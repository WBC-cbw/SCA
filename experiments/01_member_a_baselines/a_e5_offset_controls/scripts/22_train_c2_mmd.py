#!/usr/bin/env python3
"""A-E5 C2：反向 CDPA-MMD（device02/04 -> device01），λ_MMD=0.1。

与 C1 使用同样的 9 类 Official CNN、RMSprop 1e-5、batch 200、75 epochs；
唯一变化是源设备与目标设备，从对应反向源模型初始化。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from c2_common import C2, ROOT, load_c2_protocol, metrics, save_json  # noqa: E402

A4 = HERE.parent / "a_e4_real_device" / "scripts"
sys.path.insert(0, str(A4))
from xmega_common import (CDPANet, MMD_LAYERS, accuracy, collapse_level,  # noqa: E402
                          count_params, ge_curve, monitor_stats, predict_probs,
                          seed_everything)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-device", required=True, choices=["device02", "device04"])
    ap.add_argument("--target", default="device01", choices=["device01"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=75)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=200)
    ap.add_argument("--lambda-mmd", type=float, default=0.1)
    ap.add_argument("--probe-every", type=int, default=2)
    ap.add_argument("--probe-traces", type=int, default=500)
    ap.add_argument("--monitor-n", type=int, default=2000)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()
    source = args.source_device
    run = f"cdpa_mmd_rev_{source}_s{args.seed}"
    out = C2 / "runs" / run
    out.mkdir(parents=True, exist_ok=True)
    if args.skip_existing and (out / "eval.json").exists():
        print("[skip existing]", run, flush=True)
        return
    src_meta = C2 / "source_models" / f"source_rev_{source}_s{args.seed}" / "run_meta.json"
    if not src_meta.exists():
        raise FileNotFoundError(f"missing source meta: {src_meta}")
    src_info = json.loads(src_meta.read_text(encoding="utf-8"))
    if src_info.get("status") != "ok":
        raise RuntimeError(f"source model not usable: {src_info.get('status')} {src_meta}")
    d = load_c2_protocol(source, args.target)
    xs, ys = d["source_train_x"], d["source_train_y"]
    xv, yv = d["source_val_x"], d["source_val_y"]
    xt = ((d["target_adapt_raw"] - d["norm_mean"]) / d["norm_std"])[:, None, :]
    xa = d["source_only_target_x"]
    ya = d["target_attack_y"]
    pa = d["target_attack_plaintext"]
    key = d["target_key"]
    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    model = CDPANet(num_classes=9).to(device)
    ckpt = ROOT / "outputs/models/a_e5_c2" / f"source_rev_{source}_s{args.seed}" / "ckpt.pt"
    sd = torch.load(str(ckpt), map_location=device, weights_only=False)["model"]
    mapped = {f"backbone.{k}": v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"source load mismatch: missing={missing} unexpected={unexpected}")
    opt = torch.optim.RMSprop(model.parameters(), lr=args.lr)
    ce = nn.CrossEntropyLoss()
    n_params = count_params(model)
    probe_x = xa[:args.probe_traces]; probe_p = pa[:args.probe_traces]
    monitor_x = xt[:min(args.monitor_n, len(xt))]
    history = {"epochs": [], "cls_loss": [], "adapt_loss": [], "val_acc": [],
               "attack_acc": [], "mmd": [], "monitor": [], "ge_probe": [],
               "epoch_seconds": [], "collapse_flags": []}
    bs = args.batch_size
    n, nt = len(xs), len(xt)
    t_all = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        perm = np.random.permutation(n)
        tperm = np.random.permutation(nt); tptr = 0
        ep = {"cls": 0.0, "adapt": 0.0, "mmd": 0.0, "cnt": 0}
        for s in range(0, n, bs):
            idx = perm[s:s+bs]; k = len(idx)
            if tptr + k > nt:
                tperm = np.random.permutation(nt); tptr = 0
            tix = tperm[tptr:tptr+k]; tptr += k
            xb = torch.from_numpy(xs[idx]).to(device)
            yb = torch.from_numpy(ys[idx]).to(device)
            tb = torch.from_numpy(xt[tix]).to(device)
            logits_s, terms = model.forward_pair(xb, tb, layers=MMD_LAYERS if args.lambda_mmd > 0 else ())
            cls_loss = ce(logits_s, yb)
            mmd = sum(terms.values()) if terms else torch.zeros((), device=device)
            loss = cls_loss + args.lambda_mmd * mmd
            opt.zero_grad(); loss.backward(); opt.step()
            ep["cls"] += float(cls_loss.item()) * k
            ep["adapt"] += float(loss.item() - cls_loss.item()) * k
            ep["mmd"] += float(mmd.item()) * k
            ep["cnt"] += k
        model.eval()
        val_acc = accuracy(model, xv, yv, device=device)
        attack_acc = accuracy(model, xa, ya, device=device) if (epoch % 5 == 0 or epoch == args.epochs) else None
        mon = monitor_stats(predict_probs(model, monitor_x, device=device))
        flag = collapse_level(mon["top1_share"])
        probe_rank = None
        if epoch % args.probe_every == 0 or epoch == args.epochs:
            pp = predict_probs(model, probe_x, device=device)
            curve = ge_curve(pp, probe_p, key, step=100)
            probe_rank = curve[-1][1] if curve else None
        sec = time.time() - t0
        history["epochs"].append(epoch)
        history["cls_loss"].append(ep["cls"] / ep["cnt"])
        history["adapt_loss"].append(ep["adapt"] / ep["cnt"])
        history["val_acc"].append(val_acc)
        history["attack_acc"].append(attack_acc)
        history["mmd"].append(ep["mmd"] / ep["cnt"] if args.lambda_mmd > 0 else None)
        history["monitor"].append(mon)
        history["ge_probe"].append(probe_rank)
        history["epoch_seconds"].append(sec)
        history["collapse_flags"].append(flag)
        print(json.dumps({"run": run, "epoch": epoch,
                          "cls": round(ep["cls"]/ep["cnt"], 4),
                          "adapt": round(ep["adapt"]/ep["cnt"], 4),
                          "mmd": round(ep["mmd"]/ep["cnt"], 4) if args.lambda_mmd > 0 else None,
                          "val_acc": round(val_acc, 4),
                          "ge_probe": probe_rank,
                          "top1": round(mon["top1_share"], 3),
                          "sec": round(sec, 1)}), flush=True)
    probs = predict_probs(model, xa, device=device)
    m = metrics(probs, ya, pa, key, budget=25000)
    np.save(out / "predictions_attack.npy", probs.astype(np.float32))
    save_json(out / "history.json", history)
    ev = {"run": run, "method": "cdpa_mmd", "source_device": source,
          "target_device": args.target, "seed": args.seed, "key": key,
          "params": n_params, "train_seconds": round(time.time() - t_all, 1),
          "source_ckpt": str(ckpt), "source_ckpt_sha256": src_info.get("ckpt_sha256"),
          "lambda_mmd": args.lambda_mmd, "target_adapt_used": 25000,
          "source_train_shape": list(xs.shape),
          "target_adapt_shape": list(xt.shape),
          "target_attack_shape": list(xa.shape),
          "norm_mean": d["norm_mean"], "norm_std": d["norm_std"],
          "target_adapt_raw_mean": d["target_adapt_raw_mean"],
          "target_attack_raw_mean": d["target_attack_raw_mean"],
          "target_labels_used_for_training": False,
          **{k: v for k, v in m.items() if k != "curve"},
          "ge_curve": m["curve"]}
    save_json(out / "eval.json", ev)
    save_json(out / "run_meta.json", {**ev, "history_epochs": len(history["epochs"]),
                                     "batch_size": bs, "lr": args.lr,
                                     "optimizer": "RMSprop",
                                     "final_val_acc": history["val_acc"][-1],
                                     "final_attack_acc": history["attack_acc"][-1]})
    print("RESULT", json.dumps({k: ev[k] for k in (
        "run", "ntge_first_step1", "ntge_stable_step1", "ge5000", "accuracy",
        "train_seconds")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
