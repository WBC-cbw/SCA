#!/usr/bin/env python3
"""A-E5 C2：反向源模型训练（device02/04 各自同域 9 类 HW 模型）。

源模型只使用源设备数据；device01 不参与训练、选模或统计量估计。
输出 ckpt 到 outputs/models/a_e5_c2/（不入 Git），指标写入 results/c2_reverse/source_models/。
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
from c2_common import C2, ROOT, load_c2_protocol, load_device, metrics, save_json  # noqa: E402

from xmega_common import (XMEGACNN, accuracy, count_params, ge_curve,  # noqa: E402
                          monitor_stats, collapse_level, predict_probs,
                          seed_everything)

SRC = HERE.parent / "a_e4_real_device" / "scripts"
sys.path.insert(0, str(SRC))
from xmega_common import calibration_stats, first_ntge, stable_ntge  # noqa: E402


def evaluate_metrics(probs, y, pt, key):
    curve = ge_curve(probs, pt, key, step=1)
    cal = calibration_stats(probs, y)
    return {
        "accuracy": cal["accuracy"], "ece_15bin": cal["ece_15bin"],
        "top1_share": cal["top1_share"],
        "mean_entropy_nats": cal["mean_entropy_nats"],
        "ntge_first_step1": first_ntge(curve),
        "ntge_stable_step1": stable_ntge(curve),
        "ge5000": curve[-1][1] if curve else None,
        "curve_points": len(curve),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="device02,device04")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--epochs", type=int, default=75)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()
    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    all_rows = []
    for source in sources:
        d = load_c2_protocol(source)
        xs, ys = d["source_train_x"], d["source_train_y"]
        xv, yv = d["source_val_x"], d["source_val_y"]
        xa, ya = d["source_attack_y"], d["source_attack_y"]
        xa_norm = d["source_only_target_x"]  # placeholder, replaced below
        # 源设备自己的 attack 归一化（不是 target device01）
        src = load_device(source)
        xa_raw = src["X_attack"].astype(np.float32)
        xa_norm = ((xa_raw - d["norm_mean"]) / d["norm_std"])[:, None, :]
        xa = xa_norm
        pa = d["source_attack_plaintext"]
        key = d["source_key"]
        for seed in seeds:
            run = f"source_rev_{source}_s{seed}"
            out = C2 / "source_models" / run
            model_dir = ROOT / "outputs/models/a_e5_c2" / run
            out.mkdir(parents=True, exist_ok=True)
            model_dir.mkdir(parents=True, exist_ok=True)
            ckpt_path = model_dir / "ckpt.pt"
            hist_path = out / "history.json"
            meta_path = out / "run_meta.json"
            if args.skip_existing and meta_path.exists():
                print("[skip existing]", run, flush=True)
                all_rows.append(json.loads(meta_path.read_text(encoding="utf-8")))
                continue
            seed_everything(seed)
            model = XMEGACNN(num_classes=9).to(device)
            opt = torch.optim.RMSprop(model.parameters(), lr=args.lr)
            ce = nn.CrossEntropyLoss()
            history = {"epochs": [], "cls_loss": [], "train_acc": [], "val_acc": [],
                       "val_ce": [], "attack_acc": [], "ge_probe": [], "monitor": [],
                       "epoch_seconds": [], "collapse_flags": []}
            start_epoch = 0
            if ckpt_path.exists() and hist_path.exists():
                st = torch.load(str(ckpt_path), map_location=device, weights_only=False)
                start_epoch = int(st.get("epoch", 0))
                if start_epoch >= args.epochs:
                    print("[already done]", run, start_epoch, flush=True)
                    if meta_path.exists():
                        all_rows.append(json.loads(meta_path.read_text(encoding="utf-8")))
                    continue
                model.load_state_dict(st["model"])
                opt.load_state_dict(st["optimizer"])
                history = st.get("history", history)
                print(f"[resume] {run} from epoch {start_epoch}", flush=True)
            bs = args.batch_size
            n = len(xs)
            t_all = time.time()
            for epoch in range(start_epoch + 1, args.epochs + 1):
                t0 = time.time()
                model.train()
                perm = np.random.permutation(n)
                tot_loss = 0.0; tot_correct = 0; tot_n = 0
                for s in range(0, n, bs):
                    idx = perm[s:s+bs]
                    xb = torch.from_numpy(xs[idx]).to(device)
                    yb = torch.from_numpy(ys[idx]).to(device)
                    logits = model(xb)
                    loss = ce(logits, yb)
                    opt.zero_grad(); loss.backward(); opt.step()
                    k = len(idx)
                    tot_loss += float(loss.item()) * k
                    tot_correct += int((logits.argmax(1) == yb).sum().item())
                    tot_n += k
                model.eval()
                val_acc = accuracy(model, xv, yv, device=device)
                with torch.no_grad():
                    vp = []
                    for s in range(0, len(xv), 2000):
                        vp.append(torch.softmax(model(torch.from_numpy(xv[s:s+2000]).to(device)), 1).cpu().numpy())
                    vp = np.concatenate(vp)
                    val_ce = float(-np.log(np.clip(vp[np.arange(len(yv)), yv], 1e-12, 1.0)).mean())
                attack_acc = accuracy(model, xa, ya, device=device)
                probe_rank = None
                if epoch % 2 == 0 or epoch == args.epochs:
                    pp = predict_probs(model, xa[:500], device=device)
                    curve = ge_curve(pp, pa[:500], key, step=100)
                    probe_rank = curve[-1][1] if curve else None
                mon = monitor_stats(predict_probs(model, xa[:2000], device=device))
                flag = collapse_level(mon["top1_share"])
                sec = time.time() - t0
                history["epochs"].append(epoch)
                history["cls_loss"].append(tot_loss / tot_n)
                history["train_acc"].append(tot_correct / tot_n)
                history["val_acc"].append(val_acc)
                history["val_ce"].append(val_ce)
                history["attack_acc"].append(attack_acc)
                history["ge_probe"].append(probe_rank)
                history["monitor"].append(mon)
                history["epoch_seconds"].append(sec)
                history["collapse_flags"].append(flag)
                print(json.dumps({"run": run, "epoch": epoch,
                                  "cls": round(tot_loss/tot_n, 4),
                                  "train_acc": round(tot_correct/tot_n, 4),
                                  "val_acc": round(val_acc, 4),
                                  "val_ce": round(val_ce, 4),
                                  "attack_acc": round(attack_acc, 4),
                                  "ge_probe": probe_rank,
                                  "top1": round(mon["top1_share"], 4),
                                  "sec": round(sec, 1)}), flush=True)
                if epoch % args.save_every == 0 or epoch == args.epochs:
                    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                                "epoch": epoch, "history": history}, str(ckpt_path))
                    save_json(hist_path, history)
            model.eval()
            probs = predict_probs(model, xa, device=device)
            np.save(out / "predictions_source_attack.npy", probs.astype(np.float32))
            ev = evaluate_metrics(probs, ya, pa, key)
            final_val = float(history["val_acc"][-1]) if history["val_acc"] else 0.0
            status = "ok" if (final_val >= 0.20 and ev["ntge_stable_step1"] is not None) else "failed"
            meta = {
                "run": run, "method": "source_only_reverse", "source_device": source,
                "target_device": "device01", "seed": seed,
                "epochs": args.epochs, "lr": args.lr, "batch_size": bs,
                "optimizer": "RMSprop", "num_classes": 9, "input_length": 500,
                "params": count_params(model), "norm_mean": d["norm_mean"],
                "norm_std": d["norm_std"], "target_adapt_used": 0,
                "train_seconds": round(time.time() - t_all, 1),
                "source_train_shape": list(xs.shape), "source_val_shape": list(xv.shape),
                "source_attack_shape": list(xa.shape),
                "final_val_acc": final_val,
                "final_attack_acc": history["attack_acc"][-1] if history["attack_acc"] else None,
                "source_eval_step1": ev, "status": status,
                "ckpt": str(ckpt_path), "ckpt_bytes": int(ckpt_path.stat().st_size),
                "ckpt_sha256": "", "input_norm": "(x - source_train_mean)/source_train_std",
                "target_used_for_training": False,
            }
            meta["ckpt_sha256"] = __import__("hashlib").sha256(ckpt_path.read_bytes()).hexdigest()
            save_json(meta_path, meta)
            save_json(out / "source_eval.json", ev)
            all_rows.append(meta)
            print("META", json.dumps({k: meta[k] for k in (
                "run", "final_val_acc", "source_eval_step1", "status", "train_seconds")},
                ensure_ascii=False), flush=True)
    # 汇总（重新扫目录，避免半途失败时丢行）
    rows = []
    for p in sorted((C2 / "source_models").glob("source_rev_*/run_meta.json")):
        rows.append(json.loads(p.read_text(encoding="utf-8")))
    from c2_common import write_csv
    write_csv(C2 / "c2_source_models.csv", rows)


if __name__ == "__main__":
    main()
