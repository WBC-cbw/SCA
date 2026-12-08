#!/usr/bin/env python3
"""A-E4：XMEGA device01 同域源模型训练（9 类 HW，官方 500 点 CNN 配方）。"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from xmega_common import (HERE, ROOT, XMEGACNN, accuracy, count_params, ge_curve,
                          load_device, monitor_stats, collapse_level, predict_probs,
                          save_json, seed_everything, shift_augment)

SRC_DEVICE = "device01"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=75)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=200)
    ap.add_argument("--probe-every", type=int, default=2)
    ap.add_argument("--probe-traces", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    run = f"source_s{args.seed}" + (f"_{args.tag}" if args.tag else "")
    out_dir = HERE / "results/source" / run
    model_dir = ROOT / "outputs/models/a_e4" / run
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    d = load_device(SRC_DEVICE)
    xs_raw = d["X_train"][:20000].astype(np.float32)
    xv_raw = d["X_train"][20000:25000].astype(np.float32)
    xa_raw = d["X_attack"].astype(np.float32)
    mean, std = float(xs_raw.mean()), float(xs_raw.std())
    xs = ((xs_raw - mean) / std)[:, None, :]
    xv = ((xv_raw - mean) / std)[:, None, :]
    xa = ((xa_raw - mean) / std)[:, None, :]
    ys = d["Y_train"][:20000].astype(np.int64)
    yv = d["Y_train"][20000:25000].astype(np.int64)
    ya = d["Y_attack"].astype(np.int64)
    pa = d["plaintexts_attack"].reshape(-1).astype(np.uint8)
    key = int(d["key"])
    if args.limit_train:
        xs, ys = xs[:args.limit_train], ys[:args.limit_train]

    model = XMEGACNN(num_classes=9).to(device)
    opt = torch.optim.RMSprop(model.parameters(), lr=args.lr)
    ce = nn.CrossEntropyLoss()
    n_params = count_params(model)

    history = {"epochs": [], "cls_loss": [], "train_acc": [], "val_acc": [], "val_ce": [],
               "attack_acc": [], "ge_probe": [], "monitor": [], "epoch_seconds": [], "collapse_flags": []}
    start_epoch = 0
    ckpt_path = model_dir / "ckpt.pt"
    hist_path = out_dir / "history.json"
    if ckpt_path.exists() and hist_path.exists():
        st = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["optimizer"])
        history = st["history"]; start_epoch = st["epoch"]
        print(f"[resume] {run} from epoch {start_epoch}", flush=True)

    probe_x = xa[:args.probe_traces]
    probe_p = pa[:args.probe_traces]
    bs = args.batch_size
    n = len(xs)
    t_all = time.time()
    for epoch in range(start_epoch + 1, args.epochs + 1):
        t0 = time.time()
        model.train()
        perm = np.random.permutation(n)
        tot_loss = 0.0
        tot_correct = 0
        tot_n = 0
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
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
        if epoch % args.probe_every == 0 or epoch == args.epochs:
            pp = predict_probs(model, probe_x, device=device)
            curve = ge_curve(pp, probe_p, key, step=100)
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
        print(json.dumps({"epoch": epoch, "cls": round(tot_loss/tot_n, 4),
                          "train_acc": round(tot_correct/tot_n, 4), "val_acc": round(val_acc, 4),
                          "val_ce": round(val_ce, 4), "attack_acc": round(attack_acc, 4),
                          "ge_probe": probe_rank, "top1": round(mon["top1_share"], 4),
                          "sec": round(sec, 1)}), flush=True)
        if epoch % args.save_every == 0 or epoch == args.epochs:
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                        "epoch": epoch, "history": history}, str(ckpt_path))
            save_json(hist_path, history)

    meta = {
        "run": run, "method": "source_only", "source_device": SRC_DEVICE,
        "seed": args.seed, "epochs": args.epochs, "lr": args.lr, "batch_size": bs,
        "optimizer": "RMSprop", "input": "raw int8-like ADC, global affine (x-mean)/std",
        "norm_mean": mean, "norm_std": std, "num_classes": 9,
        "params": n_params, "input_length": 500,
        "train_seconds": round(time.time() - t_all, 1),
        "source_train": list(xs.shape), "source_val": list(xv.shape),
        "same_domain_attack": list(xa.shape), "key": key,
        "final_val_acc": history["val_acc"][-1] if history["val_acc"] else None,
        "final_attack_acc": history["attack_acc"][-1] if history["attack_acc"] else None,
        "final_probe_ge": history["ge_probe"][-1] if history["ge_probe"] else None,
        "ckpt": str(ckpt_path), "ckpt_bytes": int(ckpt_path.stat().st_size) if ckpt_path.exists() else None,
    }
    save_json(out_dir / "run_meta.json", meta)
    save_json(out_dir / "history.json", history)
    print("META", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
