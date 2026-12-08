#!/usr/bin/env python3
"""A-E4：source_val 平移敏感度曲线与增广强度 S 的自动估计。

由于增广是随机 ±S 均匀平移，平均位移幅度约 S/2，故候选规则把曲线上的
临界位移 s* 乘 2 作为 S。三条规则（R1 accuracy 半降、R2 CE 峰值、R2b rank 饱和）
全部记录；主规则在结果中固定并写入 configs。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from xmega_common import (HERE, ROOT, XMEGACNN, count_params, ge_curve, load_device,
                          predict_probs, save_json, seed_everything)

SHIFTS = [0, 5, 10, 25, 50, 75, 100, 150, 200, 250]
SEEDS = [42, 43, 44]


def shift_fixed(x, s, mode="edge"):
    if s == 0:
        return x
    length = x.shape[2]
    idx = torch.arange(length, device=x.device).unsqueeze(0) - s
    idx = idx.expand(x.shape[0], -1)
    if mode == "edge":
        out = x.gather(2, idx.clamp(0, length - 1).unsqueeze(1))
    else:
        valid = ((idx >= 0) & (idx < length)).unsqueeze(1).to(x.dtype)
        out = x.gather(2, idx.clamp(0, length - 1).unsqueeze(1)) * valid
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results/sensitivity.json"))
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d = load_device("device01")
    xv_raw = d["X_train"][20000:25000].astype(np.float32)
    pv = d["plaintexts_train"][20000:25000].reshape(-1).astype(np.uint8)
    yv = d["Y_train"][20000:25000].astype(np.int64)
    key = int(d["key"])
    mean, std = float(d["X_train"][:20000].mean()), float(d["X_train"][:20000].std())
    xv = (((xv_raw - mean) / std)[:, None, :])
    xv_t = torch.from_numpy(xv).to(device)

    rows = []
    for seed in SEEDS:
        ckpt = ROOT / "outputs/models/a_e4" / f"source_s{seed}" / "ckpt.pt"
        model = XMEGACNN(num_classes=9).to(device)
        st = torch.load(str(ckpt), map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); model.eval()
        for s in SHIFTS:
            directions = [1] if s == 0 else [1, -1]
            for direction in directions:
                xs = shift_fixed(xv_t, direction * s, mode="edge")
                probs = predict_probs(model, xs.cpu().numpy(), device=device)
                pred = probs.argmax(1)
                acc = float((pred == yv).mean())
                ce = float(-np.log(np.clip(probs[np.arange(len(yv)), yv], 1e-12, 1.0)).mean())
                curve = ge_curve(probs, pv, key, step=100)
                row = {"seed": seed, "s": int(s), "direction": int(direction),
                       "accuracy": acc, "ce": ce,
                       "rank_final": int(curve[-1][1]) if curve else None,
                       "rank_mean": float(np.mean([g for _, g in curve])) if curve else None,
                       "ntge_first": next((t for t, g in curve if g == 0), None)}
                rows.append(row)
                print(json.dumps(row), flush=True)
    save_json(args.out, {"shifts": SHIFTS, "seeds": SEEDS, "rows": rows,
                         "n_val": int(len(yv)), "key": key,
                         "norm_mean": mean, "norm_std": std})
    print("wrote", args.out)


if __name__ == "__main__":
    main()
