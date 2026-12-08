#!/usr/bin/env python3
"""A-E5 A3：单条 target_adapt 轨迹估计全局标量均值的重复稳定性。

每个 target x source seed 独立抽 20 条轨迹（有放回，抽样种子单独记录），
每次只用这 1 条轨迹的标量均值做 DC 去偏，然后源模型推理 target_attack。
同时给出 10/100/25000 条均值和目标仿射的确定性对照。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
A5 = HERE.parent
A4 = A5.parents[0] / "a_e4_real_device"
sys.path.insert(0, str(A4 / "scripts"))
from xmega_common import (ROOT, XMEGACNN, calibration_stats, first_ntge,  # noqa: E402
                          ge_curve, load_device, predict_probs, stable_ntge)


def stats_curve(probs, y, pt, key, prior=None):
    curve = ge_curve(probs, pt, key, step=1, prior=prior)
    first = first_ntge(curve)
    stable = stable_ntge(curve)
    ge = {q: next((g for t, g in curve if t == q), None)
          for q in (1, 5, 10, 20, 50, 100)}
    cal = calibration_stats(probs, y)
    return {"first": first, "stable": stable, "ge": ge,
            "ge5000": curve[-1][1] if curve else None,
            "accuracy": cal["accuracy"], "ece_15bin": cal["ece_15bin"],
            "top1_share": cal["top1_share"],
            "confident_wrong_ge_0.9": cal["confident_wrong_ge_0.9"]}


def infer_with_mu(model, xa, mu, src_std, device):
    x = ((xa - mu) / src_std)[:, None, :]
    return predict_probs(model, x, device=device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="device02,device04")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--out", default=str(A5 / "results/xmega_mean_stability.csv"))
    ap.add_argument("--out-json", default=str(A5 / "results/xmega_mean_stability.json"))
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    src = load_device("device01")
    src_std = float(src["X_train"][:20000].std())
    ys = src["Y_train"][:20000].astype(np.int64)
    prior = np.bincount(ys, minlength=9).astype(np.float64) / len(ys)
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    rows = []
    for target in targets:
        d = load_device(target)
        xa = d["X_attack"].astype(np.float32)
        y = d["Y_attack"].astype(np.int64)
        pt = d["plaintexts_attack"].reshape(-1).astype(np.uint8)
        key = int(d["key"])
        adapt = d["X_train"].astype(np.float32)
        for seed in seeds:
            model = XMEGACNN(num_classes=9).to(device)
            st = torch.load(str(ROOT / "outputs/models/a_e4" / f"source_s{seed}" / "ckpt.pt"),
                            map_location=device, weights_only=False)
            model.load_state_dict(st["model"]); model.eval()
            # 固定抽样种子：只依赖 target 与 source seed，不依赖结果
            samp_seed = 500000 + seed * 100 + (int(target[-2:]) * 1000)
            rng = np.random.default_rng(samp_seed)
            idxs = rng.integers(0, len(adapt), size=args.draws)
            for draw, idx in enumerate(idxs):
                mu = float(adapt[int(idx)].mean())
                probs = infer_with_mu(model, xa, mu, src_std, device)
                m = stats_curve(probs, y, pt, key)
                rows.append({"target": target, "source_seed": seed, "draw": draw,
                             "sampling_seed": samp_seed, "adapt_index": int(idx),
                             "n_target_unlabeled": 1, "mu": mu,
                             "ntge_first": m["first"], "ntge_stable": m["stable"],
                             "ge1": m["ge"][1], "ge5": m["ge"][5], "ge10": m["ge"][10],
                             "ge20": m["ge"][20], "ge50": m["ge"][50], "ge100": m["ge"][100],
                             "ge5000": m["ge5000"], "accuracy": m["accuracy"],
                             "ece_15bin": m["ece_15bin"], "top1_share": m["top1_share"],
                             "confident_wrong_ge_0.9": m["confident_wrong_ge_0.9"],
                             "N_total": (m["stable"] if m["stable"] is not None else 5000) + 1})
                print(target, seed, "draw", draw, "idx", int(idx),
                      "NTGE", m["stable"], "acc", round(m["accuracy"], 4), flush=True)
            for n in (10, 100, 25000):
                mu = float(adapt[:n].mean())
                probs = infer_with_mu(model, xa, mu, src_std, device)
                m = stats_curve(probs, y, pt, key)
                rows.append({"target": target, "source_seed": seed, "draw": -1,
                             "sampling_seed": -1, "adapt_index": -1,
                             "n_target_unlabeled": n, "mu": mu,
                             "ntge_first": m["first"], "ntge_stable": m["stable"],
                             "ge1": m["ge"][1], "ge5": m["ge"][5], "ge10": m["ge"][10],
                             "ge20": m["ge"][20], "ge50": m["ge"][50], "ge100": m["ge"][100],
                             "ge5000": m["ge5000"], "accuracy": m["accuracy"],
                             "ece_15bin": m["ece_15bin"], "top1_share": m["top1_share"],
                             "confident_wrong_ge_0.9": m["confident_wrong_ge_0.9"],
                             "N_total": (m["stable"] if m["stable"] is not None else 5000) + n})
                print(target, seed, "n", n, "NTGE", m["stable"],
                      "acc", round(m["accuracy"], 4), flush=True)
            # 目标仿射（均值/标准差均为全局标量）
            mu, sd = float(adapt.mean()), float(adapt.std())
            xan = ((xa - mu) / sd)[:, None, :]
            probs = predict_probs(model, xan, device=device)
            m = stats_curve(probs, y, pt, key)
            rows.append({"target": target, "source_seed": seed, "draw": -2,
                         "sampling_seed": -1, "adapt_index": -1,
                         "n_target_unlabeled": 25000, "mu": mu, "target_sd": sd,
                         "ntge_first": m["first"], "ntge_stable": m["stable"],
                         "ge1": m["ge"][1], "ge5": m["ge"][5], "ge10": m["ge"][10],
                         "ge20": m["ge"][20], "ge50": m["ge"][50], "ge100": m["ge"][100],
                         "ge5000": m["ge5000"], "accuracy": m["accuracy"],
                         "ece_15bin": m["ece_15bin"], "top1_share": m["top1_share"],
                         "confident_wrong_ge_0.9": m["confident_wrong_ge_0.9"],
                         "N_total": (m["stable"] if m["stable"] is not None else 5000) + 25000})
            print(target, seed, "affine", "NTGE", m["stable"],
                  "acc", round(m["accuracy"], 4), flush=True)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    fields = sorted({k for r in rows for k in r})
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    print("wrote", out, len(rows))


if __name__ == "__main__":
    main()
