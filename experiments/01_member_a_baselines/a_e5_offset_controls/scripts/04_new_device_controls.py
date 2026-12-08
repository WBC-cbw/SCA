#!/usr/bin/env python3
"""A-E5 C1：新目标设备（05-08）的 Source Only / 目标全局标量均值 / 仿射控制。

不训练；均值只来自 target_adapt 的 X。所有 run 写入 A-E5 results/runs，
predictions_attack.npy 保留供 step1 复核。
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

BUDGETS = (1, 10, 100, 25000)
METHODS = ["source_only"] + [f"mean_scalar_n{n}" for n in BUDGETS] + ["mean_std_affine"]


def infer(model, x_raw, device):
    return predict_probs(model, x_raw[:, None, :].astype(np.float32), device=device)


def evaluate(probs, y, pt, key, budget):
    curve = ge_curve(probs, pt, key, step=1)
    first = first_ntge(curve); stable = stable_ntge(curve)
    ge = {q: next((g for t, g in curve if t == q), None) for q in (1, 5, 10, 20, 50, 100)}
    cal = calibration_stats(probs, y)
    return {"accuracy": cal["accuracy"], "ece_15bin": cal["ece_15bin"],
            "top1_share": cal["top1_share"],
            "confident_wrong_ge_0.9": cal["confident_wrong_ge_0.9"],
            "ntge_first_step1": first, "ntge_stable_step1": stable,
            "ge1": ge[1], "ge5": ge[5], "ge10": ge[10], "ge20": ge[20],
            "ge50": ge[50], "ge100": ge[100], "ge5000": curve[-1][1],
            "n_total_stable": (stable if stable is not None else 5000) + budget,
            "target_adapt_used": budget}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="device05,device06,device07,device08")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--out", default=str(A5 / "results/new_device_controls.csv"))
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    src = load_device("device01")
    mu_s = float(src["X_train"][:20000].mean()); sd_s = float(src["X_train"][:20000].std())
    ys = src["Y_train"][:20000].astype(np.int64)
    prior = np.bincount(ys, minlength=9).astype(np.float64) / len(ys)
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    rows = []
    for target in targets:
        d = load_device(target)
        xa = d["X_attack"].astype(np.float32); y = d["Y_attack"].astype(np.int64)
        pt = d["plaintexts_attack"].reshape(-1).astype(np.uint8); key = int(d["key"])
        adapt = d["X_train"].astype(np.float32)
        for seed in seeds:
            model = XMEGACNN(num_classes=9).to(device)
            st = torch.load(str(ROOT / "outputs/models/a_e4" / f"source_s{seed}" / "ckpt.pt"),
                            map_location=device, weights_only=False)
            model.load_state_dict(st["model"]); model.eval()
            variants = [("source_only", 0, (xa - mu_s) / sd_s)]
            for n in BUDGETS:
                mu = float(adapt[:n].mean())
                variants.append((f"mean_scalar_n{n}", n, (xa - mu) / sd_s))
            mu, sd = float(adapt.mean()), float(adapt.std())
            variants.append(("mean_std_affine", 25000, (xa - mu) / sd))
            for method, budget, x_raw in variants:
                probs = infer(model, x_raw, device)
                m = evaluate(probs, y, pt, key, budget)
                run = f"{method}_{target}_s{seed}"
                rd = HERE.parent / "results/runs" / run
                rd.mkdir(parents=True, exist_ok=True)
                np.save(rd / "predictions_attack.npy", probs.astype(np.float32))
                rec = {"run": run, "method": method, "target": target, "seed": seed,
                       "budget": budget, "mu_s": mu_s, "sd_s": sd_s, **m}
                (rd / "eval.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False),
                                              encoding="utf-8")
                rows.append(rec)
                print(run, "NTGE", m["ntge_stable_step1"], "acc", round(m["accuracy"], 4),
                      flush=True)
    fields = list(rows[0].keys())
    with Path(args.out).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    print("wrote", args.out, len(rows))


if __name__ == "__main__":
    main()
