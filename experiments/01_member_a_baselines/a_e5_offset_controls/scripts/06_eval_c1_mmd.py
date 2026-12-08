#!/usr/bin/env python3
"""A-E5 C1：对 device05-08 的 CDPA-MMD 预测重算 step1 GE 与校准指标。"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
A4 = HERE.parent / "a_e4_real_device"
sys.path.insert(0, str(A4 / "scripts"))
from xmega_common import (calibration_stats, first_ntge, ge_curve, load_device,
                          stable_ntge)


def main():
    rows = []
    for target in ("device05", "device06", "device07", "device08"):
        d = load_device(target)
        y = d["Y_attack"].astype(np.int64)
        pt = d["plaintexts_attack"].reshape(-1).astype(np.uint8)
        key = int(d["key"])
        for seed in (42, 43, 44):
            rd = HERE / "results/runs" / f"cdpa_mmd_{target}_s{seed}"
            pp = rd / "predictions_attack.npy"
            if not pp.exists():
                print("missing", pp, flush=True); continue
            probs = np.load(pp)
            curve = ge_curve(probs, pt, key, step=1)
            first = first_ntge(curve); stable = stable_ntge(curve)
            cal = calibration_stats(probs, y)
            ge = {q: next((g for t, g in curve if t == q), None) for q in (1, 5, 10, 20, 50, 100)}
            rows.append({"run": rd.name, "target": target, "seed": seed,
                         "ntge_first_step1": first, "ntge_stable_step1": stable,
                         "ge1": ge[1], "ge5": ge[5], "ge10": ge[10], "ge20": ge[20],
                         "ge50": ge[50], "ge100": ge[100], "ge5000": curve[-1][1],
                         "accuracy": cal["accuracy"], "ece_15bin": cal["ece_15bin"],
                         "top1_share": cal["top1_share"],
                         "confident_wrong_ge_0.9": cal["confident_wrong_ge_0.9"],
                         "target_adapt_used": 25000,
                         "n_total_stable": (stable if stable is not None else 5000) + 25000})
            print(rd.name, "NTGE", stable, "acc", round(cal["accuracy"], 4), flush=True)
    out = HERE / "results/c1_mmd_step1.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("wrote", out, len(rows))


if __name__ == "__main__":
    main()
