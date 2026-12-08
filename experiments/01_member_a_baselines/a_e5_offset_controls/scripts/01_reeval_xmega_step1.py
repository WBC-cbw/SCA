#!/usr/bin/env python3
"""A-E5 A2：对 A-E4 已有 XMEGA 预测按 step1/5/10 重算 GE。

不重新训练；仅读取 A-E4 results/runs/*/predictions_attack.npy。
输出每个 run 的 GE@1/5/10/20/50/100、first/stable NTGE（step1 主口径）、
accuracy/ECE/top1，以及 N_total@stable = NTGE + 实际 target_adapt 条数。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
A5 = HERE.parent
A4 = A5.parents[0] / "a_e4_real_device"  # a_e5 的兄弟目录
sys.path.insert(0, str(A4 / "scripts"))
from xmega_common import (calibration_stats, first_ntge, ge_curve, load_device,  # noqa: E402
                          stable_ntge)

STEPS = (1, 5, 10)
QUERY = (1, 5, 10, 20, 50, 100)
METHODS = ("source_only", "cdpa_mmd", "dann", "cdan_sca", "aug_only", "aug_mmd")
ADAPT_BUDGET = {"source_only": 0, "cdpa_mmd": 25000, "dann": 25000,
                "cdan_sca": 25000, "aug_only": 25000, "aug_mmd": 25000,
                "source_affine": 25000}


def parse_run(run: str):
    parts = run.split("_")
    if run.startswith("source_affine_"):
        return "source_affine", parts[-2], int(parts[-1][1:])
    if run.startswith("source_only_"):
        return "source_only", parts[-2], int(parts[-1][1:])
    # <method>_<deviceXX>_s<seed>[_tag]
    method = "_".join(parts[:-2])
    target = parts[-2]
    seed = int(parts[-1].split("_")[0][1:])
    return method, target, seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a4-root", default=str(A4))
    ap.add_argument("--out", default=str(A5 / "results/reeval_xmega_step1"))
    args = ap.parse_args()
    a4 = Path(args.a4_root)
    out = Path(args.out); (out / "runs").mkdir(parents=True, exist_ok=True)
    rows = []
    for run_dir in sorted((a4 / "results/runs").iterdir()):
        if not run_dir.is_dir():
            continue
        run = run_dir.name
        if "_smoke" in run or "_aug50" in run or "_pilot" in run:
            continue
        pred_path = run_dir / "predictions_attack.npy"
        if not pred_path.exists():
            print("[skip no prediction]", run, flush=True)
            continue
        try:
            method, target, seed = parse_run(run)
        except Exception as exc:
            print("[skip parse]", run, exc, flush=True)
            continue
        if method not in METHODS:
            print("[skip method]", run, method, flush=True)
            continue
        d = load_device(target)
        probs = np.load(pred_path).astype(np.float64)
        y = d["Y_attack"].astype(np.int64)
        pt = d["plaintexts_attack"].reshape(-1).astype(np.uint8)
        key = int(d["key"])
        cal = calibration_stats(probs, y)
        rec = {"run": run, "method": method, "target": target, "seed": seed,
               "n_attack": len(probs), "accuracy": cal["accuracy"],
               "ece_15bin": cal["ece_15bin"], "top1_share": cal["top1_share"],
               "mean_entropy_nats": cal["mean_entropy_nats"],
               "confident_wrong_ge_0.9": cal["confident_wrong_ge_0.9"],
               "target_adapt_used": ADAPT_BUDGET.get(method, 25000),
               "curves": {}}
        for step in STEPS:
            curve = ge_curve(probs, pt, key, step=step)
            first = first_ntge(curve)
            stable = stable_ntge(curve)
            at = {q: next((g for t, g in curve if t == q), None) for q in QUERY if q >= step}
            rec["curves"][f"step{step}"] = {
                "first": first, "stable": stable,
                "ge_at": at,
                "ge_5000": curve[-1][1] if curve else None,
                "n_points": len(curve),
            }
        main_c = rec["curves"]["step1"]
        rec["ntge_first_step1"] = main_c["first"]
        rec["ntge_stable_step1"] = main_c["stable"]
        rec["ge1"] = main_c["ge_at"].get(1)
        rec["ge5"] = main_c["ge_at"].get(5)
        rec["ge10"] = main_c["ge_at"].get(10)
        rec["ge20"] = main_c["ge_at"].get(20)
        rec["ge50"] = main_c["ge_at"].get(50)
        rec["ge100"] = main_c["ge_at"].get(100)
        rec["ge5000"] = main_c["ge_5000"]
        base = main_c["stable"] if main_c["stable"] is not None else 5000
        rec["n_total_stable"] = base + rec["target_adapt_used"]
        rec["sr5000"] = int(main_c["ge_5000"] == 0)
        (out / "runs" / f"{run}.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False),
                                                   encoding="utf-8")
        rows.append(rec)
        print(run, "step1", rec["ntge_first_step1"], rec["ntge_stable_step1"],
              "GE@5k", rec["ge5000"], "acc", round(rec["accuracy"], 4), flush=True)
    fields = ["run", "method", "target", "seed", "accuracy", "ece_15bin", "top1_share",
              "mean_entropy_nats", "confident_wrong_ge_0.9", "target_adapt_used",
              "ntge_first_step1", "ntge_stable_step1", "n_total_stable",
              "ge1", "ge5", "ge10", "ge20", "ge50", "ge100", "ge5000", "sr5000",
              "ntge_first_step5", "ntge_stable_step5", "ntge_first_step10", "ntge_stable_step10"]
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            r2 = dict(r)
            for s in (5, 10):
                r2[f"ntge_first_step{s}"] = r["curves"][f"step{s}"]["first"]
                r2[f"ntge_stable_step{s}"] = r["curves"][f"step{s}"]["stable"]
            w.writerow({k: r2.get(k) for k in fields})
    (out / "all.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", out, "runs", len(rows))


if __name__ == "__main__":
    main()
