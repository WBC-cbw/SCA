#!/usr/bin/env python3
"""A-E4：统一重算所有 run 的 GE 曲线、NTGE、SR 与校准指标。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from xmega_common import (HERE, calibration_stats, first_ntge, ge_curve,
                          load_protocol, save_json, stable_ntge)

METHODS = ["source_only", "cdpa_mmd", "aug_only", "aug_mmd", "dann", "cdan_sca"]
TARGETS = ["device02", "device04"]


def first_le(curve, threshold=1):
    for traces, rank in curve:
        if rank <= threshold:
            return int(traces)
    return None


def stable_le(curve, threshold=1):
    if not curve or curve[-1][1] > threshold:
        return None
    start = curve[-1][0]
    for traces, rank in reversed(curve):
        if rank > threshold:
            break
        start = traces
    return int(start)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-tag", default="")
    ap.add_argument("--exclude-tag", default="")
    ap.add_argument("--out", default="results/eval")
    args = ap.parse_args()
    runs_dir = HERE / "results/runs"
    out = HERE / args.out
    out.mkdir(parents=True, exist_ok=True)
    all_rows = []
    curves = {}
    for run_dir in sorted(runs_dir.iterdir()):
        pred = run_dir / "predictions_attack.npy"
        ev = run_dir / "eval.json"
        meta = run_dir / "meta.json"
        if not pred.exists() or not ev.exists():
            continue
        if args.include_tag and not run_dir.name.endswith(args.include_tag):
            continue
        if args.exclude_tag and run_dir.name.endswith(args.exclude_tag):
            continue
        e = json.loads(ev.read_text(encoding="utf-8"))
        if meta.exists():
            e.update({k: v for k, v in json.loads(meta.read_text(encoding="utf-8")).items()
                      if k not in e})
        target = e["target_device"]; seed = int(e["seed"]); method = e["method"]
        data = load_protocol(target)
        probs = np.load(pred)
        if probs.shape != (5000, 9):
            raise RuntimeError(f"{run_dir.name} probs shape {probs.shape}")
        y_src = data["source_train_y"].astype(int)
        prior = np.bincount(y_src, minlength=9).astype(np.float64) / len(y_src)
        curve = ge_curve(probs, data["target_attack_plaintext"], data["target_key"])
        curve_prior = ge_curve(probs, data["target_attack_plaintext"], data["target_key"],
                               prior=prior)
        curve10 = ge_curve(probs, data["target_attack_plaintext"], data["target_key"],
                           step=10)
        curve10_prior = ge_curve(probs, data["target_attack_plaintext"], data["target_key"],
                                 step=10, prior=prior)
        cal = calibration_stats(probs, data["target_attack_y"])
        ge = {int(t): int(g) for t, g in curve}
        row = {
            "run": run_dir.name, "method": method, "target": target, "seed": seed,
            "accuracy": cal["accuracy"], "ece_15bin": cal["ece_15bin"],
            "confident_wrong_ge_0.9": cal["confident_wrong_ge_0.9"],
            "mean_entropy_nats": cal["mean_entropy_nats"],
            "top1_share": cal["top1_share"], "unique_pred_classes": cal["unique_pred_classes"],
            "ntge_first": first_ntge(curve), "ntge_stable": stable_ntge(curve),
            "ntge1_first": first_le(curve, 1), "ntge1_stable": stable_le(curve, 1),
            "ntge1_first_prior": first_le(curve_prior, 1),
            "ntge1_stable_prior": stable_le(curve_prior, 1),
            "ntge1_first_step10": first_le(curve10, 1),
            "ntge1_stable_step10": stable_le(curve10, 1),
            "ntge_first_prior": first_ntge(curve_prior),
            "ntge_stable_prior": stable_ntge(curve_prior),
            "ntge_first_step10": first_ntge(curve10),
            "ntge_stable_step10": stable_ntge(curve10),
            "ntge_first_step10_prior": first_ntge(curve10_prior),
            "ntge_stable_step10_prior": stable_ntge(curve10_prior),
            "ge_at_1000": ge.get(1000), "ge_at_2000": ge.get(2000),
            "ge_at_5000": ge.get(5000), "ge_at_5000_prior": curve_prior[-1][1] if curve_prior else None,
            "sr_at_1000": int(bool(ge.get(1000) == 0)),
            "sr_at_5000": int(bool(ge.get(5000) == 0)),
            "source_prior": [float(x) for x in prior],
            "ntge_first_total": (first_ntge(curve) if first_ntge(curve) is not None else 10000) + 25000,
            "ntge_stable_total": (stable_ntge(curve) if stable_ntge(curve) is not None else 10000) + 25000,
            "n_zero_points": int(sum(1 for _, g in curve if g == 0)),
            "train_seconds": e.get("train_seconds"),
            "params": e.get("params"),
            "target_key": int(data["target_key"]),
        }
        all_rows.append(row)
        curves[run_dir.name] = {"method": method, "target": target, "seed": seed,
                                "curve": [{"traces": t, "ge": g} for t, g in curve],
                                "curve_prior": [{"traces": t, "ge": g} for t, g in curve_prior],
                                "curve_step10": [{"traces": t, "ge": g} for t, g in curve10]}
        e.update({"ntge_first": row["ntge_first"], "ntge_stable": row["ntge_stable"],
                  "ntge1_first": row["ntge1_first"], "ntge1_stable": row["ntge1_stable"],
                  "ntge1_first_prior": row["ntge1_first_prior"],
                  "ntge1_stable_prior": row["ntge1_stable_prior"],
                  "ntge1_first_step10": row["ntge1_first_step10"],
                  "ntge1_stable_step10": row["ntge1_stable_step10"],
                  "ntge_first_prior": row["ntge_first_prior"],
                  "ntge_stable_prior": row["ntge_stable_prior"],
                  "ntge_first_step10": row["ntge_first_step10"],
                  "ntge_stable_step10": row["ntge_stable_step10"],
                  "ntge_first_step10_prior": row["ntge_first_step10_prior"],
                  "ntge_stable_step10_prior": row["ntge_stable_step10_prior"],
                  "ge_at_5000": row["ge_at_5000"], "ge_at_5000_prior": row["ge_at_5000_prior"],
                  "sr_at_5000": row["sr_at_5000"],
                  "calibration": cal, "ge_curve": [{"traces": t, "ge": g} for t, g in curve],
                  "ge_curve_prior": [{"traces": t, "ge": g} for t, g in curve_prior],
                  "ge_curve_step10": [{"traces": t, "ge": g} for t, g in curve10],
                  "ge_curve_step10_prior": [{"traces": t, "ge": g} for t, g in curve10_prior],
                  "source_prior": row["source_prior"], "recomputed": True})
        save_json(run_dir / "eval_recomputed.json", e)
        print(run_dir.name, row["ntge_first"], row["ntge_stable"], row["ge_at_5000"],
              round(row["accuracy"], 4), flush=True)

    keys = list(all_rows[0].keys()) if all_rows else []
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(all_rows)
    save_json(out / "all.json", {"rows": all_rows, "curves": curves,
                                 "methods": METHODS, "targets": TARGETS})
    print("runs", len(all_rows), "wrote", out)


if __name__ == "__main__":
    main()
