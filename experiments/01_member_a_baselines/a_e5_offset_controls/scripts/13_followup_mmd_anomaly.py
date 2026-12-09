#!/usr/bin/env python3
"""A-E5 follow-up: descriptive analysis of the d06/d07 MMD anomalies.

No training, no hyper-parameter changes. Recomputes step1 GE curves from the
archived attack predictions and aligns them with the archived history files.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
A5 = HERE.parent
A4 = A5.parent / "a_e4_real_device"
sys.path.insert(0, str(A4 / "scripts"))
from xmega_common import (first_ntge, ge_curve, load_device,  # noqa: E402
                          stable_ntge)

TARGETS = ("device06", "device07")
SEEDS = (42, 43, 44)
RUNS = A5 / "results/runs"
OUT = A5 / "results/followup"


def load_pred(path: Path) -> np.ndarray:
    return np.load(path)


def zeros_segments(curve: list[tuple[int, float]]) -> list[list[int]]:
    segs = []
    start = None
    for t, g in curve:
        if g == 0 and start is None:
            start = t
        elif g != 0 and start is not None:
            segs.append([start, t - 1])
            start = None
    if start is not None:
        segs.append([start, curve[-1][0]])
    return segs


def curve_at(curve: list[tuple[int, float]], t: int) -> float | None:
    return next((g for tt, g in curve if tt == t), None)


def divergence(mmd: list[tuple[int, float]], mean1: list[tuple[int, float]]) -> dict:
    assert [t for t, _ in mmd] == [t for t, _ in mean1]
    worse = [t for (t, gm), (_, gx) in zip(mmd, mean1) if gm > gx]
    better = [t for (t, gm), (_, gx) in zip(mmd, mean1) if gm < gx]
    equal = [t for (t, gm), (_, gx) in zip(mmd, mean1) if gm == gx]
    return {
        "first_mmd_worse_t": worse[0] if worse else None,
        "last_mmd_worse_t": worse[-1] if worse else None,
        "n_mmd_worse": len(worse),
        "n_mmd_better": len(better),
        "n_equal": len(equal),
        "worse_intervals": _segments_from_ts(worse),
    }


def _segments_from_ts(ts: list[int]) -> list[list[int]]:
    if not ts:
        return []
    segs = []
    start = prev = ts[0]
    for t in ts[1:]:
        if t == prev + 1:
            prev = t
        else:
            segs.append([start, prev])
            start = prev = t
    segs.append([start, prev])
    return segs


def history_metrics(h: dict) -> dict:
    def nonnull(xs):
        return [float(x) for x in xs if x is not None]

    def first_last(xs):
        vals = nonnull(xs)
        return (vals[0], vals[-1], min(vals), max(vals)) if vals else (None, None, None, None)

    mmd0, mmd1, mmd_min, mmd_max = first_last(h.get("mmd", []))
    cls0, cls1, cls_min, cls_max = first_last(h.get("cls_loss", []))
    val0, val1, val_min, val_max = first_last(h.get("val_acc", []))
    atk0, atk1, atk_min, atk_max = first_last(h.get("attack_acc", []))
    mon = [m for m in h.get("monitor", []) if isinstance(m, dict)]
    top1 = [m.get("top1_share") for m in mon if m.get("top1_share") is not None]
    ent = [m.get("mean_entropy_nats") for m in mon if m.get("mean_entropy_nats") is not None]
    flags = h.get("collapse_flags", [])
    return {
        "mmd_start": mmd0, "mmd_end": mmd1, "mmd_min": mmd_min, "mmd_max": mmd_max,
        "mmd_drop_abs": (mmd0 - mmd1) if mmd0 is not None and mmd1 is not None else None,
        "cls_start": cls0, "cls_end": cls1, "cls_min": cls_min, "cls_max": cls_max,
        "val_acc_start": val0, "val_acc_end": val1, "val_acc_max": val_max,
        "attack_acc_start": atk0, "attack_acc_end": atk1, "attack_acc_max": atk_max,
        "target_top1_mean": statistics.mean(top1) if top1 else None,
        "target_top1_max": max(top1) if top1 else None,
        "target_entropy_mean": statistics.mean(ent) if ent else None,
        "target_entropy_min": min(ent) if ent else None,
        "collapse_warn": flags.count("WARN"),
        "collapse_count": flags.count("COLLAPSE"),
        "collapse_ok": flags.count("OK"),
        "ge_probe_nonnull": len(nonnull(h.get("ge_probe", []))),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    c1 = {}
    with (A5 / "results/c1_mmd_step1.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            c1[(row["target"], int(row["seed"]))] = row

    rows = []
    curves = {}
    for target in TARGETS:
        d = load_device(target)
        pt = d["plaintexts_attack"].reshape(-1).astype(np.uint8)
        key = int(d["key"])
        y = d["Y_attack"].astype(np.int64)
        for seed in SEEDS:
            mmd_dir = RUNS / f"cdpa_mmd_{target}_s{seed}"
            mean_dir = RUNS / f"mean_scalar_n1_{target}_s{seed}"
            mmd_pred = load_pred(mmd_dir / "predictions_attack.npy")
            mean_pred = load_pred(mean_dir / "predictions_attack.npy")
            mmd_curve = [(int(t), float(g)) for t, g in ge_curve(mmd_pred, pt, key, step=1)]
            mean_curve = [(int(t), float(g)) for t, g in ge_curve(mean_pred, pt, key, step=1)]
            mmd_first, mmd_stable = first_ntge(mmd_curve), stable_ntge(mmd_curve)
            mean_first, mean_stable = first_ntge(mean_curve), stable_ntge(mean_curve)
            mmd_seg = zeros_segments(mmd_curve)
            mean_seg = zeros_segments(mean_curve)
            hist = json.loads((mmd_dir / "history.json").read_text(encoding="utf-8"))
            meta = json.loads((mmd_dir / "meta.json").read_text(encoding="utf-8"))
            mmd_eval = json.loads((mmd_dir / "eval.json").read_text(encoding="utf-8"))
            mean_eval = json.loads((mean_dir / "eval.json").read_text(encoding="utf-8"))
            mmd_cal = mmd_eval.get("calibration", mmd_eval)
            mean_cal = mean_eval.get("calibration", mean_eval)
            hm = history_metrics(hist)
            c1row = c1[(target, seed)]
            div = divergence(mmd_curve, mean_curve)
            ge_at_mean_stable = curve_at(mmd_curve, mean_stable) if mean_stable else None
            mean_at_mmd_stable = curve_at(mean_curve, mmd_stable) if mmd_stable else None
            row = {
                "target": target, "source_seed": seed,
                "mmd_first_step1": mmd_first, "mmd_stable_step1": mmd_stable,
                "mean1_first_step1": mean_first, "mean1_stable_step1": mean_stable,
                "first_gap_mmd_minus_mean1": (mmd_first - mean_first) if mmd_first is not None and mean_first is not None else None,
                "stable_gap_mmd_minus_mean1": (mmd_stable - mean_stable) if mmd_stable is not None and mean_stable is not None else None,
                "mmd_zero_segments": len(mmd_seg),
                "mean1_zero_segments": len(mean_seg),
                "mmd_zero_intervals": json.dumps(mmd_seg, ensure_ascii=False),
                "mean1_zero_intervals": json.dumps(mean_seg, ensure_ascii=False),
                "mmd_first_zero_segment": mmd_seg[0] if mmd_seg else None,
                "mmd_stable_zero_segment": mmd_seg[-1] if mmd_seg else None,
                "mean1_stable_zero_segment": mean_seg[-1] if mean_seg else None,
                "mmd_ge_at_mean1_stable": ge_at_mean_stable,
                "mean1_ge_at_mmd_stable": mean_at_mmd_stable,
                "mmd_worse_than_mean1_first_t": div["first_mmd_worse_t"],
                "mmd_worse_than_mean1_last_t": div["last_mmd_worse_t"],
                "mmd_worse_count": div["n_mmd_worse"],
                "mmd_better_count": div["n_mmd_better"],
                "mmd_worse_intervals": json.dumps(div["worse_intervals"], ensure_ascii=False),
                "mmd_accuracy": float(c1row["accuracy"]),
                "mmd_ece_15bin": float(c1row["ece_15bin"]),
                "mean1_accuracy": float(mean_cal["accuracy"]),
                "mean1_ece_15bin": float(mean_cal["ece_15bin"]),
                "mmd_top1_share": float(mmd_cal["top1_share"]),
                "mean1_top1_share": float(mean_cal["top1_share"]),
                "mmd_confident_wrong_ge_0.9": float(mmd_cal["confident_wrong_ge_0.9"]),
                "mean1_confident_wrong_ge_0.9": float(mean_cal["confident_wrong_ge_0.9"]),
                "c1_stable_step1": float(c1row["ntge_stable_step1"]),
                "c1_first_step1": float(c1row["ntge_first_step1"]),
                "train_seconds": float(meta.get("train_seconds") or 0.0),
                "epochs": meta.get("epochs"),
                "target_adapt_used": meta.get("target_adapt_used"),
                **hm,
            }
            rows.append(row)
            curves[f"{target}_s{seed}"] = {
                "target": target, "source_seed": seed,
                "mmd_curve": mmd_curve, "mean1_curve": mean_curve,
                "metrics": row,
                "history": {
                    "epochs": hist.get("epochs"), "mmd": hist.get("mmd"),
                    "cls_loss": hist.get("cls_loss"), "val_acc": hist.get("val_acc"),
                    "attack_acc": hist.get("attack_acc"),
                    "monitor": hist.get("monitor"),
                    "collapse_flags": hist.get("collapse_flags"),
                    "ge_probe": hist.get("ge_probe"),
                },
            }
            print(target, seed, "mmd", mmd_first, mmd_stable, "mean1", mean_first, mean_stable,
                  "worse_first", div["first_mmd_worse_t"], "mmd_loss", hm["mmd_start"], "->", hm["mmd_end"], flush=True)

    fields = list(rows[0].keys())
    with (out / "mmd_anomaly_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    payload = {
        "experiment": "A-E5 follow-up: d06/d07 MMD anomaly descriptive analysis",
        "note": "step1 GE recomputed from archived predictions; history/diag are descriptive only; no feature norm/layer-wise MMD available.",
        "runs": curves,
        "metrics": rows,
    }
    (out / "mmd_anomaly_curves.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", out / "mmd_anomaly_metrics.csv", len(rows))
    print("wrote", out / "mmd_anomaly_curves.json")


if __name__ == "__main__":
    main()
