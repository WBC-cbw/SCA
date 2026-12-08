#!/usr/bin/env python3
"""A-E5：汇总任务 A/B/C1 的 step1 主表、设备对表与 ASCAD 对照表。"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
A4 = HERE.parent / "a_e4_real_device"
RESULTS = HERE / "results"
CENSOR = 5000.0


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(x, default=None):
    if x is None or x == "" or x == "None":
        return default
    try:
        return float(x)
    except ValueError:
        return default


def stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0


def row(target, method, budget, seeds, stables, firsts, ge5000, accs, eces, tops, ntot):
    sm, ss = stats(stables)
    fm, _ = stats(firsts)
    gm, _ = stats(ge5000)
    am, _ = stats(accs)
    em, _ = stats(eces)
    tm, _ = stats(tops)
    return {
        "target": target, "method": method, "target_adapt_used": budget,
        "n_seeds": len(seeds), "n_stable": sum(1 for v in stables if v is not None and v < CENSOR),
        "stable_ntge_mean": None if sm is None else round(sm, 2),
        "stable_ntge_sd": None if ss is None else round(ss, 2),
        "stable_ntge_censored_mean": round(sm, 2) if sm is not None else CENSOR,
        "first_ntge_mean": None if fm is None else round(fm, 2),
        "ge5000_mean": None if gm is None else round(gm, 2),
        "accuracy_mean": None if am is None else round(am, 5),
        "ece_mean": None if em is None else round(em, 5),
        "top1_share_mean": None if tm is None else round(tm, 5),
        "n_total_mean": None if not ntot else round(float(np.mean(ntot)), 2),
        "seeds": ",".join(str(s) for s in seeds),
    }


def main():
    out = []
    # Task A: device02/04 trained methods (step1 re-eval) and mean/affine controls.
    a2 = read_csv(RESULTS / "reeval_xmega_step1/summary.csv")
    methods = ["source_only", "cdpa_mmd", "dann", "cdan_sca", "aug_only", "aug_mmd"]
    for target in ("device02", "device04"):
        for m in methods:
            rr = [r for r in a2 if r["target"] == target and r["method"] == m]
            out.append(row(target, m, 0 if m == "source_only" else 25000,
                           [int(r["seed"]) for r in rr],
                           [num(r["ntge_stable_step1"]) for r in rr],
                           [num(r["ntge_first_step1"]) for r in rr],
                           [num(r["ge5000"]) for r in rr],
                           [num(r["accuracy"]) for r in rr],
                           [num(r["ece_15bin"]) for r in rr],
                           [num(r["top1_share"]) for r in rr],
                           [num(r["n_total_stable"]) for r in rr]))
    a3 = read_csv(RESULTS / "xmega_mean_stability.csv")
    for target in ("device02", "device04"):
        # 20 random 1-trace draws: average across all draws and seeds.
        rr = [r for r in a3 if r["target"] == target and num(r["draw"], -99) >= 0]
        out.append(row(target, "mean_scalar_n1_random20", 1,
                       sorted({int(r["source_seed"]) for r in rr}),
                       [num(r["ntge_stable"]) for r in rr],
                       [num(r["ntge_first"]) for r in rr],
                       [num(r["ge5000"]) for r in rr],
                       [num(r["accuracy"]) for r in rr],
                       [num(r["ece_15bin"]) for r in rr],
                       [num(r["top1_share"]) for r in rr],
                       [num(r["N_total"]) for r in rr]))
        for n in (10, 100, 25000):
            rr = [r for r in a3 if r["target"] == target and r["draw"] == "-1"
                  and int(r["n_target_unlabeled"]) == n]
            out.append(row(target, f"mean_scalar_n{n}", n,
                           [int(r["source_seed"]) for r in rr],
                           [num(r["ntge_stable"]) for r in rr],
                           [num(r["ntge_first"]) for r in rr],
                           [num(r["ge5000"]) for r in rr],
                           [num(r["accuracy"]) for r in rr],
                           [num(r["ece_15bin"]) for r in rr],
                           [num(r["top1_share"]) for r in rr],
                           [num(r["N_total"]) for r in rr]))
        rr = [r for r in a3 if r["target"] == target and r["draw"] == "-2"]
        out.append(row(target, "mean_std_affine_n25000", 25000,
                       [int(r["source_seed"]) for r in rr],
                       [num(r["ntge_stable"]) for r in rr],
                       [num(r["ntge_first"]) for r in rr],
                       [num(r["ge5000"]) for r in rr],
                       [num(r["accuracy"]) for r in rr],
                       [num(r["ece_15bin"]) for r in rr],
                       [num(r["top1_share"]) for r in rr],
                       [num(r["N_total"]) for r in rr]))

    # Task C1: device05-08 controls (first trace for n=1) + MMD if already evaluated.
    c1 = read_csv(RESULTS / "new_device_controls.csv") if (RESULTS / "new_device_controls.csv").exists() else []
    label = {"source_only": "source_only", "mean_scalar_n1": "mean_scalar_n1",
             "mean_scalar_n10": "mean_scalar_n10", "mean_scalar_n100": "mean_scalar_n100",
             "mean_scalar_n25000": "mean_scalar_n25000",
             "mean_std_affine": "mean_std_affine_n25000"}
    for target in ("device05", "device06", "device07", "device08"):
        for m, name in label.items():
            rr = [r for r in c1 if r["target"] == target and r["method"] == m]
            if not rr:
                continue
            budget = 0 if m == "source_only" else int(rr[0]["budget"])
            out.append(row(target, name, budget, [int(r["seed"]) for r in rr],
                           [num(r["ntge_stable_step1"]) for r in rr],
                           [num(r["ntge_first_step1"]) for r in rr],
                           [num(r["ge5000"]) for r in rr],
                           [num(r["accuracy"]) for r in rr],
                           [num(r["ece_15bin"]) for r in rr],
                           [num(r["top1_share"]) for r in rr],
                           [num(r["n_total_stable"]) for r in rr]))
    # C1 MMD, if 06 has produced it.
    c1m = RESULTS / "c1_mmd_step1.csv"
    if c1m.exists():
        mm_rows = read_csv(c1m)
        for target in ("device05", "device06", "device07", "device08"):
            rr = [r for r in mm_rows if r["target"] == target]
            if not rr:
                continue
            out.append(row(target, "cdpa_mmd", 25000,
                           [int(r["seed"]) for r in rr],
                           [num(r["ntge_stable_step1"]) for r in rr],
                           [num(r["ntge_first_step1"]) for r in rr],
                           [num(r["ge5000"]) for r in rr],
                           [num(r["accuracy"]) for r in rr],
                           [num(r["ece_15bin"]) for r in rr],
                           [num(r["top1_share"]) for r in rr],
                           [num(r["n_total_stable"]) for r in rr]))

    fields = list(out[0].keys())
    with (RESULTS / "xmega_step1_methods.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(out)
    (RESULTS / "xmega_step1_methods.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    # Device-pair table.
    dev = json.loads((A4 / "results/device_analysis.json").read_text(encoding="utf-8"))
    pairs = []
    for d in ("device02", "device04", "device05", "device06", "device07", "device08"):
        p = dev["pairs"][f"device01->{d}"]
        src = [r for r in out if r["target"] == d and r["method"] == "source_only"][0]
        mean1 = [r for r in out if r["target"] == d and r["method"] == "mean_scalar_n1_random20"]
        if not mean1:
            mean1 = [r for r in out if r["target"] == d and r["method"] == "mean_scalar_n1"]
        mean1 = mean1[0]
        mm = [r for r in out if r["target"] == d and r["method"] == "cdpa_mmd"]
        mm = mm[0] if mm else None
        pairs.append({
            "target": d, "key": dev["devices"][d]["key"],
            "target_mean": round(dev["devices"][d]["mean"], 2),
            "target_std": round(dev["devices"][d]["std"], 2),
            "offset": round(p["offset"], 2),
            "offset_in_source_sd": round(p["offset_in_source_sd"], 4),
            "std_ratio": round(p["std_ratio"], 4),
            "avg_wave_corr_raw": round(p["avg_wave_corr_raw"], 4),
            "avg_wave_corr_centered": round(p["avg_wave_corr_centered"], 4),
            "best_lag": p["best_lag"], "std_wave_corr": round(p["std_wave_corr"], 4),
            "label_js": f"{p['label_js']:.3e}",
            "source_only_stable": src["stable_ntge_censored_mean"],
            "source_only_n_stable": src["n_stable"],
            "mean_n1_stable": mean1["stable_ntge_mean"],
            "mean_n1_n_stable": mean1["n_stable"],
            "cdpa_mmd_stable": None if mm is None else mm["stable_ntge_mean"],
            "cdpa_mmd_n_stable": None if mm is None else mm["n_stable"],
        })
    with (RESULTS / "xmega_device_pairs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pairs[0].keys())); w.writeheader(); w.writerows(pairs)
    print("wrote xmega_step1_methods.csv", len(out), "rows; device pairs", len(pairs))

    # ASCAD summary.
    ac = read_csv(RESULTS / "ascad_mean_controls.csv")
    aout = []
    for shift in ("desync50", "desync100"):
        for m in ("source_only", "mean_scalar", "mean_std_affine"):
            budgets = [0] if m == "source_only" else ([1, 10, 100, 500, 45000] if m == "mean_scalar" else [1, 45000])
            for n in budgets:
                rr = [r for r in ac if r["shift"] == shift and r["method"] == m and int(r["budget"]) == n]
                if not rr:
                    continue
                st = [num(r["ntge_stable"]) for r in rr]
                aout.append({
                    "shift": shift, "method": m, "budget": n, "n_seeds": len(rr),
                    "n_stable": sum(1 for v in st if v is not None),
                    "stable_ntge_mean": None if all(v is None for v in st) else round(float(np.mean([v for v in st if v is not None])), 2),
                    "stable_ntge_sd": None if sum(v is not None for v in st) < 2 else round(float(np.std([v for v in st if v is not None], ddof=1)), 2),
                    "first_ntge_mean": None if all(num(r["ntge_first"]) is None for r in rr) else round(float(np.mean([num(r["ntge_first"]) for r in rr if num(r["ntge_first"]) is not None])), 2),
                    "ge10000_mean": round(float(np.mean([num(r["ge_at_10000"]) for r in rr])), 2),
                    "accuracy_mean": round(float(np.mean([num(r["accuracy"]) for r in rr])), 5),
                    "ece_mean": round(float(np.mean([num(r["ece_15bin"]) for r in rr])), 5),
                    "top1_share_mean": round(float(np.mean([num(r["top1_share"]) for r in rr])), 5),
                })
    with (RESULTS / "ascad_mean_controls_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(aout[0].keys())); w.writeheader(); w.writerows(aout)
    print("wrote ascad_mean_controls_summary.csv", len(aout))


if __name__ == "__main__":
    main()
