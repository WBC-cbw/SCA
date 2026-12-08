#!/usr/bin/env python3
"""A-E5：MMD vs 1-trace mean 的逐目标配对（step1 stable）。"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
RES = HERE / "results"


def read(name):
    with (RES / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f(x):
    return None if x in ("", None, "None") else float(x)


def main():
    c1 = read("new_device_controls.csv")
    mm = read("c1_mmd_step1.csv") if (RES / "c1_mmd_step1.csv").exists() else []
    a3 = read("xmega_mean_stability.csv")
    a2 = read("xmega_step1_methods.csv")
    out = []
    for target in ("device02", "device04", "device05", "device06", "device07", "device08"):
        if target in ("device02", "device04"):
            draws = [r for r in a3 if r["target"] == target and int(r["draw"]) >= 0]
            mean1 = float(np.mean([f(r["ntge_stable"]) for r in draws]))
            mean1_n = float(np.mean([f(r["N_total"]) for r in draws]))
            mean1_acc = float(np.mean([f(r["accuracy"]) for r in draws]))
            mean1_ece = float(np.mean([f(r["ece_15bin"]) for r in draws]))
            r = [x for x in a2 if x["target"] == target and x["method"] == "cdpa_mmd"][0]
            mmd = f(r["stable_ntge_mean"])
            mmd_n = f(r["n_total_mean"])
            mmd_acc = f(r["accuracy_mean"])
            mmd_ece = f(r["ece_mean"])
        else:
            rr = [r for r in c1 if r["target"] == target and r["method"] == "mean_scalar_n1"]
            mean1 = float(np.mean([f(r["ntge_stable_step1"]) for r in rr]))
            mean1_n = float(np.mean([f(r["n_total_stable"]) for r in rr]))
            mean1_acc = float(np.mean([f(r["accuracy"]) for r in rr]))
            mean1_ece = float(np.mean([f(r["ece_15bin"]) for r in rr]))
            mrows = [r for r in mm if r["target"] == target]
            mmd = float(np.mean([f(r["ntge_stable_step1"]) for r in mrows])) if mrows else None
            mmd_n = float(np.mean([f(r["n_total_stable"]) for r in mrows])) if mrows else None
            mmd_acc = float(np.mean([f(r["accuracy"]) for r in mrows])) if mrows else None
            mmd_ece = float(np.mean([f(r["ece_15bin"]) for r in mrows])) if mrows else None
        out.append({
            "target": target, "mean1_stable": round(mean1, 2),
            "mmd_stable": None if mmd is None else round(mmd, 2),
            "delta_mmd_minus_mean1": None if mmd is None else round(mmd - mean1, 2),
            "ratio_mmd_over_mean1": None if not mmd else round(mmd / mean1, 3),
            "mean1_n_total": round(mean1_n, 2),
            "mmd_n_total": None if mmd_n is None else round(mmd_n, 2),
            "mean1_accuracy": round(mean1_acc, 5),
            "mmd_accuracy": None if mmd_acc is None else round(mmd_acc, 5),
            "mean1_ece": round(mean1_ece, 5),
            "mmd_ece": None if mmd_ece is None else round(mmd_ece, 5),
        })
    with (RES / "paired_a5.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    print("wrote paired_a5.csv")
    for r in out:
        print(r)


if __name__ == "__main__":
    main()
