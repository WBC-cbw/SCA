#!/usr/bin/env python3
"""Evaluate the lambda=0 control runs at step 1 and compare with Source/mean1/MMD."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[0] / "a_e4_real_device" / "scripts"))
from xmega_common import calibration_stats, first_ntge, ge_curve, load_protocol, stable_ntge  # noqa: E402

TARGETS = ("device06", "device07")
SEEDS = (42, 43, 44)
CENSOR = 5000
MMD_BUDGET = 25000


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fnum(v):
    return None if v in ("", None) else float(v)


def main():
    src_rows = {int(r["seed"]): r for r in read_csv(HERE / "results/new_device_controls.csv")
                if r["method"] == "source_only" and r["target"] == "device06"}  # placeholder replaced per target below
    mmd_rows = {(r["target"], int(r["seed"])): r for r in read_csv(HERE / "results/c1_mmd_step1.csv")}
    mean_rows = {(r["target"], int(r["source_seed"])): r for r in read_csv(HERE / "results/followup/xmega_mean_stability_summary.csv")}
    rows = []
    curves = {}
    for target in TARGETS:
        src = {int(r["seed"]): r for r in read_csv(HERE / "results/new_device_controls.csv")
               if r["method"] == "source_only" and r["target"] == target}
        d = load_protocol(target)
        ya = d["target_attack_y"]
        pa = d["target_attack_plaintext"]
        key = d["target_key"]
        curves[target] = {}
        for seed in SEEDS:
            # Source Only: step-1 stable is censored at 5000 for both devices
            sr = src[seed]
            rows.append(dict(target=target, method="source_only", seed=seed,
                             ntge_first_step1=CENSOR, ntge_stable_step1=None,
                             n_attack_stable=CENSOR, n_total_stable=CENSOR,
                             censored=True, accuracy=round(float(sr["accuracy"]), 6),
                             ece_15bin=round(float(sr["ece_15bin"]), 6),
                             top1_share=round(float(sr["top1_share"]), 6),
                             mean_entropy_nats=None,
                             confident_wrong_ge_0p9=round(float(sr["confident_wrong_ge_0.9"]), 6),
                             target_adapt_used=0, train_seconds=0.0))
            # CDPA-MMD from the C1 step-1 re-evaluation
            mr = mmd_rows[(target, seed)]
            mm_st = int(float(mr["ntge_stable_step1"]))
            rows.append(dict(target=target, method="cdpa_mmd", seed=seed,
                             ntge_first_step1=int(float(mr["ntge_first_step1"])),
                             ntge_stable_step1=mm_st,
                             n_attack_stable=mm_st,
                             n_total_stable=int(float(mr["n_total_stable"])),
                             censored=False, accuracy=round(float(mr["accuracy"]), 6),
                             ece_15bin=round(float(mr["ece_15bin"]), 6),
                             top1_share=round(float(mr["top1_share"]), 6),
                             mean_entropy_nats=None,
                             confident_wrong_ge_0p9=round(float(mr["confident_wrong_ge_0.9"]), 6),
                             target_adapt_used=MMD_BUDGET, train_seconds=0.0))
            # lambda=0: predictions only; no retraining
            run = f"cdpa_mmd_{target}_s{seed}_lam0"
            p = HERE / "results/runs" / run / "predictions_attack.npy"
            probs = np.load(p).astype(np.float64)
            if probs.shape != (len(ya), 9):
                raise RuntimeError(f"{run}: unexpected shape {probs.shape}")
            cal = calibration_stats(probs, ya)
            acc = float((probs.argmax(1) == ya).mean())
            curve = ge_curve(probs, pa, key, step=1)
            st = stable_ntge(curve)
            first = first_ntge(curve)
            meta = json.load(open(HERE / "results/runs" / run / "meta.json"))
            ts = float(meta.get("train_seconds") or 0.0)
            rows.append(dict(target=target, method="lambda0", seed=seed,
                             ntge_first_step1=first,
                             ntge_stable_step1=st,
                             n_attack_stable=st if st is not None else CENSOR,
                             n_total_stable=(st if st is not None else CENSOR) + MMD_BUDGET,
                             censored=st is None, accuracy=round(acc, 6),
                             ece_15bin=round(cal["ece_15bin"], 6),
                             top1_share=round(cal["top1_share"], 6),
                             mean_entropy_nats=round(cal["mean_entropy_nats"], 6),
                             confident_wrong_ge_0p9=round(cal["confident_wrong_ge_0.9"], 6),
                             target_adapt_used=MMD_BUDGET, train_seconds=round(ts, 1)))
            curves[target][f"s{seed}_lambda0"] = [[int(t), float(v)] for t, v in curve]
            ev = dict(run=run, target=target, seed=seed, method="lambda0",
                      ntge_first_step1=first, ntge_stable_step1=st)
            ev.update(cal); ev["accuracy"] = acc
            out = HERE / "results/lambda0/eval"
            out.mkdir(parents=True, exist_ok=True)
            json.dump(ev, open(out / f"{run}_step1.json", "w"), indent=1)
            print(run, "stable", st, "first", first, "acc", round(acc, 4), flush=True)
            # mean1: 20-draw mean per seed from the 240-draw follow-up
            r = mean_rows[(target, seed)]
            mean1 = float(r["mean"])
            rows.append(dict(target=target, method="mean1", seed=seed,
                             ntge_first_step1=round(mean1, 4),
                             ntge_stable_step1=round(mean1, 4),
                             n_attack_stable=round(mean1, 4),
                             n_total_stable=round(mean1 + 1.0, 4),
                             censored=False,
                             accuracy=round(float(r["mean_accuracy"]), 6),
                             ece_15bin=round(float(r["mean_ece_15bin"]), 6),
                             top1_share=round(float(r["mean_top1_share"]), 6),
                             mean_entropy_nats=None,
                             confident_wrong_ge_0p9=None,
                             target_adapt_used=1, train_seconds=0.0))

    fields = ["target", "method", "seed", "ntge_first_step1", "ntge_stable_step1",
              "n_attack_stable", "n_total_stable", "censored", "accuracy", "ece_15bin",
              "top1_share", "mean_entropy_nats", "confident_wrong_ge_0p9",
              "target_adapt_used", "train_seconds"]
    order = {m: i for i, m in enumerate(("source_only", "mean1", "lambda0", "cdpa_mmd"))}
    rows.sort(key=lambda r: (r["target"], order[r["method"]], int(r["seed"])))
    out = HERE / "results/lambda0"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "lambda0_step1.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)

    pair = []
    for target in TARGETS:
        for seed in SEEDS:
            l0 = next(r for r in rows if r["target"] == target and r["method"] == "lambda0" and int(r["seed"]) == seed)
            mm = next(r for r in rows if r["target"] == target and r["method"] == "cdpa_mmd" and int(r["seed"]) == seed)
            pair.append(dict(target=target, seed=seed,
                             lambda0_stable=l0["n_attack_stable"],
                             mmd_stable=mm["n_attack_stable"],
                             delta_lambda0_minus_mmd=l0["n_attack_stable"] - mm["n_attack_stable"],
                             winner="MMD" if mm["n_attack_stable"] < l0["n_attack_stable"] else ("lambda0" if l0["n_attack_stable"] < mm["n_attack_stable"] else "tie")))
    with open(out / "lambda0_vs_mmd.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pair[0]))
        w.writeheader(); w.writerows(pair)
    json.dump({"curves": curves,
               "note": "Curves are step-1 key-rank curves for lambda=0 only; Source/MMD/mean1 are summarised in lambda0_step1.csv."},
              open(out / "lambda0_curves.json", "w"))
    print("wrote", out, flush=True)

if __name__ == "__main__":
    main()
