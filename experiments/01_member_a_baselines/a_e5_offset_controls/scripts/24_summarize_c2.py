#!/usr/bin/env python3
"""A-E5 C2：汇总源模型、四种控制/MMD、mean1 60-draw 与曲线。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from c2_common import C2, METHOD_ORDER, save_json, write_csv  # noqa: E402


def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def flatten_eval(ev, method=None, train_seconds=None, params=None):
    return {
        "method": method or ev["method"],
        "source_device": ev["source_device"], "target_device": ev.get("target_device", "device01"),
        "seed": int(ev["seed"]),
        "ntge_first_step1": ev.get("ntge_first_step1"),
        "ntge_stable_step1": ev.get("ntge_stable_step1"),
        "ge1": ev.get("ge1"), "ge5": ev.get("ge5"), "ge10": ev.get("ge10"),
        "ge20": ev.get("ge20"), "ge50": ev.get("ge50"), "ge100": ev.get("ge100"),
        "ge5000": ev.get("ge5000"), "accuracy": ev.get("accuracy"),
        "ece_15bin": ev.get("ece_15bin"), "top1_share": ev.get("top1_share"),
        "mean_entropy_nats": ev.get("mean_entropy_nats"),
        "confident_wrong_ge_0.9": ev.get("confident_wrong_ge_0.9"),
        "target_adapt_used": ev.get("target_adapt_used"),
        "n_total_stable": ev.get("n_total_stable"),
        "train_seconds": train_seconds if train_seconds is not None else ev.get("train_seconds"),
        "params": params if params is not None else ev.get("params"),
        "censored": ev.get("censored", ev.get("ntge_stable_step1") is None),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="device02,device04")
    args = ap.parse_args()
    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    # 1. source models
    src_rows = []
    for p in sorted((C2 / "source_models").glob("source_rev_*/run_meta.json")):
        m = read_json(p); ev = m.get("source_eval_step1", {})
        src_rows.append({
            "run": m["run"], "source_device": m["source_device"], "seed": m["seed"],
            "status": m["status"], "epochs": m["epochs"], "lr": m["lr"],
            "batch_size": m["batch_size"], "params": m["params"],
            "norm_mean": m["norm_mean"], "norm_std": m["norm_std"],
            "final_val_acc": m["final_val_acc"],
            "final_attack_acc": m.get("final_attack_acc"),
            "source_attack_acc": ev.get("accuracy"),
            "source_attack_ece": ev.get("ece_15bin"),
            "source_attack_ntge_first": ev.get("ntge_first_step1"),
            "source_attack_ntge_stable": ev.get("ntge_stable_step1"),
            "train_seconds": m["train_seconds"], "ckpt": m.get("ckpt"),
            "ckpt_bytes": m.get("ckpt_bytes"), "ckpt_sha256": m.get("ckpt_sha256"),
        })
    write_csv(C2 / "c2_source_models.csv", src_rows)
    # 2. actual runs
    method_rows = []
    for method in ("source_only", "mean10", "mean100"):
        for p in sorted((C2 / "controls").glob(f"{method}_rev_*/eval.json")):
            method_rows.append(flatten_eval(read_json(p)))
    for p in sorted((C2 / "runs").glob("cdpa_mmd_rev_*/eval.json")):
        method_rows.append(flatten_eval(read_json(p)))
    method_rows.sort(key=lambda r: (r["source_device"], r["seed"], METHOD_ORDER.index(r["method"])))
    write_csv(C2 / "c2_methods_step1.csv", method_rows)
    # 3. mean1 summary (recompute from csv for consistency)
    mean_rows = []
    csv_rows = []
    import csv
    with (C2 / "c2_mean_stability.csv").open(encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    for r in csv_rows:
        r["ntge_stable_step1"] = int(r["ntge_stable_step1"]) if r["ntge_stable_step1"] else None
        r["ntge_first_step1"] = int(r["ntge_first_step1"]) if r["ntge_first_step1"] else None
        r["n_total_stable"] = int(r["n_total_stable"])
        r["accuracy"] = float(r["accuracy"]); r["ece_15bin"] = float(r["ece_15bin"])
        r["top1_share"] = float(r["top1_share"]); r["mean_entropy_nats"] = float(r["mean_entropy_nats"])
    for scope, keyfn in (("pair_60draw", lambda r: (r["source_device"], "all")),
                         ("seed_20draw", lambda r: (r["source_device"], r["source_seed"]))):
        groups = {}
        for r in csv_rows:
            groups.setdefault(keyfn(r), []).append(r)
        for (source, seed), rs in sorted(groups.items()):
            stable = [r["ntge_stable_step1"] if r["ntge_stable_step1"] is not None else 5000 for r in rs]
            obs = [r["ntge_stable_step1"] for r in rs if r["ntge_stable_step1"] is not None]
            first = [r["ntge_first_step1"] if r["ntge_first_step1"] is not None else 5000 for r in rs]
            mean_rows.append({
                "source_device": source, "target_device": "device01", "scope": scope,
                "source_seed": seed, "n_draws": len(rs), "n_stable": len(obs),
                "stable_rate": round(len(obs)/len(rs), 6),
                "stable_mean_censored": round(float(np.mean(stable)), 4),
                "stable_median_censored": round(float(np.median(stable)), 4),
                "stable_std_censored": round(float(np.std(stable, ddof=1)), 4) if len(stable) > 1 else None,
                "stable_min_censored": int(np.min(stable)),
                "stable_max_censored": int(np.max(stable)),
                "stable_mean_observed": round(float(np.mean(obs)), 4) if obs else None,
                "first_mean_censored": round(float(np.mean(first)), 4),
                "n_total_mean": round(float(np.mean([r["n_total_stable"] for r in rs])), 4),
                "accuracy_mean": round(float(np.mean([r["accuracy"] for r in rs])), 6),
                "ece_mean": round(float(np.mean([r["ece_15bin"] for r in rs])), 6),
                "top1_mean": round(float(np.mean([r["top1_share"] for r in rs])), 6),
                "entropy_mean": round(float(np.mean([r["mean_entropy_nats"] for r in rs])), 6),
            })
    write_csv(C2 / "c2_mean_stability_summary.csv", mean_rows)
    # 4. curves: actual runs + mean1 aggregate
    curves = {"target_device": "device01", "methods": {}}
    for method in ("source_only", "mean10", "mean100", "cdpa_mmd"):
        curves["methods"][method] = {}
    for method in ("source_only", "mean10", "mean100"):
        for p in sorted((C2 / "controls").glob(f"{method}_rev_*/eval.json")):
            ev = read_json(p)
            curves["methods"][method].setdefault(ev["source_device"], {})[str(ev["seed"])] = ev["ge_curve"]
    for p in sorted((C2 / "runs").glob("cdpa_mmd_rev_*/eval.json")):
        ev = read_json(p)
        curves["methods"]["cdpa_mmd"].setdefault(ev["source_device"], {})[str(ev["seed"])] = ev["ge_curve"]
    mean1 = read_json(C2 / "c2_mean1_curves.json")["curves"]
    curves["mean1"] = mean1
    save_json(C2 / "c2_curves.json", curves)
    # 5. H1/H2 summary
    pair_summary = {r["source_device"]: r for r in mean_rows if r["scope"] == "pair_60draw"}
    seed_summary = {(r["source_device"], str(r["source_seed"])): r
                    for r in mean_rows if r["scope"] == "seed_20draw"}
    by_key = {}
    for r in method_rows:
        by_key[(r["source_device"], r["seed"], r["method"])] = r
    summary = {"target_device": "device01", "sources": {}}
    for source in sources:
        p = pair_summary.get(source)
        mmd = [by_key[(source, s, "cdpa_mmd")] for s in (42, 43, 44) if (source, s, "cdpa_mmd") in by_key]
        if not mmd or not p:
            summary["sources"][source] = {"error": "missing mmd or mean1 summary"}
            continue
        mmd_stable = float(np.mean([r["ntge_stable_step1"] if r["ntge_stable_step1"] is not None else 5000 for r in mmd]))
        mmd_first = float(np.mean([r["ntge_first_step1"] if r["ntge_first_step1"] is not None else 5000 for r in mmd]))
        mmd_acc = float(np.mean([r["accuracy"] for r in mmd]))
        mmd_ece = float(np.mean([r["ece_15bin"] for r in mmd]))
        per_seed = []
        for r in mmd:
            ssum = seed_summary.get((source, str(r["seed"])))
            m1 = float(ssum["stable_mean_censored"]) if ssum else None
            delta = (float(r["ntge_stable_step1"]) - m1) if (r["ntge_stable_step1"] is not None and m1 is not None) else None
            per_seed.append({"seed": r["seed"], "mmd_stable": r["ntge_stable_step1"],
                             "mean1_20draw_mean": m1, "delta_stable": delta,
                             "mmd_accuracy": r["accuracy"], "mmd_ece": r["ece_15bin"],
                             "n_total_mmd": r["n_total_stable"],
                             "n_total_mean1": None if m1 is None else m1 + 1})
        pair = {
            "mean1": p, "mmd": {
                "stable_mean_censored": round(mmd_stable, 4),
                "first_mean_censored": round(mmd_first, 4),
                "accuracy_mean": round(mmd_acc, 6),
                "ece_mean": round(mmd_ece, 6),
                "n_total_stable_mean": round(float(np.mean([r["n_total_stable"] for r in mmd])), 4),
            },
            "delta_stable_mmd_minus_mean1": round(mmd_stable - p["stable_mean_censored"], 4),
            "delta_n_total_mmd_minus_mean1": round(float(np.mean([r["n_total_stable"] for r in mmd])) - p["n_total_mean"], 4),
            "per_seed": per_seed,
        }
        sgn = pair["delta_stable_mmd_minus_mean1"]
        wins = sum(1 for r in per_seed if r["delta_stable"] is not None and r["delta_stable"] < 0)
        losses = sum(1 for r in per_seed if r["delta_stable"] is not None and r["delta_stable"] > 0)
        pair["verdict_descriptive"] = ("mmd_lower" if sgn < 0 else
                                        "mmd_higher" if sgn > 0 else "tie")
        pair["seeds_mmd_better"] = wins
        pair["seeds_mean1_better"] = losses
        summary["sources"][source] = pair
    # H1 is pair-level; H2 descriptive
    summary["H1"] = {s: {"mean1_stable_mean_censored": summary["sources"][s]["mean1"]["stable_mean_censored"],
                         "mean1_stable_rate": summary["sources"][s]["mean1"]["stable_rate"],
                         "passes_below_30": bool(summary["sources"][s]["mean1"]["stable_mean_censored"] < 30)}
                     for s in summary["sources"] if "mean1" in summary["sources"][s]}
    summary["H2"] = {s: {"delta_stable": summary["sources"][s].get("delta_stable_mmd_minus_mean1"),
                         "delta_n_total": summary["sources"][s].get("delta_n_total_mmd_minus_mean1"),
                         "verdict": summary["sources"][s].get("verdict_descriptive")}
                     for s in summary["sources"] if "mean1" in summary["sources"][s]}
    summary["notes"] = ["3 seeds only descriptive; no significance claim.",
                        "mean1 summaries use 20 draws per seed (60 per pair); not independent training seeds.",
                        "N_total@stable = stable NTGE + actual target_adapt traces (Source=0, mean1=1, mean10=10, mean100=100, CDPA-MMD=25000)."]
    save_json(C2 / "c2_summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
