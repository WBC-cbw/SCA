#!/usr/bin/env python3
"""C2 reverse-device 5-seed merge.

Reads the frozen 3-seed C2 artifacts and the new seeds 45/46 artifacts, then
writes ONLY into results/c2_reverse_5seed. Old CSVs/JSONs are never modified.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from c2_common import METHOD_ORDER, save_json, write_csv  # noqa: E402

A5 = HERE.parent
OLD = A5 / "results/c2_reverse"
NEW = A5 / "results/c2_reverse_5seed"
SEEDS = [42, 43, 44, 45, 46]
CENSOR = 5000


def read_json(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def flatten(ev):
    return {
        "method": ev["method"], "source_device": ev["source_device"],
        "target_device": ev.get("target_device", "device01"), "seed": int(ev["seed"]),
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
        "train_seconds": ev.get("train_seconds"),
        "params": ev.get("params"),
        "censored": ev.get("censored", ev.get("ntge_stable_step1") is None),
    }


def collect_methods():
    # 42/43/44 are frozen aggregate rows; 45/46 are the only new eval JSONs.
    rows = []
    ints = ("seed", "target_adapt_used", "n_total_stable")
    floats = ("ntge_first_step1", "ntge_stable_step1", "ge1", "ge5", "ge10", "ge20",
              "ge50", "ge100", "ge5000", "accuracy", "ece_15bin", "top1_share",
              "mean_entropy_nats", "confident_wrong_ge_0.9", "train_seconds")
    with (OLD / "c2_methods_step1.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            q = dict(r)
            for k in ints:
                q[k] = int(q[k]) if q.get(k) not in (None, "") else None
            for k in floats:
                q[k] = float(q[k]) if q.get(k) not in (None, "") else None
            q["censored"] = str(q.get("censored", "")).lower() == "true"
            q.setdefault("params", None)
            rows.append(q)
    for root, pattern in ((NEW / "controls", "*_rev_*/eval.json"),
                          (NEW / "runs", "cdpa_mmd_rev_*/eval.json")):
        for p in sorted(root.glob(pattern)):
            rows.append(flatten(read_json(p)))
    rows.sort(key=lambda r: (r["source_device"], r["seed"], METHOD_ORDER.index(r["method"])))
    if len(rows) != 40:
        raise RuntimeError(f"expected 40 method rows, got {len(rows)}")
    return rows


def collect_sources():
    rows = []
    with (OLD / "c2_source_models.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            q = dict(r)
            for k in ("seed", "epochs", "batch_size", "params", "final_attack_acc",
                      "source_attack_ntge_first", "source_attack_ntge_stable", "ckpt_bytes"):
                q[k] = int(float(q[k])) if q.get(k) not in (None, "") else None
            for k in ("lr", "norm_mean", "norm_std", "final_val_acc", "source_attack_acc",
                      "source_attack_ece", "train_seconds"):
                q[k] = float(q[k]) if q.get(k) not in (None, "") else None
            rows.append(q)
    for p in sorted((NEW / "source_models").glob("source_rev_*/run_meta.json")):
        m = read_json(p)
        ev = m.get("source_eval_step1", {})
        rows.append({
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
    rows.sort(key=lambda r: (r["source_device"], r["seed"]))
    if len(rows) != 10:
        raise RuntimeError(f"expected 10 source models, got {len(rows)}")
    return rows


def read_mean_rows():
    rows = []
    fields = {"source_seed": int, "draw": int, "sampling_seed": int, "adapt_index": int,
              "mu": float, "source_std": float, "n_total_stable": int,
              "accuracy": float, "ece_15bin": float, "top1_share": float,
              "mean_entropy_nats": float, "confident_wrong_ge_0.9": float}
    for phase, path in (("3seed", OLD / "c2_mean_stability.csv"),
                        ("5seed_new", NEW / "c2_mean_stability.csv")):
        with path.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                q = dict(r)
                q["phase"] = phase
                for k, typ in fields.items():
                    q[k] = typ(q[k])
                for k in ("ntge_first_step1", "ntge_stable_step1"):
                    q[k] = int(q[k]) if q.get(k) not in (None, "") else None
                rows.append(q)
    rows.sort(key=lambda r: (r["source_device"], r["source_seed"], r["draw"]))
    if len(rows) != 200:
        raise RuntimeError(f"expected 200 mean1 rows, got {len(rows)}")
    return rows


def mean_summary(rows):
    out = []
    for scope, keyfn in (("pair_100draw", lambda r: (r["source_device"], "all")),
                         ("seed_20draw", lambda r: (r["source_device"], r["source_seed"]))):
        groups = {}
        for r in rows:
            groups.setdefault(keyfn(r), []).append(r)
        for (source, seed), rs in sorted(groups.items()):
            stable = [r["ntge_stable_step1"] if r["ntge_stable_step1"] is not None else CENSOR for r in rs]
            observed = [r["ntge_stable_step1"] for r in rs if r["ntge_stable_step1"] is not None]
            first = [r["ntge_first_step1"] if r["ntge_first_step1"] is not None else CENSOR for r in rs]
            out.append({
                "source_device": source, "target_device": "device01", "scope": scope,
                "source_seed": seed, "n_draws": len(rs), "n_stable": len(observed),
                "stable_rate": round(len(observed) / len(rs), 6),
                "stable_mean_censored": round(float(np.mean(stable)), 4),
                "stable_median_censored": round(float(np.median(stable)), 4),
                "stable_std_censored": round(float(np.std(stable, ddof=1)), 4) if len(stable) > 1 else None,
                "stable_min_censored": int(np.min(stable)),
                "stable_max_censored": int(np.max(stable)),
                "stable_mean_observed": round(float(np.mean(observed)), 4) if observed else None,
                "first_mean_censored": round(float(np.mean(first)), 4),
                "n_total_mean": round(float(np.mean([r["n_total_stable"] for r in rs])), 4),
                "accuracy_mean": round(float(np.mean([r["accuracy"] for r in rs])), 6),
                "ece_mean": round(float(np.mean([r["ece_15bin"] for r in rs])), 6),
                "top1_mean": round(float(np.mean([r["top1_share"] for r in rs])), 6),
                "entropy_mean": round(float(np.mean([r["mean_entropy_nats"] for r in rs])), 6),
            })
    return out


def collect_curves(method_rows):
    curves = {"target_device": "device01", "n_seeds": len(SEEDS), "methods": {},
              "mean1": {}}
    for method in ("source_only", "mean10", "mean100", "cdpa_mmd"):
        curves["methods"][method] = {}
    for r in method_rows:
        if r["method"] == "mean1":
            continue
        # find eval json path without relying on CSV curve field
    old_curves = read_json(OLD / "c2_curves.json")
    for method in ("source_only", "mean10", "mean100", "cdpa_mmd"):
        curves["methods"][method] = old_curves["methods"][method]
    for root in (NEW / "controls", NEW / "runs"):
        for p in sorted(root.glob("*/eval.json")):
            ev = read_json(p)
            curves["methods"][ev["method"]].setdefault(ev["source_device"], {})[str(ev["seed"])] = ev["ge_curve"]
    # merge mean1 seed curves and rebuild the 100-draw aggregate
    old = read_json(OLD / "c2_mean1_curves.json")["curves"]
    new = read_json(NEW / "c2_mean1_curves.json")["curves"]
    for source in ("device02", "device04"):
        merged = {}
        for src in (old, new):
            for seed, agg in src[source].items():
                if seed == "all":
                    continue
                merged[seed] = agg
        if sorted(int(k) for k in merged) != SEEDS:
            raise RuntimeError(f"mean1 curve seeds for {source}: {sorted(merged)}")
        seed_arrays = [np.asarray(merged[str(s)]["mean"], dtype=float) for s in SEEDS]
        arr = np.stack(seed_arrays, axis=0)
        merged["all"] = {
            "t": list(range(1, arr.shape[1] + 1)),
            "mean": np.round(arr.mean(0), 4).tolist(),
            "q25": np.round(np.quantile(arr, 0.25, axis=0), 4).tolist(),
            "q75": np.round(np.quantile(arr, 0.75, axis=0), 4).tolist(),
        }
        curves["mean1"][source] = merged
    return curves


def t_stat(vals):
    a = np.asarray(vals, dtype=float)
    if len(a) < 2 or np.isclose(a.std(ddof=1), 0):
        return None
    return float(a.mean() / (a.std(ddof=1) / math.sqrt(len(a))))


def main():
    NEW.mkdir(parents=True, exist_ok=True)
    source_rows = collect_sources()
    write_csv(NEW / "c2_source_models.csv", source_rows)

    methods = collect_methods()
    write_csv(NEW / "c2_methods_step1.csv", methods)

    raw_mean = read_mean_rows()
    write_csv(NEW / "c2_mean_stability.csv", raw_mean)

    summaries = mean_summary(raw_mean)
    write_csv(NEW / "c2_mean_stability_summary.csv", summaries)
    pair_mean = {r["source_device"]: r for r in summaries if r["scope"] == "pair_100draw"}
    seed_mean = {(r["source_device"], int(r["source_seed"])): r
                 for r in summaries if r["scope"] == "seed_20draw"}
    by_key = {(r["source_device"], r["seed"], r["method"]): r for r in methods}

    curves = collect_curves(methods)
    save_json(NEW / "c2_curves.json", curves)

    pair_rows = []
    all_summary = {"target_device": "device01", "n_seeds": len(SEEDS), "mean1_draws": 100,
                   "sources": {}}
    means = {}
    for method in METHOD_ORDER:
        means[method] = {}
    for source in ("device02", "device04"):
        p = pair_mean[source]
        mmd = [by_key[(source, s, "cdpa_mmd")] for s in SEEDS]
        mmd_vals = [float(r["ntge_stable_step1"]) if r["ntge_stable_step1"] is not None else CENSOR for r in mmd]
        delta = float(np.mean(mmd_vals)) - p["stable_mean_censored"]
        per_seed = []
        for r in mmd:
            s = int(r["seed"])
            sm = seed_mean[(source, s)]
            m1 = float(sm["stable_mean_censored"])
            d = (float(r["ntge_stable_step1"]) if r["ntge_stable_step1"] is not None else CENSOR) - m1
            per_seed.append({
                "seed": s,
                "mmd_stable": r["ntge_stable_step1"],
                "mean1_20draw_mean": m1,
                "delta_stable": round(d, 4),
                "mmd_accuracy": r["accuracy"], "mmd_ece": r["ece_15bin"],
                "mean1_accuracy": sm["accuracy_mean"], "mean1_ece": sm["ece_mean"],
                "n_total_mmd": r["n_total_stable"],
                "n_total_mean1": sm["n_total_mean"],
            })
            pair_rows.append({
                "source_device": source, "target_device": "device01", "seed": s,
                "mmd_stable": r["ntge_stable_step1"],
                "mean1_20draw_mean": round(m1, 4), "delta_mmd_minus_mean1": round(d, 4),
                "mmd_n_total": r["n_total_stable"], "mean1_n_total": sm["n_total_mean"],
                "mmd_accuracy": r["accuracy"], "mmd_ece": r["ece_15bin"],
                "mean1_accuracy": sm["accuracy_mean"], "mean1_ece": sm["ece_mean"],
            })
        wins = sum(1 for x in per_seed if x["delta_stable"] < 0)
        losses = sum(1 for x in per_seed if x["delta_stable"] > 0)
        mmd_stat = {
            "stable_mean_censored": round(float(np.mean(mmd_vals)), 4),
            "stable_sd_censored": round(float(np.std(mmd_vals, ddof=1)), 4),
            "stable_min": int(np.min(mmd_vals)), "stable_max": int(np.max(mmd_vals)),
            "first_mean_censored": round(float(np.mean([r["ntge_first_step1"] if r["ntge_first_step1"] is not None else CENSOR for r in mmd])), 4),
            "accuracy_mean": round(float(np.mean([r["accuracy"] for r in mmd])), 6),
            "ece_mean": round(float(np.mean([r["ece_15bin"] for r in mmd])), 6),
            "n_total_stable_mean": round(float(np.mean([r["n_total_stable"] for r in mmd])), 4),
            "per_seed": [r["ntge_stable_step1"] for r in mmd],
        }
        src_stat = {}
        for method in ("source_only", "mean10", "mean100", "cdpa_mmd"):
            rs = [by_key[(source, s, method)] for s in SEEDS]
            src_stat[method] = {
                "stable_mean": round(float(np.mean([r["ntge_stable_step1"] if r["ntge_stable_step1"] is not None else CENSOR for r in rs])), 4),
                "stable_sd": round(float(np.std([r["ntge_stable_step1"] if r["ntge_stable_step1"] is not None else CENSOR for r in rs], ddof=1)), 4),
                "accuracy_mean": round(float(np.mean([r["accuracy"] for r in rs])), 6),
                "ece_mean": round(float(np.mean([r["ece_15bin"] for r in rs])), 6),
                "n_total_mean": round(float(np.mean([r["n_total_stable"] for r in rs])), 4),
            }
        pair = {
            "source_device": source, "target_device": "device01",
            "mean1": p, "mmd": mmd_stat,
            "other_methods": src_stat,
            "delta_stable_mmd_minus_mean1": round(delta, 4),
            "delta_n_total_mmd_minus_mean1": round(mmd_stat["n_total_stable_mean"] - p["n_total_mean"], 4),
            "approx_tie_abs_delta_le_2": bool(abs(delta) <= 2.0),
            "verdict_descriptive": ("approx_tie" if abs(delta) <= 2.0 else
                                     "mmd_lower" if delta < 0 else "mmd_higher"),
            "seeds_mmd_better": wins, "seeds_mean1_better": losses, "seeds_tied": len(per_seed) - wins - losses,
            "per_seed": per_seed,
            "seed_delta_mean": round(float(np.mean([x["delta_stable"] for x in per_seed])), 4),
            "seed_delta_sd": round(float(np.std([x["delta_stable"] for x in per_seed], ddof=1)), 4),
            "seed_delta_t_descriptive": t_stat([x["delta_stable"] for x in per_seed]),
            "H1_mean1_below_30": bool(p["stable_mean_censored"] < 30),
        }
        all_summary["sources"][source] = pair
    all_summary["three_seed_reference"] = {
        "device02": {"mean1": 33.80, "mmd": 13.67, "delta": -20.13, "seeds": [5, 9, 27]},
        "device04": {"mean1": 14.47, "mmd": 14.33, "delta": -0.13, "seeds": [30, 9, 4]},
        "note": "These are frozen 3-seed values; the 5-seed files are additive and do not overwrite them.",
    }
    all_summary["notes"] = [
        "5 training seeds for MMD; mean1 is 100 random draws per pair (20 per source seed), not 100 independent training seeds.",
        "N_total@stable = stable NTGE + target_adapt used (source=0, mean1=1, mean10=10, mean100=100, MMD=25000).",
        "C2 only covers device02/04 -> device01; it does not re-interpret the d06/d07 lambda=0 anomaly.",
        "Descriptive only; no significance claim and no target-attack labels used for adaptation or model selection.",
    ]
    save_json(NEW / "c2_summary.json", all_summary)
    write_csv(NEW / "c2_paired.csv", pair_rows)
    print(json.dumps(all_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
