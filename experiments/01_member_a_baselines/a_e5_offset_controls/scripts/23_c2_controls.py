#!/usr/bin/env python3
"""A-E5 C2：device01 目标上的 Source Only / mean10 / mean100 / mean1 重复抽样。

均值只用 target_adapt 的 X 的全局标量；target_adapt 的 Y 不参与任何步骤。
mean1 每个源设备 x 源 seed 独立抽 20 条，抽样种子固定并记录。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from c2_common import (C2, load_c2_protocol, load_source_model, metrics,  # noqa: E402
                       save_json, write_csv)

from xmega_common import predict_probs  # noqa: E402


def aggregate_curves(curves):
    arr = np.asarray(curves, dtype=np.float64)
    return {
        "t": list(range(1, arr.shape[1] + 1)),
        "mean": np.round(arr.mean(0), 4).tolist(),
        "q25": np.round(np.quantile(arr, 0.25, axis=0), 4).tolist(),
        "q75": np.round(np.quantile(arr, 0.75, axis=0), 4).tolist(),
    }


def mean1_summary(rows):
    out = []
    for scope, keyfn in (("pair_60draw", lambda r: (r["source_device"], "all")),
                         ("seed_20draw", lambda r: (r["source_device"], r["source_seed"]))):
        groups = {}
        for r in rows:
            groups.setdefault(keyfn(r), []).append(r)
        for (source, seed), rs in sorted(groups.items()):
            stable = [r["ntge_stable_step1"] if r["ntge_stable_step1"] is not None else 5000 for r in rs]
            observed = [r["ntge_stable_step1"] for r in rs if r["ntge_stable_step1"] is not None]
            first = [r["ntge_first_step1"] if r["ntge_first_step1"] is not None else 5000 for r in rs]
            out.append({
                "source_device": source, "target_device": "device01",
                "scope": scope, "source_seed": seed, "n_draws": len(rs),
                "n_stable": len(observed), "stable_rate": round(len(observed) / len(rs), 6),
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="device02,device04")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--draws", type=int, default=20)
    args = ap.parse_args()
    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    mean1_curves = {}
    for source in sources:
        d = load_c2_protocol(source, "device01")
        xa_raw = d["target_attack_raw"]
        ya = d["target_attack_y"]
        pa = d["target_attack_plaintext"]
        key = d["target_key"]
        std = d["norm_std"]
        adapt = d["target_adapt_raw"]
        for seed in seeds:
            model, ckpt = load_source_model(source, seed, device)
            source_mean = d["norm_mean"]
            # deterministic controls
            variants = [
                ("source_only", 0, (xa_raw - source_mean) / std),
                ("mean10", 10, (xa_raw - float(adapt[:10].mean())) / std),
                ("mean100", 100, (xa_raw - float(adapt[:100].mean())) / std),
            ]
            for method, budget, xraw in variants:
                run = f"{method}_rev_{source}_s{seed}"
                out = C2 / "controls" / run
                out.mkdir(parents=True, exist_ok=True)
                probs = predict_probs(model, xraw[:, None, :].astype(np.float32), device=device)
                m = metrics(probs, ya, pa, key, budget=budget)
                np.save(out / "predictions_attack.npy", probs.astype(np.float32))
                ev = {"run": run, "method": method, "source_device": source,
                      "target_device": "device01", "seed": seed, "key": key,
                      "source_ckpt": str(ckpt), "source_mean": source_mean,
                      "source_std": std, "target_adapt_used": budget,
                      "target_labels_used_for_mean": False,
                      "mu": float(adapt[:budget].mean()) if budget else None,
                      **{k: v for k, v in m.items() if k != "curve"},
                      "ge_curve": m["curve"]}
                save_json(out / "eval.json", ev)
                print(run, "stable", m["ntge_stable_step1"], "acc", round(m["accuracy"], 4),
                      flush=True)
            # mean1 draws: fixed sampling seed, with replacement
            source_num = int(source[-2:])
            samp_seed = 900000 + source_num * 1000 + seed * 100
            rng = np.random.default_rng(samp_seed)
            idxs = rng.integers(0, len(adapt), size=args.draws)
            curves_this_seed = []
            for draw, idx in enumerate(idxs):
                idx = int(idx)
                mu = float(adapt[idx].mean())
                xraw = (xa_raw - mu) / std
                probs = predict_probs(model, xraw[:, None, :].astype(np.float32), device=device)
                m = metrics(probs, ya, pa, key, budget=1)
                curves_this_seed.append(m["curve"])
                rows.append({
                    "source_device": source, "target_device": "device01",
                    "source_seed": seed, "draw": draw, "sampling_seed": samp_seed,
                    "adapt_index": idx, "mu": mu, "source_std": std,
                    "ntge_first_step1": m["ntge_first_step1"],
                    "ntge_stable_step1": m["ntge_stable_step1"],
                    "ge1": m["ge1"], "ge5": m["ge5"], "ge10": m["ge10"],
                    "ge20": m["ge20"], "ge50": m["ge50"], "ge100": m["ge100"],
                    "ge5000": m["ge5000"], "accuracy": m["accuracy"],
                    "ece_15bin": m["ece_15bin"], "top1_share": m["top1_share"],
                    "mean_entropy_nats": m["mean_entropy_nats"],
                    "confident_wrong_ge_0.9": m["confident_wrong_ge_0.9"],
                    "target_adapt_used": 1, "n_total_stable": m["n_total_stable"],
                    "censored": m["censored"],
                })
                print(f"{source} s{seed} draw{draw} idx{idx} stable={m['ntge_stable_step1']}",
                      flush=True)
            mean1_curves.setdefault(source, {})[str(seed)] = aggregate_curves(curves_this_seed)
        # aggregate across all seeds/draws for this source
        all_cur = [c for seed in seeds for c in []]  # placeholder
        # build from rows belonging to source, recompute curves by draw index? use in-memory below
    # Aggregate mean1 curves across all draws per source (recompute curve arrays from saved rows is not possible;
    # collect all per-seed arrays in a second pass from json: store raw per-seed aggregate only)
    for source in mean1_curves:
        seed_arrays = []
        for seed, agg in mean1_curves[source].items():
            seed_arrays.append(np.asarray(agg["mean"], dtype=np.float64))
        if seed_arrays:
            arr = np.stack(seed_arrays, axis=0)
            mean1_curves[source]["all"] = {
                "t": list(range(1, arr.shape[1] + 1)),
                "mean": np.round(arr.mean(0), 4).tolist(),
                "q25": np.round(np.quantile(arr, 0.25, axis=0), 4).tolist(),
                "q75": np.round(np.quantile(arr, 0.75, axis=0), 4).tolist(),
            }
    write_csv(C2 / "c2_mean_stability.csv", rows)
    save_json(C2 / "c2_mean1_curves.json", {"source": sources, "target": "device01",
                                            "curves": mean1_curves})
    summary = mean1_summary(rows)
    write_csv(C2 / "c2_mean_stability_summary.csv", summary)
    print("wrote", C2 / "c2_mean_stability.csv", len(rows), flush=True)
    print("wrote", C2 / "c2_mean_stability_summary.csv", len(summary), flush=True)


if __name__ == "__main__":
    main()
