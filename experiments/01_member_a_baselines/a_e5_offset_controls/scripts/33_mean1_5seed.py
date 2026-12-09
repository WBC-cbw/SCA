#!/usr/bin/env python3
"""5-seed 补点：mean1 重复抽样（device01 -> d02/04/06/07, seeds 45/46）。

只做推理；20 个 random target_adapt 单轨迹全局标量均值，每次独立估计 mu。
统一 step1、5000 截尾、N_total=stable+1。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
A5 = HERE.parent
ROOT = A5.parents[2]
sys.path.insert(0, str(A5 / "scripts"))
sys.path.insert(0, str(A5.parent / "a_e4_real_device" / "scripts"))
from c2_common import metrics, save_json, write_csv  # noqa: E402
from xmega_common import (XMEGACNN, load_device, load_protocol,  # noqa: E402
                          predict_probs, seed_everything)

OUT = A5 / "results/five_seed"
TARGETS = ("device02", "device04", "device06", "device07")
SEEDS = (45, 46)
DRAWS = 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default=",".join(TARGETS))
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--gpu", default="cuda:0")
    args = ap.parse_args()
    targets = tuple(x.strip() for x in args.targets.split(",") if x.strip())
    seeds = tuple(int(x) for x in args.seeds.split(",") if x.strip())
    device = args.gpu if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    rows, curves = [], {}
    for target in targets:
        d = load_protocol(target)
        raw_attack = load_device(target)["X_attack"].astype(np.float32)
        raw_adapt = load_device(target)["X_train"].astype(np.float32)
        std = float(d["norm_std"])
        for seed in seeds:
            ckpt = ROOT / "outputs/models/a_e4" / f"source_s{seed}" / "ckpt.pt"
            if not ckpt.exists():
                raise FileNotFoundError(ckpt)
            model = XMEGACNN(num_classes=9).to(device)
            state = torch.load(str(ckpt), map_location=device, weights_only=False)
            model.load_state_dict(state["model"])
            model.eval()
            rng = np.random.default_rng(950000 + TARGETS.index(target) * 1000 + seed * 100)
            idxs = rng.integers(0, len(raw_adapt), size=args.draws, endpoint=False)
            for draw, idx in enumerate(idxs.tolist()):
                mu = float(raw_adapt[idx].mean())
                x = ((raw_attack - mu) / std)[:, None, :]
                probs = predict_probs(model, torch.from_numpy(x), device=device)
                m = metrics(probs, d["target_attack_y"], d["target_attack_plaintext"],
                            d["target_key"], budget=1)
                rows.append({
                    "target_device": target, "source_device": "device01",
                    "source_seed": seed, "draw": draw,
                    "sampling_seed": int(950000 + TARGETS.index(target) * 1000 + seed * 100),
                    "adapt_index": int(idx), "mu": mu,
                    "ntge_first_step1": m["ntge_first_step1"],
                    "ntge_stable_step1": m["ntge_stable_step1"],
                    "stable_reached": bool(m["ntge_stable_step1"] is not None),
                    "ge1": m["ge1"], "ge5": m["ge5"], "ge10": m["ge10"],
                    "ge20": m["ge20"], "ge50": m["ge50"], "ge100": m["ge100"],
                    "ge5000": m["ge5000"], "n_total_stable": m["n_total_stable"],
                    "accuracy": m["accuracy"], "ece_15bin": m["ece_15bin"],
                    "top1_share": m["top1_share"],
                    "mean_entropy_nats": m["mean_entropy_nats"],
                    "mean_max_softmax": None, "unique_pred_classes": None,
                })
                curves[f"{target}_s{seed}_d{draw}"] = m["curve"]
            print(f"[mean1-5seed] {target} s{seed} x{args.draws}", flush=True)
    write_csv(OUT / "mean1_draws_s45_s46.csv", rows)
    save_json(OUT / "mean1_curves_s45_s46.json", curves)
    summary = []
    for target in targets:
        for seed in seeds:
            vals = [r["ntge_stable_step1"] for r in rows
                    if r["target_device"] == target and r["source_seed"] == seed]
            vals = [v for v in vals if v is not None]
            summary.append({"target_device": target, "source_seed": seed,
                            "n_draws": args.draws, "n_stable": len(vals),
                            "mean": float(np.mean(vals)) if vals else None,
                            "median": float(np.median(vals)) if vals else None,
                            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                            "min": int(min(vals)) if vals else None,
                            "max": int(max(vals)) if vals else None})
    write_csv(OUT / "mean1_summary_s45_s46.csv", summary)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
