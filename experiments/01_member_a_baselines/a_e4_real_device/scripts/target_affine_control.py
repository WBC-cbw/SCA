#!/usr/bin/env python3
"""A-E4 控制基线：只用目标域无标签波形估计仿射归一化（均值/标准差），
不做任何训练，然后用源模型推理。用于判断 MMD/对抗适应的收益是否只是
全局幅度/偏置对齐。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from xmega_common import (HERE, ROOT, XMEGACNN, calibration_stats, first_ntge,
                          ge_curve, load_device, load_protocol, predict_probs,
                          save_json, stable_ntge)

SEEDS = [42, 43, 44]
TARGETS = ["device02", "device04"]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_root = HERE / "results/control_target_affine"
    out_root.mkdir(parents=True, exist_ok=True)
    src = load_protocol("device01")
    ys = src["source_train_y"].astype(int)
    prior = np.bincount(ys, minlength=9).astype(np.float64) / len(ys)
    rows = []
    for seed in SEEDS:
        ckpt = ROOT / "outputs/models/a_e4" / f"source_s{seed}" / "ckpt.pt"
        model = XMEGACNN(num_classes=9).to(device)
        model.load_state_dict(torch.load(str(ckpt), map_location=device,
                                         weights_only=False)["model"])
        model.eval()
        for target in TARGETS:
            d = load_device(target)
            xtr = d["X_train"].astype(np.float64)
            xa = d["X_attack"].astype(np.float32)
            mu, sd = float(xtr.mean()), float(xtr.std())
            xan = ((xa - mu) / sd)[:, None, :]
            probs = predict_probs(model, xan, device=device)
            key = int(d["key"]); pt = d["plaintexts_attack"].reshape(-1)
            y = d["Y_attack"].astype(int)
            curve = ge_curve(probs, pt, key)
            curve_prior = ge_curve(probs, pt, key, prior=prior)
            curve10 = ge_curve(probs, pt, key, step=10)
            curve10_prior = ge_curve(probs, pt, key, step=10, prior=prior)
            cal = calibration_stats(probs, y)
            run = f"source_affine_{target}_s{seed}"
            rd = out_root / run; rd.mkdir(exist_ok=True)
            np.save(rd / "predictions_attack.npy", probs.astype(np.float32))
            rec = {
                "run": run, "method": "source_affine", "target_device": target,
                "seed": seed, "key": key, "accuracy": cal["accuracy"],
                "calibration": cal,
                "ntge_first": first_ntge(curve), "ntge_stable": stable_ntge(curve),
                "ntge_first_prior": first_ntge(curve_prior),
                "ntge_stable_prior": stable_ntge(curve_prior),
                "ntge_first_step10": first_ntge(curve10),
                "ntge_stable_step10": stable_ntge(curve10),
                "ntge_first_step10_prior": first_ntge(curve10_prior),
                "ntge_stable_step10_prior": stable_ntge(curve10_prior),
                "ge_at_5000": curve[-1][1],
                "ge_at_5000_prior": curve_prior[-1][1] if curve_prior else None,
                "pred_class_counts": np.bincount(probs.argmax(1), minlength=9).tolist(),
                "source_prior": [float(x) for x in prior],
                "N_attack": 5000, "N_total": 5000 + 25000,
                "ntge_first_total": (first_ntge(curve) if first_ntge(curve) is not None else 10000) + 25000,
                "ntge_stable_total": (stable_ntge(curve) if stable_ntge(curve) is not None else 10000) + 25000,
                "target_affine_mean": mu, "target_affine_std": sd,
                "target_adapt_used": 25000, "train_seconds": 0.0,
                "ge_curve": [{"traces": t, "ge": g} for t, g in curve],
                "ge_curve_prior": [{"traces": t, "ge": g} for t, g in curve_prior],
                "ge_curve_step10": [{"traces": t, "ge": g} for t, g in curve10],
                "ge_curve_step10_prior": [{"traces": t, "ge": g} for t, g in curve10_prior],
            }
            save_json(rd / "eval.json", rec)
            rows.append(rec)
            print(run, "acc", round(cal["accuracy"], 4),
                  "NTGE", rec["ntge_first"], rec["ntge_stable"],
                  "step10", rec["ntge_first_step10"], rec["ntge_stable_step10"], flush=True)
    (HERE / "results/target_affine_summary.json").write_text(
        json.dumps({"rows": rows, "note": "仅用 target_adapt 的均值/标准差，无训练"}, indent=2,
                   ensure_ascii=False), encoding="utf-8")
    print("wrote results/target_affine_summary.json")


if __name__ == "__main__":
    main()
