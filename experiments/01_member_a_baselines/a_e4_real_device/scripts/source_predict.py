#!/usr/bin/env python3
"""A-E4：源模型跨设备推理（Source Only 不重训），并评估同域 device01。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from xmega_common import (HERE, ROOT, XMEGACNN, accuracy, calibration_stats,
                          count_params, ge_curve, first_ntge, stable_ntge,
                          load_device, load_protocol, predict_probs, save_json,
                          seed_everything)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--targets", default="device02,device04")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed_everything(args.seed)
    ckpt = ROOT / "outputs/models/a_e4" / f"source_s{args.seed}" / "ckpt.pt"
    model = XMEGACNN(num_classes=9).to(device)
    st = torch.load(str(ckpt), map_location=device, weights_only=False)
    model.load_state_dict(st["model"])
    model.eval()
    print("loaded", ckpt, "epoch", st["epoch"], flush=True)

    # 同域 device01 attack 诊断
    d1 = load_device("device01")
    mean, std = float(d1["X_train"][:20000].mean()), float(d1["X_train"][:20000].std())
    xa1 = (((d1["X_attack"].astype(np.float32) - mean) / std)[:, None, :])
    ya1 = d1["Y_attack"].astype(np.int64)
    p1 = predict_probs(model, xa1, device=device)
    c1 = ge_curve(p1, d1["plaintexts_attack"].reshape(-1).astype(np.uint8), int(d1["key"]))
    same = {"device": "device01", "accuracy": float((p1.argmax(1) == ya1).mean()),
            "calibration": calibration_stats(p1, ya1),
            "ge_curve": [{"traces": t, "ge": g} for t, g in c1],
            "ntge_first": first_ntge(c1), "ntge_stable": stable_ntge(c1),
            "ge_at_5000": c1[-1][1] if c1 else None}
    save_json(HERE / "results/source" / f"source_s{args.seed}" / "eval_device01.json", same)
    print("device01 same-domain", same["accuracy"], same["ntge_stable"], same["ge_at_5000"], flush=True)

    for target in args.targets.split(","):
        data = load_protocol(target)
        probs = predict_probs(model, data["target_attack_x"], device=device)
        curve = ge_curve(probs, data["target_attack_plaintext"], data["target_key"])
        run = f"source_only_{target}_s{args.seed}"
        out = HERE / "results/runs" / run
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "predictions_attack.npy", probs.astype(np.float32))
        cal = calibration_stats(probs, data["target_attack_y"])
        result = {
            "run": run, "method": "source_only", "target_device": target,
            "seed": args.seed, "key": data["target_key"],
            "accuracy": cal["accuracy"], "calibration": cal,
            "ge_curve": [{"traces": t, "ge": g} for t, g in curve],
            "ntge_first": first_ntge(curve), "ntge_stable": stable_ntge(curve),
            "ge_at_5000": curve[-1][1] if curve else None,
            "sr_at_5000": int(bool(curve and curve[-1][1] == 0)),
            "N_attack": 5000, "N_total": 5000 + 25000,
            "source_ckpt": str(ckpt), "source_train_epoch": int(st["epoch"]),
            "params": count_params(model),
            "data": {k: data[k] for k in ("norm_mean", "norm_std", "target_adapt_raw_mean",
                                          "target_adapt_raw_std")},
        }
        save_json(out / "eval.json", result)
        print(run, "acc", round(cal["accuracy"], 4), "NTGE first/stable",
              result["ntge_first"], result["ntge_stable"], "GE@5k", result["ge_at_5000"],
              "top1", round(cal["top1_share"], 3), flush=True)


if __name__ == "__main__":
    main()
