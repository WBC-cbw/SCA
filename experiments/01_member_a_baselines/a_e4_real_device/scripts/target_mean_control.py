#!/usr/bin/env python3
"""A-E4：目标均值去偏需要多少条无标签轨迹。

只用 target_adapt 的前 n 条估计逐点均值，减掉后用源模型推理；不训练。
用于判断“零参数去偏”的成本下界，并与目标仿射（均值+标准差，n=25000）对照。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from xmega_common import (HERE, ROOT, XMEGACNN, ge_curve, load_device,
                          predict_probs, first_ntge, stable_ntge)

NS = [1, 10, 100, 500, 1000, 5000, 25000]
SEEDS = [42, 43, 44]
TARGETS = ["device02", "device04"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results/target_mean_control.json"))
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    src = load_device("device01")
    src_mean = float(src["X_train"][:20000].mean())
    src_std = float(src["X_train"][:20000].std())
    prior = np.bincount(src["Y_train"][:20000], minlength=9).astype(np.float64)
    prior /= prior.sum()
    rows = []
    for target in TARGETS:
        d = load_device(target)
        xa = d["X_attack"].astype(np.float32)
        pa = d["plaintexts_attack"].reshape(-1).astype(np.uint8)
        ya = d["Y_attack"].astype(np.int64)
        key = int(d["key"])
        adapt = d["X_train"].astype(np.float32)
        attack_mean = float(xa.mean())
        for seed in SEEDS:
            ckpt = ROOT / "outputs/models/a_e4" / f"source_s{seed}" / "ckpt.pt"
            model = XMEGACNN(num_classes=9).to(device)
            st = torch.load(str(ckpt), map_location=device, weights_only=False)
            model.load_state_dict(st["model"]); model.eval()
            for n in NS:
                mu = float(adapt[:n].mean()) if n > 0 else 0.0
                x = ((xa - mu) / src_std)[:, None, :]
                probs = predict_probs(model, x, device=device)
                std = ge_curve(probs, pa, key, step=10)
                corr = ge_curve(probs, pa, key, step=10, prior=prior)
                pred = probs.argmax(1)
                rows.append({
                    "target": target, "seed": seed, "n_target_unlabeled": n,
                    "source": "target_adapt_prefix",
                    "accuracy": float((pred == ya).mean()),
                    "ntge_std_first": first_ntge(std), "ntge_std_stable": stable_ntge(std),
                    "ntge_prior_first": first_ntge(corr), "ntge_prior_stable": stable_ntge(corr),
                    "ge10_at_5000": int(std[-1][1]) if std else None,
                    "pred_counts": np.bincount(pred, minlength=9).tolist(),
                })
                print(target, seed, n, round(rows[-1]["accuracy"], 4),
                      rows[-1]["ntge_std_first"], rows[-1]["ntge_std_stable"],
                      rows[-1]["ntge_prior_first"], flush=True)
            # attack-set mean, transductive; reported separately
            mu = attack_mean
            x = ((xa - mu) / src_std)[:, None, :]
            probs = predict_probs(model, x, device=device)
            std = ge_curve(probs, pa, key, step=10)
            corr = ge_curve(probs, pa, key, step=10, prior=prior)
            pred = probs.argmax(1)
            rows.append({
                "target": target, "seed": seed, "n_target_unlabeled": 5000,
                "source": "target_attack_mean_transductive",
                "accuracy": float((pred == ya).mean()),
                "ntge_std_first": first_ntge(std), "ntge_std_stable": stable_ntge(std),
                "ntge_prior_first": first_ntge(corr), "ntge_prior_stable": stable_ntge(corr),
                "ge10_at_5000": int(std[-1][1]) if std else None,
                "pred_counts": np.bincount(pred, minlength=9).tolist(),
            })
    Path(args.out).write_text(json.dumps({"ns": NS, "seeds": SEEDS,
                                           "targets": TARGETS, "rows": rows}, indent=2),
                                encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
