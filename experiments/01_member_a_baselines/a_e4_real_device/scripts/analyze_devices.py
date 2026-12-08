#!/usr/bin/env python3
"""A-E4：8 台 XMEGA 设备的波形统计、标签分布与形状/时移差异。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
NPZ = HERE.parents[2] / "outputs/data/xmega_npz"

DEVICES = [f"device{i:02d}" for i in range(1, 9)]


def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def best_lag(a, b, max_lag=100):
    best = (-2.0, 0)
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            aa, bb = a[:len(a) - lag], b[lag:]
        else:
            aa, bb = a[-lag:], b[:len(b) + lag]
        c = corr(aa, bb)
        if c > best[0]:
            best = (c, lag)
    return best


def js(p, q):
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log(a[mask] / b[mask])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def main():
    stats = {}
    for d in DEVICES:
        z = np.load(NPZ / f"{d}.npz")
        xtr = z["X_train"].astype(np.float64); xat = z["X_attack"].astype(np.float64)
        y = z["Y_train"].astype(int)
        counts = np.bincount(y, minlength=9)
        stats[d] = {
            "key": int(z["key"]),
            "train_shape": list(xtr.shape), "attack_shape": list(xat.shape),
            "mean": float(xtr.mean()), "std": float(xtr.std()),
            "min": float(xtr.min()), "max": float(xtr.max()),
            "attack_mean": float(xat.mean()), "attack_std": float(xat.std()),
            "label_counts": counts.tolist(),
            "label_freq": (counts / counts.sum()).round(6).tolist(),
            "avg_wave": xtr.mean(0), "std_wave": xtr.std(0),
        }

    base = stats["device01"]
    pairs = {}
    for d in DEVICES[1:]:
        s = stats[d]
        c_shape, lag = best_lag(base["avg_wave"] - base["avg_wave"].mean(),
                                s["avg_wave"] - s["avg_wave"].mean())
        c_std = corr(base["std_wave"], s["std_wave"])
        c_raw = corr(base["avg_wave"], s["avg_wave"])
        pairs[f"device01->{d}"] = {
            "offset": s["mean"] - base["mean"],
            "offset_in_source_sd": (s["mean"] - base["mean"]) / base["std"],
            "std_ratio": s["std"] / base["std"],
            "avg_wave_corr_raw": c_raw,
            "avg_wave_corr_centered": c_shape,
            "best_lag": int(lag),
            "std_wave_corr": c_std,
            "label_js": js(np.asarray(base["label_freq"]), np.asarray(s["label_freq"])),
        }

    out = {"devices": {d: {k: v for k, v in stats[d].items()
                           if k not in ("avg_wave", "std_wave")} for d in DEVICES},
           "pairs": pairs,
           "note": "best_lag 为正表示目标平均波形相对源整体右移；offset 为原始 ADC 均值差。"}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/device_analysis.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out["pairs"], indent=2))
    print("wrote results/device_analysis.json")


if __name__ == "__main__":
    main()
