#!/usr/bin/env python3
"""A-E4 设备差异图：原始均值波形与去均值波形。"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.titlesize": 9,
                     "axes.labelsize": 9, "legend.fontsize": 7, "axes.linewidth": 0.8,
                     "lines.linewidth": 1.3})
D = ROOT / "outputs/data/xmega_npz"


def load(name):
    z = np.load(D / f"{name}.npz")
    x = z["X_train"].astype(np.float64)
    return x[:20000].mean(0)


def main():
    src = load("device01")
    tgt = {n: load(n) for n in ("device02", "device04")}
    colors = {"device01": "#1f77b4", "device02": "#ff7f0e", "device04": "#d62728"}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharex=True)
    for name, x in [("device01", src)] + list(tgt.items()):
        axes[0].plot(x, color=colors[name], label=name, lw=1.0)
        axes[1].plot(x - x.mean(), color=colors[name], label=name, lw=1.0)
    axes[0].set_title("(a) mean trace (raw)")
    axes[1].set_title("(b) mean trace (centered)")
    for ax in axes:
        ax.set_xlabel("Sample index")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Amplitude")
    axes[1].set_ylabel("Amplitude (centered)")
    # annotate centered correlation / best lag
    for name, x in tgt.items():
        a = src - src.mean(); b = x - x.mean()
        corr = float(np.corrcoef(a, b)[0, 1])
        lags = range(-30, 31)
        vals = [float(np.corrcoef(a[:500 - l] if l >= 0 else a[-l:],
                                  b[l:] if l >= 0 else b[:500 + l])[0, 1])
                for l in lags]
        lag = list(lags)[int(np.argmax(vals))]
        axes[1].text(0.02, 0.95 if name == "device02" else 0.86,
                     f"{name}: r={corr:.2f}, lag={lag}",
                     transform=axes[1].transAxes, fontsize=7,
                     color=colors[name])
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(HERE / "figures/a_e4_device_waveforms.png", dpi=300)
    fig.savefig(HERE / "figures/a_e4_device_waveforms.pdf")
    plt.close(fig)
    print("wrote device waveform figure")


if __name__ == "__main__":
    main()
