#!/usr/bin/env python3
"""A-E5 C1：device05-08 的 step1 GE 曲线（Source / mean1 / mean25k / MMD）。"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parents[1]
A4 = HERE.parent / "a_e4_real_device"
sys.path.insert(0, str(A4 / "scripts"))
from xmega_common import ge_curve, load_device  # noqa: E402

FIG = HERE / "figures"
plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9,
    "axes.labelsize": 9, "legend.fontsize": 7.2, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.linewidth": 0.8, "lines.linewidth": 1.3,
    "grid.linewidth": 0.4,
})
METHODS = ["source_only", "mean_scalar_n1", "mean_scalar_n25000", "cdpa_mmd"]
LABEL = {"source_only": "Source Only", "mean_scalar_n1": "Mean 1 trace",
         "mean_scalar_n25000": "Mean 25k traces", "cdpa_mmd": "CDPA-MMD"}
COLOR = {"source_only": "#1f77b4", "mean_scalar_n1": "#2ca02c",
         "mean_scalar_n25000": "#9467bd", "cdpa_mmd": "#d62728"}


def curves(target, method):
    d = load_device(target)
    pt = d["plaintexts_attack"].reshape(-1).astype(np.uint8)
    key = int(d["key"])
    arrs = []
    for seed in (42, 43, 44):
        pp = HERE / "results/runs" / f"{method}_{target}_s{seed}" / "predictions_attack.npy"
        if not pp.exists():
            return None
        probs = np.load(pp).astype(np.float64)
        curve = ge_curve(probs, pt, key, step=1)
        arrs.append([g for _, g in curve])
    n = min(len(a) for a in arrs)
    a = np.asarray([x[:n] for x in arrs], dtype=float)
    return a.mean(0), (a.std(0, ddof=1) if len(a) > 1 else np.zeros(n))


def main():
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.9), sharex=True, sharey=True)
    for ax, target in zip(axes.ravel(), ("device05", "device06", "device07", "device08")):
        for m in METHODS:
            out = curves(target, m)
            if out is None:
                continue
            mu, sd = out
            xs = np.arange(1, len(mu) + 1)
            ax.plot(xs, np.where(mu > 0, mu, 0.5), color=COLOR[m], label=LABEL[m])
            lo = np.where(mu - sd > 0, mu - sd, 0.5)
            ax.fill_between(xs, lo, np.maximum(mu + sd, 0.5), color=COLOR[m],
                            alpha=0.14, linewidth=0)
        ax.set_yscale("log"); ax.set_ylim(0.5, 256)
        ax.set_yticks([1, 4, 16, 64, 256])
        ax.set_yticklabels(["1", "4", "16", "64", "256"])
        ax.set_xlim(0, 5000)
        ax.set_xticks([0, 1000, 2000, 3000, 4000, 5000])
        ax.grid(alpha=0.3)
        ax.set_title(f"device01 → {target[-2:]}")
    for ax in axes[1]:
        ax.set_xlabel("Number of attack traces")
    for ax in axes[:, 0]:
        ax.set_ylabel("Key rank")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.005), columnspacing=1.0, handlelength=1.6)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.savefig(FIG / "a_e5_ge_new_devices.png", dpi=300)
    fig.savefig(FIG / "a_e5_ge_new_devices.pdf")
    plt.close(fig)
    print("wrote", FIG / "a_e5_ge_new_devices.png")


if __name__ == "__main__":
    main()
