#!/usr/bin/env python3
"""A-E5 ASCAD 均值/仿射控制：GE@10000（越低越好，0 为恢复）。"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parents[1]
FIG = HERE / "figures"
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 9,
    "axes.labelsize": 8.5, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7.5, "axes.linewidth": 0.8, "lines.linewidth": 1.2,
    "grid.linewidth": 0.4,
})

# (method, budget, x label)
CFG = [("source_only", 0, "Src"), ("mean_scalar", 1, "m1"),
       ("mean_scalar", 10, "m10"), ("mean_scalar", 100, "m100"),
       ("mean_scalar", 500, "m500"), ("mean_scalar", 45000, "m45k"),
       ("mean_std_affine", 1, "a1"), ("mean_std_affine", 45000, "a45k")]
COLORS = ["#4d4d4d"] + ["#1f77b4"] * 5 + ["#9467bd"] * 2


def main():
    rows = list(csv.DictReader((HERE / "results/ascad_mean_controls_summary.csv").open(encoding="utf-8")))
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.6), sharey=True)
    for ax, shift in zip(axes, ("desync50", "desync100")):
        vals = []
        for m, n, _ in CFG:
            r = [x for x in rows if x["shift"] == shift and x["method"] == m
                 and int(x["budget"]) == n][0]
            vals.append(float(r["ge10000_mean"]))
        x = np.arange(len(CFG))
        bars = ax.bar(x, vals, color=COLORS, width=0.72, edgecolor="white", linewidth=0.4)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, max(v * 1.12, 1.2), f"{v:.1f}",
                    ha="center", va="bottom", fontsize=6.2)
        ax.set_yscale("log"); ax.set_ylim(1, 300)
        ax.set_yticks([1, 10, 100, 256])
        ax.set_yticklabels(["1", "10", "100", "256"])
        ax.set_xticks(x)
        ax.set_xticklabels([c[2] for c in CFG], rotation=40, ha="right")
        ax.set_title(shift)
        ax.grid(axis="y", alpha=0.3)
        ax.text(0.02, 0.96, "no stable GE=0 in any config", transform=ax.transAxes,
                va="top", fontsize=5.8, color="#b22222")
    axes[0].set_ylabel("GE @ 10,000 traces")
    fig.tight_layout()
    fig.savefig(FIG / "a_e5_ascad_controls.png", dpi=300)
    fig.savefig(FIG / "a_e5_ascad_controls.pdf")
    plt.close(fig)
    print("wrote", FIG / "a_e5_ascad_controls.png")


if __name__ == "__main__":
    main()
