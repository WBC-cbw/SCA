#!/usr/bin/env python3
"""Plot the 60-draw (3 seeds x 20) 1-trace mean stability for device05-08."""
from pathlib import Path
import csv
import statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "followup" / "xmega_mean_stability_extended.csv"
OUT = ROOT / "figures" / "a_e5_followup_mean_stability"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 8.5,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

rows = list(csv.DictReader(SRC.open(encoding="utf-8")))
targets = ["device05", "device06", "device07", "device08"]
seeds = [42, 43, 44]
colors = {42: "#2C7FB8", 43: "#41AB5D", 44: "#E6550D"}
rng = np.random.default_rng(20261209)

fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.9), sharey=False)
for ax, target in zip(axes.ravel(), targets):
    all_vals = [int(r["ntge_stable"]) for r in rows if r["target"] == target]
    med = st.median(all_vals)
    for j, seed in enumerate(seeds):
        vals = np.array([int(r["ntge_stable"]) for r in rows
                         if r["target"] == target and int(r["source_seed"]) == seed])
        x = j + 1
        bp = ax.boxplot([vals], positions=[x], widths=0.55, patch_artist=True,
                        showfliers=False, whis=1.5,
                        boxprops=dict(facecolor="white", edgecolor=colors[seed], linewidth=1.0),
                        whiskerprops=dict(color=colors[seed], linewidth=0.9),
                        capprops=dict(color=colors[seed], linewidth=0.9),
                        medianprops=dict(color=colors[seed], linewidth=1.3))
        xj = x + rng.uniform(-0.12, 0.12, size=len(vals))
        ax.scatter(xj, vals, s=9, color=colors[seed], alpha=0.65, zorder=3,
                   edgecolors="none")
        ax.text(x, vals.max() + 0.45, f"{vals.min()}-{vals.max()}",
                ha="center", va="bottom", fontsize=6.8, color=colors[seed])
    ax.axhline(med, color="0.35", ls=(0, (3, 2)), lw=0.9, zorder=1)
    ax.text(0.03, 0.96, f"60-draw median = {med:g}\n{len(all_vals)}/60 stable",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.2,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="0.75", alpha=0.9))
    ax.set_xlim(0.35, 3.65)
    ax.set_xticks([1, 2, 3], [f"s{s}" for s in seeds])
    ax.set_title(target.replace("device", "device "))
    ax.set_ylim(0, max(all_vals) + 3.5)
    ax.grid(True, axis="y", color="0.9", lw=0.6)
    ax.set_axisbelow(True)
    if target in ("device05", "device07"):
        ax.set_ylabel("Stable NTGE (step 1, traces)")

fig.suptitle("1-trace global-mean adaptation: 20 random target_adapt draws per seed",
             fontsize=9.5, y=0.995)
fig.text(0.5, 0.005, "box = interquartile range; points = individual draws; labels = min-max of 20 draws",
         ha="center", va="bottom", fontsize=7.0, color="0.3")
fig.tight_layout(rect=(0, 0.03, 1, 0.96), w_pad=1.4, h_pad=1.4)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(str(OUT) + ".png", dpi=300, bbox_inches="tight")
fig.savefig(str(OUT) + ".pdf", bbox_inches="tight")
print("wrote", OUT.with_suffix(".png"), OUT.with_suffix(".pdf"))
