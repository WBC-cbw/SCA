#!/usr/bin/env python3
"""Plot d06/d07 MMD anomaly: early GE trajectories and per-seed stable NTGE."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "followup" / "mmd_anomaly_curves.json"
OUT = ROOT / "figures" / "a_e5_followup_mmd_anomaly"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 8.5,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

obj = json.loads(SRC.read_text(encoding="utf-8"))
runs = obj["runs"]
metrics = obj["metrics"]
seeds = [42, 43, 44]
targets = ["device06", "device07"]
colors = {42: "#2C7FB8", 43: "#41AB5D", 44: "#E6550D"}

fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.2))
for col, target in enumerate(targets):
    ax = axes[0, col]
    for seed in seeds:
        v = runs[f"{target}_s{seed}"]
        mmd_arr = np.asarray(v["mmd_curve"], dtype=float)[:101]
        mean_arr = np.asarray(v["mean1_curve"], dtype=float)[:101]
        x = mmd_arr[:, 0]
        mmd = mmd_arr[:, 1]
        mean1 = mean_arr[:, 1]
        ax.plot(x, np.maximum(mmd, 0.5), color=colors[seed], lw=1.0, alpha=0.75)
        ax.plot(x, np.maximum(mean1, 0.5), color="0.35", lw=0.9, ls=(0, (3, 2)), alpha=0.75)
    ax.set_yscale("log")
    ax.set_ylim(0.45, 256)
    ax.set_xlim(0, 100)
    ax.set_yticks([0.5, 1, 4, 16, 64, 256])
    ax.set_yticklabels(["0", "1", "4", "16", "64", "256"])
    ax.set_title(f"{target.replace('device', 'device ')}: early key rank")
    ax.set_xlabel("Number of attack traces")
    if col == 0:
        ax.set_ylabel("Key rank (log)")
    ax.grid(True, color="0.9", lw=0.6)
    ax.set_axisbelow(True)
    ax.plot([], [], color="0.35", lw=0.9, ls=(0, (3, 2)), label="1-trace mean")
    ax.plot([], [], color="#2C7FB8", lw=1.0, label="CDPA-MMD")
    ax.legend(loc="upper right", frameon=False)

    ax2 = axes[1, col]
    m = [next(r for r in metrics if r["target"] == target and int(r["source_seed"]) == s) for s in seeds]
    xpos = np.arange(len(seeds))
    width = 0.34
    ax2.bar(xpos - width / 2, [int(r["mean1_stable_step1"]) for r in m], width,
            color="0.72", edgecolor="0.25", linewidth=0.7, label="1-trace mean")
    ax2.bar(xpos + width / 2, [int(r["mmd_stable_step1"]) for r in m], width,
            color="#E6550D", edgecolor="#8C2D04", linewidth=0.7, label="CDPA-MMD")
    for i, r in enumerate(m):
        ax2.text(i - width / 2, int(r["mean1_stable_step1"]) + 0.4, str(r["mean1_stable_step1"]),
                 ha="center", va="bottom", fontsize=7)
        ax2.text(i + width / 2, int(r["mmd_stable_step1"]) + 0.4, str(r["mmd_stable_step1"]),
                 ha="center", va="bottom", fontsize=7)
    ax2.set_xticks(xpos, [f"s{s}" for s in seeds])
    ax2.set_ylabel("Stable NTGE (traces)")
    ax2.set_title(f"{target.replace('device', 'device ')}: stable key rank")
    ax2.set_ylim(0, max(int(r["mmd_stable_step1"]) for r in m) + 5)
    ax2.grid(True, axis="y", color="0.9", lw=0.6)
    ax2.set_axisbelow(True)

fig.suptitle("CDPA-MMD vs 1-trace mean on device06/device07 (3 seeds)", fontsize=9.5, y=0.995)
handles = [plt.Rectangle((0, 0), 1, 1, facecolor="0.72", edgecolor="0.25"),
           plt.Rectangle((0, 0), 1, 1, facecolor="#E6550D", edgecolor="#8C2D04")]
fig.legend(handles, ["1-trace mean", "CDPA-MMD"], loc="lower center", ncol=2,
           frameon=False, bbox_to_anchor=(0.5, 0.015))
fig.text(0.5, 0.005, "top: individual seed GE curves, 0-100 traces; bottom: step1 stable GE=0 point; labels are traces",
         ha="center", va="bottom", fontsize=7.0, color="0.3")
fig.tight_layout(rect=(0, 0.06, 1, 0.96), w_pad=1.4, h_pad=1.4)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(str(OUT) + ".png", dpi=300, bbox_inches="tight")
fig.savefig(str(OUT) + ".pdf", bbox_inches="tight")
print("wrote", OUT.with_suffix(".png"), OUT.with_suffix(".pdf"))
