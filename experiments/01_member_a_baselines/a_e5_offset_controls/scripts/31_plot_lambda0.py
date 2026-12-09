#!/usr/bin/env python3
"""Plot lambda=0, mean1, MMD and Source Only on device06/device07."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "figures"
OUT.mkdir(parents=True, exist_ok=True)
CENSOR = 5000
METHODS = [("source_only", "Source Only", "#7f7f7f"),
           ("mean1", "mean 1 trace", "#e6a817"),
           ("lambda0", "CDPA, lambda=0", "#d95f02"),
           ("cdpa_mmd", "CDPA-MMD", "#1b9e77")]
TARGETS = ["device06", "device07"]


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    rows = read_csv(HERE / "results/lambda0/lambda0_step1.csv")
    plt.rcParams.update({"font.family": "serif", "font.size": 9,
                         "axes.linewidth": 1.0, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    for ax, col, ylabel, title in (
            (axes[0], "n_attack_stable", "Stable NTGE (traces, step 1)", "(a) Attack traces"),
            (axes[1], "n_total_stable", "N_total @ stable (traces)", "(b) Attack + adaptation cost")):
        width = 0.20
        xs = np.arange(len(TARGETS))
        for j, (method, label, color) in enumerate(METHODS):
            vals, means, errs = [], [], []
            for target in TARGETS:
                rs = [r for r in rows if r["target"] == target and r["method"] == method]
                v = [float(r[col]) for r in rs]
                vals.append(v)
                means.append(float(np.mean(v)))
                errs.append(float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
            pos = xs + (j - 1.5) * width
            bars = ax.bar(pos, means, width=width, color=color, edgecolor="black",
                           linewidth=0.5, label=label)
            ax.errorbar(pos, means, yerr=errs, fmt="none", ecolor="black",
                        elinewidth=0.7, capsize=2)
            for x, v in zip(pos, vals):
                ax.scatter([x] * len(v), v, s=5, color="black", alpha=0.55, zorder=3)
        ax.set_yscale("log")
        ax.set_xticks(xs); ax.set_xticklabels(["device06", "device07"])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, axis="y", which="both", alpha=0.25)
        ax.set_ylim(1, 1e5 if col == "n_total_stable" else 1e4)
    axes[0].axhline(CENSOR, ls=":", color="black", lw=0.8)
    axes[0].text(0.02, CENSOR * 1.05, "censor 5000", fontsize=7, color="0.3")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.02), fontsize=8)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"lambda0_vs_mmd.{ext}", dpi=300, bbox_inches="tight")
    print("wrote", OUT / "lambda0_vs_mmd.png")


if __name__ == "__main__":
    main()
