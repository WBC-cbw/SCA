#!/usr/bin/env python3
"""A-E5：均值稳定性、设备偏移-效果、N_total 对比图。"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parents[1]
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9,
    "axes.labelsize": 9, "legend.fontsize": 7.2, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.linewidth": 0.8, "lines.linewidth": 1.3,
    "grid.linewidth": 0.4,
})
COL = {"device02": "#1f77b4", "device04": "#d62728", "device05": "#2ca02c",
       "device06": "#9467bd", "device07": "#8c564b", "device08": "#e377c2"}


def read(name):
    with (HERE / "results" / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(x):
    return None if x in ("", None, "None") else float(x)


def stability():
    rows = read("xmega_mean_stability.csv")
    draws = [r for r in rows if int(r["draw"]) >= 0]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    for ax, target in zip(axes, ("device02", "device04")):
        d = [r for r in draws if r["target"] == target]
        data = []
        for seed in ("42", "43", "44"):
            vals = [num(r["ntge_stable"]) for r in d if r["source_seed"] == seed]
            data.append(vals)
        bp = ax.boxplot(data, positions=[1, 2, 3], widths=0.52, patch_artist=True,
                        medianprops=dict(color="black", lw=1.0),
                        flierprops=dict(marker="o", markersize=2.5, alpha=0.6))
        for patch, seed in zip(bp["boxes"], ("42", "43", "44")):
            patch.set_facecolor(COL[target]); patch.set_alpha(0.28)
        rng = np.random.default_rng(123)
        for i, vals in enumerate(data):
            x = i + 1 + rng.uniform(-0.13, 0.13, len(vals))
            ax.scatter(x, vals, s=8, color=COL[target], alpha=0.65, edgecolors="none")
        ax.axhline(10.7 if target == "device04" else 10.3, color="black", ls="--", lw=0.9,
                   label="CDPA-MMD")
        ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["seed 42", "seed 43", "seed 44"])
        ax.set_title(f"device01 → {target[-2:]} (20 random 1-trace draws/seed)")
        ax.grid(alpha=0.3, axis="y")
        ax.set_ylim(0, 75)
    axes[0].set_ylabel("Stable NTGE, step 1 (traces)")
    axes[0].legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "a_e5_mean_stability.png", dpi=300)
    fig.savefig(FIG / "a_e5_mean_stability.pdf")
    plt.close(fig)


def offset():
    rows = read("xmega_device_pairs.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharex=True)
    for ax, key, title in ((axes[0], "source_only_stable", "Source Only"),
                           (axes[1], "mean_n1_stable", "1-trace mean debias")):
        for idx, r in enumerate(rows):
            if r["target"] not in COL:
                continue
            x = float(r["offset_in_source_sd"]); y = num(r[key])
            cens = (key == "source_only_stable" and r["source_only_n_stable"] == "0")
            yy = y if y is not None else 5000
            ax.scatter(x, yy, s=30, color=COL[r["target"]],
                       edgecolor="white" if not cens else "black", linewidth=0.7,
                       facecolor="none" if cens else COL[r["target"]], zorder=3)
            if key == "source_only_stable":
                off = {"02": (4, -12), "04": (4, 4), "05": (-12, 8), "06": (-10, -14),
                       "07": (6, 8), "08": (8, -14)}[r["target"][-2:]]
            else:
                off = {"02": (4, -12), "04": (4, 4), "05": (5, 7), "06": (8, 5),
                       "07": (6, 7), "08": (-14, -13)}[r["target"][-2:]]
            ax.annotate(r["target"][-2:], (x, yy), xytext=off,
                        textcoords="offset points", fontsize=7)
        ax.set_xlabel("Mean offset / source std")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.set_yscale("log")
    axes[0].set_ylabel("Stable NTGE, step 1 (traces)")
    axes[0].set_ylim(5, 7000)
    axes[1].set_ylim(2.5, 7000)
    axes[0].axhline(5000, color="gray", ls=":", lw=0.8)
    axes[0].text(0.02, 0.95, "open/marked 5000 = no GE=0", transform=axes[0].transAxes,
                 fontsize=6.5, color="gray", va="top")
    fig.tight_layout()
    fig.savefig(FIG / "a_e5_offset_vs_effect.png", dpi=300)
    fig.savefig(FIG / "a_e5_offset_vs_effect.pdf")
    plt.close(fig)


def ntotal():
    rows = read("xmega_step1_methods.csv")
    methods = ["source_only", "mean_scalar_n1_random20", "mean_scalar_n10",
               "mean_scalar_n100", "mean_scalar_n25000", "mean_std_affine_n25000",
               "cdpa_mmd", "dann", "cdan_sca"]
    label = {"source_only": "Source", "mean_scalar_n1_random20": "mean 1",
             "mean_scalar_n10": "mean 10", "mean_scalar_n100": "mean 100",
             "mean_scalar_n25000": "mean 25k", "mean_std_affine_n25000": "affine 25k",
             "cdpa_mmd": "MMD", "dann": "DANN", "cdan_sca": "CDAN"}
    colors = ["#4c78a8", "#54a24b", "#8cd17d", "#b6d7a8", "#d9d9d9",
              "#bdbdbd", "#e45756", "#f58518", "#8c564b"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, target in zip(axes, ("device02", "device04")):
        vals, nts, ks = [], [], []
        for m in methods:
            rr = [r for r in rows if r["target"] == target and r["method"] == m]
            r = rr[0]
            vals.append(num(r["n_total_mean"]) or 5000)
            nts.append(num(r["stable_ntge_mean"]))
            ks.append(r["n_stable"])
        xs = np.arange(len(methods))
        ax.bar(xs, vals, 0.65, color=colors, edgecolor="black", linewidth=0.4)
        for x, v, nt, k in zip(xs, vals, nts, ks):
            ax.text(x, v * 1.08, f"{int(v)}", ha="center", va="bottom", fontsize=5.2, rotation=90, clip_on=False)
        ax.set_yscale("log"); ax.set_ylim(8, 200000)
        ax.set_xticks(xs); ax.set_xticklabels([label[m] for m in methods], rotation=45,
                                              ha="right", fontsize=6.8)
        ax.set_title(f"device01 → {target[-2:]}")
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("N_total@stable (traces)")
    fig.tight_layout()
    fig.savefig(FIG / "a_e5_n_total.png", dpi=300)
    fig.savefig(FIG / "a_e5_n_total.pdf")
    plt.close(fig)


def main():
    stability(); offset(); ntotal()
    print("wrote figures")


if __name__ == "__main__":
    main()
