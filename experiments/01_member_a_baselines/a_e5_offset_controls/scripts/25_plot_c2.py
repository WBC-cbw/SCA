#!/usr/bin/env python3
"""A-E5 C2 图：反向设备 GE、mean1 重复分布、N_total。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
A5 = HERE.parent
C2 = A5 / "results/c2_reverse"
FIG = A5 / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8.5, "axes.labelsize": 9.5, "axes.titlesize": 9.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.2,
        "axes.linewidth": 0.9, "grid.linewidth": 0.4,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def curve_of(method, source, curves, seed=None):
    d = curves["methods"][method][source]
    if seed is not None:
        return np.asarray(d[str(seed)], dtype=float)
    arrs = [np.asarray(v, dtype=float) for v in d.values()]
    n = min(len(a) for a in arrs)
    arr = np.stack([a[:n] for a in arrs], axis=0)
    # each arr[i] is already [trace, rank]; average the rank axis
    return arr.mean(axis=0)


def mean1_curve(source, curves):
    d = curves["mean1"][source]["all"]
    return np.asarray(d["mean"], dtype=float)


def plot_ge():
    curves = read_json(C2 / "c2_curves.json")
    sources = sorted(curves["mean1"].keys())
    names = {"source_only": "Source Only", "mean1": "mean1 (60 draws)",
             "mean10": "mean10", "mean100": "mean100", "cdpa_mmd": "CDPA-MMD"}
    colors = {"source_only": "#2b6cb0", "mean1": "#d69e2e", "mean10": "#38a169",
              "mean100": "#805ad5", "cdpa_mmd": "#c53030"}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for ax, source in zip(axes, sources):
        for method in ("source_only", "mean1", "mean10", "mean100", "cdpa_mmd"):
            if method == "mean1":
                c = mean1_curve(source, curves)
            else:
                c = curve_of(method, source, curves)
            ax.plot(c[:, 0], c[:, 1], color=colors[method], lw=1.2, label=names[method])
        ax.set_title(f"{source} → device01 (zoom 0–100)")
        ax.set_xlim(0, 100); ax.set_ylim(0, 128)
        ax.set_yticks([0, 32, 64, 96, 128])
        ax.set_xlabel("Number of attack traces")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("Key rank")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=1.0)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"c2_reverse_ge.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_mean_stability():
    import csv
    with (C2 / "c2_mean_stability.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    sources = sorted({r["source_device"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    all_vals = []
    for r in rows:
        v = r["ntge_stable_step1"]
        all_vals.append(float(v) if v else 5000.0)
    ymax = max(35.0, max(all_vals) * 1.12)
    for ax, source in zip(axes, sources):
        data = []
        for seed in ("42", "43", "44"):
            vals = []
            for r in rows:
                if r["source_device"] == source and r["source_seed"] == seed:
                    v = r["ntge_stable_step1"]
                    vals.append(float(v) if v else 5000.0)
            data.append(vals)
        bp = ax.boxplot(data, positions=[1, 2, 3], widths=0.45,
                        patch_artist=True, showfliers=False)
        for patch, color in zip(bp["boxes"], ["#63b3ed", "#68d391", "#f6ad55"]):
            patch.set_facecolor(color); patch.set_alpha(0.7)
        rng = np.random.default_rng(123)
        for i, vals in enumerate(data, 1):
            jitter = rng.uniform(-0.12, 0.12, size=len(vals))
            ax.scatter(np.full(len(vals), i) + jitter, vals, color="#1a202c", s=8, alpha=0.65, zorder=3)
        ax.axhline(30, color="#c53030", ls=":", lw=1.0, label="H1 reference = 30")
        ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["42", "43", "44"])
        ax.set_title(source)
        ax.set_xlabel("Source model seed")
        ax.set_ylim(0, ymax); ax.grid(True, axis="y", alpha=0.25)
    axes[0].set_ylabel("mean1 stable NTGE (1 trace, 20 draws)")
    axes[0].legend(loc="upper left", fontsize=6.5, frameon=False)
    fig.tight_layout(w_pad=1.0)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"c2_reverse_mean_stability.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_n_total():
    import csv
    methods = []
    with (C2 / "c2_methods_step1.csv").open(encoding="utf-8") as f:
        methods = list(csv.DictReader(f))
    mrows = []
    with (C2 / "c2_mean_stability_summary.csv").open(encoding="utf-8") as f:
        mrows = list(csv.DictReader(f))
    sources = sorted({r["source_device"] for r in methods})
    labels = ["Source", "mean1", "mean10", "mean100", "CDPA-MMD"]
    keys = ["source_only", "mean1", "mean10", "mean100", "cdpa_mmd"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    for ax, source in zip(axes, sources):
        vals = []
        for key in keys:
            if key == "mean1":
                r = next(x for x in mrows if x["source_device"] == source
                         and x["scope"] == "pair_60draw")
                vals.append(float(r["n_total_mean"]))
            else:
                rs = [r for r in methods if r["source_device"] == source and r["method"] == key]
                vals.append(float(np.mean([float(r["n_total_stable"]) for r in rs])))
        bars = ax.bar(np.arange(len(keys)), vals, color=["#2b6cb0", "#d69e2e", "#38a169", "#805ad5", "#c53030"])
        ax.set_yscale("log"); ax.set_ylim(1, 1e5)
        ax.set_xticks(np.arange(len(keys))); ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_title(source)
        ax.grid(True, axis="y", alpha=0.25)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v * 1.25, f"{v:.0f}", ha="center", va="bottom", fontsize=6.8)
    axes[0].set_ylabel("N_total@stable (traces)")
    fig.tight_layout(w_pad=1.0)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"c2_reverse_n_total.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    style()
    plot_ge()
    plot_mean_stability()
    plot_n_total()
    print("wrote figures to", FIG)


if __name__ == "__main__":
    main()
