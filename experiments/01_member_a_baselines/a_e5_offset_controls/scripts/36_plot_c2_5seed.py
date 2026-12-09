#!/usr/bin/env python3
"""C2 reverse-device 5-seed figures: GE, paired slope, N_total."""
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
A5 = HERE.parent
C5 = A5 / "results/c2_reverse_5seed"
FIG = A5 / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SOURCES = ("device02", "device04")
SEEDS = (42, 43, 44, 45, 46)
METHODS = ("source_only", "mean1", "mean10", "mean100", "cdpa_mmd")
NAMES = {"source_only": "Source Only", "mean1": "mean1 (100 draws)",
         "mean10": "mean10", "mean100": "mean100", "cdpa_mmd": "CDPA-MMD"}
COLORS = {"source_only": "#2b6cb0", "mean1": "#d69e2e", "mean10": "#38a169",
          "mean100": "#805ad5", "cdpa_mmd": "#c53030"}
MARKERS = {"source_only": "o", "mean1": "D", "mean10": "s", "mean100": "^", "cdpa_mmd": "o"}


def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def read_curves():
    p = C5 / "c2_curves.json"
    if p.exists():
        return read_json(p)
    gz = C5 / "c2_curves.json.gz"
    return json.loads(gzip.decompress(gz.read_bytes()).decode("utf-8"))


def read_csv(p):
    with Path(p).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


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
    return np.stack([a[:n] for a in arrs], axis=0).mean(axis=0)


def mean1_curve(source, curves):
    return np.asarray(curves["mean1"][source]["all"]["mean"], dtype=float)


def plot_ge():
    curves = read_curves()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=False)
    for ax, source in zip(axes, SOURCES):
        for method in METHODS:
            c = mean1_curve(source, curves) if method == "mean1" else curve_of(method, source, curves)
            ax.plot(c[:, 0], c[:, 1], color=COLORS[method], lw=1.2,
                    ls="--" if method == "mean1" else "-", label=NAMES[method])
        if source == "device02":
            ax.set_title(f"{source} → device01 (zoom 0–100)")
            ax.set_xlim(0, 100)
            ax.set_ylim(0, 64)
            ax.set_yticks([0, 16, 32, 48, 64])
        else:
            ax.set_title(f"{source} → device01 (zoom 0–30)")
            ax.set_xlim(0, 30)
            ax.set_ylim(0, 32)
            ax.set_yticks([0, 8, 16, 24, 32])
        ax.set_xlabel("Number of attack traces")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("Key rank")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=1.0)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"c2_reverse_5seed_ge.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_paired():
    rows = read_csv(C5 / "c2_paired.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    for ax, source in zip(axes, SOURCES):
        rs = [r for r in rows if r["source_device"] == source]
        for r in rs:
            mmd = float(r["mmd_stable"])
            m1 = float(r["mean1_20draw_mean"])
            ax.plot([0, 1], [mmd, m1], color="0.55", lw=0.9, alpha=0.8)
            ax.scatter([0], [mmd], s=20, color=COLORS["cdpa_mmd"], zorder=3)
            ax.scatter([1], [m1], s=20, color=COLORS["mean1"], zorder=3)
        if source == "device02":
            ax.axhline(30, color="#c53030", lw=0.8, ls=":")
            ax.text(0.02, 30.7, "H1 reference = 30", fontsize=6.5, color="#c53030")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["CDPA-MMD", "mean1\n(20 draws)"])
        ax.set_xlim(-0.25, 1.28)
        ax.set_ylim(0, 75)
        ax.set_title(f"{source} → device01 (5 seeds)")
        ax.text(0.98, 0.95, "each line = one seed", transform=ax.transAxes,
                ha="right", va="top", fontsize=6.5, color="0.35")
        ax.grid(True, axis="y", alpha=0.25)
    axes[0].set_ylabel("Stable NTGE (step 1, traces)")
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["cdpa_mmd"],
                      markeredgecolor=COLORS["cdpa_mmd"], markersize=5, label="CDPA-MMD (seed)"),
               Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["mean1"],
                      markeredgecolor=COLORS["mean1"], markersize=5, label="mean1 (20 draws/seed)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.10, 1, 1), w_pad=1.5)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"c2_reverse_5seed_paired.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_n_total():
    summary = read_json(C5 / "c2_summary.json")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    xs = np.arange(len(METHODS))
    for ax, source in zip(axes, SOURCES):
        others = summary["sources"][source]["other_methods"]
        m1 = summary["sources"][source]["mean1"]
        vals = {
            "source_only": others["source_only"]["n_total_mean"],
            "mean1": m1["n_total_mean"],
            "mean10": others["mean10"]["n_total_mean"],
            "mean100": others["mean100"]["n_total_mean"],
            "cdpa_mmd": summary["sources"][source]["mmd"]["n_total_stable_mean"],
        }
        bars = ax.bar(xs, [vals[m] for m in METHODS],
                      color=[COLORS[m] for m in METHODS], width=0.68, edgecolor="black", linewidth=0.35)
        for b, m in zip(bars, METHODS):
            ax.text(b.get_x() + b.get_width() / 2, vals[m] * 1.12, f"{vals[m]:.0f}",
                    ha="center", va="bottom", fontsize=6.2, rotation=0)
        ax.set_yscale("log")
        ax.set_ylim(1, 1e5)
        ax.set_xticks(xs)
        ax.set_xticklabels(["Source", "mean1", "mean10", "mean100", "MMD"], rotation=20, ha="right")
        ax.set_title(f"{source} → device01 (N_total)")
        ax.grid(True, axis="y", alpha=0.25, which="both")
    axes[0].set_ylabel("N_total @ stable (traces)")
    handles = [Line2D([0], [0], color=COLORS[m], lw=6, label=NAMES[m]) for m in METHODS]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=1.0)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"c2_reverse_5seed_n_total.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    style()
    plot_ge()
    plot_paired()
    plot_n_total()
    print("FIG_DONE")


if __name__ == "__main__":
    main()
