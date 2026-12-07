# -*- coding: utf-8 -*-
"""Figures for the 3-seed S sweep.

figures/c_sweep_curve.{png,pdf}        stable NTGE vs S (mean+-sd, 3 seeds), real-shift guides
figures/c_sweep_ge_desync{50,100}{,_log}.{png,pdf}  mean GE curves per S
figures/c_sweep_valacc.{png,pdf}       source-val accuracy vs S (over-coverage cost)
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "figures"
COMP = HERE / "results/compare"
EVAL = HERE / "results/eval"
SHIFTS = ["desync50", "desync100"]
SS = [50, 100, 150, 250]
REAL = {"desync50": 50, "desync100": 100}
CENSOR = 10000
COLORS = {50: "#6baed6", 100: "#2171b5", 150: "#e6550d", 250: "#a63603"}
STYLE = {
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "STIXGeneral"],
    "font.size": 7.5,
    "axes.linewidth": 0.9,
    "axes.labelsize": 8.5,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}
plt.rcParams.update(STYLE)


def load_summary():
    p = COMP / "summary.json"
    return json.loads(p.read_text(encoding="utf-8"))


def load_curves(shift):
    """mean and sd of GE curve per S over the 3 seeds."""
    out = {}
    for S in SS:
        rows = []
        for seed in (42, 43, 44):
            pat = list((EVAL / shift).glob(f"cdpa_{shift}_s{seed}_aug{S}w15_ge.csv"))
            if not pat:
                continue
            with pat[0].open(encoding="utf-8") as f:
                rows_csv = list(csv.reader(f))
                r = [(int(a), int(b)) for a, b in rows_csv[1:]]
            rows.append(dict(r))
        if rows:
            n = min(len(r) for r in rows)
            xs = [k for k, _ in sorted(rows[0].items())[:n]]
            ys = np.array([[r[k] for k in xs] for r in rows], dtype=float)
            out[S] = (np.array(xs), ys.mean(0), ys.std(0, ddof=1) if len(rows) > 1 else np.zeros(len(xs)))
    return out


def plot_curve(d):
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.55), sharey=True)
    for ax, sh in zip(axes, SHIFTS):
        cells = [c for c in d["summary"] if c["shift"] == sh]
        cells.sort(key=lambda c: c["S"])
        xs = [c["S"] for c in cells]
        ys = [c["stable_mean"] for c in cells]
        es = [c["stable_sd"] or 0 for c in cells]
        ax.errorbar(xs, ys, yerr=es, marker="o", ms=3.2, lw=1.0, capsize=2.2,
                    color="#333333", ecolor="#888888", mfc="white", mew=0.9, zorder=3)
        for i, (x, y) in enumerate(zip(xs, ys)):
            last = i == len(xs) - 1
            ax.annotate(f"{y:.0f}", (x, y), textcoords="offset points",
                        xytext=(-5, 6) if last else (5, 6),
                        ha="right" if last else "left", fontsize=5.6, color="#333333")
        ax.axhline(CENSOR, ls=":", lw=0.7, color="#999999")
        ax.text(REAL[sh] * 1.35, CENSOR * 1.05, "censor 10k", fontsize=5.4, color="#777777")
        real = REAL[sh]
        ax.axvline(real, ls="--", lw=0.8, color="#cb181d")
        ax.annotate(f"real shift = {real}", xy=(real, 130), xytext=(real + 14, 160),
                    fontsize=5.6, color="#cb181d",
                    arrowprops=dict(arrowstyle="-", lw=0.6, color="#cb181d"))
        ax.set_xscale("log")
        ax.set_xticks(SS)
        ax.set_xticklabels([str(s) for s in SS])
        ax.minorticks_off()
        ax.set_ylim(110, 16000)
        ax.set_yscale("log")
        ax.set_yticks([100, 200, 500, 1000, 2000, 5000, 10000])
        ax.set_yticklabels(["100", "200", "500", "1k", "2k", "5k", "10k"])
        ax.grid(True, which="major", lw=0.35, color="#dddddd", zorder=0)
        ax.set_title(sh, fontsize=8.5)
        ax.set_xlabel("")
        if ax is axes[0]:
            ax.set_ylabel("Stable NTGE (tracks)")
    fig.supxlabel("Augmentation magnitude S (samples)", fontsize=7.6, y=0.0)
    fig.tight_layout(w_pad=0.4, pad=0.3, rect=(0, 0.07, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"c_sweep_curve.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_ge(sh, d):
    curves = load_curves(sh)
    for log in (False, True):
        fig, ax = plt.subplots(figsize=(3.5, 2.55))
        for S in SS:
            if S not in curves:
                continue
            xs, m, s = curves[S]
            y = np.clip(m, 0.5, None) if log else m
            ax.plot(xs, y, lw=1.0, color=COLORS[S], label=f"S = {S}")
            if log:
                ax.fill_between(xs, np.clip(m - s, 0.5, None), np.clip(m + s, 0.5, None),
                                color=COLORS[S], alpha=0.12, lw=0)
            else:
                ax.fill_between(xs, m - s, m + s, color=COLORS[S], alpha=0.12, lw=0)
        ax.set_xlim(0, 10000)
        if log:
            ax.set_ylim(0.5, 256)
        else:
            ax.set_ylim(0, 256)
        if log:
            ax.set_yscale("log")
            ax.set_yticks([1, 4, 16, 64, 256])
            ax.set_yticklabels(["1", "4", "16", "64", "256"])
            ax.axhline(0.5, lw=0.6, color="#bbbbbb")
        else:
            ax.set_yticks([0, 64, 128, 192, 256])
        ax.set_xlabel("Number of attack traces")
        ax.set_ylabel("Key rank")
        ax.set_title(sh)
        ax.grid(True, lw=0.35, color="#dddddd", zorder=0)
        ax.legend(frameon=False, fontsize=6.2, loc="upper right")
        fig.tight_layout(pad=0.3)
        tag = "_log" if log else ""
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"c_sweep_ge_{sh}{tag}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)


def plot_valacc(d):
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for sh, mk in zip(SHIFTS, ("o", "s")):
        cells = sorted([c for c in d["summary"] if c["shift"] == sh], key=lambda c: c["S"])
        xs = [c["S"] for c in cells]
        ys = [100 * c["val_acc_mean"] for c in cells]
        es = [100 * (c["val_acc_sd"] or 0) for c in cells]
        ax.errorbar(xs, ys, yerr=es, marker=mk, ms=3.0, lw=0.9, capsize=2.0,
                    label=sh, color={"desync50": "#2171b5", "desync100": "#cb181d"}[sh])
    ax.set_xscale("log")
    ax.set_xticks(SS)
    ax.set_xticklabels([str(s) for s in SS])
    ax.minorticks_off()
    ax.set_xlabel("Augmentation magnitude S (samples)")
    ax.set_ylabel("Source-val top-1 accuracy (%)")
    ax.grid(True, lw=0.35, color="#dddddd", zorder=0)
    ax.legend(frameon=False, fontsize=6.4)
    fig.tight_layout(pad=0.3)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"c_sweep_valacc.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load_summary()
    plot_curve(d)
    for sh in SHIFTS:
        plot_ge(sh, d)
    plot_valacc(d)
    print("figures ->", OUT, sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
