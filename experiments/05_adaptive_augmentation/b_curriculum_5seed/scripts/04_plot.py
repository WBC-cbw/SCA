# -*- coding: utf-8 -*-
"""Figures: 5-seed curriculum vs fixed S=100 vs base (same protocol).

Curriculum curves: results/eval/<shift>/*.json (this experiment, 10 runs).
Controls: experiments/04_server_overnight/results/p345_{curves,5seed}.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
P345C = ROOT / "experiments/04_server_overnight/results/p345_curves.json"
P345S = ROOT / "experiments/04_server_overnight/results/p345_5seed.json"
EVAL = HERE / "results/eval"
FIG = HERE / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SHIFTS = ["desync50", "desync100"]
SEEDS = [42, 43, 44, 45, 46]
CENSOR = 10000

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "legend.fontsize": 7.0, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.8, "lines.linewidth": 1.4, "grid.linewidth": 0.4,
})
C_CUR, C_100, C_BASE = "#9467bd", "#17becf", "#7f7f7f"

curves = json.loads(P345C.read_text(encoding="utf-8"))
summ = json.loads(P345S.read_text(encoding="utf-8"))


def load_curriculum():
    out = {}
    for p in sorted(EVAL.glob("*/cdpa_*_aug250cur.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        out.setdefault(r["shift"], []).append([(pt["traces"], pt["ge"]) for pt in r["ge_curve"]])
    return out


CUR = load_curriculum()


def curve_stats(curves_list):
    L = min(len(c) for c in curves_list)
    xs = [curves_list[0][i][0] for i in range(L)]
    arr = np.array([[c[i][1] for i in range(L)] for c in curves_list], dtype=float)
    return xs, arr


def add_curve(ax, xs, arr, color, label, ls="-", lw=1.4):
    m = arr.mean(0)
    if arr.shape[0] > 1:
        sd = arr.std(0, ddof=1)
        ax.fill_between(xs, np.clip(m - sd, 0, None), m + sd, color=color, alpha=0.15, linewidth=0)
    ax.plot(xs, m, ls=ls, lw=lw, color=color, label=label)


# ---------- GE curves ----------
for shift in SHIFTS:
    for scale, suffix in [("linear", ""), ("log", "_log")]:
        fig, ax = plt.subplots(figsize=(3.5, 2.7))
        c100 = [[tuple(p) for p in curves["cdpa_aug"][shift][str(s)]] for s in SEEDS]
        xs, arr = curve_stats(c100)
        yy = arr.copy()
        if scale == "log":
            yy[yy == 0] = 0.5
        add_curve(ax, xs, yy, C_100, f"Fixed S=100 (n={arr.shape[0]})", ls="--", lw=1.2)
        base = [[tuple(p) for p in curves["cdpa_mmd"][shift][str(s)]] for s in SEEDS]
        xs0, arr0 = curve_stats(base)
        yy0 = arr0.copy()
        if scale == "log":
            yy0[yy0 == 0] = 0.5
        add_curve(ax, xs0, yy0, C_BASE, f"Base CDPA-MMD (n={arr0.shape[0]})", ls=":", lw=1.2)
        cur = CUR.get(shift, [])
        if cur:
            xsc, arrc = curve_stats(cur)
            yyc = arrc.copy()
            if scale == "log":
                yyc[yyc == 0] = 0.5
            add_curve(ax, xsc, yyc, C_CUR, f"Curriculum 0->250 (n={arrc.shape[0]})")
        if scale == "log":
            ax.set_yscale("log")
            ax.set_ylim(0.5, 256)
            ax.set_yticks([1, 4, 16, 64, 256])
            ax.set_yticklabels(["1", "4", "16", "64", "256"])
        else:
            ax.set_ylim(0, 256)
            ax.set_yticks([0, 64, 128, 192, 256])
        ax.set_xlim(0, 10000)
        ax.set_xlabel("Number of attack traces")
        ax.set_ylabel("Key rank")
        ax.set_title(shift)
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, loc="upper right", fontsize=6.4)
        fig.tight_layout()
        fig.savefig(FIG / f"b5c_ge_{shift}{suffix}.png", dpi=300)
        fig.savefig(FIG / f"b5c_ge_{shift}{suffix}.pdf")
        plt.close(fig)

# ---------- stable NTGE bars ----------
def stable_list(key):
    out = {}
    for shift in SHIFTS:
        vals = []
        for s in SEEDS:
            v = summ[key][shift]["per_seed_stable"][str(s)]
            vals.append(v)
        out[shift] = vals
    return out


arms = [("Base", stable_list("cdpa_mmd"), C_BASE),
        ("Fixed S=100", stable_list("cdpa_aug"), C_100)]
cur_vals = {}
for shift in SHIFTS:
    vals = []
    for p in sorted(EVAL.glob(f"{shift}/cdpa_{shift}_s*_aug250cur.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        vals.append(r["ntge_stable"] if r["ntge_stable"] is not None else CENSOR)
    cur_vals[shift] = sorted(vals)
arms.append(("Curriculum 0->250", cur_vals, C_CUR))

fig, ax = plt.subplots(figsize=(3.9, 3.0))
w = 0.26
for i, shift in enumerate(SHIFTS):
    for j, (lab, vals, col) in enumerate(arms):
        v = [x if x is not None else CENSOR for x in vals[shift]]
        m = float(np.mean(v)); sd = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        x = i + (j - 1) * w
        ax.bar(x, m, width=w * 0.92, color=col, edgecolor="black", linewidth=0.5,
               yerr=sd, capsize=2.0, error_kw=dict(lw=0.7))
        n_ok = sum(1 for y in v if y < CENSOR)
        ax.text(x, m * 0.34, f"{n_ok}/5", ha="center", va="center", fontsize=6.0,
                rotation=90, color="white" if col == C_BASE else "black")
ax.set_yscale("log")
ax.set_ylim(140, 30000)
ax.set_xticks(range(len(SHIFTS)))
ax.set_xticklabels(SHIFTS)
ax.set_ylabel("Stable NTGE (tracks)")
ax.axhline(CENSOR, color="#888888", ls=":", lw=0.8)
ax.text(0.015, 0.97, "censor 10k", transform=ax.transAxes, fontsize=5.8,
        color="#777777", va="top")
ax.set_xlabel("in-bar label = seeds with stable GE=0", fontsize=6.6)
ax.grid(alpha=0.3, axis="y", which="both")
handles = [plt.Rectangle((0, 0), 1, 1, fc=c, ec="black", lw=0.5) for _, _, c in arms]
ax.legend(handles, [a[0] for a in arms], frameon=False, fontsize=6.4, ncol=2,
          loc="upper center", bbox_to_anchor=(0.5, -0.20))
fig.tight_layout()
fig.savefig(FIG / "b5c_ntge.png", dpi=300)
fig.savefig(FIG / "b5c_ntge.pdf")
plt.close(fig)

# ---------- paired plot: curriculum vs fixed S=100, one column per seed ----------
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
for ax, shift in zip(axes, SHIFTS):
    a = [summ["cdpa_aug"][shift]["per_seed_stable"][str(s)] for s in SEEDS]
    cur = []
    for s in SEEDS:
        fp = EVAL / shift / f"cdpa_{shift}_s{s}_aug250cur.json"
        r = json.loads(fp.read_text(encoding="utf-8")) if fp.exists() else None
        cur.append(r["ntge_stable"] if r and r["ntge_stable"] is not None else CENSOR)
    for i, s in enumerate(SEEDS):
        ax.plot([i, i], [a[i], cur[i]], "-", color="#cccccc", lw=1.1, zorder=1)
    ax.scatter(range(len(SEEDS)), a, s=30, color=C_100, edgecolor="black", linewidth=0.45,
               zorder=3, label="Fixed S=100")
    ax.scatter(range(len(SEEDS)), cur, s=30, color=C_CUR, edgecolor="black", linewidth=0.45,
               zorder=3, label="Curriculum 0->250")
    for i, s in enumerate(SEEDS):
        ax.annotate(f"{a[i]}", xy=(i - 0.16, a[i]), fontsize=5.6, ha="right", va="center", color="#444444")
        ax.annotate(f"{cur[i]}", xy=(i + 0.16, cur[i]), fontsize=5.6, ha="left", va="center", color="#444444")
    ax.set_xticks(range(len(SEEDS)))
    ax.set_xticklabels([f"s{s}" for s in SEEDS])
    ax.set_xlim(-0.6, len(SEEDS) - 0.4)
    ax.set_yscale("log")
    ax.set_ylim(150, 13000)
    ax.set_title(shift)
    ax.axhline(CENSOR, color="#999999", ls=":", lw=0.8)
    ax.grid(alpha=0.3, axis="y", which="both")
    ax.set_xlabel("Seed")
axes[0].set_ylabel("Stable NTGE (tracks, censored at 10k)")
axes[0].legend(frameon=False, loc="upper left", fontsize=6.4)
fig.tight_layout()
fig.savefig(FIG / "b5c_paired.png", dpi=300)
fig.savefig(FIG / "b5c_paired.pdf")
plt.close(fig)

print("figures done ->", FIG)
