# -*- coding: utf-8 -*-
"""Figures: S sweep, GE curves, NTGE comparison (S_est = 200 vs controls).

Controls are read from experiments/04_server_overnight/results/p345_{curves,5seed}.json
and the S_est=200 curves from results/eval/*.json (this experiment).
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
SWEEP = ROOT / "experiments/04_server_overnight/results/p345_sweep.csv"
EVAL = HERE / "results/eval"
FIG = HERE / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SHIFTS = ["desync50", "desync100"]
SEEDS = [42, 43, 44]
CENSOR = 10000

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "legend.fontsize": 7.2, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.8, "lines.linewidth": 1.4, "grid.linewidth": 0.4,
})
C_OURS, C_100, C_250, C_CUR = "#d62728", "#17becf", "#7f7f7f", "#9467bd"

curves = json.loads(P345C.read_text(encoding="utf-8"))
summ = json.loads(P345S.read_text(encoding="utf-8"))


def eval_curves():
    out = {}
    for p in sorted(EVAL.glob("*/cdpa_*_augS200.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        out.setdefault(r["shift"], []).append([(pt["traces"], pt["ge"]) for pt in r["ge_curve"]])
    return out


OURS = eval_curves()


def curve_mean(curves_list):
    if not curves_list:
        return None, None, 0
    L = min(len(c) for c in curves_list)
    xs = [curves_list[0][i][0] for i in range(L)]
    arr = np.array([[c[i][1] for i in range(L)] for c in curves_list], dtype=float)
    return xs, arr, len(curves_list)


# ---------- figure 1: stable NTGE vs S ----------
sweep = {}
import csv as _csv
with SWEEP.open(newline="", encoding="utf-8") as f:
    for row in _csv.DictReader(f):
        sweep[(row["arm"], row["shift"])] = (float(row["S"]), int(row["n"]),
                                             float(row["ntge_stable_mean"]))

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
for ax, shift in zip(axes, SHIFTS):
    pts = []
    for (arm, sh), (S, n, v) in sweep.items():
        if sh == shift and arm != "curriculum":
            pts.append((S, v, n, arm))
    pts.sort()
    for S, v, n, arm in pts:
        ax.plot(S, v, "o", ms=4.5, mfc="white" if n == 1 else "#555555", mec="#555555",
                mew=0.9, zorder=3)
    ax.plot([p[0] for p in pts], [p[1] for p in pts], "-", color="#bbbbbb", lw=1.0, zorder=2)
    # S=200 from this experiment
    ours_stable = []
    for p in sorted(EVAL.glob(f"{shift}/cdpa_{shift}_*_augS200.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        st = r["ntge_stable"] if r["ntge_stable"] is not None else CENSOR
        ours_stable.append(st)
    if ours_stable:
        m, sd = float(np.mean(ours_stable)), (float(np.std(ours_stable, ddof=1))
                                              if len(ours_stable) > 1 else 0.0)
        ax.errorbar(200, m, yerr=sd, fmt="o", ms=6.5, color=C_OURS, capsize=2.5, zorder=5,
                    label=f"S_est = 200 (this work, n={len(ours_stable)})")
    cur = summ["curriculum"][shift]["ntge_stable"]
    ax.axhline(cur[0], color=C_CUR, ls=":", lw=1.0, zorder=1,
               label="curriculum 0->250 (n=3)")
    ax.set_xscale("linear")
    ax.set_yscale("log")
    ax.set_xlabel("Augmentation magnitude $S$ (samples)")
    ax.set_title(shift)
    ax.set_xlim(-10, 265)
    ax.grid(alpha=0.3, which="both")
axes[0].set_ylabel("Stable NTGE (tracks, censored at 10k)")
axes[0].legend(frameon=False, loc="upper right", fontsize=6.5)
axes[0].annotate("filled = 5 seeds, open = 1 seed", xy=(0.03, 0.06),
                 xycoords="axes fraction", fontsize=6.2, color="#666666")
axes[0].text(8, 9400, "censor 10k", fontsize=6.2, color="#888888")
fig.tight_layout()
fig.savefig(FIG / "sens_sweep.png", dpi=300)
fig.savefig(FIG / "sens_sweep.pdf")
plt.close(fig)

# ---------- figure 2: GE curves ----------
def add_curve(ax, xs, arr, color, label, ls="-", lw=1.4):
    m = arr.mean(0)
    if arr.shape[0] > 1:
        sd = arr.std(0, ddof=1)
        ax.fill_between(xs, np.clip(m - sd, 0, None), m + sd, color=color, alpha=0.15, linewidth=0)
    ax.plot(xs, m, ls=ls, lw=lw, color=color, label=label)


for shift in SHIFTS:
    for scale, suffix in [("linear", ""), ("log", "_log")]:
        fig, ax = plt.subplots(figsize=(3.5, 2.7))
        # S=100 (5 seeds)
        c100 = [[tuple(p) for p in curves["cdpa_aug"][shift][str(s)]] for s in [42, 43, 44, 45, 46]]
        xs, arr, n = curve_mean(c100)
        if xs:
            yy = arr.copy()
            if scale == "log":
                yy[yy == 0] = 0.5
                ax.set_yscale("log")
                ax.set_ylim(0.5, 256)
                ax.set_yticks([1, 4, 16, 64, 256])
                ax.set_yticklabels(["1", "4", "16", "64", "256"])
            add_curve(ax, xs, yy, C_100, f"S = 100 (n={n})")
        # S=200 (this work)
        ours = OURS.get(shift, [])
        if ours:
            xs2, arr2, n2 = curve_mean(ours)
            yy2 = arr2.copy()
            if scale == "log":
                yy2[yy2 == 0] = 0.5
            add_curve(ax, xs2, yy2, C_OURS, f"S = 200 (n={n2})")
        # S=250 single seed
        c250 = [[tuple(p) for p in curves["sweep_aug250w15"][shift]["42"]]]
        xs3, arr3, _ = curve_mean(c250)
        if xs3:
            yy3 = arr3.copy()
            if scale == "log":
                yy3[yy3 == 0] = 0.5
            add_curve(ax, xs3, yy3, C_250, "S = 250 (n=1)", ls="--", lw=1.1)
        # curriculum (3 seeds)
        cur = []
        for s in SEEDS:
            if str(s) in curves["curriculum"][shift]:
                cur.append([tuple(p) for p in curves["curriculum"][shift][str(s)]])
        if cur:
            xs4, arr4, n4 = curve_mean(cur)
            yy4 = arr4.copy()
            if scale == "log":
                yy4[yy4 == 0] = 0.5
            add_curve(ax, xs4, yy4, C_CUR, f"curriculum (n={n4})", ls=":", lw=1.3)
        if scale == "linear":
            ax.set_ylim(0, 256)
            ax.set_yticks([0, 64, 128, 192, 256])
        ax.set_xlim(0, 10000)
        ax.set_xlabel("Number of attack traces")
        ax.set_ylabel("Key rank")
        ax.set_title(shift)
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, loc="upper right", fontsize=6.4)
        fig.tight_layout()
        fig.savefig(FIG / f"sens_ge_{shift}{suffix}.png", dpi=300)
        fig.savefig(FIG / f"sens_ge_{shift}{suffix}.pdf")
        plt.close(fig)

# ---------- figure 3: NTGE bars (4 configs) ----------
labels = ["S=100", "S=200 (S_est)", "S=250", "curriculum"]
colors = [C_100, C_OURS, C_250, C_CUR]
vals = {shift: [] for shift in SHIFTS}
ns = {shift: [] for shift in SHIFTS}
for shift in SHIFTS:
    for lab in labels:
        if lab == "S=200 (S_est)":
            arr = [json.loads(p.read_text(encoding="utf-8"))["ntge_stable"] for p in
                   sorted(EVAL.glob(f"{shift}/cdpa_{shift}_*_augS200.json"))]
            arr = [v if v is not None else CENSOR for v in arr]
            m = float(np.mean(arr)) if arr else np.nan
            sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            n = len(arr)
        elif lab == "S=100":
            d = summ["cdpa_aug"][shift]
            m, sd, n = d["ntge_stable"][0], d["ntge_stable"][1], d["ntge_stable"][2]
        elif lab == "S=250":
            d = summ["sweep_aug250w15"][shift]
            m, sd, n = d["ntge_stable"][0], 0.0, d["ntge_stable"][2]
        else:
            d = summ["curriculum"][shift]
            m, sd, n = d["ntge_stable"][0], d["ntge_stable"][1], d["ntge_stable"][2]
        vals[shift].append((m, sd, n))

fig, ax = plt.subplots(figsize=(3.5, 2.7))
x = np.arange(len(SHIFTS))
w = 0.2
for i, (lab, c) in enumerate(zip(labels, colors)):
    ms = [vals[s][i][0] for s in SHIFTS]
    sds = [vals[s][i][1] for s in SHIFTS]
    ax.bar(x + (i - 1.5) * w, ms, w, color=c, edgecolor="black", linewidth=0.4,
           yerr=sds, capsize=1.8, error_kw=dict(lw=0.7), label=lab)
    for j, s in enumerate(SHIFTS):
        n = vals[s][i][2]
        ax.text(x[j] + (i - 1.5) * w, ms[j] * 1.06, f"{n}", ha="center", va="bottom", fontsize=5.6)
ax.set_yscale("log")
ax.set_ylim(100, 20000)
ax.set_xticks(x)
ax.set_xticklabels(SHIFTS)
ax.set_ylabel("Stable NTGE (tracks)")
ax.axhline(CENSOR, color="#888888", ls=":", lw=0.8)
ax.text(-0.45, CENSOR * 1.12, "censor 10k", fontsize=6, color="#666666")
ax.grid(alpha=0.3, axis="y", which="both")
ax.legend(frameon=False, ncol=2, fontsize=6.4, loc="upper center")
ax.set_title("in-bar label = number of seeds")
fig.tight_layout()
fig.savefig(FIG / "sens_ntge.png", dpi=300)
fig.savefig(FIG / "sens_ntge.pdf")
plt.close(fig)
print("figures written to", FIG)
