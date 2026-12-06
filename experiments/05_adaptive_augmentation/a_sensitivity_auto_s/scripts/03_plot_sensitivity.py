# -*- coding: utf-8 -*-
"""Paper-style shift-sensitivity curves (source_val of B-E1 checkpoints).

data: results/sensitivity_curve_full.json (3 seeds x {+1,-1} deterministic shifts)
out : figures/sens_curves.{png,pdf}, figures/sens_ce.{png,pdf}
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parents[1]
DATA = HERE / "results" / "sensitivity_curve_full.json"
EST = HERE / "results" / "estimates.json"
FIG = HERE / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.4,
    "grid.linewidth": 0.4,
})

d = json.loads(DATA.read_text(encoding="utf-8"))
est = json.loads(EST.read_text(encoding="utf-8"))
S = [int(x) for x in d["meta"]["s_values"]]
seeds = sorted(d["results"].keys())
dirs = ["1", "-1"]

def series(metric):
    rows = []
    for s in S:
        vals = [d["results"][sd]["dirs"][dd][str(s)][metric] for sd in seeds for dd in dirs]
        rows.append((np.mean(vals), np.std(vals, ddof=1)))
    m = np.array([r[0] for r in rows]); sd_ = np.array([r[1] for r in rows])
    return m, sd_

acc_m, acc_s = series("acc")
ce_m, ce_s = series("ce")
rank_m, rank_s = series("rank")
r1_half = 0.5 * acc_m[0]
s_ce = est["rules"]["R2_ce_peak_x2"]["s_star"]
s_rank = est["rules"]["R2b_rank_sat_x2"]["s_star"]

C_ACC, C_CE, C_RANK = "#1f77b4", "#d62728", "#2ca02c"

fig, axes = plt.subplots(3, 1, figsize=(3.5, 6.4), sharex=True)
panels = [
    (axes[0], acc_m * 100, acc_s * 100, C_ACC, "Top-1 accuracy (\\%)", "Source validation accuracy"),
    (axes[1], ce_m, ce_s, C_CE, "Cross-entropy (nats)", "Source validation cross-entropy"),
    (axes[2], rank_m, rank_s, C_RANK, "Key rank", "Key rank on source validation"),
]
for ax, m, sd_, c, ylab, title in panels:
    ax.plot(S, m, "-o", ms=3, color=c, label="mean over 3 seeds x 2 directions")
    ax.fill_between(S, m - sd_, m + sd_, color=c, alpha=0.18, linewidth=0)
    ax.set_ylabel(ylab)
    ax.set_title(title, loc="left")
    ax.grid(alpha=0.3)

axes[0].axhline(r1_half, color="#d62728", ls="--", lw=0.8, alpha=0.75)
axes[0].text(8, r1_half + 0.03, "R1: 0.5 x peak = 0.293\\% (never reached)", fontsize=6.2, color="#a33")
axes[0].set_ylim(0, max(acc_m * 100 + acc_s * 100) * 1.15)
axes[1].axvline(s_ce, color=C_CE, ls=":", lw=0.9)
axes[1].annotate("$s^*$ = %d (CE peak)\n$S_{est}$ = %d" % (s_ce, 2 * s_ce),
                 xy=(s_ce, ce_m[S.index(s_ce)]), xytext=(s_ce + 10, ce_m[S.index(s_ce)] * 0.55),
                 fontsize=7, color="#8c1b1b")
axes[1].set_ylim(0, max(ce_m + ce_s) * 1.15)
axes[2].axhline(128.5, color="#7f7f7f", ls="--", lw=0.9)
axes[2].text(8, 124.2, "random guess (128.5)", fontsize=6.5, color="#555555")
axes[2].axvline(s_rank, color=C_RANK, ls=":", lw=0.9)
axes[2].annotate("$s$ = %d (rank saturated)\n$S_{est}$ = %d" % (s_rank, 2 * s_rank),
                 xy=(s_rank, rank_m[S.index(s_rank)]), xytext=(s_rank + 12, 116.5),
                 fontsize=7, color="#1a5c1a")
axes[2].set_ylim(110, 132)
axes[2].set_xlabel("Deterministic shift $s$ (samples)")
fig.tight_layout(h_pad=1.0)
fig.savefig(FIG / "sens_curves.png", dpi=300)
fig.savefig(FIG / "sens_curves.pdf")
plt.close(fig)

fig, ax = plt.subplots(figsize=(3.5, 2.6))
ax.plot(S, ce_m, "-o", ms=3.5, color=C_CE, label="mean over 3 seeds x 2 directions")
ax.fill_between(S, ce_m - ce_s, ce_m + ce_s, color=C_CE, alpha=0.18, linewidth=0)
ax.axvline(s_ce, color="#555555", ls=":", lw=0.9)
ax.annotate("$s^*$ = %d\n$S_{est}$ = 2$s^*$ = %d" % (s_ce, 2 * s_ce),
            xy=(s_ce, ce_m[S.index(s_ce)]), xytext=(s_ce + 8, ce_m.max() * 0.45), fontsize=7.5)
ax.set_xlabel("Deterministic shift $s$ (samples)")
ax.set_ylabel("Source validation\ncross-entropy (nats)")
ax.set_xlim(0, 255)
ax.set_ylim(0, ce_m.max() * 1.12)
ax.grid(alpha=0.3)
ax.legend(frameon=False, loc="upper left", fontsize=7)
fig.tight_layout(pad=0.3)
fig.savefig(FIG / "sens_ce.png", dpi=300)
fig.savefig(FIG / "sens_ce.pdf")
plt.close(fig)
print("figures ->", FIG)
print("s_ce", s_ce, "s_rank", s_rank, "r1_half", round(r1_half * 100, 3))
