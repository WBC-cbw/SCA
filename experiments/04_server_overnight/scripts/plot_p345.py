#!/usr/bin/env python3
"""P345 figures: paper-style GE curves + NTGE bars for the 5-seed / S-sweep / UDA+aug results.

Reads results/p345_curves.json + results/p345_5seed.json (built by combine_p345.py) and
writes figures/p345_*.png|pdf (3.5 in single column, serif, 300 dpi, Y 0-256 + log twin).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
RES = HERE / "results"
FIG = HERE / "figures"
CENSOR = 10000
SHIFTS = ("desync50", "desync100")
LABEL = {"source_only": "Source Only", "dann": "DANN", "dann_aug": "DANN + shift aug",
         "cdan": "CDAN", "cdan_aug": "CDAN + shift aug",
         "cdpa_mmd": "CDPA-MMD", "cdpa_aug": "CDPA-MMD + shift aug",
         "p_cmmd": "P-CMMD", "curriculum": "aug curriculum"}
COLOR = {"source_only": "#2878b5", "dann": "#f28522", "dann_aug": "#f28522",
         "cdan": "#2e8b57", "cdan_aug": "#2e8b57",
         "cdpa_mmd": "#c8242a", "cdpa_aug": "#1f9e89",
         "p_cmmd": "#6a3d9a", "curriculum": "#d95f02"}
STYLE = {"source_only": "--", "dann": "-", "dann_aug": ":", "cdan": "-", "cdan_aug": ":",
         "cdpa_mmd": "-", "cdpa_aug": "-", "p_cmmd": "-", "curriculum": "-"}
MAIN = ["source_only", "dann", "cdpa_mmd", "cdpa_aug"]


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif"],
        "font.size": 8.5, "axes.linewidth": 0.9,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
        "savefig.dpi": 300, "savefig.bbox": "tight",
    })
    return plt


def _band(plt, ax, seeds_curves, color, label, linestyle="-"):
    ts = np.arange(100, CENSOR + 1, 100)
    arr = []
    for c in seeds_curves:
        d = {int(t): int(r) for t, r in c}
        arr.append([0.5 if d.get(int(t), 256) == 0 else d.get(int(t), 256) for t in ts])
    arr = np.array(arr, dtype=float)
    mu = arr.mean(0)
    sd = arr.std(0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(arr[0])
    ax.plot(ts, mu, color=color, lw=1.5, ls=linestyle, label=label)
    if arr.shape[0] > 1:
        ax.fill_between(ts, np.clip(mu - sd, 0.45, None), mu + sd, color=color, alpha=0.15, lw=0)


def ge_fig(plt, curves, sh, log, arms, out):
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    for m in arms:
        cc = curves.get(m, {}).get(sh, {})
        if cc:
            _band(plt, ax, list(cc.values()), COLOR[m], LABEL[m], STYLE[m])
    ax.set_xlim(0, CENSOR)
    ax.set_xlabel("Number of attack traces")
    ax.set_ylabel("Key rank")
    if log:
        ax.set_yscale("log")
        ax.set_ylim(0.45, 320)
        ax.set_yticks([0.5, 1, 4, 16, 64, 256])
        ax.set_yticklabels(["0", "1", "4", "16", "64", "256"])
    else:
        ax.set_ylim(0, 256)
        ax.set_yticks([0, 64, 128, 192, 256])
    ax.set_title(sh, fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False,
              fontsize=7.2, handlelength=2.0, columnspacing=1.1)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{out}{'_log' if log else ''}.{ext}")
    plt.close(fig)


def ntge_bars(plt, agg, arms, out, title=None):
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    width = 0.8 / len(arms)
    xs = np.arange(len(SHIFTS))
    for i, m in enumerate(arms):
        vals, errs, rates, ns = [], [], [], []
        for sh in SHIFTS:
            r = agg.get(m, {}).get(sh)
            vals.append(r["ntge_first"][0] if r else 0)
            errs.append(r["ntge_first"][1] if r else 0)
            rates.append(r["stable_rate"] if r else 0)
            ns.append(r["n"] if r else 0)
        pos = xs + (i - (len(arms) - 1) / 2) * width
        ax.bar(pos, vals, width * 0.92, color=COLOR[m], label=LABEL[m], edgecolor="none")
        ax.errorbar(pos, vals, yerr=errs, fmt="none", ecolor="#333333", elinewidth=0.7, capsize=1.6)
        for x, v, rt, n in zip(pos, vals, rates, ns):
            inside = v > 700
            ax.text(x, max(v * 0.55, 130) if inside else max(v * 1.15, 130),
                    f"{int(round(rt * n))}/{n}", ha="center", va="center",
                    fontsize=5.4, rotation=90,
                    color="#ffffff" if inside else "#333333")
    ax.set_yscale("log")
    ax.set_ylim(100, 20000)
    ax.axhline(CENSOR, color="#888888", ls=":", lw=0.8)
    ax.text(0.02, CENSOR * 1.06, "censor 10k", fontsize=6, color="#666666")
    ax.set_xticks(xs)
    ax.set_xticklabels(SHIFTS)
    ax.set_ylabel("NTGE (traces)")
    ax.set_yticks([100, 1000, 10000])
    if title:
        ax.set_title(title, fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=7.2)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{out}.{ext}")
    plt.close(fig)


def sweep_fig(plt, agg, out):
    arms = [("cdpa_mmd", 0), ("sweep_aug50w15", 50), ("cdpa_aug", 100), ("sweep_aug150w15", 150),
            ("sweep_aug250w15", 250), ("curriculum", 250)]
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    for sh, col, mk in zip(SHIFTS, ("#c8242a", "#2878b5"), ("o", "s")):
        pts = []
        for arm, S in arms:
            r = agg.get(arm, {}).get(sh)
            if not r:
                continue
            pts.append((S, r["ntge_first"][0], r["ntge_first"][1], r["stable_rate"], arm))
        if not pts:
            continue
        pts.sort(key=lambda t: t[0])
        xs = [max(p[0], 30) for p in pts]
        ys = [p[1] for p in pts]
        es = [p[2] for p in pts]
        ax.errorbar(xs, ys, yerr=es, marker=mk, ms=4, lw=1.4, capsize=2, color=col, label=sh)
        for p in pts:
            if p[4] == "curriculum":
                ax.plot([max(p[0], 30)], [p[1]], marker="*", ms=8, color=col, zorder=5)
    ax.set_xscale("log")
    ax.set_xlim(25, 400)
    ax.set_ylim(300, 22000)
    ax.axhline(CENSOR, color="#888888", ls=":", lw=0.8)
    ax.axhline(5700, color="#1f9e89", ls="--", lw=0.9)
    ax.text(330, 5900, "CDPA-MMD\n(45k adapt) 5700", fontsize=5.6, color="#1f9e89",
            ha="right", va="bottom")
    ax.set_xlabel("Shift augmentation budget S (px)")
    ax.set_ylabel("NTGE (traces)")
    ax.set_xticks([30, 50, 100, 150, 250])
    ax.set_xticklabels(["0", "50", "100", "150", "250"])
    ax.legend(loc="upper right", frameon=False, fontsize=7.2)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{out}.{ext}")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curves", default=str(RES / "p345_curves.json"))
    ap.add_argument("--agg", default=str(RES / "p345_5seed.json"))
    args = ap.parse_args()
    curves = json.loads(Path(args.curves).read_text(encoding="utf-8"))
    agg = json.loads(Path(args.agg).read_text(encoding="utf-8"))
    FIG.mkdir(parents=True, exist_ok=True)
    plt = _style()

    for sh in SHIFTS:
        ge_fig(plt, curves, sh, False, MAIN, f"p345_ge_{sh}")
        ge_fig(plt, curves, sh, True, MAIN, f"p345_ge_{sh}")
    ntge_bars(plt, agg, MAIN, "p345_ntge")

    uda_arms = [a for a in ("dann", "dann_aug", "cdan", "cdan_aug") if a in agg]
    if uda_arms:
        ntge_bars(plt, agg, uda_arms, "p345_uda_aug", title="UDA + shift augmentation")

    if any(a.startswith("sweep_") or a == "curriculum" for a in agg):
        sweep_fig(plt, agg, "p345_sweep")
    print("[figs] written to", FIG)


if __name__ == "__main__":
    os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mplconfig"))
    main()
