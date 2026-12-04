#!/usr/bin/env python3
"""Figures for Gated Center-CMMD (8.1.15).

Panels:
  A. GE curves per shift: base CDPA-MMD (5 seeds), pure shift aug (5 seeds),
     gated hard (pilot, 1 seed).
  B. Stable NTGE bars: base / aug / gated.
  C. Gate diagnostics along training: gate_frac and gated_acc per epoch.

Paper style: 3.5 in wide, Y 0-256, linear+log pair, 300 dpi PNG + PDF, serif.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import h5py

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[2]
SCRIPT = REPO / "experiments/cdan-sca-diagnosis/scripts"
sys.path.insert(0, str(SCRIPT))
import importlib.util

spec = importlib.util.spec_from_file_location("ev", SCRIPT / "evaluate_ascad.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATASET = "D:/sca_project/ASCAD_data/ASCAD.h5"
SHIFTS = [("desync50", "desync50"), ("desync100", "desync100")]
P345_CURVES = REPO / "experiments/04_server_overnight/results/p345_curves.json"
P345_5SEED = REPO / "experiments/04_server_overnight/results/p345_5seed.json"
GATED_ROOT = HERE / "results_gated"
FIG = HERE / "figures"
BYTE = 2
CENSOR = 10000

COL = {"base": "#7f7f7f", "aug": "#17becf", "gated": "#d62728"}
LAB = {"base": "CDPA-MMD (5 seeds)", "aug": "CDPA-MMD + shift aug (5 seeds)",
       "gated": "Gated CMMD, pseudo+gate (s42)"}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 8,
    "axes.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.minor.size": 1.6,
    "ytick.minor.size": 1.6,
    "axes.grid": True,
    "grid.linewidth": 0.35,
    "grid.alpha": 0.35,
    "legend.frameon": False,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})
FIG_W = 3.5


def curves_from_predictions(pred_path: Path):
    with h5py.File(DATASET, "r") as h:
        meta = np.array(h["Attack_traces/metadata"])
        pt = np.asarray(meta["plaintext"])
        key = np.asarray(meta["key"])
    probs = np.load(pred_path)
    return ev.ranks(probs, pt, key, BYTE, 100)


def stack_stats(per_seed: dict):
    """per_seed: {seed: [[traces, ge], ...]} -> (traces, mean, std)."""
    xs = None
    ys = []
    for k in sorted(per_seed):
        arr = np.array(per_seed[k], dtype=float)
        xs = arr[:, 0]
        ys.append(arr[:, 1])
    Y = np.vstack(ys)
    return xs, Y.mean(0), Y.std(0)


def ge_panel(shift, tag, log=False):
    # 只画真正有门控 run 的 shift（desync100 的 pilot 被中止，没有预测，不能画空图）
    has_any = any((GATED_ROOT / ("cdpa_gated_hard_%s_s42%s" % (shift, suf)) / "predictions_attack.npy").exists()
                  for suf in ("", "_oracle", "_gsh10t30"))
    if not has_any:
        print("[skip] no gated predictions for %s" % shift)
        return
    data = json.loads(P345_CURVES.read_text())
    fig, ax = plt.subplots(figsize=(FIG_W, 2.55))
    for key in ("base", "aug"):
        src = "cdpa_mmd" if key == "base" else "cdpa_aug"
        xs, m, s = stack_stats(data[src][shift])
        yy = np.where(m <= 0, 0.5, m)
        ax.plot(xs, yy, color=COL[key], lw=1.3, label=LAB[key])
        lo = np.where(m - s <= 0, 0.5, m - s)
        hi = m + s
        ax.fill_between(xs, lo, hi, color=COL[key], alpha=0.13, lw=0)
    extra = [
        ("cdpa_gated_hard_%s_s42" % shift, "#d62728", "-", "Gated CMMD, pseudo+gate (s42)"),
        ("cdpa_gated_hard_%s_s42_oracle" % shift, "#ff7f0e", "--", "Gated CMMD, oracle labels (s42)"),
        ("cdpa_gated_hard_%s_s42_gsh10t30" % shift, "#2ca02c", ":", "Gated CMMD, +-10 gate tau=0.3 (s42)"),
    ]
    for dname, colr, ls, lab in extra:
        d = GATED_ROOT / dname
        if (d / "predictions_attack.npy").exists():
            cur = np.array(curves_from_predictions(d / "predictions_attack.npy"), dtype=float)
            yy = np.where(cur[:, 1] <= 0, 0.5, cur[:, 1])
            ax.plot(cur[:, 0], yy, color=colr, lw=1.2, ls=ls, label=lab)
    ax.set_xlabel("Number of attack traces")
    ax.set_ylabel("Key rank")
    ax.set_xlim(0, CENSOR)
    if log:
        ax.set_ylim(0.5, 256)
        ax.set_yscale("log")
        ax.set_yticks([0.5, 1, 4, 16, 64, 256])
        ax.set_yticklabels(["0", "1", "4", "16", "64", "256"])
    else:
        ax.set_ylim(0, 256)
        ax.set_yticks([0, 64, 128, 192, 256])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=1, fontsize=7)
    ax.set_title(tag, fontsize=8, pad=2)
    for suffix in ("png", "pdf"):
        fig.savefig(FIG / ("gated_ge_%s%s.%s" % (shift, "_log" if log else "", suffix)), dpi=300)
    plt.close(fig)


def ntge_panel():
    s5 = json.loads(P345_5SEED.read_text())
    gated = {}
    sp = GATED_ROOT / "eval/summary.json"
    if sp.exists():
        d = json.loads(sp.read_text(encoding="utf-8"))
        gated = {r["run"]: r for r in d} if isinstance(d, list) else d
    fig, ax = plt.subplots(figsize=(FIG_W, 2.6))
    width = 0.26
    xs = np.arange(len(SHIFTS))
    series = [("base", "cdpa_mmd"), ("aug", "cdpa_aug")]
    for i, (key, src) in enumerate(series):
        vals = [s5[src][s]["ntge_stable"][0] for s, _ in SHIFTS]
        errs = [s5[src][s]["ntge_stable"][1] for s, _ in SHIFTS]
        ax.bar(xs + (i - 1) * width, vals, width, color=COL[key], edgecolor="black",
               linewidth=0.5, label=LAB[key], yerr=errs, capsize=1.8,
               error_kw=dict(lw=0.7, capthick=0.7))
        for x, v in zip(xs + (i - 1) * width, vals):
            ax.text(x, 105, "%d" % round(v), ha="center", va="bottom", fontsize=5.6, color="white", rotation=90)
    gvals, gerr, gdone = [], [], []
    for shift, _ in SHIFTS:
        row = gated.get("cdpa_gated_hard_%s_s42" % shift, {})
        v = row.get("ntge_stable")
        gdone.append(bool(v))
        gvals.append(v if v else CENSOR)
        gerr.append(0.0)
    gbars = ax.bar(xs + width, gvals, width, color=COL["gated"], edgecolor="black", linewidth=0.5,
                   label=LAB["gated"])
    for b, done in zip(gbars, gdone):
        if not done:                       # run 未完成：画空心斜线柱，避免读成 10000
            b.set_facecolor("white")
            b.set_hatch("//")
            b.set_edgecolor(COL["gated"])
            b.set_linewidth(0.6)
    for x, v, done in zip(xs + width, gvals, gdone):
        ax.text(x, 105, "1 seed" if done else "not run", ha="center", va="bottom", fontsize=5.6,
                color="white" if done else "0.30", rotation=90)
    ax.axhline(CENSOR, color="0.35", lw=0.6, ls=":", zorder=0)
    ax.text(1.02, CENSOR * 1.05, "censor 10k", fontsize=6, color="0.35", ha="right")
    ax.set_yscale("log")
    ax.set_ylim(90, 26000)
    ax.set_xticks(xs)
    ax.set_xticklabels([t for _, t in SHIFTS])
    ax.set_ylabel("Stable NTGE (traces)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, fontsize=6.8)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(FIG / ("gated_ntge.%s" % suffix), dpi=300)
    plt.close(fig)


def gate_panel():
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 2.1), sharex=True)
    for shift, tag in SHIFTS:
        dirs = sorted(GATED_ROOT.glob("cdpa_gated_*_%s_s42" % shift))
        if not dirs:
            continue
        h = json.loads((dirs[0] / "history.json").read_text())
        ep = h["epochs"]
        col = "#d62728" if shift == "desync50" else "#6a3d9a"
        axes[0].plot(ep, np.array(h["gate_frac"]) * 100, color=col, lw=1.1, label=tag)
        ga = np.array([np.nan if v is None else v for v in h["gated_acc"]], dtype=float)
        lab = tag if len(ep) >= 60 else tag + " (aborted at %d)" % len(ep)
        axes[1].plot(ep, ga * 100, color=col, lw=1.1, label=lab)
    axes[0].set_ylabel("Gated fraction (%)")
    axes[1].set_ylabel("Gated-sample accuracy (%)")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.axhline(0.39, color="0.45", lw=0.6, ls=":", zorder=0)
    axes[1].text(30, 8.2, "random guess 0.39%", fontsize=5.8, color="0.35")
    axes[0].legend(loc="upper right", fontsize=6)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(FIG / ("gated_diag.%s" % suffix), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    for shift, tag in SHIFTS:
        ge_panel(shift, tag, log=False)
        ge_panel(shift, tag, log=True)
    ntge_panel()
    gate_panel()
    print("figures written to", FIG)
