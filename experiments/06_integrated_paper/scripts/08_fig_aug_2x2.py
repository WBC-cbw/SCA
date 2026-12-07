#!/usr/bin/env python3
"""fig_aug_before_after: 2x2 (shift augmentation x MMD) stable NTGE."""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parents[1]
RES = HERE / "results"
FIG = HERE / "figures"
CENSOR = 10000

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.8,
                     "xtick.major.width": 0.8, "ytick.major.width": 0.8})

def main():
    S = json.loads((RES / "aug_2x2_summary.json").read_text(encoding="utf-8"))
    cells = [("neither", "SO"), ("mmd_only", "MMD"), ("aug_only", "Aug"), ("aug_mmd", "A+M")]
    colors = ["0.55", "#7f9fc4", "#7fb98b", "#2a9d8f"]
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.5), sharey=True)
    meta = {"title": "2x2: shift augmentation x MMD", "type": "ablation",
            "source": "06/results/aug_2x2_summary.json", "y": "stable NTGE (tracks; censor 10k)"}
    for ax, sh in ((axes[0], "desync50"), (axes[1], "desync100")):
        vals, errs, labels, ns = [], [], [], []
        for key, lab in cells:
            c = S[sh].get(key)
            if not c: continue
            vals.append(c["stable_mean"]); errs.append(c["stable_sd"]); labels.append(lab)
            ns.append(f"{c['stable_reached']}/{c['n']}")
        x = np.arange(len(vals))
        ax.bar(x, vals, yerr=errs, color=colors[:len(vals)], width=0.68,
               error_kw=dict(lw=0.9, capsize=2.5, ecolor="0.25"))
        for xi, v, n in zip(x, vals, ns):
            ax.text(xi, v * 0.86, n, ha="center", va="top", fontsize=6.5,
                    color="white", fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7)
        ax.set_title(sh, fontsize=9)
        ax.set_yscale("log"); ax.set_ylim(100, 12000)
        ax.axhline(CENSOR, color="0.6", ls=":", lw=0.8)
        ax.grid(True, axis="y", which="major", color="0.9", lw=0.6)
        meta[sh] = {k: S[sh][k] for k, _ in cells if k in S[sh]}
    axes[0].set_ylabel("Stable NTGE (tracks, censored at 10k)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig_aug_before_after.{ext}", dpi=300, bbox_inches="tight")
    fm = RES / "figures_meta.json"
    old = json.loads(fm.read_text(encoding="utf-8")) if fm.exists() else {}
    old["fig_aug_before_after"] = meta
    fm.write_text(json.dumps(old, indent=1, ensure_ascii=False), encoding="utf-8")
    print("saved fig_aug_before_after")

if __name__ == "__main__":
    main()
