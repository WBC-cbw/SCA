#!/usr/bin/env python3
"""Center-CMMD 图：GE 曲线（同 seed s42 对照）+ NTGE 柱状。

对照口径严格按 seed：base CDPA-MMD s42、P-CMMD oracle s42、Center-CMMD oracle s42。
样式沿用 plot_a_e3.py / plot_ge_paper.py：serif、9pt、3.5in 单栏、300dpi PNG+PDF、
Y 轴 0-256、对数版 rank=0 映射 0.5。
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parents[1]
EVAL = HERE / "results/eval"
CEVAL = HERE / "results_center/eval"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
ORACLE = HERE.parents[1] / "04_server_overnight/results_oracle/summary_overnight.json"

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9,
    "axes.labelsize": 9, "legend.fontsize": 7.5, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.linewidth": 0.8, "lines.linewidth": 1.4,
    "grid.linewidth": 0.4,
})

COL = {"base": "#1f77b4", "pcmmd": "#2ca02c", "center": "#d62728"}
LAB = {"base": "CDPA-MMD (s42)", "pcmmd": "P-CMMD + oracle (s42)",
       "center": "Center-CMMD + oracle (s42)"}
LAB_SHORT = {"base": "CDPA-MMD", "pcmmd": "P-CMMD + oracle",
             "center": "Center-CMMD + oracle"}
SHIFTS = ["desync50", "desync100"]


def load_curve(path):
    r = json.loads(Path(path).read_text(encoding="utf-8"))
    xs = [0] + [p["traces"] for p in r["ge_curve"]]
    ys = [255] + [p["ge"] for p in r["ge_curve"]]
    return np.array(xs), np.array(ys, dtype=float), r


def oracle_points(shift, seed=42):
    s = json.loads(ORACLE.read_text(encoding="utf-8"))
    for r in s["runs"]:
        if r["shift"] == shift and r["seed"] == seed:
            xs = [0, 100, 500, 1000, 2000, 5000, 10000]
            ys = [255, r["ge@100"], r["ge@500"], r["ge@1000"],
                  r["ge@2000"], r["ge@5000"], r["ge@10000"]]
            return np.array(xs), np.array(ys, dtype=float)
    raise KeyError((shift, seed))


def ge_plot(shift):
    # P-CMMD oracle 只有 6 个稀疏采样点（summary_overnight.json），连成曲线会
    # 造成"它比 base 好"的视觉误导；这里只画两条完整曲线，并用竖直虚线标出
    # 各自的 stable NTGE，P-CMMD oracle 只进柱状图。
    for scale, suffix in [("linear", ""), ("log", "_log")]:
        fig, ax = plt.subplots(figsize=(3.5, 2.9))
        xs, ys, rbase = load_curve(EVAL / shift / f"cdpa_{shift}_s42.json")
        cxs, cys, rcenter = load_curve(CEVAL / shift / f"cdpa_center_{shift}_s42.json")
        f = (lambda v: np.where(v > 0, v, 0.5)) if scale == "log" else (lambda v: v)
        ax.step(xs, f(ys), where="post", color=COL["base"], label=LAB["base"])
        ax.step(cxs, f(cys), where="post", color=COL["center"], label=LAB["center"])
        for r, key in [(rbase, "base"), (rcenter, "center")]:
            if r.get("ntge_stable"):
                ax.axvline(r["ntge_stable"], color=COL[key], ls=":", lw=0.9, alpha=0.8)
        if scale == "log":
            ax.set_yscale("log"); ax.set_ylim(0.5, 256)
            ax.set_yticks([0.5, 1, 4, 16, 64, 256])
            ax.set_yticklabels(["0", "1", "4", "16", "64", "256"])
        else:
            ax.set_ylim(0, 256); ax.set_yticks([0, 64, 128, 192, 256])
        ax.set_xlim(0, 10000); ax.grid(alpha=0.25, lw=0.4)
        ax.set_xlabel("Number of attack traces")
        ax.set_ylabel("Key rank")
        ax.set_title(shift)
        ax.legend(loc="upper right", frameon=False, fontsize=6.8)
        fig.tight_layout()
        for ext in ["png", "pdf"]:
            fig.savefig(FIG / f"center_cmmd_ge_{shift}{suffix}.{ext}", dpi=300)
        plt.close(fig)


def ntge_bar():
    rows = [
        ("desync50", "base", 8000, 3, "8000 (s42)"),
        ("desync50", "pcmmd", 7400, 1, "7400 (s42)"),
        ("desync50", "center", 5000, 1, "5000 (s42)"),
        ("desync100", "base", 7700, 1, "7700 (s42)"),
        ("desync100", "pcmmd", 3900, 1, "3900 (s42)"),
        ("desync100", "center", 7200, 1, "7200 (s42)"),
    ]
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    w = 0.26
    for i, (shift, key, val, _, _) in enumerate(rows):
        x = (i // 3) + (i % 3 - 1) * w
        ax.bar(x, val, width=w, color=COL[key],
               label=LAB_SHORT[key] if i < 3 else None)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["desync50", "desync100"])
    ax.set_yscale("log"); ax.set_ylim(2000, 12000)
    ax.set_ylabel("stable NTGE (tracks)")
    ax.grid(alpha=0.25, lw=0.4, axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2,
              frameon=False, fontsize=6.0, handlelength=3.0,
              columnspacing=1.0, labelspacing=0.3)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(FIG / f"center_cmmd_ntge.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    for shift in SHIFTS:
        ge_plot(shift)
    ntge_bar()
    print("figures ->", FIG)
