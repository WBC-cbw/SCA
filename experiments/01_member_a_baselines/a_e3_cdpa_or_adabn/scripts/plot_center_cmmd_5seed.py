#!/usr/bin/env python3
"""Center-CMMD 5-seed 图：GE 曲线（均值 +- sd）、NTGE 柱、配对 slope。

口径：desync50/desync100 各 5 个 seed（42/43/44/45/46）。
base = CDPA-MMD（无标签，真实无监督）；center = Center-CMMD + oracle 类标签
（oracle 上界，不可部署，仅用于判定"去公共分量后的类条件对齐"是否有用）。
样式沿用 plot_ge_paper.py：serif、9pt、3.5in 单栏、300dpi PNG+PDF、Y 0-256、
对数版 rank=0 映射 0.5、截尾 10000。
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
SEEDS = [42, 43, 44, 45, 46]
SHIFTS = ["desync50", "desync100"]
CENSOR = 10000.0

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9,
    "axes.labelsize": 9, "legend.fontsize": 7.0, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.linewidth": 0.8, "lines.linewidth": 1.5,
    "grid.linewidth": 0.4,
})
COL = {"base": "#1f77b4", "center": "#d62728"}
LAB = {"base": "CDPA-MMD (n=5)", "center": "Center-CMMD + oracle (n=5)"}


def load_curve(p):
    r = json.loads(Path(p).read_text(encoding="utf-8"))
    xs = np.array([0] + [q["traces"] for q in r["ge_curve"]], dtype=float)
    ys = np.array([256.0] + [float(q["ge"]) for q in r["ge_curve"]])
    return xs, ys, r


def path_of(kind, shift, s):
    name = "cdpa_center" if kind == "center" else "cdpa"
    return (CEVAL if kind == "center" else EVAL) / shift / f"{name}_{shift}_s{s}.json"


def seed_curves(kind, shift):
    xs, mat, st = None, [], []
    for s in SEEDS:
        x, y, r = load_curve(path_of(kind, shift, s))
        if xs is None:
            xs = x
        else:
            assert len(x) == len(xs), (kind, shift, s)
        mat.append(y)
        sv = r.get("ntge_stable")
        st.append(CENSOR if sv is None else float(sv))
    return xs, np.vstack(mat), np.array(st)


def ge_plot(shift):
    xs_b, mb, _ = seed_curves("base", shift)
    xs_c, mc, _ = seed_curves("center", shift)
    for scale, suffix in [("linear", ""), ("log", "_log")]:
        fig, ax = plt.subplots(figsize=(3.5, 2.9))
        f = (lambda v: np.where(v > 0, v, 0.5)) if scale == "log" else (lambda v: v)
        for xs, mat, key in [(xs_b, mb, "base"), (xs_c, mc, "center")]:
            mu = mat.mean(0)
            sd = mat.std(0, ddof=1)
            ax.step(xs, f(mu), where="post", color=COL[key], label=LAB[key], zorder=3)
            ax.fill_between(xs, f(np.clip(mu - sd, 0, None)), f(mu + sd),
                            step="post", color=COL[key], alpha=0.16, lw=0, zorder=2)
        if scale == "log":
            ax.set_yscale("log")
            ax.set_ylim(0.5, 256)
            ax.set_yticks([0.5, 1, 4, 16, 64, 256])
            ax.set_yticklabels(["0", "1", "4", "16", "64", "256"])
        else:
            ax.set_ylim(0, 256)
            ax.set_yticks([0, 64, 128, 192, 256])
        ax.set_xlim(0, 10000)
        ax.set_xticks([0, 2000, 4000, 6000, 8000, 10000])
        ax.set_xlabel("Number of attack traces")
        ax.set_ylabel("Key rank")
        ax.set_title(shift, pad=4)
        ax.grid(True, alpha=0.25, lw=0.4)
        ax.legend(loc="upper right", frameon=True, framealpha=0.92)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(FIG / f"center_cmmd5s_ge_{shift}{suffix}.{ext}", dpi=300)
        plt.close(fig)
        print("wrote", FIG / f"center_cmmd5s_ge_{shift}{suffix}.png")


def ntge_plot():
    s5 = json.loads((HERE / "results_center/summary_center_5seed.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    width, off = 0.34, 0.19
    xt = np.arange(len(SHIFTS))
    for key, dx in [("base", -off), ("center", +off)]:
        mu = [s5["summary"][sh]["cdpa_mmd_base" if key == "base" else "center_cmmd_oracle"]["ntge_stable_mean"] for sh in SHIFTS]
        sd = [s5["summary"][sh]["cdpa_mmd_base" if key == "base" else "center_cmmd_oracle"]["ntge_stable_sd"] for sh in SHIFTS]
        rate = [s5["summary"][sh]["cdpa_mmd_base" if key == "base" else "center_cmmd_oracle"]["stable_rate"] for sh in SHIFTS]
        ax.bar(xt + dx, mu, width, color=COL[key], edgecolor="black", linewidth=0.5,
               yerr=sd, capsize=2.5, error_kw={"elinewidth": 0.8, "ecolor": "black"}, label=LAB[key])
        for i, (m, r) in enumerate(zip(mu, rate)):
            ax.text(xt[i] + dx, 118, r, ha="center", va="bottom", fontsize=6.5,
                    color="white" if key == "base" else "white", rotation=90)
    ax.axhline(CENSOR, color="gray", ls=":", lw=0.8)
    ax.text(0.02, 0.97, "censor 10k", transform=ax.transAxes, ha="left", va="top",
            fontsize=6.5, color="gray")
    ax.set_yscale("log")
    ax.set_ylim(100, CENSOR * 2)
    ax.set_xticks(xt)
    ax.set_xticklabels(SHIFTS)
    ax.set_ylabel("stable NTGE (tracks)")
    ax.grid(True, axis="y", alpha=0.25, lw=0.4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=6.8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"center_cmmd5s_ntge.{ext}", dpi=300)
    plt.close(fig)
    print("wrote", FIG / "center_cmmd5s_ntge.png")


def slope_plot():
    """每 seed 一条线：base stable -> center stable；未达 GE=0 的 seed 画空心并标注。"""
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.6), sharey=True)
    for ax, shift in zip(axes, SHIFTS):
        _, mb, stb_b = seed_curves("base", shift)
        _, mc, stb_c = seed_curves("center", shift)
        for i, s in enumerate(SEEDS):
            y0, y1 = stb_b[i], stb_c[i]
            cens0 = y0 >= CENSOR
            cens1 = y1 >= CENSOR
            ax.plot([0, 1], [y0, y1], color="#888888", lw=0.7, alpha=0.7, zorder=1)
            ax.scatter([0], [y0], s=14, color=COL["base"], edgecolor="none" if not cens0 else "black",
                       facecolor=COL["base"] if not cens0 else "white", zorder=3, linewidth=0.6)
            ax.scatter([1], [y1], s=14, color=COL["center"], edgecolor="none" if not cens1 else "black",
                       facecolor=COL["center"] if not cens1 else "white", zorder=3, linewidth=0.6)
            used = ax._lab_ys if hasattr(ax, "_lab_ys") else set()
            ax._lab_ys = used
            yy = y1
            while round(yy / y1, 4) in used:
                yy = yy * 1.06
            used.add(round(yy / y1, 4))
            ax.annotate(str(s), (1.03, yy), fontsize=5.5, va="center", color="#444444")
        ax.set_xlim(-0.25, 1.25)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["CDPA\nMMD", "Center\n+oracle"])
        ax.set_title(shift, fontsize=8)
        ax.set_yscale("log")
        ax.set_ylim(700, CENSOR * 1.6)
        ax.axhline(CENSOR, color="gray", ls=":", lw=0.7)
        ax.grid(True, axis="y", alpha=0.22, lw=0.4)
    axes[0].set_ylabel("stable NTGE (tracks)")
    axes[0].text(0.02, 0.02, "hollow = no stable GE=0", transform=axes[0].transAxes,
                 fontsize=5.5, color="#555555")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"center_cmmd5s_paired.{ext}", dpi=300)
    plt.close(fig)
    print("wrote", FIG / "center_cmmd5s_paired.png")


if __name__ == "__main__":
    for sh in SHIFTS:
        ge_plot(sh)
    ntge_plot()
    slope_plot()
