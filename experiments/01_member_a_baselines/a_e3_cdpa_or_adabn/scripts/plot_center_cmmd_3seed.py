
#!/usr/bin/env python3
"""Center-CMMD 3-seed 图：GE 曲线（均值 +- sd）与 NTGE 柱状。

口径：同一 shift 下 base CDPA-MMD 与 Center-CMMD 各 3 个 seed（42/43/44），
ATTENTION 两者都是 oracle 类标签的 P-CMMD 变体与无标签 base 的对照——
base 是真实无监督结果，center 是 oracle 上界，这点必须在图注/README 里写清。
样式沿用 plot_ge_paper.py：serif、9pt、3.5in 单栏、300dpi PNG+PDF、Y 0-256、
对数版 rank=0 映射 0.5。
"""
import csv, json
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
SEEDS = [42, 43, 44]

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9,
    "axes.labelsize": 9, "legend.fontsize": 7.0, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.linewidth": 0.8, "lines.linewidth": 1.5,
    "grid.linewidth": 0.4,
})
COL = {"base": "#1f77b4", "pcmmd": "#2ca02c", "center": "#d62728"}
LAB = {"base": "CDPA-MMD (n=3)", "pcmmd": "P-CMMD + oracle (n=3)",
       "center": "Center-CMMD + oracle (n=3)"}
SHIFTS = ["desync50", "desync100"]
CENSOR = 10000.0


def load_curve(path):
    r = json.loads(Path(path).read_text(encoding="utf-8"))
    xs = np.array([0] + [p["traces"] for p in r["ge_curve"]], dtype=float)
    ys = np.array([256.0] + [float(p["ge"]) for p in r["ge_curve"]])
    return xs, ys, r


def seed_curves(kind, shift):
    """返回 (xs, 3xN 矩阵, stable 值列表)。"""
    mat, stables = [], []
    xs = None
    for s in SEEDS:
        p = (CEVAL if kind == "center" else EVAL) / shift / f"{'cdpa_center' if kind=='center' else 'cdpa'}_{shift}_s{s}.json"
        x, y, r = load_curve(p)
        if xs is None:
            xs = x
        else:
            assert len(x) == len(xs), (kind, shift, s, len(x), len(xs))
        mat.append(y)
        sv = r.get("ntge_stable")
        stables.append(CENSOR if sv is None else float(sv))
    return xs, np.vstack(mat), stables


def ge_plot(shift):
    xs_b, mb, stb_b = seed_curves("base", shift)
    xs_c, mc, stb_c = seed_curves("center", shift)
    for scale, suffix in [("linear", ""), ("log", "_log")]:
        fig, ax = plt.subplots(figsize=(3.5, 2.9))
        f = (lambda v: np.where(v > 0, v, 0.5)) if scale == "log" else (lambda v: v)
        for xs, mat, key in [(xs_b, mb, "base"), (xs_c, mc, "center")]:
            mu = mat.mean(0); sd = mat.std(0, ddof=1)
            ax.step(xs, f(mu), where="post", color=COL[key], label=LAB[key], zorder=3)
            ax.fill_between(xs, f(np.clip(mu - sd, 0, None)), f(mu + sd),
                            step="post", color=COL[key], alpha=0.16, lw=0, zorder=2)
        for stb, key in [(stb_b, "base"), (stb_c, "center")]:
            ax.axvline(float(np.mean(stb)), color=COL[key], ls=":", lw=0.9, alpha=0.85)
        if scale == "log":
            ax.set_yscale("log"); ax.set_ylim(0.5, 256)
            ax.set_yticks([0.5, 1, 4, 16, 64, 256])
            ax.set_yticklabels(["0", "1", "4", "16", "64", "256"])
        else:
            ax.set_ylim(0, 256); ax.set_yticks([0, 64, 128, 192, 256])
        ax.set_xlim(0, 10000); ax.set_xticks([0, 2000, 4000, 6000, 8000, 10000])
        ax.set_xlabel("Number of attack traces"); ax.set_ylabel("Key rank")
        ax.set_title(shift, pad=4)
        ax.grid(True, alpha=0.25, lw=0.4)
        ax.legend(loc="upper right", frameon=True, framealpha=0.92)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(FIG / f"center_cmmd3s_ge_{shift}{suffix}.{ext}", dpi=300)
        plt.close(fig)
        print("wrote", FIG / f"center_cmmd3s_ge_{shift}{suffix}.png")


def ntge_plot():
    tbl = {}
    with (CEVAL / "table_center_vs_baselines.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            tbl[(r["shift"], r["method"])] = r
    # center 的 2-seed 服务器行不用；用本地 3-seed 汇总值
    s3 = json.loads((HERE / "results_center/summary_center_3seed.json").read_text(encoding="utf-8"))

    def val(shift, method):
        if method == "center":
            d = s3[shift]["center_cmmd_oracle"]; return d["ntge_stable_mean"], d["ntge_stable_sd"], d["stable_rate"]
        if method == "base":
            d = s3[shift]["cdpa_mmd_base"]; return d["ntge_stable_mean"], d["ntge_stable_sd"], d["stable_rate"]
        r = tbl[(shift, "p_cmmd_oracle")]
        sd = float(r["ntge_stable_sd"]) if "ntge_stable_sd" in r and r["ntge_stable_sd"] else 0.0
        return float(r["ntge_stable_mean"]), sd, r["stable_rate"]

    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    width = 0.26
    xpos = np.arange(len(SHIFTS))
    methods = ["base", "center", "pcmmd"]
    for i, m in enumerate(methods):
        means, sds, labels = [], [], []
        for sh in SHIFTS:
            v, sd, rate = val(sh, m)
            means.append(v); sds.append(sd); labels.append(rate)
        x = xpos + (i - 1) * width
        ax.bar(x, means, width * 0.92, color=COL[m], label=LAB[m], zorder=3)
        ax.errorbar(x, means, yerr=sds, fmt="none", ecolor="k", elinewidth=0.7, capsize=2, zorder=4)
        for xi, mi, sd_i, lb in zip(x, means, sds, labels):
            top = mi + (sd_i if sd_i else 0.0)
            ax.text(xi, top * 1.08, lb, ha="center", va="bottom", fontsize=5.6, zorder=6)
    ax.axhline(CENSOR, color="0.45", ls=":", lw=0.8, zorder=0)
    ax.set_yscale("log"); ax.set_ylim(2200, 16000)
    ax.set_xticks(xpos); ax.set_xticklabels(SHIFTS)
    ax.set_ylabel("stable NTGE (tracks, censored at 10k)")
    ax.grid(True, axis="y", alpha=0.25, lw=0.4)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2,
              frameon=False, fontsize=5.8, handlelength=1.4, columnspacing=0.8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"center_cmmd3s_ntge.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / "center_cmmd3s_ntge.png")


for sh in SHIFTS:
    ge_plot(sh)
ntge_plot()
