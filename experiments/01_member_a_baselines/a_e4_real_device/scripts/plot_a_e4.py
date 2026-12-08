#!/usr/bin/env python3
"""A-E4 主图：GE 曲线（线性/对数）、NTGE、校准、目标偏置控制。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parents[1]
plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9,
    "axes.labelsize": 9, "legend.fontsize": 7.2, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.linewidth": 0.8, "lines.linewidth": 1.3,
    "grid.linewidth": 0.4,
})
METHODS = ["source_only", "cdpa_mmd", "aug_only", "aug_mmd", "dann", "cdan_sca"]
LABEL = {"source_only": "Source Only", "cdpa_mmd": "CDPA-MMD",
         "aug_only": "Shift aug only", "aug_mmd": "Shift aug + MMD",
         "dann": "DANN", "cdan_sca": "CDAN-SCA full"}
COLOR = {"source_only": "#1f77b4", "cdpa_mmd": "#d62728",
         "aug_only": "#2ca02c", "aug_mmd": "#9467bd",
         "dann": "#ff7f0e", "cdan_sca": "#8c564b"}
TARGET_LABEL = {"device02": "device01 → device02", "device04": "device01 → device04"}


def load():
    return json.loads((HERE / "results/eval/all.json").read_text(encoding="utf-8"))


def curve_matrix(data, method, target):
    arrs = []
    for c in data["curves"].values():
        if c["method"] == method and c["target"] == target:
            arrs.append([p["ge"] for p in c["curve_step10"]])
    if not arrs:
        return None, None
    n = min(len(a) for a in arrs)
    a = np.asarray([x[:n] for x in arrs], dtype=float)
    return a.mean(0), a.std(0, ddof=1) if len(a) > 1 else np.zeros(n)


def plot_ge(data, target, log=False):
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    for m in METHODS:
        mu, sd = curve_matrix(data, m, target)
        if mu is None:
            continue
        xs = np.arange(1, len(mu) + 1) * 10
        if log:
            ax.plot(xs, np.where(mu > 0, mu, 0.5), color=COLOR[m], label=LABEL[m])
            lo = np.where(mu - sd > 0, mu - sd, 0.5)
            hi = np.maximum(mu + sd, 0.5)
            ax.fill_between(xs, lo, hi, color=COLOR[m], alpha=0.14, linewidth=0)
        else:
            ax.plot(xs, mu, color=COLOR[m], label=LABEL[m])
            ax.fill_between(xs, np.maximum(mu - sd, 0), mu + sd, color=COLOR[m],
                            alpha=0.14, linewidth=0)
    ax.set_xlim(0, 5000)
    ax.set_xticks([0, 1000, 2000, 3000, 4000, 5000])
    ax.set_xlabel("Number of attack traces")
    ax.set_ylabel("Key rank")
    ax.grid(alpha=0.3)
    if log:
        ax.set_yscale("log"); ax.set_ylim(0.5, 256)
        ax.set_yticks([1, 4, 16, 64, 256])
        ax.set_yticklabels(["1", "4", "16", "64", "256"])
    else:
        ax.set_ylim(0, 256); ax.set_yticks([0, 64, 128, 192, 256])
    ax.set_title(TARGET_LABEL[target])
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.015), columnspacing=1.0, handlelength=1.6)
    fig.tight_layout(rect=(0, 0.20, 1, 1))
    suffix = "_log" if log else ""
    fig.savefig(HERE / f"figures/a_e4_ge_{target}{suffix}.png", dpi=300)
    fig.savefig(HERE / f"figures/a_e4_ge_{target}{suffix}.pdf")
    plt.close(fig)


def plot_ntge(summary):
    cells = summary["cells"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    xs = np.arange(len(METHODS))
    for ax, target in zip(axes, ["device02", "device04"]):
        vals, errs, ks = [], [], []
        for m in METHODS:
            c = cells.get(f"{m}|{target}")
            vals.append(c["ntge_stable_step10_mean"] if c else np.nan)
            errs.append(c["ntge_stable_step10_sd"] if c else 0)
            ks.append(c["stable10_count"] if c else 0)
        ax.bar(xs, vals, 0.62, yerr=errs, capsize=2,
               color=[COLOR[m] for m in METHODS], edgecolor="black", linewidth=0.4)
        for x, v, k in zip(xs, vals, ks):
            if np.isfinite(v):
                ax.text(x, v * 1.08, f"{k}/3", ha="center", va="bottom", fontsize=6)
        ax.axhline(10000, color="gray", ls=":", lw=0.8)
        ax.set_yscale("log"); ax.set_ylim(5, 30000)
        ax.set_xticks(xs); ax.set_xticklabels([LABEL[m].replace(" ", "\n") for m in METHODS], fontsize=6.5)
        ax.set_title(TARGET_LABEL[target])
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("Stable NTGE, step 10 (traces)")
    axes[0].text(0.02, 0.96, "censor 10k", transform=axes[0].transAxes, fontsize=6.5,
                 color="gray", va="top")
    fig.tight_layout()
    fig.savefig(HERE / "figures/a_e4_ntge.png", dpi=300)
    fig.savefig(HERE / "figures/a_e4_ntge.pdf")
    plt.close(fig)


def plot_calibration(summary):
    cells = summary["cells"]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.4), sharex=True, sharey=True)
    xs = np.arange(len(METHODS))
    metrics = [("ece_15bin", "ECE (15 bins)"), ("confident_wrong_ge_0.9", "Confident-wrong (p≥0.9)")]
    for i, target in enumerate(["device02", "device04"]):
        for j, (key, lab) in enumerate(metrics):
            ax = axes[i, j]
            vals = [cells[f"{m}|{target}"][key] for m in METHODS]
            ax.bar(xs, vals, 0.65, color=[COLOR[m] for m in METHODS],
                   edgecolor="black", linewidth=0.35)
            ax.set_title(f"{TARGET_LABEL[target]} — {lab}", fontsize=8)
            ax.set_ylim(0, 1); ax.grid(alpha=0.3, axis="y")
    for ax in axes[1, :]:
        ax.set_xticks(xs); ax.set_xticklabels([LABEL[m].replace(" ", "\n") for m in METHODS], fontsize=6.4)
    axes[0, 0].set_ylabel("ECE"); axes[1, 0].set_ylabel("ECE")
    axes[0, 1].set_ylabel(""); axes[1, 1].set_ylabel("")
    fig.tight_layout()
    fig.savefig(HERE / "figures/a_e4_calibration.png", dpi=300)
    fig.savefig(HERE / "figures/a_e4_calibration.pdf")
    plt.close(fig)


def plot_monitor():
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.2), sharex=True)
    show = ["aug_only", "cdpa_mmd", "cdan_sca"]
    styles = {"aug_only": "-", "cdpa_mmd": "--", "cdan_sca": ":"}
    for j, target in enumerate(["device02", "device04"]):
        for m in show:
            arrs_t, arrs_h = [], []
            for ev in (HERE / "results/runs").glob(f"*_{target}_s*"):
                if "smoke" in ev.name or "_aug50" in ev.name:
                    continue
                hp = ev / "history.json"
                if not hp.exists():
                    continue
                h = json.loads(hp.read_text())
                mon = h.get("monitor", [])
                if len(mon) < 10:
                    continue
                arrs_t.append([x.get("top1_share", np.nan) for x in mon])
                arrs_h.append([x.get("mean_entropy_nats", np.nan) for x in mon])
            if not arrs_t:
                continue
            n = min(len(a) for a in arrs_t)
            a = np.asarray([x[:n] for x in arrs_t], dtype=float)
            b = np.asarray([x[:n] for x in arrs_h], dtype=float)
            ep = np.arange(1, n + 1)
            mu, sd = np.nanmean(a, 0), np.nanstd(a, 0, ddof=1) if len(a) > 1 else np.zeros(n)
            mu2, sd2 = np.nanmean(b, 0), np.nanstd(b, 0, ddof=1) if len(b) > 1 else np.zeros(n)
            axes[0, j].plot(ep, mu, color=COLOR[m], label=LABEL[m], lw=1.0, ls=styles[m])
            axes[1, j].plot(ep, mu2, color=COLOR[m], lw=1.0, ls=styles[m])
            if m == "aug_only":
                axes[0, j].fill_between(ep, np.maximum(mu - sd, 0), mu + sd, color=COLOR[m], alpha=0.10, linewidth=0)
                axes[1, j].fill_between(ep, np.maximum(mu2 - sd2, 0), mu2 + sd2, color=COLOR[m], alpha=0.10, linewidth=0)
        axes[0, j].axhline(0.30, color="gray", ls="--", lw=0.7)
        axes[0, j].axhline(0.50, color="firebrick", ls=":", lw=0.7)
        axes[0, j].set_ylim(0, 1); axes[0, j].set_ylabel("Target top-1 share")
        axes[1, j].set_ylim(0, 2.6); axes[1, j].set_ylabel("Target entropy (nats)")
        axes[1, j].set_xlabel("Epoch")
        axes[0, j].set_title(TARGET_LABEL[target])
        for ax in (axes[0, j], axes[1, j]):
            ax.grid(alpha=0.3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.01), columnspacing=1.0, handlelength=1.6)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.savefig(HERE / "figures/a_e4_monitor.png", dpi=300)
    fig.savefig(HERE / "figures/a_e4_monitor.pdf")
    plt.close(fig)


def plot_control():
    mp = HERE / "results/target_mean_control.json"
    if not mp.exists():
        print("no target_mean_control.json; skip control figure")
        return
    mrows = json.loads(mp.read_text(encoding="utf-8"))["rows"]
    summary = json.loads((HERE / "results/summary.json").read_text(encoding="utf-8"))
    labels = ["Source Only", "Target mean\n(1 trace)", "CDPA-MMD", "DANN", "Aug + MMD"]
    keys = ["source_only", "target_mean", "cdpa_mmd", "dann", "aug_mmd"]
    colors = ["#1f77b4", "#7f7f7f", "#d62728", "#ff7f0e", "#9467bd"]
    fig, ax = plt.subplots(figsize=(4.0, 2.7))
    width = 0.15
    xs = np.arange(2)
    for j, (lab, key, color) in enumerate(zip(labels, keys, colors)):
        vals, errs, ks = [], [], []
        for target in ["device02", "device04"]:
            if key == "target_mean":
                rs = [r for r in mrows if r["target"] == target and r["n_target_unlabeled"] == 1]
                v = [r["ntge_std_stable"] if r["ntge_std_stable"] is not None else 10000 for r in rs]
                vals.append(float(np.mean(v))); errs.append(float(np.std(v, ddof=1)))
                ks.append(sum(r["ntge_std_stable"] is not None for r in rs))
            else:
                c = summary["cells"].get(f"{key}|{target}")
                if not c:
                    vals.append(np.nan); errs.append(0); ks.append(0); continue
                vals.append(c["ntge_stable_step10_mean"]); errs.append(c["ntge_stable_step10_sd"])
                ks.append(c["stable10_count"])
        ax.bar(xs + (j - 2) * width, vals, width, yerr=errs, capsize=2, color=color,
               edgecolor="black", linewidth=0.3, label=lab)
        for x, v, k in zip(xs + (j - 2) * width, vals, ks):
            if np.isfinite(v):
                ax.text(x, v * 1.08, f"{k}/3", ha="center", va="bottom", fontsize=5.8)
    ax.set_yscale("log"); ax.set_ylim(5, 4000)
    ax.set_xticks(xs); ax.set_xticklabels(["device01→02", "device01→04"])
    ax.set_ylabel("Stable NTGE@step10 (tracks)")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(frameon=False, fontsize=6.0, ncol=2, columnspacing=0.8, handlelength=1.2)
    fig.tight_layout()
    fig.savefig(HERE / "figures/a_e4_control_bias.png", dpi=300)
    fig.savefig(HERE / "figures/a_e4_control_bias.pdf")
    plt.close(fig)


def main():
    (HERE / "figures").mkdir(exist_ok=True)
    data = load()
    for target in ["device02", "device04"]:
        plot_ge(data, target, log=False)
        plot_ge(data, target, log=True)
    summary = json.loads((HERE / "results/summary.json").read_text(encoding="utf-8"))
    plot_ntge(summary)
    plot_calibration(summary)
    plot_control()
    plot_monitor()
    print("figures written")


if __name__ == "__main__":
    main()
