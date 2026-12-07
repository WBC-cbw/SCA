# -*- coding: utf-8 -*-
"""Paper figures for the integrated package (300 dpi PNG + PDF, 3.5 in, serif)."""
from __future__ import annotations
import csv, json, os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parents[1]
RES = HERE / "results"; FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8.5,
                     "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 7.2,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.8,
                     "lines.linewidth": 1.4, "savefig.dpi": 300, "figure.dpi": 120})
C = dict(so="#4C72B0", dann="#DD8452", cdan="#55A868", cdpa="#C44E52", full="#8172B3",
         aug="#17A2B8", cur="#6B4C9A", gray="#7f7f7f")
CENSOR = 10000

def save(fig, name, meta):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", dpi=300)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    meta.setdefault("files", []).append(name)
    return meta

def load_summary():
    rows = []
    with (RES / "reeval/summary.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k in ("seed", "n_adapt", "ntge_first", "ntge_stable", "ge_at_10000", "sr_at_10000", "n_total"):
                r[k] = int(float(r[k])) if r.get(k) not in (None, "") else None
            rows.append(r)
    return rows

def curves():
    return json.loads((RES / "reeval/curves.json").read_text(encoding="utf-8"))

def mean_curve(cur, runs):
    arr = []
    for r in runs:
        if r in cur:
            a = np.array(cur[r], dtype=float)
            arr.append(a)
    if not arr: return None
    n = min(len(a) for a in arr); arr = [a[:n] for a in arr]
    x = arr[0][:, 0]
    y = np.stack([a[:, 1] for a in arr])
    return x, y.mean(0), y.min(0), y.max(0)

def main_ge(summary, cur):
    methods = [("source_only", "Source Only", C["so"], "-"),
               ("dann", "DANN", C["dann"], "--"),
               ("cdpa_mmd", "CDPA-MMD", C["cdpa"], "-"),
               ("cdan_sca_full", "CDAN-SCA full", C["full"], "-"),
               ("cdpa_aug", "CDPA-MMD + shift aug", C["aug"], "-"),
               ("curriculum", "Curriculum 0->250", C["cur"], "-.")]
    metas = {}
    for sh, tag in (("desync50", "desync50"), ("desync100", "desync100")):
        for log in (False, True):
            fig, ax = plt.subplots(figsize=(3.5, 2.75))
            runs_meta = []
            for m, lab, col, ls in methods:
                runs = [r["run"] for r in summary if r["method"] == m and r["shift"] == sh]
                mc = mean_curve(cur, runs)
                if not mc: continue
                x, mu, lo, hi = mc
                if log:
                    mu, lo, hi = [np.where(v == 0, 0.5, v) for v in (mu, lo, hi)]
                ax.fill_between(x, lo, hi, color=col, alpha=0.13, linewidth=0)
                ax.plot(x, mu, color=col, ls=ls, label=f"{lab} (n={len(runs)})")
                runs_meta.append(dict(method=lab, runs=runs, n=len(runs)))
            ax.set_xlabel("Number of attack traces")
            ax.set_ylabel("Key rank" if not log else "Key rank (log)")
            ax.set_xlim(0, 10000)
            if log:
                ax.set_yscale("log"); ax.set_ylim(0.4, 300)
                ax.set_yticks([0.5, 1, 4, 16, 64, 256]); ax.set_yticklabels(["0", "1", "4", "16", "64", "256"])
            else:
                ax.set_ylim(0, 256); ax.set_yticks([0, 64, 128, 192, 256])
            ax.grid(True, color="0.9", linewidth=0.6)
            fig.legend(loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.32))
            fig.tight_layout()
            name = f"fig_main_ge_{tag}" + ("_log" if log else "")
            metas[name] = save(fig, name, dict(title=f"Main GE curves, {sh}", type="main-ge",
                                             source="06/results/reeval/curves.json", x="attack traces",
                                             y="GE (rank)", log=log, series=runs_meta))
    return metas

def position():
    j = json.loads((RES / "position_sensitivity.json").read_text(encoding="utf-8"))
    S = j["meta"]["s_values"]
    archs = [("cnn", "Official CNN", C["so"], "-"), ("mlp", "MLP", C["cdpa"], "--"), ("resnet1d", "ResNet1D", C["cdan"], "-.")]
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.6), sharex=True)
    meta = dict(title="Shift sensitivity of B-E1 backbones on source validation",
                source="06/results/position_sensitivity.json", x="deterministic shift s (samples)",
                y="top-1 accuracy (%) / cross-entropy (nats)", series=[])
    for arch, lab, col, ls in archs:
        acc_m, acc_lo, acc_hi, ce_m, ce_lo, ce_hi = [], [], [], [], [], []
        for s in S:
            a = [j["results"][arch][str(seed)][f"{d:+d}_{s}"]["acc"] for seed in (42, 43, 44) for d in (1, -1)]
            c = [j["results"][arch][str(seed)][f"{d:+d}_{s}"]["ce"] for seed in (42, 43, 44) for d in (1, -1)]
            acc_m.append(np.mean(a) * 100); acc_lo.append(np.min(a) * 100); acc_hi.append(np.max(a) * 100)
            ce_m.append(np.mean(c)); ce_lo.append(np.min(c)); ce_hi.append(np.max(c))
        axes[0].plot(S, acc_m, color=col, ls=ls, marker="o", ms=3, label=lab)
        axes[0].fill_between(S, acc_lo, acc_hi, color=col, alpha=0.12, linewidth=0)
        axes[1].plot(S, ce_m, color=col, ls=ls, marker="o", ms=3, label=lab)
        axes[1].fill_between(S, ce_lo, ce_hi, color=col, alpha=0.12, linewidth=0)
        meta["series"].append(dict(arch=arch, acc_mean=acc_m, ce_mean=ce_m, seeds=[42, 43, 44], dirs=[1, -1]))
    axes[1].axhline(np.log(256), color="0.6", ls=":", lw=0.8)
    axes[1].set_ylim(0, 62)
    axes[0].set_ylabel("Top-1 accuracy (%)"); axes[1].set_ylabel("Cross-entropy (nats)")
    axes[1].set_xlabel("Deterministic shift s (samples; mean over 3 seeds x 2 directions)")
    for ax in axes: ax.grid(True, color="0.9", lw=0.6)
    handles = [Line2D([0], [0], color=c, ls=ls, marker="o", ms=3, label=l) for a, l, c, ls in archs]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return {"fig_position_sensitivity": save(fig, "fig_position_sensitivity", meta)}

def s_sweep(summary):
    methods = [("cdpa_aug50_sweep", 50), ("cdpa_aug100_sweep", 100), ("cdpa_aug150_sweep", 150),
               ("cdpa_aug200", 200), ("cdpa_aug250_sweep", 250)]
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.4), sharey=True)
    meta = dict(title="Augmentation magnitude vs stable NTGE", type="s-sweep",
                source="06/results/reeval/summary.csv", x="augmentation magnitude S (samples)",
                y="stable NTGE (tracks, censored at 10k)", series=[])
    for ax, sh, real in ((axes[0], "desync50", 50), (axes[1], "desync100", 100)):
        xs, ms, los, his = [], [], [], []
        for m, s in methods:
            sub = [r for r in summary if r["method"] == m and r["shift"] == sh]
            if not sub: continue
            v = np.array([r["ntge_stable"] if r["ntge_stable"] is not None else CENSOR for r in sub], float)
            xs.append(s); ms.append(v.mean()); los.append(v.min()); his.append(v.max())
            meta["series"].append(dict(shift=sh, S=s, n=len(v), values=v.tolist()))
        ax.plot(xs, ms, color="0.35", marker="o", ms=3.5, lw=1.2)
        ax.vlines(xs, los, his, color="0.35", lw=1.0)
        ax.axvline(real, color=C["cdpa"], ls="--", lw=1.0)
        ax.text(real * 1.12, 130, f"real shift = {real}", color=C["cdpa"], fontsize=7)
        ax.set_xlim(20, 285); ax.set_xticks([50, 100, 150, 200, 250]); ax.set_xticklabels(["50", "100", "150", "200", "250"])
        ax.set_title(sh)
        ax.set_yscale("log"); ax.set_ylim(100, 12000); ax.axhline(CENSOR, color="0.6", ls=":", lw=0.8)
        ax.grid(True, color="0.9", lw=0.6)
    axes[0].set_ylabel("Stable NTGE (tracks; censor 10k)")
    fig.supxlabel("Augmentation magnitude S (samples)", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return {"fig_s_sweep": save(fig, "fig_s_sweep", meta)}

def curriculum_paired(summary):
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.5), sharey=True)
    meta = dict(title="Curriculum vs fixed S=100 (paired by seed, 5 seeds)", type="paired",
                source="06/results/reeval/summary.csv (S=100: c_sweep a8 x3 + a6_seed5 s45/46)",
                y="stable NTGE (tracks, censored at 10k)", series=[])
    for ax, sh in ((axes[0], "desync50"), (axes[1], "desync100")):
        a = {r["seed"]: r for r in summary if r["method"] in ("cdpa_aug", "cdpa_aug5") and r["shift"] == sh}
        b = {r["seed"]: r for r in summary if r["method"] == "curriculum" and r["shift"] == sh}
        seeds = sorted(set(a) & set(b))
        for i, s in enumerate(seeds):
            va = a[s]["ntge_stable"] if a[s]["ntge_stable"] is not None else CENSOR
            vb = b[s]["ntge_stable"] if b[s]["ntge_stable"] is not None else CENSOR
            j = (i - (len(seeds) - 1) / 2) * 0.06
            ax.plot([j, 1 + j], [va, vb], color="0.65", lw=0.8, zorder=1)
            ax.scatter([j], [va], s=15, color=C["aug"], zorder=3, edgecolor="k", linewidth=0.3)
            ax.scatter([1 + j], [vb], s=15, color=C["cur"], zorder=3, edgecolor="k", linewidth=0.3)
            meta["series"].append(dict(shift=sh, seed=s, s100=va, curriculum=vb))
        ax.set_xticks([0, 1]); ax.set_xticklabels(["S=100", "Curriculum"], fontsize=7.5)
        ax.set_yscale("log"); ax.set_ylim(95, 12000); ax.axhline(CENSOR, color="0.6", ls=":", lw=0.8)
        ax.set_title(sh); ax.grid(True, color="0.9", lw=0.6)
        ax.set_xlim(-0.3, 1.4)
    axes[0].set_ylabel("Stable NTGE (tracks; censor 10k)")
    fig.tight_layout()
    return {"fig_curriculum_paired": save(fig, "fig_curriculum_paired", meta)}

def budget():
    rows = list(csv.DictReader((RES / "tables_budget.csv").open(encoding="utf-8")))
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.5))
    meta = dict(title="Target adaptation budget vs attack cost", type="budget",
                source="06/results/tables_budget.csv (C-E4 + 45k main runs)",
                x="target adaptation traces", series=[])
    for lab, col in (("CDPA-MMD", C["cdpa"]), ("DANN", C["dann"]), ("CDAN-SCA full", C["full"])):
        pts = sorted([(int(r["budget"]), float(r["ntge_stable_mean"]), float(r["ntge_first_mean"]),
                       float(r["n_total"])) for r in rows if r["label"] == lab and r["shift"] == "desync50"])
        b = [p[0] for p in pts]; st = [p[1] for p in pts]; tot = [p[3] for p in pts]
        axes[0].plot(b, st, marker="o", ms=3.5, color=col, label=lab)
        axes[1].plot(b, tot, marker="o", ms=3.5, color=col, label=lab)
        meta["series"].append(dict(method=lab, shift="desync50", budget=b, ntge_stable=st, n_total=tot))
    for ax in axes:
        ax.set_xscale("log"); ax.set_xticks([50, 500, 5000, 45000]); ax.set_xticklabels(["50", "500", "5k", "45k"])
        ax.set_xlabel("Target adaptation traces"); ax.grid(True, color="0.9", lw=0.6)
    axes[0].set_ylabel("Stable NTGE (tracks)"); axes[1].set_ylabel("N_total @ GE=1 (tracks)")
    handles = [Line2D([0], [0], color=c, marker="o", ms=3.5, label=l) for l, c in (("CDPA-MMD", C["cdpa"]), ("DANN", C["dann"]), ("CDAN-SCA full", C["full"]))]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return {"fig_budget": save(fig, "fig_budget", meta)}

def main():
    s = load_summary(); cur = curves()
    meta = {}
    meta.update(main_ge(s, cur))
    meta.update(position())
    meta.update(s_sweep(s))
    meta.update(curriculum_paired(s))
    meta.update(budget())
    (RES / "figures_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("figures:", sorted(meta))

if __name__ == "__main__":
    main()
