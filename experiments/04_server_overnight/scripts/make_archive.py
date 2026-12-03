#!/usr/bin/env python3
"""Build the 04_server_overnight archive: metrics/summary/curves + paper-style figures.

Inputs
  results/server_export_a4_a2b_v2.json  (13 runs: P-CMMD 6 + DANN base/A/C 7, from the server)
  results/server_export_a2b_B.json      (3 DANN-TTUR runs, v1 but valid)
  ../01_member_a_baselines/a_e3_cdpa_or_adabn/results/eval/<shift>/*.json  (SO/DANN/CDAN/CDPA references)

Outputs
  results/metrics.csv, results/summary.json, results/table_methods.csv, results/curves.json
  figures/*.png|pdf
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
REPO_EXP = HERE.parent
RES = HERE / "results"
FIG = HERE / "figures"
A3EVAL = REPO_EXP / "01_member_a_baselines/a_e3_cdpa_or_adabn/results/eval"
SHIFTS = ("desync50", "desync100")
CENSOR = 10000
TARGET_ADAPT = 45000
ORDER = ["source_only", "dann", "cdpa_mmd", "p_cmmd", "cdpa_aug"]
LABEL = {"source_only": "Source Only", "dann": "DANN", "cdpa_mmd": "CDPA-MMD",
         "p_cmmd": "P-CMMD", "cdpa_aug": "CDPA-MMD + shift aug"}
COLOR = {"source_only": "#2878b5", "dann": "#f28522", "cdpa_mmd": "#c8242a",
         "p_cmmd": "#6a3d9a", "cdpa_aug": "#1f9e89"}
STYLE = {"source_only": "--", "dann": "-", "cdpa_mmd": "-", "p_cmmd": "-", "cdpa_aug": "-"}
ARM2METHOD = {"p_cmmd": "p_cmmd", "dann_base": "dann", "cdpa_aug": "cdpa_aug"}


def load_reference():
    out = []
    for sh in SHIFTS:
        for p in sorted((A3EVAL / sh).glob("*.json")):
            if p.name.endswith("_ge.json"):
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            m = d.get("method")
            if m not in ORDER:
                continue
            gc = []
            for pt in d.get("ge_curve") or []:
                if isinstance(pt, dict):
                    gc.append([int(pt["traces"]), int(pt["ge"])])
                else:
                    gc.append([int(pt[0]), int(pt[1])])
            out.append({
                "method": m, "shift": d.get("shift"), "seed": d.get("seed"),
                "source": "A-E3 archive", "run": d.get("run"),
                "ntge_first": d.get("ntge_first") if d.get("ntge_first") is not None else CENSOR,
                "ntge_stable": d.get("ntge_stable") if d.get("ntge_stable") is not None else CENSOR,
                "ge@100": d.get("ge_at_100", d.get("ge@100")),
                "ge@1000": d.get("ge_at_1000"), "ge@2000": d.get("ge_at_2000"),
                "ge@5000": d.get("ge_at_5000"), "ge@10000": d.get("ge_at_10000"),
                "min_ge": d.get("min_ge"), "attack_acc": d.get("attack_accuracy"),
                "train_seconds": d.get("train_seconds"),
                "n_total_ge1": d.get("n_total_at_ge1"),
                "curve": gc,
            })
    return out


def load_server():
    out = []
    for fn in ("server_export_a4_a2b_v2.json", "server_export_a2b_B.json",
               "server_export_aug.json"):
        p = RES / fn
        if not p.exists():
            continue
        for r in json.loads(p.read_text(encoding="utf-8"))["runs"]:
            arm = r["arm"]
            method = ARM2METHOD.get(arm)
            if method is None:
                continue  # audit arms A/B/C are a separate table, not a "method"
            r = dict(r)
            r["method"] = method
            r["source"] = "server"
            # base(v2) re-runs the A-E2 baseline with one seed: keep it as a replication
            # record (metrics.csv), never mixed into the 3-seed DANN aggregate.
            r["role"] = "replication" if r["arm"] == "dann_base" else "main"
            out.append(r)
    return out


def mean_sd(xs):
    xs = [float(x) for x in xs if x is not None]
    if not xs:
        return None, None
    return float(np.mean(xs)), float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0


def main():
    rows = load_reference() + load_server()
    RES.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    # ---- metrics.csv
    cols = ["method", "shift", "seed", "run", "source", "ntge_first", "ntge_stable",
            "stable_hit", "ge@100", "ge@1000", "ge@2000", "ge@5000", "ge@10000",
            "min_ge", "attack_acc", "train_seconds", "n_total_ge1"]
    lines = [",".join(cols)]
    for r in sorted(rows, key=lambda z: (z["shift"], ORDER.index(z["method"]), z["seed"] or 0)):
        r.setdefault("stable_hit", r["ntge_stable"] < CENSOR)
        lines.append(",".join("" if r.get(c) is None else str(r.get(c)) for c in cols))
    (RES / "metrics.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- curves.json (for plotting / reuse)
    curves = {}
    for r in rows:
        if r.get("role", "main") != "main":
            continue
        curves.setdefault(r["method"], {}).setdefault(r["shift"], {})[str(r["seed"])] = r["curve"]
    (RES / "curves.json").write_text(json.dumps(curves), encoding="utf-8")

    # ---- summary.json + table_methods.csv
    summary, tlines = {}, ["method,shift,n_runs,ntge_first_mean,ntge_first_sd,ntge_stable_mean,stable_rate,ge@1000_mean,ge@10000_mean,ge@10000_sd,sr@1000,n_attack@ge1,n_total@ge1,attack_acc_mean"]
    for sh in SHIFTS:
        for m in ORDER:
            sel = [r for r in rows if r["shift"] == sh and r["method"] == m
                   and r.get("role", "main") == "main"]
            if not sel:
                continue
            nt = [r["ntge_first"] for r in sel]
            stb = [r["ntge_stable"] for r in sel]
            ge1k = [r["ge@1000"] for r in sel]
            ge10 = [r["ge@10000"] for r in sel]
            acc = [r["attack_acc"] for r in sel]
            mean_nt, sd_nt = mean_sd(nt)
            mean_st, _ = mean_sd(stb)
            stable_rate = sum(1 for s in stb if s < CENSOR) / len(stb)
            sr1k = sum(1 for g in ge1k if g == 0) / len(ge1k)
            m10, s10 = mean_sd(ge10)
            m1k, _ = mean_sd(ge1k)
            ma, _ = mean_sd(acc)
            summary[f"{sh}|{m}"] = {
                "shift": sh, "method": m, "n_runs": len(sel),
                "ntge_first_mean": mean_nt, "ntge_first_sd": sd_nt,
                "ntge_stable_mean": mean_st, "stable_rate": stable_rate,
                "ge@1000_mean": m1k, "ge@10000_mean": m10, "ge@10000_sd": s10,
                "sr@1000": sr1k,
                "n_attack@ge1": mean_nt,
                "n_total@ge1": mean_nt + TARGET_ADAPT if mean_nt < CENSOR else CENSOR + TARGET_ADAPT,
                "attack_acc_mean": ma,
                "per_seed_ntge": nt,
            }
            tlines.append(f"{m},{sh},{len(sel)},{mean_nt:.1f},{sd_nt:.1f},{mean_st:.1f},"
                          f"{stable_rate:.2f},{m1k:.2f},{m10:.2f},{s10:.2f},{sr1k:.2f},"
                          f"{mean_nt:.0f},{summary[f'{sh}|{m}']['n_total@ge1']:.0f},{ma:.4f}")
    (RES / "table_methods.csv").write_text("\n".join(tlines) + "\n", encoding="utf-8")

    # ---- shift-aug section tables (8.1.14)
    AUG = HERE / "results_aug"
    AUG.mkdir(parents=True, exist_ok=True)
    alines = ["shift,seed,run,ntge_first,ntge_stable,ge@1000,ge@2000,ge@5000,ge@10000,attack_acc,train_seconds"]
    for r in sorted([r for r in rows if r["method"] == "cdpa_aug"], key=lambda z: (z["shift"], z["seed"])):
        alines.append(f'{r["shift"]},{r["seed"]},{r["run"]},{r["ntge_first"]},{r["ntge_stable"]},'
                      f'{r.get("ge@1000")},{r.get("ge@2000")},{r.get("ge@5000")},{r.get("ge@10000")},'
                      f'{r["attack_acc"]:.4f},{r["train_seconds"]:.1f}')
    (AUG / "table_aug_runs.csv").write_text("\n".join(alines) + "\n", encoding="utf-8")

    cmp_cols = ["shift", "method", "n_runs", "ntge_first_mean", "ntge_first_sd", "ntge_stable_mean",
                "stable_rate", "ge@1000_mean", "ge@10000_mean", "attack_acc_mean", "n_total@ge1"]
    clines = [",".join(cmp_cols)]
    for sh in SHIFTS:
        for m in ORDER:
            s = summary.get(f"{sh}|{m}")
            if not s:
                continue
            clines.append(",".join("" if s.get(c) is None else (f"{s[c]:.2f}" if isinstance(s[c], float) else str(s[c]))
                                   for c in cmp_cols))
    (AUG / "table_aug_vs_baselines.csv").write_text("\n".join(clines) + "\n", encoding="utf-8")
    print(f"[aug] tables -> {AUG}")

    # ---- DANN audit arms (desync50 only)
    arms = {}
    for fn in ("server_export_a4_a2b_v2.json", "server_export_a2b_B.json"):
        p = RES / fn
        if not p.exists():
            continue
        for r in json.loads(p.read_text(encoding="utf-8"))["runs"]:
            if not r["arm"].startswith("dann_") or r["shift"] != "desync50":
                continue
            arms.setdefault(r["arm"], []).append(r)
    audit = {}
    for a, sel in arms.items():
        nt = [r["ntge_first"] for r in sel]
        ge10 = [r["ge@10000"] for r in sel]
        nts = [r["ntge_stable"] for r in sel]
        audit[a] = {"n": len(sel), "ntge_mean": mean_sd(nt)[0], "ntge_sd": mean_sd(nt)[1],
                    "per_seed": nt, "ge@10000_mean": mean_sd(ge10)[0],
                    "ge@10000_sd": mean_sd(ge10)[1],
                    "stable_rate": sum(1 for s in nts if s < CENSOR) / len(nts)}
    base_ref = summary.get("desync50|dann")
    if base_ref:
        audit["dann_base(A-E2,3 seeds)"] = {
            "n": 3, "ntge_mean": base_ref["ntge_first_mean"], "ntge_sd": base_ref["ntge_first_sd"],
            "per_seed": base_ref["per_seed_ntge"], "ge@10000_mean": base_ref["ge@10000_mean"],
            "ge@10000_sd": base_ref["ge@10000_sd"], "stable_rate": base_ref["stable_rate"]}
    summary["_dann_audit_desync50"] = audit
    (RES / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False)[:2200])
    make_figures(curves, summary, audit)


# ----------------------------------------------------------------- figures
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
    mu, sd = arr.mean(0), arr.std(0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(arr[0])
    ax.plot(ts, mu, color=color, lw=1.5, ls=linestyle, label=label)
    if arr.shape[0] > 1:
        ax.fill_between(ts, np.clip(mu - sd, 0.45, None), mu + sd, color=color, alpha=0.16, lw=0)


def _ge_fig(plt, curves, summary, sh, log):
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    for m in ORDER:
        cc = curves.get(m, {}).get(sh, {})
        if not cc:
            continue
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
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=7.5,
              handlelength=2.0, columnspacing=1.2)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"oo_ge_{sh}{'_log' if log else ''}.{ext}")
    plt.close(fig)


def make_figures(curves, summary, audit):
    plt = _style()
    for sh in SHIFTS:
        _ge_fig(plt, curves, summary, sh, False)
        _ge_fig(plt, curves, summary, sh, True)

    # NTGE bars
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    width = 0.19
    xs = np.arange(len(SHIFTS))
    for i, m in enumerate(ORDER):
        vals, errs, rates = [], [], []
        for sh in SHIFTS:
            s = summary.get(f"{sh}|{m}")
            vals.append(s["ntge_first_mean"] if s else 0)
            errs.append(s["ntge_first_sd"] if s else 0)
            rates.append(s["stable_rate"] if s else 0)
        pos = xs + (i - (len(ORDER) - 1) / 2) * width
        ax.bar(pos, vals, width, color=COLOR[m], label=LABEL[m], edgecolor="none")
        ax.errorbar(pos, vals, yerr=errs, fmt="none", ecolor="#333333", elinewidth=0.7, capsize=1.6)
        for x, rt in zip(pos, rates):
            ax.text(x, 15000, f"{int(round(rt*3))}/3", ha="center", va="bottom", fontsize=5.8, rotation=90)
    ax.set_yscale("log")
    ax.set_ylim(300, 24000)
    ax.axhline(CENSOR, color="#888888", ls=":", lw=0.8)
    ax.text(0.02, CENSOR * 1.05, "censor 10k", fontsize=6, color="#666666")
    ax.set_xticks(xs)
    ax.set_xticklabels(SHIFTS)
    ax.set_ylabel("NTGE (traces)")
    ax.set_yticks([1000, 10000])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=7.5)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"oo_ntge.{ext}")
    plt.close(fig)

    # DANN audit arms
    keys = ["dann_base(A-E2,3 seeds)", "dann_a", "dann_b", "dann_c"]
    names = ["base\n(A-E2, 3 seeds)", "A\nλ ramp", "B\nTTUR", "C\nD-input BN"]
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    vals = [audit.get(k, {}).get("ntge_mean", 0) for k in keys]
    errs = [audit.get(k, {}).get("ntge_sd", 0) for k in keys]
    pos = np.arange(len(keys))
    ax.bar(pos, vals, 0.55, color=["#444444", "#f28522", "#f28522", "#f28522"], edgecolor="none")
    ax.errorbar(pos, vals, yerr=errs, fmt="none", ecolor="#333333", elinewidth=0.7, capsize=2)
    xt = []
    for k, nm in zip(keys, names):
        a = audit.get(k, {})
        xt.append(f"{nm}\nGE@10k {a.get('ge@10000_mean', 0):.1f}")
    ax.set_ylim(3000, 11600)
    ax.set_yticks([4000, 6000, 8000, 10000])
    ax.axhline(CENSOR, color="#888888", ls=":", lw=0.8)
    ax.axhline(5700, color=COLOR["cdpa_mmd"], ls="--", lw=0.9)
    ax.text(3.58, 5700, "CDPA-MMD\n5700", fontsize=5.6, color=COLOR["cdpa_mmd"],
            ha="left", va="center", clip_on=False)
    ax.set_xticks(pos)
    ax.set_xticklabels(xt, fontsize=6.6)
    ax.set_ylabel("NTGE, desync50 (traces)")
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"oo_dann_arms.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mplconfig"))
    main()
