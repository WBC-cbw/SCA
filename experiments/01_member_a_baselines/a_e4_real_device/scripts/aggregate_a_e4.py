#!/usr/bin/env python3
"""A-E4：方法×设备聚合、先验校正/细粒度口径、配对比较与核心问题判定。"""
from __future__ import annotations

import csv
import itertools
import json
from collections import defaultdict

import numpy as np

from xmega_common import HERE, save_json

METHOD_LABEL = {
    "source_only": "Source Only", "cdpa_mmd": "CDPA-MMD",
    "aug_only": "Shift aug only", "aug_mmd": "Shift aug + MMD",
    "dann": "DANN", "cdan_sca": "CDAN-SCA full",
}
METHODS = list(METHOD_LABEL)
TARGETS = ["device02", "device04"]
CENSOR = 10000


def mean_std(v):
    a = np.asarray(v, dtype=np.float64)
    if len(a) == 0:
        return float("nan"), float("nan")
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


def signflip_p(deltas):
    a = np.asarray(deltas, dtype=np.float64)
    obs = abs(a.mean())
    n = len(a)
    hits = 0
    total = 2 ** n
    for signs in itertools.product([-1, 1], repeat=n):
        if abs((a * np.array(signs)).mean()) >= obs - 1e-12:
            hits += 1
    return hits / total


def val(r, key):
    v = r.get(key)
    return CENSOR if v is None else v


def main():
    data = json.loads((HERE / "results/eval/all.json").read_text(encoding="utf-8"))
    rows = data["rows"]
    cells = defaultdict(list)
    for r in rows:
        cells[(r["method"], r["target"])].append(r)

    summary = {}
    table = []
    for (method, target), rs in sorted(cells.items()):
        rs = sorted(rs, key=lambda x: x["seed"])
        stable = [val(r, "ntge_stable") for r in rs]
        first = [val(r, "ntge_first") for r in rs]
        stable_prior = [val(r, "ntge_stable_prior") for r in rs]
        first_prior = [val(r, "ntge_first_prior") for r in rs]
        stable10 = [val(r, "ntge_stable_step10") for r in rs]
        first10 = [val(r, "ntge_first_step10") for r in rs]
        stable10_prior = [val(r, "ntge_stable_step10_prior") for r in rs]
        ge1_first = [val(r, "ntge1_first") for r in rs]
        ge1_stable = [val(r, "ntge1_stable") for r in rs]
        sm, ss = mean_std(stable); fm, fs = mean_std(first)
        spm, sps = mean_std(stable_prior)
        s10m, s10s = mean_std(stable10); f10m, f10s = mean_std(first10)
        g1m, g1s = mean_std(ge1_first)
        ge5 = [r["ge_at_5000"] for r in rs]
        cal = {k: mean_std([r[k] for r in rs])[0] for k in
               ("accuracy", "ece_15bin", "confident_wrong_ge_0.9",
                "mean_entropy_nats", "top1_share")}
        entry = {
            "method": method, "label": METHOD_LABEL[method], "target": target, "n": len(rs),
            "seeds": [r["seed"] for r in rs],
            "ntge_stable_mean": sm, "ntge_stable_sd": ss,
            "ntge_first_mean": fm, "ntge_first_sd": fs,
            "ntge_stable_prior_mean": spm, "ntge_stable_prior_sd": sps,
            "ntge_first_prior_mean": mean_std(first_prior)[0],
            "ntge_stable_step10_mean": s10m, "ntge_stable_step10_sd": s10s,
            "ntge_first_step10_mean": f10m, "ntge_first_step10_sd": f10s,
            "ntge1_first_mean": g1m, "ntge1_first_sd": g1s,
            "ntge1_stable_mean": mean_std(ge1_stable)[0],
            "stable_count": sum(1 for r in rs if r["ntge_stable"] is not None),
            "stable_count_prior": sum(1 for r in rs if r["ntge_stable_prior"] is not None),
            "stable10_count": sum(1 for r in rs if r["ntge_stable_step10"] is not None),
            "first_count": sum(1 for r in rs if r["ntge_first"] is not None),
            "ge_at_5000_mean": float(np.mean(ge5)) if ge5 else float("nan"),
            "ge_at_5000_per_seed": ge5,
            "accuracy": cal["accuracy"], "ece_15bin": cal["ece_15bin"],
            "confident_wrong_ge_0.9": cal["confident_wrong_ge_0.9"],
            "mean_entropy_nats": cal["mean_entropy_nats"],
            "top1_share": cal["top1_share"],
            "train_seconds_total": sum(r["train_seconds"] or 0 for r in rs),
            "ntge_stable_per_seed": [r["ntge_stable"] for r in rs],
            "n_adapt": 0 if method == "source_only" else 25000,
            "ntge_stable_total_mean": sm + (0 if method == "source_only" else 25000),
            "ntge_stable_step10_total_mean": s10m + (0 if method == "source_only" else 25000),
            "ntge_stable_prior_per_seed": [r["ntge_stable_prior"] for r in rs],
            "ntge_stable_step10_per_seed": [r["ntge_stable_step10"] for r in rs],
            "ntge1_first_per_seed": [r["ntge1_first"] for r in rs],
        }
        summary[f"{method}|{target}"] = entry
        table.append({
            "method": method, "label": entry["label"], "target": target, "n": len(rs),
            "stable_mean": round(sm, 1), "stable_sd": round(ss, 1), "stable_k": entry["stable_count"],
            "first_mean": round(fm, 1), "first_sd": round(fs, 1), "first_k": entry["first_count"],
            "prior_stable_mean": round(spm, 1), "prior_stable_sd": round(sps, 1),
            "prior_k": entry["stable_count_prior"],
            "step10_mean": round(s10m, 1), "step10_sd": round(s10s, 1),
            "step10_k": entry["stable10_count"],
            "ntge_total": round(entry["ntge_stable_total_mean"], 1),
            "step10_total": round(entry["ntge_stable_step10_total_mean"], 1),
            "ge1_first_mean": round(g1m, 1),
            "ge5k_mean": round(entry["ge_at_5000_mean"], 2),
            "accuracy": round(entry["accuracy"], 4), "ece": round(entry["ece_15bin"], 3),
            "conf_wrong": round(entry["confident_wrong_ge_0.9"], 3),
            "entropy": round(entry["mean_entropy_nats"], 3),
            "top1": round(entry["top1_share"], 3),
            "train_s": round(entry["train_seconds_total"], 1),
        })

    # 配对：同 target、同 seed；delta = b - a，负值表示 b 更好。
    def get(method, target, key="ntge_stable"):
        d = {}
        for r in cells[(method, target)]:
            v = r.get(key)
            d[r["seed"]] = CENSOR if v is None else v
        return d

    pairs = [
        ("source_only", "cdpa_mmd"), ("source_only", "aug_only"),
        ("cdpa_mmd", "aug_only"), ("aug_only", "aug_mmd"),
        ("cdpa_mmd", "aug_mmd"), ("source_only", "dann"),
        ("source_only", "cdan_sca"), ("dann", "aug_mmd"), ("cdan_sca", "aug_mmd"),
        ("cdpa_mmd", "dann"), ("cdpa_mmd", "cdan_sca"),
    ]
    paired = {}
    for target in TARGETS:
        for a, b in pairs:
            if f"{a}|{target}" not in summary or f"{b}|{target}" not in summary:
                continue
            da, db = get(a, target), get(b, target)
            seeds = sorted(set(da) & set(db))
            if not seeds:
                continue
            deltas = [db[s] - da[s] for s in seeds]
            m, sd = mean_std(deltas)
            entry = {
                "a": a, "b": b, "target": target, "seeds": seeds,
                "delta_b_minus_a": deltas, "mean": m, "sd": sd,
                "wins_b": sum(1 for d in deltas if d < 0),
                "ties": sum(1 for d in deltas if d == 0),
                "losses_b": sum(1 for d in deltas if d > 0),
                "p_signflip": signflip_p(deltas),
            }
            for key, suffix in [("ntge_stable_prior", "_prior"),
                               ("ntge_stable_step10", "_step10")]:
                da2, db2 = get(a, target, key), get(b, target, key)
                deltas2 = [db2[s] - da2[s] for s in seeds]
                entry["delta" + suffix] = deltas2
                entry["mean" + suffix] = mean_std(deltas2)[0]
                entry["p" + suffix] = signflip_p(deltas2)
            paired[f"{a}->{b}|{target}"] = entry

    def cell(method, target):
        return summary[f"{method}|{target}"]

    questions = {}
    for target in TARGETS:
        if any(f"{m}|{target}" not in summary for m in METHODS):
            continue
        so, aug, mmd, both = (cell("source_only", target), cell("aug_only", target),
                              cell("cdpa_mmd", target), cell("aug_mmd", target))
        questions[target] = {
            "Q1_source_only": {"stable": so["ntge_stable_mean"], "stable_prior": so["ntge_stable_prior_mean"],
                               "step10": so["ntge_stable_step10_mean"], "acc": so["accuracy"],
                               "ge5k": so["ge_at_5000_mean"], "stable_k": so["stable_count"]},
            "Q2_aug_only_vs_so": {"stable_aug": aug["ntge_stable_mean"],
                                  "stable_so": so["ntge_stable_mean"],
                                  "delta": aug["ntge_stable_mean"] - so["ntge_stable_mean"],
                                  "step10_aug": aug["ntge_stable_step10_mean"],
                                  "step10_so": so["ntge_stable_step10_mean"]},
            "Q3_mmd_residual_aug_mmd_vs_aug_only": {
                "stable_aug_mmd": both["ntge_stable_mean"], "stable_aug_only": aug["ntge_stable_mean"],
                "delta": both["ntge_stable_mean"] - aug["ntge_stable_mean"],
                "step10_aug_mmd": both["ntge_stable_step10_mean"],
                "step10_aug_only": aug["ntge_stable_step10_mean"]},
            "Q4_best_method": min(
                [(m, cell(m, target)["ntge_stable_step10_mean"],
                  cell(m, target)["stable_count"]) for m in METHODS],
                key=lambda t: (t[1], -t[2])),
            "Q5_adversarial": {
                "dann": cell("dann", target)["ntge_stable_mean"],
                "cdan_sca": cell("cdan_sca", target)["ntge_stable_mean"],
                "aug_mmd": both["ntge_stable_mean"]},
        }

    save_json(HERE / "results/summary.json",
              {"cells": summary, "paired": paired, "questions": questions,
               "censor": CENSOR,
               "note": "stable=末尾连续 GE=0 起点；未达截尾 10000；step10 为 10 条粒度"})
    with open(HERE / "results/table_methods.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys())); w.writeheader(); w.writerows(table)
    with open(HERE / "results/metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    save_json(HERE / "results/paired.json", paired)

    # 目标偏置控制（非主方法）
    p = HERE / "results/target_affine_summary.json"
    control = []
    if p.exists():
        cdata = json.loads(p.read_text(encoding="utf-8"))
        for target in TARGETS:
            rs = [r for r in cdata["rows"] if r["target_device"] == target]
            if not rs:
                continue
            rec = {"method": "source_affine", "label": "Target bias removal (no training)",
                   "target": target, "n": len(rs),
                   "accuracy": mean_std([r["accuracy"] for r in rs])[0],
                   "ntge_stable_mean": mean_std([r["ntge_stable"] if r["ntge_stable"] is not None else CENSOR for r in rs])[0],
                   "ntge_stable_step10_mean": mean_std([r["ntge_stable_step10"] if r["ntge_stable_step10"] is not None else CENSOR for r in rs])[0],
                   "ntge_stable_step10_sd": mean_std([r["ntge_stable_step10"] if r["ntge_stable_step10"] is not None else CENSOR for r in rs])[1],
                   "ntge_stable_step10_count": sum(1 for r in rs if r["ntge_stable_step10"] is not None),
                   "stable_count": sum(1 for r in rs if r["ntge_stable"] is not None),
                   "ece_15bin": mean_std([r["calibration"]["ece_15bin"] for r in rs])[0],
                   "confident_wrong_ge_0.9": mean_std([r["calibration"]["confident_wrong_ge_0.9"] for r in rs])[0],
                   "top1_share": mean_std([r["calibration"]["top1_share"] for r in rs])[0],
                   "train_seconds_total": 0.0,
                   "ntge_stable_total": (mean_std([r["ntge_stable"] if r["ntge_stable"] is not None else CENSOR for r in rs])[0] + 25000),
                   "ntge_stable_step10_total": (mean_std([r["ntge_stable_step10"] if r["ntge_stable_step10"] is not None else CENSOR for r in rs])[0] + 25000),
                   "note": "仅用 target_adapt 的均值/标准差，不做训练；N_total=NTGE+25000"}
            control.append(rec)
        save_json(HERE / "results/control_summary.json", {"cells": control})
        with open(HERE / "results/table_control.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(control[0].keys())); w.writeheader(); w.writerows(control)

    # 目标全局均值去偏：不同无标签样本量的控制
    pmean = HERE / "results/target_mean_control.json"
    mean_rows = []
    if pmean.exists():
        mdata = json.loads(pmean.read_text(encoding="utf-8"))
        from collections import defaultdict as _dd
        g = _dd(list)
        for r in mdata["rows"]:
            if r["source"] == "target_adapt_prefix":
                g[(r["target"], r["n_target_unlabeled"])].append(r)
        for (target, n), rs in sorted(g.items()):
            stdv = [r["ntge_std_stable"] if r["ntge_std_stable"] is not None else CENSOR for r in rs]
            priorv = [r["ntge_prior_stable"] if r["ntge_prior_stable"] is not None else CENSOR for r in rs]
            mean_rows.append({
                "target": target, "n_unlabeled": n, "n_seeds": len(rs),
                "accuracy": round(mean_std([r["accuracy"] for r in rs])[0], 4),
                "std_stable_mean": round(mean_std(stdv)[0], 1),
                "std_stable_sd": round(mean_std(stdv)[1], 1),
                "prior_stable_mean": round(mean_std(priorv)[0], 1),
                "stable_k": sum(1 for r in rs if r["ntge_std_stable"] is not None),
                "N_total": round(mean_std(stdv)[0] + n, 1),
            })
        save_json(HERE / "results/mean_control_summary.json", {"rows": mean_rows})
        with open(HERE / "results/table_mean_control.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(mean_rows[0].keys())); w.writeheader(); w.writerows(mean_rows)

    print(json.dumps(questions, indent=2, ensure_ascii=False))
    print("cells:", len(summary), "paired:", len(paired), "control:", len(control))
    print("wrote summary.json table_methods.csv table_control.csv")


if __name__ == "__main__":
    main()
