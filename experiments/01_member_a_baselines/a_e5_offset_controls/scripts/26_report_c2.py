#!/usr/bin/env python3
"""A-E5 C2 报告：device02/04 -> device01 反向验证。"""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
A5 = HERE.parent
C2 = A5 / "results" / "c2_reverse"
OUT = A5 / "reports" / "c2_reverse_report.md"
SOURCES = ("device02", "device04")
SEEDS = (42, 43, 44)


def load_csv(p):
    return list(csv.DictReader(Path(p).open(encoding="utf-8")))


def num(x):
    try:
        return float(x)
    except Exception:
        return None


def mean(v):
    v = [x for x in v if x is not None]
    return statistics.mean(v) if v else None


def f(x, n=1):
    return "—" if x is None else f"{x:.{n}f}"


def main():
    methods = load_csv(C2 / "c2_methods_step1.csv")
    msum = load_csv(C2 / "c2_mean_stability_summary.csv")
    srcs = load_csv(C2 / "c2_source_models.csv")
    summary = json.loads((C2 / "c2_summary.json").read_text(encoding="utf-8"))
    pair = {r["source_device"]: r for r in msum if r["scope"] == "pair_60draw"}
    lines = ["# A-E5 C2：device02/04 → device01 反向设备验证", "",
             "## 1. 目的与设置", "",
             "只回答两个问题：(1) 换用 device02、device04 作为源设备后，目标全局标量均值去偏是否仍有效；(2) MMD 相对 mean 控制的收益是否随源—目标设备对改变。",
             "C2 的目标固定为 device01；不能用它复现 device06/07 的 MMD 反例，也不能替代那组反例复核。", "",
             "- 设备对：device02→device01、device04→device01。",
             "- 每个源设备：source_train=源 X_train 前 20000，source_val=后 5000；target_adapt=device01 X_train 全部 25000（只用 X）；target_attack=device01 X_attack 5000。",
             "- 源归一化只用该源设备自己的 source_train mean/std，未套用 device01 统计量。",
             "- 训练：2 源 × 3 seeds = 6 个源模型；2 设备对 × 3 seeds = 6 个 CDPA-MMD；共 12 个训练 run。",
             "- 推理：每个源×seed 的 Source Only、mean10、mean100 各 1 次（18 次），mean1 20 draws（120 次），合计 138 次推理。",
             "- 统一 step1、5000 条截尾、first/stable NTGE、N_total@stable；3 seeds 只作描述性统计。", ""]
    lines += ["## 2. 源模型（反向源设备，同域训练）", "",
              "| source | seed | status | val acc | source attack acc | source stable NTGE | train s |",
              "|---|---:|---|---:|---:|---:|---:|"]
    for r in srcs:
        lines.append("| {} | {} | {} | {} | {} | {} | {} |".format(
            r["source_device"], r["seed"], r["status"], f(num(r["final_val_acc"]), 3),
            f(num(r["source_attack_acc"]), 3), r["source_attack_ntge_stable"], f(num(r["train_seconds"]), 1)))
    lines += ["", "源模型 status=ok 的条件是 final_val_acc≥0.20 且源攻击集达到 stable GE=0；未达标的模型不会进入正式适应。", ""]
    lines += ["## 3. 逐设备对结果（stable NTGE，step1）", ""]
    for source in SOURCES:
        lines += [f"### {source} → device01", "",
                  "| seed | Source | mean1(60d mean) | mean10 | mean100 | CDPA-MMD | MMD−mean1 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for seed in SEEDS:
            src = next((r for r in methods if r["source_device"] == source and int(r["seed"]) == seed and r["method"] == "source_only"), None)
            m10 = next((r for r in methods if r["source_device"] == source and int(r["seed"]) == seed and r["method"] == "mean10"), None)
            m100 = next((r for r in methods if r["source_device"] == source and int(r["seed"]) == seed and r["method"] == "mean100"), None)
            mm = next((r for r in methods if r["source_device"] == source and int(r["seed"]) == seed and r["method"] == "cdpa_mmd"), None)
            sd = next((r for r in msum if r["scope"] == "seed_20draw" and r["source_device"] == source and int(r["source_seed"]) == seed), None)
            d = None
            if mm and sd and mm["ntge_stable_step1"] not in ("", None) and sd["stable_mean_censored"] not in ("", None):
                d = float(mm["ntge_stable_step1"]) - float(sd["stable_mean_censored"])
            lines.append("| {} | {} | {} | {} | {} | {} | {} |".format(
                seed, (src or {}).get("ntge_stable_step1", "—"), f(num((sd or {}).get("stable_mean_censored")), 2),
                (m10 or {}).get("ntge_stable_step1", "—"), (m100 or {}).get("ntge_stable_step1", "—"),
                (mm or {}).get("ntge_stable_step1", "—"), "—" if d is None else f"{d:+.1f}"))
        p = pair.get(source, {})
        lines += ["", "pair 60-draw mean1: mean {} / median {} / sd {} / min {} / max {}；stable rate {}。".format(
            f(num(p.get("stable_mean_censored")), 2), f(num(p.get("stable_median_censored")), 2),
            f(num(p.get("stable_std_censored")), 2), p.get("stable_min_censored"), p.get("stable_max_censored"),
            p.get("stable_rate")), ""]
    lines += ["## 4. 方法汇总（3 seeds 均值）", "",
              "| source | method | stable NTGE | first NTGE | GE@5000 | accuracy | ECE | N_total |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for source in SOURCES:
        for method in ("source_only", "mean10", "mean100", "cdpa_mmd"):
            rs = [r for r in methods if r["source_device"] == source and r["method"] == method]
            st = mean([num(r["ntge_stable_step1"]) if r["ntge_stable_step1"] not in ("", None) else 5000 for r in rs])
            fi = mean([num(r["ntge_first_step1"]) if r["ntge_first_step1"] not in ("", None) else 5000 for r in rs])
            lines.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
                source, method, f(st), f(fi), f(mean([num(r["ge5000"]) for r in rs]), 2),
                f(mean([num(r["accuracy"]) for r in rs]), 4), f(mean([num(r["ece_15bin"]) for r in rs]), 4),
                f(mean([num(r["n_total_stable"]) for r in rs]))))
        p = pair.get(source, {})
        lines.append("| {} | mean1(60d) | {} | — | — | — | — | {} |".format(
            source, f(num(p.get("stable_mean_censored")), 2), f(num(p.get("n_total_mean")))))
    lines += ["", "注：mean1 行为 60-draw 汇总，不与 mean10/mean100 的预算控制混同；Source Only 的 target_adapt=0。", ""]
    lines += ["## 5. H1/H2（预注册判据，描述性）", ""]
    for source in SOURCES:
        p = pair.get(source, {})
        h1 = summary.get("H1", {}).get(source, {})
        h2 = summary.get("H2", {}).get(source, {})
        lines.append("- **{} H1**：60-draw mean1 stable NTGE={}，stable rate={}；低于 30 条：{}。".format(
            source, f(num(p.get("stable_mean_censored")), 2), p.get("stable_rate"), h1.get("passes_below_30")))
        lines.append("- **{} H2**：MMD−mean1={:+.1f} 条；N_total 差={:+.1f}；描述性判定={}；逐 seed MMD 更好 {} / mean1 更好 {}。".format(
            source, float(h2.get("delta_stable") or 0), float(h2.get("delta_n_total") or 0), h2.get("verdict"),
            summary["sources"][source].get("seeds_mmd_better"), summary["sources"][source].get("seeds_mean1_better")))
    lines += ["", "## 6. 解释与边界", "",
              "1. C2 只检验 device02/04 作为源设备时的方向性；不能把结论外推到 device06/07 的 MMD 反例。",
              "2. mean1 的 60-draw 分布是重复抽样稳定性，不是 60 个独立训练 seed，也不是 worst-case 上界。",
              "3. MMD 与 mean1 的差值按设备对分别报告；3 seeds 不宣称显著性。",
              "4. 若 MMD 在某个源设备上低于 mean1，只说明该设备对上的描述性差异；不能写成“MMD 普遍改善”。",
              "5. N_total 已计入 25000 条 target_adapt；不能忽略适应成本只比较攻击轨迹数。", ""]
    lines += ["## 7. 产物", "",
              "- results/c2_reverse/c2_source_models.csv、c2_methods_step1.csv、c2_mean_stability.csv、c2_mean_stability_summary.csv、c2_curves.json、c2_summary.json。",
              "- figures/c2_reverse_ge.{png,pdf}、c2_reverse_mean_stability.{png,pdf}、c2_reverse_n_total.{png,pdf}。", ""]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", OUT, len("\n".join(lines)))


if __name__ == "__main__":
    main()
