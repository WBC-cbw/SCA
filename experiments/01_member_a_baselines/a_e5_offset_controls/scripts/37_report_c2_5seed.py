#!/usr/bin/env python3
"""Generate the C2 reverse-device 5-seed report from merged artifacts."""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
A5 = HERE.parent
C5 = A5 / "results/c2_reverse_5seed"
OUT = A5 / "reports/c2_reverse_5seed_report.md"
SOURCES = ("device02", "device04")


def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def read_csv(p):
    with Path(p).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f(x, n=2):
    if x is None or x == "":
        return "-"
    return f"{float(x):.{n}f}"


def yn(b):
    return "是" if b else "否"


def main():
    summary = read_json(C5 / "c2_summary.json")
    srcs = read_csv(C5 / "c2_source_models.csv")
    paired = read_csv(C5 / "c2_paired.csv")
    n_ok = sum(1 for r in srcs if r["status"] == "ok")
    lines = []
    lines += ["# A-E5 C2：device02/04 → device01 反向设备验证（5 seeds）", "",
              "本报告只使用 A-E5 的 C2 反向设备对。旧的 3-seed 文件仍保留在 results/c2_reverse/，5-seed 结果写入 results/c2_reverse_5seed/，不覆盖旧记录。", "",
              "## 1. 目的与预注册规则", "",
              "C2 回答：换用 device02、device04 作为源设备后，(1) 单条 target_adapt 轨迹的全局标量均值去偏是否仍有效；(2) CDPA-MMD 与 mean1 的 attack NTGE 排序是否随源设备和 seed 改变。", "",
              "预注册规则（先于 45/46 结果写入 configs/c2_reverse_5seed_prereg.json）：", "",
              "1. 主指标：step1 stable NTGE，5000 条截尾。",
              "2. mean1：每个设备对 100 draws 报 mean/median/std/min/max/stable 比例。",
              "3. MMD：报 5 个逐 seed 数值，不只报均值。",
              "4. 配对差值 Δ=MMD−mean1，负值表示 MMD 更少轨迹。",
              "5. 近似打平预注册为 |Δ|≤2 条；否则只报 Δ，不强行判 winner。",
              "6. N_total@stable = stable NTGE + target_adapt 使用量（Source=0，mean1=1，mean10=10，mean100=100，MMD=25000）。",
              "7. accuracy/ECE 与 GE 分开解释；accuracy/ECE 只作 5-seed 均值层面的辅助证据。",
              "8. 5 seeds 仍优先报告逐 seed 和效应量；小样本不作 p<0.05 目标。",
              "9. 45/46 之后不再追加 seed，不因为结果不符合预期而继续补 seed。", "",
              "## 2. 实验范围与计数", "",
              "- 设备对：device02→device01、device04→device01；目标固定 device01。",
              "- 新增 seeds：45、46；已有 42/43/44 不重跑。",
              "- 新增训练：2 源设备 × 2 seeds 的源模型 = 4 个；2 设备对 × 2 seeds 的 CDPA-MMD = 4 个；合计 8 个训练 run，全部 status=ok。",
              "- 新增 mean1 重复抽样：2 设备对 × 2 seeds × 20 draws = 80 次推理（独立预测）。",
              "- 新增其他目标攻击集预测：Source Only 4、mean10 4、mean100 4、CDPA-MMD 4，合计 16 条预测记录；Source/MMD 直接复用训练产物，mean10/mean100 复用源模型预测，均不计入独立推理。",
              "- 5-seed 全矩阵目标攻击集预测记录：mean1 200 draws + Source 10 + mean10 10 + mean100 10 + MMD 10 = 240 条；其中 mean1 是每设备对 100 draws，不是 100 个训练 seed。",
              "- 3-seed 旧矩阵：mean1 120 + Source 6 + mean10 6 + mean100 6 + MMD 6 = 144 条；上一轮完成汇报曾简写成 138 次推理，本报告拆开计数，不再使用单一 138 口径。", "",
              "数据划分：源设备 X_train 前 20000 为 source_train，后 5000 为 source_val；device01 X_train 全部 25000 为 target_adapt（只用 X）；device01 X_attack 5000 为 target_attack（Y 仅评估）。源归一化只用该源设备 source_train 的 mean/std；源模型训练不接触 device01。", "",
              "源模型全部达到既有 status=ok 标准（final_val_acc≥0.20 且源攻击集 stable GE=0）：{} / 10。".format(n_ok), ""]

    lines += ["## 3. 5-seed 结果", ""]
    for source in SOURCES:
        p = summary["sources"][source]
        m1 = p["mean1"]
        mmd = p["mmd"]
        lines += [f"### {source} → device01", "",
                  "| 项目 | 数值 |", "|---|---:|",
                  f"| mean1（100 draws）mean / median | {f(m1['stable_mean_censored'])} / {f(m1['stable_median_censored'])} |",
                  f"| mean1 100-draw sd / min / max | {f(m1['stable_std_censored'])} / {m1['stable_min_censored']} / {m1['stable_max_censored']} |",
                  f"| mean1 stable 比例 | {m1['n_stable']}/{m1['n_draws']} |",
                  f"| MMD 5 seeds | {' / '.join(str(x) for x in mmd['per_seed'])} |",
                  f"| MMD mean / sd | {f(mmd['stable_mean_censored'])} / {f(mmd['stable_sd_censored'])} |",
                  f"| Δ=MMD−mean1 | {f(p['delta_stable_mmd_minus_mean1'])} |",
                  f"| 近似打平（abs(Δ)≤2） | {yn(p['approx_tie_abs_delta_le_2'])} |",
                  f"| 逐 seed MMD 胜 / mean1 胜 / 平 | {p['seeds_mmd_better']} / {p['seeds_mean1_better']} / {p['seeds_tied']} |",
                  f"| 逐 seed Δ mean / sd | {f(p['seed_delta_mean'])} / {f(p['seed_delta_sd'])} |",
                  f"| N_total：mean1 / MMD | {f(m1['n_total_mean'])} / {f(mmd['n_total_stable_mean'])} |",
                  f"| accuracy：mean1 / MMD | {f(m1['accuracy_mean'], 4)} / {f(mmd['accuracy_mean'], 4)} |",
                  f"| ECE：mean1 / MMD | {f(m1['ece_mean'], 4)} / {f(mmd['ece_mean'], 4)} |", ""]
    lines += ["### 3.1 其他控制方法（5 seeds 均值）", "",
              "| 设备对 | Source Only | mean10 | mean100 | MMD |", "|---|---:|---:|---:|---:|"]
    for source in SOURCES:
        o = summary["sources"][source]["other_methods"]
        lines.append("| {} → device01 | {} | {} | {} | {} |".format(
            source, f(o["source_only"]["stable_mean"]), f(o["mean10"]["stable_mean"]),
            f(o["mean100"]["stable_mean"]), f(o["cdpa_mmd"]["stable_mean"])))
    lines += ["", "N_total 仍按 stable NTGE + target_adapt 计；mean1 的 1 条适应轨迹与 MMD 的 25000 条适应轨迹不可省略。", ""]

    lines += ["### 3.2 逐 seed 配对表", "",
              "| 设备对 | seed | MMD | mean1（20 draws 均值） | Δ | MMD N_total | mean1 N_total |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for r in paired:
        lines.append("| {} | {} | {} | {} | {} | {} | {} |".format(
            r["source_device"], r["seed"], r["mmd_stable"], f(r["mean1_20draw_mean"]),
            f(r["delta_mmd_minus_mean1"]), r["mmd_n_total"], f(r["mean1_n_total"], 1)))
    lines += [""]

    lines += ["## 4. 与 3-seed 结果相比", "",
              "| 设备对 | 3-seed mean1 | 3-seed MMD | 3-seed Δ | 5-seed mean1 | 5-seed MMD | 5-seed Δ |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    ref = summary["three_seed_reference"]
    for source in SOURCES:
        r = ref[source]
        p = summary["sources"][source]
        lines.append("| {} | {} | {} | {} | {} | {} | {} |".format(
            source, f(r["mean1"]), f(r["mmd"]), f(r["delta"]),
            f(p["mean1"]["stable_mean_censored"]), f(p["mmd"]["stable_mean_censored"]),
            f(p["delta_stable_mmd_minus_mean1"])))
    lines += ["", "3-seed 数值来自冻结的 results/c2_reverse/，未重算、未改写；5-seed 数值来自 results/c2_reverse_5seed/。", "",
              "两个变化必须保留：device02 的 H1 从 3-seed 的 False 变成 5-seed 的 True，但 100-draw 分布同时包含 s42=55.8 与 s46=7.55 两端，均值仍受 seed 组成影响；device04 的 3-seed 近似打平（-0.13）在 5-seed 变成 +3.49，且逐 seed 为 3 胜 2 负，不能称稳定方向。", ""]

    lines += ["## 5. 六个必须回答的问题", ""]
    for source in SOURCES:
        p = summary["sources"][source]
        m1 = p["mean1"]
        mmd = p["mmd"]
        lines += [f"### {source} → device01", "",
                  f"1. mean1 100-draw 均值是否低于 30？{yn(p['H1_mean1_below_30'])}（{f(m1['stable_mean_censored'])}）。",
                  f"2. MMD 均值是否低于 mean1？{yn(p['delta_stable_mmd_minus_mean1'] < 0)}（Δ={f(p['delta_stable_mmd_minus_mean1'])}；逐 seed {p['seeds_mmd_better']} 胜 / {p['seeds_mean1_better']} 负 / {p['seeds_tied']} 平）。",
                  f"3. 是否近似打平？{yn(p['approx_tie_abs_delta_le_2'])}（|Δ|≤2 规则；若否则只报差值）。",
                  f"4. 方差：mean1 100-draw sd={f(m1['stable_std_censored'])}；MMD 5-seed sd={f(mmd['stable_sd_censored'])}；逐 seed Δ sd={f(p['seed_delta_sd'])}。",
                  f"5. N_total 是否 mean1 明显占优？{yn(p['delta_n_total_mmd_minus_mean1'] > 0)}（mean1 {f(m1['n_total_mean'])} vs MMD {f(mmd['n_total_stable_mean'])}；差 {f(p['delta_n_total_mmd_minus_mean1'])}）。",
                  "6. 5-seed 是否改变“C2 只能作描述性证据”的判断？仍只能描述性：设备对只有 2 个、目标固定 device01，且逐 seed 符号/幅度仍需保留；5 seeds 只增加稳定性描述，不构成跨设备总体推断。", ""]
    lines += ["## 6. 结论与边界", "",
              "可以写的：", "",
              "1. MMD 相对同预算 λ=0 能明显缓解预测坍塌（既有 d06/d07 对照，本轮不复跑）。",
              "2. mean1 在 N_total 上具有明显优势，因为只使用 1 条 target_adapt 轨迹。",
              "3. MMD 与 mean1 的相对 attack NTGE 表现具有设备对和 seed 依赖性；C2 的逐 seed 反转必须保留。",
              "4. C2 的 5-seed 结果只覆盖 device02/04→device01，不能替代 d06/d07 的 λ=0 反例，也不能外推为所有设备对。", "",
              "不能写的：", "",
              "- 不能写“MMD 在所有设备上稳定胜出”或“mean1 普遍最优”。",
              "- 不能把 100 draws 写成 100 个独立训练 seed，也不能把 5-seed 均值当成跨设备总体效应。",
              "- 不能用 C2 解释或覆盖 d06/d07 的负迁移/λ=0 结论。",
              "- accuracy/ECE 只能作为 5-seed 均值层面的辅助描述，不能写成每个 seed 都改善。", "",
              "## 7. 产物", "",
              "- results/c2_reverse_5seed/c2_source_models.csv（10 个源模型）",
              "- results/c2_reverse_5seed/c2_methods_step1.csv（4 个目标攻击集方法 × 2 设备对 × 5 seeds = 40 行；mean1 的 200 draws 另表）",
              "- results/c2_reverse_5seed/c2_mean_stability.csv（200 draws）",
              "- results/c2_reverse_5seed/c2_mean_stability_summary.csv（100-draw 与 20-draw 两层）",
              "- results/c2_reverse_5seed/c2_paired.csv（10 个逐 seed 配对）",
              "- results/c2_reverse_5seed/c2_summary.json",
              "- results/c2_reverse_5seed/c2_curves.json",
              "- figures/c2_reverse_5seed_ge.{png,pdf}、figures/c2_reverse_5seed_paired.{png,pdf}、figures/c2_reverse_5seed_n_total.{png,pdf}", "",
              "预注册配置：configs/c2_reverse_5seed_prereg.json。", ""]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("REPORT_OK", OUT, OUT.stat().st_size)


if __name__ == "__main__":
    main()
