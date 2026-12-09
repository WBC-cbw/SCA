# A-E5 C2：device02/04 → device01 反向设备验证

> **历史说明（后补）**：本文记录 C2 的 3-seed 阶段。后续已定向补 seeds 45/46，5-seed 结果为 device02→device01 MMD 9.80 vs mean1 28.00（4 胜 1 负），device04→device01 16.20 vs 12.71（3 胜 2 负）；本文 d04 的 −0.13“近似打平”没有在 5-seed 保持。5-seed 的完整报告见 `reports/c2_reverse_5seed_report.md`。本文正文与 3-seed 数值保留，不删除、不改写。

## 1. 目的与设置

只回答两个问题：(1) 换用 device02、device04 作为源设备后，目标全局标量均值去偏是否仍有效；(2) MMD 相对 mean 控制的收益是否随源—目标设备对改变。
C2 的目标固定为 device01；不能用它复现 device06/07 的 MMD 反例，也不能替代那组反例复核。

- 设备对：device02→device01、device04→device01。
- 每个源设备：source_train=源 X_train 前 20000，source_val=后 5000；target_adapt=device01 X_train 全部 25000（只用 X）；target_attack=device01 X_attack 5000。
- 源归一化只用该源设备自己的 source_train mean/std，未套用 device01 统计量。
- 训练：2 源 × 3 seeds = 6 个源模型；2 设备对 × 3 seeds = 6 个 CDPA-MMD；共 12 个训练 run。
- 目标攻击集预测计数（3-seed 阶段，统一口径）：mean1 重复抽样 120 次 + Source Only 6 次 + mean10 6 次 + mean100 6 次 + CDPA-MMD 6 次 = **144 次**。其中 Source Only 与 CDPA-MMD 的预测直接复用训练产物，不是新增的独立推理；不能把 138 与 144 同时当作总数。5-seed 全矩阵为 **240 次**（mean1 200 + Source 10 + mean10 10 + mean100 10 + CDPA-MMD 10），训练累计 20 run。
- 统一 step1、5000 条截尾、first/stable NTGE、N_total@stable；3 seeds 只作描述性统计。

## 2. 源模型（反向源设备，同域训练）

| source | seed | status | val acc | source attack acc | source stable NTGE | train s |
|---|---:|---|---:|---:|---:|---:|
| device02 | 42 | ok | 0.421 | 0.421 | 5 | 127.4 |
| device02 | 43 | ok | 0.395 | 0.392 | 12 | 121.7 |
| device02 | 44 | ok | 0.521 | 0.522 | 7 | 125.3 |
| device04 | 42 | ok | 0.505 | 0.505 | 8 | 133.8 |
| device04 | 43 | ok | 0.413 | 0.429 | 8 | 128.3 |
| device04 | 44 | ok | 0.457 | 0.462 | 11 | 129.6 |

源模型 status=ok 的条件是 final_val_acc≥0.20 且源攻击集达到 stable GE=0；未达标的模型不会进入正式适应。

## 3. 逐设备对结果（stable NTGE，step1）

### device02 → device01

| seed | Source | mean1(60d mean) | mean10 | mean100 | CDPA-MMD | MMD−mean1 |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 285 | 55.80 | 58 | 56 | 5 | -50.8 |
| 43 | 1488 | 26.70 | 31 | 30 | 9 | -17.7 |
| 44 | 278 | 18.90 | 29 | 9 | 27 | +8.1 |

pair 60-draw mean1: mean 33.80 / median 30.00 / sd 18.08 / min 7 / max 68；stable rate 1.0。

### device04 → device01

| seed | Source | mean1(60d mean) | mean10 | mean100 | CDPA-MMD | MMD−mean1 |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 33 | 11.45 | 9 | 9 | 30 | +18.6 |
| 43 | 33 | 11.10 | 9 | 9 | 9 | -2.1 |
| 44 | 33 | 20.85 | 29 | 18 | 4 | -16.9 |

pair 60-draw mean1: mean 14.47 / median 10.00 / sd 8.36 / min 7 / max 40；stable rate 1.0。

## 4. 方法汇总（3 seeds 均值）

| source | method | stable NTGE | first NTGE | GE@5000 | accuracy | ECE | N_total |
|---|---|---:|---:|---:|---:|---:|---:|
| device02 | source_only | 683.7 | 17.7 | 0.00 | 0.1446 | 0.7103 | 683.7 |
| device02 | mean10 | 39.3 | 25.0 | 0.00 | 0.3366 | 0.1895 | 49.3 |
| device02 | mean100 | 31.7 | 24.3 | 0.00 | 0.3525 | 0.1694 | 131.7 |
| device02 | cdpa_mmd | 13.7 | 6.3 | 0.00 | 0.4611 | 0.0783 | 25013.7 |
| device02 | mean1(60d) | 33.80 | — | — | — | — | 34.8 |
| device04 | source_only | 33.0 | 9.7 | 0.00 | 0.2919 | 0.4762 | 33.0 |
| device04 | mean10 | 15.7 | 12.7 | 0.00 | 0.4287 | 0.0863 | 25.7 |
| device04 | mean100 | 12.0 | 8.7 | 0.00 | 0.4195 | 0.0977 | 112.0 |
| device04 | cdpa_mmd | 14.3 | 7.3 | 0.00 | 0.4239 | 0.1013 | 25014.3 |
| device04 | mean1(60d) | 14.47 | — | — | — | — | 15.5 |

注：mean1 行为 60-draw 汇总，不与 mean10/mean100 的预算控制混同；Source Only 的 target_adapt=0。

## 5. H1/H2（预注册判据，描述性）

- **device02 H1**：60-draw mean1 stable NTGE=33.80，stable rate=1.0；低于 30 条：False。
- **device02 H2**：MMD−mean1=-20.1 条；N_total 差=+24978.9；描述性判定=mmd_lower；逐 seed MMD 更好 2 / mean1 更好 1。
- **device04 H1**：60-draw mean1 stable NTGE=14.47，stable rate=1.0；低于 30 条：True。
- **device04 H2**：MMD−mean1=-0.1 条；N_total 差=+24998.9；|Δ|≤2，描述性判定=**近似打平**；逐 seed MMD 更好 2 / mean1 更好 1。

## 6. 解释与边界

1. C2 只检验 device02/04 作为源设备时的方向性；不能把结论外推到 device06/07 的 MMD 反例。
2. mean1 的 60-draw 分布是重复抽样稳定性，不是 60 个独立训练 seed，也不是 worst-case 上界。
3. MMD 与 mean1 的差值按设备对分别报告；3 seeds 不宣称显著性。
4. 若 MMD 在某个源设备上低于 mean1，只说明该设备对上的描述性差异；不能写成“MMD 普遍改善”。device04→device01 的 14.33 vs 14.47 只能称近似打平，不写“稳定胜出”。
5. C2 的 accuracy/ECE 差异只在 3 seeds 均值层面成立，不能写成每个 seed 都改善。
6. 排名变化不能主要归因于 MMD 自身不稳定：mean1 的效果依赖源设备，MMD 的逐 seed 方差同样较大（device02 为 5/9/27），排名由两者共同造成。
7. N_total 已计入 25000 条 target_adapt；不能忽略适应成本只比较攻击轨迹数。

## 7. 产物

- results/c2_reverse/c2_source_models.csv、c2_methods_step1.csv、c2_mean_stability.csv、c2_mean_stability_summary.csv、c2_curves.json（聚合）、c2_curves_full.json.gz（120 draw 原始曲线）、c2_mean1_curves.json、c2_summary.json。
- figures/c2_reverse_ge.{png,pdf}、c2_reverse_mean_stability.{png,pdf}、c2_reverse_n_total.{png,pdf}。
- scripts/21–26、c2_common.py；训练 12 run；3-seed 阶段目标攻击集预测 144 次（120 mean1 + 6 Source + 6 mean10 + 6 mean100 + 6 MMD），其中 Source/MMD 为训练产物。
