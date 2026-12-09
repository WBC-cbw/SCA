# A-E5 C2：device02/04 → device01 反向设备验证

## 1. 目的与设置

只回答两个问题：(1) 换用 device02、device04 作为源设备后，目标全局标量均值去偏是否仍有效；(2) MMD 相对 mean 控制的收益是否随源—目标设备对改变。
C2 的目标固定为 device01；不能用它复现 device06/07 的 MMD 反例，也不能替代那组反例复核。

- 设备对：device02→device01、device04→device01。
- 每个源设备：source_train=源 X_train 前 20000，source_val=后 5000；target_adapt=device01 X_train 全部 25000（只用 X）；target_attack=device01 X_attack 5000。
- 源归一化只用该源设备自己的 source_train mean/std，未套用 device01 统计量。
- 训练：2 源 × 3 seeds = 6 个源模型；2 设备对 × 3 seeds = 6 个 CDPA-MMD；共 12 个训练 run。
- 推理：每个源×seed 的 Source Only、mean10、mean100 各 1 次（18 次），mean1 20 draws（120 次），合计 138 次推理。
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
- **device04 H2**：MMD−mean1=-0.1 条；N_total 差=+24998.9；描述性判定=mmd_lower；逐 seed MMD 更好 2 / mean1 更好 1。

## 6. 解释与边界

1. C2 只检验 device02/04 作为源设备时的方向性；不能把结论外推到 device06/07 的 MMD 反例。
2. mean1 的 60-draw 分布是重复抽样稳定性，不是 60 个独立训练 seed，也不是 worst-case 上界。
3. MMD 与 mean1 的差值按设备对分别报告；3 seeds 不宣称显著性。
4. 若 MMD 在某个源设备上低于 mean1，只说明该设备对上的描述性差异；不能写成“MMD 普遍改善”。
5. N_total 已计入 25000 条 target_adapt；不能忽略适应成本只比较攻击轨迹数。

## 7. 产物

- results/c2_reverse/c2_source_models.csv、c2_methods_step1.csv、c2_mean_stability.csv、c2_mean_stability_summary.csv、c2_curves.json（聚合）、c2_curves_full.json.gz（120 draw 原始曲线）、c2_mean1_curves.json、c2_summary.json。
- figures/c2_reverse_ge.{png,pdf}、c2_reverse_mean_stability.{png,pdf}、c2_reverse_n_total.{png,pdf}。
- scripts/21–26、c2_common.py；训练 12 run、推理 138 次。
