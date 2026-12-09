# 论文 v0.2 证据包：偏移类型决定“简单基线”是否有效

> 状态：A-E5 证据整理，2026-12-09 更新（device05–08 已补 240 次重复；C2 反向实验已完成 3+5 seeds；d06/d07 λ=0 对照已完成）。除 C2 的 seeds 45/46 定向补充外，其余实验为 3 seeds；C2 的 5 seeds 也只作描述性统计，不做显著性宣称。所有数字来自本仓库归档结果；XMEGA 为 9 类 HW，ASCAD 为 256 类 ID，二者 NTGE 不可横比。

## 0. 可直接写进摘要的五条

1. **真实 XMEGA 设备对的主要退化可由一个全局标量 DC 偏置解释**：device01→{02,04,05,06,07,08} 的 offset 为 −0.337～+0.665 个源域标准差；Source Only 的 stable NTGE 为 282.7/1660.7 或在 5000 条内无 GE=0；只用 1 条 target_adapt 轨迹估计全局均值、不做训练，六个目标都恢复到 stable NTGE 6.33–27.0（N_total 7.33–28.0）。
2. **CDPA-MMD 的收益是目标依赖的，不是稳定的数量级收益**：在 device02/04 上它相对 1 条均值把 stable NTGE 从 24.6/27.0 降到 10.3/10.7，accuracy 从 21–35% 提到 50–53%、ECE 从 0.16–0.29 降到 0.025–0.040；device05 只有 14.67 vs 16.97（accuracy .491 vs .394）；device06 9.0 vs 6.33、device07 24.0 vs 22.12、device08 16.33 vs 15.50（略差 0.83，见 2.4；d05–08 为 60 draw 均值）；C2 反向（5 seeds）d02→01 为 9.8 vs 28.0（Δ −18.2，4/5 seeds MMD 更低）、d04→01 为 16.2 vs 12.7（Δ +3.5，但 3/5 seeds MMD 更低，方向不稳定）。但 d06/d07 的同预算 λ=0 为 156/920，MMD 6/6 更好。因此不能把它写成“普遍比均值更强”，也不能写成“MMD 相对无 MMD 训练负迁移”。
3. **ASCAD 的 desync 偏移不是全局 DC**：均值/仿射去偏最多把 GE@10000 从 22.7/23.0 降到 6.0/14.67，16 个配置中 stable GE=0 为 0 个；因此“1 条均值”不能替代平移增广/MMD。
4. **ASCAD 上增广与 MMD 互补，2×2 对照使用 3 seeds**：desync50 的 Source/MMD/Aug/Aug+MMD stable NTGE 为 10000/6333/3233/1933；desync100 为 10000/9233/9967/1333。**Aug+MMD 在两档均为 3/3 稳定 GE=0；Source Only 两档均为 0/3，MMD only 与 Aug only 在 desync100 上均为 1/3。稳定性并不一致，不能概括为全部配置都稳定。**
5. **不存在一个跨偏移类型的“万能简单基线”**：XMEGA 偏置型优先目标均值校正，ASCAD 位置型优先平移增广+MMD；复杂 UDA 必须在 N_total 口径下证明相对这些简单基线的净收益。

## 1. 问题与证据边界

论文 v0.1 的主张是“条件对抗 + 熵权重可跨设备保持类别结构”。A-E4 在 XMEGA 上已经发现：Source Only 在真实设备上 accuracy 只有 3% 左右；CDPA-MMD、DANN、CDAN-SCA full 在 device02/04 上打平；而一个不训练的目标均值校正就能把 GE 拉到 10–27。A-E5 的任务不是再改 CDAN-SCA，而是把“偏移类型”变成可复核的证据：

- 真实 XMEGA 的退化是整体幅度/偏置，还是位置/噪声？
- 1 条 target_adapt 轨迹估均值是否稳定？最坏能坏到哪里？
- CDPA-MMD 相对 1 条均值还有没有 key rank 收益？如果没有，它还有什么价值？
- ASCAD 的 desync50/100 为什么不能用同一种简单基线解决？

证据边界：

- XMEGA 只有 device01→{02,04,05,06,07,08} 六个有向设备对；device03 未进入矩阵，因此不是“8 台全面验证”。
- XMEGA 目标是 9 类 HW；ASCAD 是 256 类 ID；NTGE 数字不能直接比大小。
- 除 C2 的 seeds 45/46 定向补充外，主实验为 3 seeds（42/43/44）；device02/04 和 device05–08 的 1 条均值均有 20 次随机抽样 × 3 seed = 60 draw（device05–08 共 240 次推理）。C2 的 mean1 为 100 draw（20 × 5 seeds）。60/100 draw 都是重复抽样分布，不是独立训练 seed，也不是 worst-case 上界。
- 所有 target_adapt 的 Y 未参与训练、模型选择或超参调整；均值预算 n 只决定用前 n 条，不按 GE 挑。

## 2. XMEGA：偏置型偏移

### 2.1 数据与协议

8 个设备包均为 `X_train (25000,500) float32`、`X_attack (5000,500)`、`Y` 为 `HW(Sbox[p xor key])` 9 类（0–8）。A-E4 逐设备暴力搜 key 并验证 train/attack 标签匹配率 1.0；device01–08 的 key 分别为 1–8。本实验 source=device01：`source_train` 前 20000 条带标签，`source_val` 后 5000 条只监控；`target_adapt` 为目标 X_train 全 25000 条、只用 X；`target_attack` 为目标 X_attack 5000 条、Y 只评估。target_adapt 与 target_attack 不重叠。

XMEGA 输入使用源域统计量：`x' = (x - mu_source_train) / sd_source_train`；均值控制为 `x' = (x - mu_t) / sd_source_train`，其中 `mu_t = float(target_adapt_X[:n].mean())` 是 1 个全局标量，不是 500 点向量，也不是逐轨迹归一化。仿射控制把 `sd_source_train` 换成 `sd_t`。

### 2.2 Source Only 与设备偏移

| 目标 | offset / source sd | 原始平均波形相关 | 去均值后相关 | 最佳时移 | 标签 JS | Source stable NTGE | 1 条均值 stable NTGE（60 draw） |
|---|---:|---:|---:|---:|---:|---:|---:|
| device02 | −0.337 | 0.768 | 0.770 | −1 | 1.14e−4 | 282.7 | 24.6（20 draw 均值） |
| device04 | −0.368 | −0.112 | 0.811 | −11 | 7.73e−5 | 1660.7 | 27.0（20 draw 均值） |
| device05 | +0.539 | 0.422 | 0.924 | −4 | 1.56e−4 | >5000（无 GE=0） | 16.97（60 draw） |
| device06 | +0.639 | 0.872 | 0.950 | +1 | 2.42e−5 | >5000（无 GE=0） | 6.33（60 draw） |
| device07 | +0.665 | 0.756 | 0.845 | +1 | 5.68e−5 | >5000（无 GE=0） | 22.12（60 draw） |
| device08 | +0.606 | 0.933 | 0.933 | 0 | 8.74e−5 | >5000（无 GE=0） | 15.50（60 draw） |

要点：

- 六个设备对的 |offset| 为 0.34–0.67 个源域标准差；去均值后平均波形相关为 0.77–0.95，其中 device04/05/06/07 明显提升，device02 仅小幅变化，device08 基本不变。
- 标签分布几乎相同（JS 2.4e−5～1.56e−4），排除“标签定义/类别结构变化”作为主因。
- 最佳时移在 −11～+1 个采样点；device04 有时移，但它的 1 条均值去偏仍把 stable NTGE 从 1660.7 降到 27.0。
- device05–08 的 Source Only 在 5000 条内无稳定 GE=0，top1 类别占比 0.775–0.999（严重坍塌）；device02/04 只是靠 5000 条聚合才在 283/1661 条触底，单轨迹 accuracy 仍约 3.1%。

### 2.3 1 条 target_adapt 轨迹的稳定性

device02/04 每个 target × seed 随机抽 20 条 target_adapt 轨迹，独立估均值并推理：

| target | seed | mean | median | sd | min–max |
|---|---:|---:|---:|---:|---:|
| device02 | 42 | 28.3 | 28 | 1.22 | 27–33 |
| device02 | 43 | 17.25 | 19 | 2.45 | 14–19 |
| device02 | 44 | 28.2 | 29 | 3.46 | 19–31 |
| device02 | all 60 | 24.58 | 28 | 5.80 | 14–33 |
| device04 | 42 | 36.3 | 34 | 11.13 | 21–67 |
| device04 | 43 | 19.55 | 20 | 5.03 | 9–34 |
| device04 | 44 | 25.05 | 20.5 | 6.75 | 20–34 |
| device04 | all 60 | 26.97 | 21 | 10.59 | 9–67 |

60/60 draw 都达到 stable GE=0；最差是 device04 seed42 的 67 条，仍远低于 Source Only 的 1660.7。

device05–08 的 240 次重复（每 target 60 draw，step1）如下：

| target | mean | median | sd | min–max | stable |
|---|---:|---:|---:|---:|---:|
| device05 | 16.967 | 18 | 1.677 | 14–18 | 60/60 |
| device06 | 6.333 | 5 | 2.549 | 5–20 | 60/60 |
| device07 | 22.117 | 23 | 2.532 | 7–23 | 60/60 |
| device08 | 15.500 | 17 | 3.089 | 12–25 | 60/60 |

240/240 stable GE=0，0 censored；这是重复抽样稳定性，不是 240 个独立训练 seed，也不是 worst-case 上界。旧 first-trace 值 16.33/5.0/17.0/17.0 只作历史对照。

### 2.4 CDPA-MMD 在真实设备上的剩余收益

| 目标 | mean1 stable（60 draw） | MMD stable | Δ（MMD−mean1） | mean1 acc/ECE（首条） | MMD acc/ECE | MMD N_total |
|---|---:|---:|---:|---:|---:|---:|
| device05 | 16.97 | 14.67 | −2.30 | .2957 / .1919 | .4910 / .0521 | 25014.7 |
| device06 | 6.33 | 9.00 | +2.67 | .5125 / .0513 | .4680 / .0734 | 25009.0 |
| device07 | 22.12 | 24.00 | +1.88 | .4849 / .0314 | .4911 / .0476 | 25024.0 |
| device08 | 15.50 | 16.33 | +0.83 | .4178 / .0698 | .4603 / .0828 | 25016.3 |

在 **device01 作为源设备的初始设备对**（device01→device02/04）中，MMD 的 stable NTGE 为 10.3/10.7，60-draw mean1 为 24.6/27.0（Δ −14.3/−16.3）；这是该两个初始对的描述性结果，不能外推到反向对。**C2 反向设备对（5 seeds；seeds 45/46 为定向补充）**：device02→device01 的 MMD 为 5/9/27/4/4，均值 9.80；mean1 为 100 draws，均值 28.00、median 30、sd 17.49、min 6、max 68；Δ −18.20，逐 seed 4 胜 1 负。device04→device01 的 MMD 为 30/9/4/9/29，均值 16.20；mean1 为 12.71、median 9、sd 7.21、min 7、max 40；Δ +3.49，逐 seed 3 胜 2 负，|Δ|>2，不能称近似打平。C2 的 accuracy/ECE 只在 5-seed 均值层面：d02 MMD .4772/.0667 vs mean1 .3690/.1587，d04 .4304/.0974 vs .3951/.1204；不能写成每个 seed 都改善。3-seed 的 d04 −0.13“近似打平”在 5-seed 变为 +3.49，说明该打平不稳定；d02 的 H1 也从 3-seed 的 False 变为 5-seed 的 True（28.00<30），但 100-draw 分布横跨 6–68，均值仍受 seed 组成影响。新设备上：d05 小幅更好（14.67 vs 16.97），d06/d07 更差（9.0 vs 6.33、24.0 vs 22.12），d08 略差（16.33 vs 15.50，Δ **+0.83**）。device01→05–08 的 12 个 MMD run 都是 3/3 稳定 GE=0，但 N_total 为 25009–25024，而 mean1 的 N_total 只有 7.33–23.12；1–4 条 key-rank 差异被 2.5 万条适应预算淹没。结论：MMD 不是“比 1 条均值更强”的通用简单基线；device01 初始对 d02/d04 的收益不能外推到 C2 反向对或 05–08；C2 的 d02 方向较一致、d04 仍随 seed 反转。

同预算 λ=0 对照（同 checkpoint、同 25000 条 target_adapt、同 75 epoch，只把 λ_MMD 从 0.1 改为 0）：d06 的 λ=0 stable 为 324/31/113（mean 156），d07 为 2276/182/302（mean 920）；MMD 为 9.0/24.0，6/6 个 seed 都是 λ=0 更差（差 22–2251 条）。λ=0 的 target top1 占比 0.72–1.00、accuracy 0.19–0.31，说明去掉 MMD 后会严重单类坍塌。因此 MMD 至少抑制了坍塌；但仍未追上 mean1（d06 6.33、d07 22.12）。

注：上表 accuracy/ECE 是 MMD 与 3 个固定首条 mean1 的对照（与 `reports/followup_mmd_anomaly.md` 一致）；60-draw mean1 的 accuracy/ECE 为 d05 .394/.103、d06 .466/.040、d07 .443/.054、d08 .454/.045。两种 mean1 定义不能混用。

### 2.5 device02/04 的方法对照

| 方法 | d02 stable NTGE | d02 accuracy | d02 ECE | d04 stable NTGE | d04 accuracy | d04 ECE |
|---|---:|---:|---:|---:|---:|---:|
| Source Only | 282.7 | 0.0316 | 0.4217 | 1660.7 | 0.0310 | 0.4194 |
| CDPA-MMD | 10.3 | 0.5078 | 0.0402 | 10.7 | 0.5293 | 0.0252 |
| DANN | 9.3 | 0.5217 | 0.0275 | 10.7 | 0.5041 | 0.0311 |
| CDAN-SCA full | 10.0 | 0.5053 | 0.0490 | 13.0 | 0.4966 | 0.0691 |
| Shift aug only | 117.7 | 0.2802 | 0.3554 | 153.0 | 0.0246 | 0.5342 |
| Shift aug + MMD | 32.7 | 0.2959 | 0.1863 | 25.3 | 0.3819 | 0.1036 |

在 device02/04 上，CDPA-MMD、DANN、CDAN-SCA full 三者 stable NTGE 为 9–13 条，差距 ≤4 条；DANN 不再劣于 CDPA，CDAN-SCA 也没有优势。仅平移增广在 XMEGA 上反而弱且不稳定（d04 accuracy 2.5%）；增广+MMD 比仅增广好，但仍不如纯 MMD。

## 3. ASCAD：位置型偏移

### 3.1 增广与 MMD 的 2×2

| 目标 | Source Only | MMD only | Aug only | Aug + MMD |
|---|---:|---:|---:|---:|
| desync50 | 10000 (0/3) | 6333 (3/3) | 3233 (3/3) | 1933 (3/3) |
| desync100 | 10000 (0/3) | 9233 (1/3) | 9967 (1/3) | 1333 (3/3) |

表内为 stable NTGE（截尾 10000），括号为 3 seed 中稳定 GE=0 的个数。desync50 上增广是主增益、MMD 是加分项；desync100 上缺一不可。该 2×2 来自 `06_integrated_paper` 的统一复核，覆盖四组合 × 2 shift × 3 seeds；其中 6 个仅增广、关闭 MMD 的 run 为新增，其余复用既有结果。A-E5 引用该统一口径，未重训。

### 3.2 均值/仿射去偏不足以解决 ASCAD

| 配置 | d50 GE@10000 | d50 stable | d100 GE@10000 | d100 stable |
|---|---:|---:|---:|---:|
| Source Only | 22.67 | 无 | 23.00 | 无 |
| mean 1 | 100.67 | 无 | 42.33 | 无 |
| mean 10 | 24.00 | 无 | 20.67 | 无 |
| mean 100 | 11.00 | 无 | 16.67 | 无 |
| mean 500 | 6.00 | 无 | 15.33 | 无 |
| mean 45000 | 9.33 | 无 | 16.33 | 无 |
| affine 1 | 111.33 | 无 | 38.67 | 无 |
| affine 45000 | 6.00 | 无 | 14.67 | 无 |

16 个配置中 stable GE=0 为 0 个；最好的 d50 mean 500/affine 45000 与 d100 affine 45000 仍只有 GE@10000 6.0/14.67。均值 1 条在 ASCAD 上反而最差（100.67/42.33），说明单条轨迹估的全局均值不能替代位置对齐。

### 3.3 机制对照

XMEGA 的偏移主要表现为全局 DC 偏置：offset 0.34–0.67 sd、去均值后相关为 0.77–0.95、lag 最多 −11；减去 1 个标量即可恢复 GE。ASCAD desync 是去同步造成的采样点平移，均值/仿射不改变时间对齐，所以不能恢复 GE=0；增广通过随机平移提高模型的平移鲁棒性，MMD 再补偿残余分布差。desync50 上增广是主增益、MMD 是加分项，desync100 上两者缺一不可。

## 4. 两类偏移的对照

| 维度 | XMEGA | ASCAD desync50/100 |
|---|---|---|
| 主要偏移 | 全局 DC 偏置（部分含小 lag/形状差） | 去同步造成的采样点平移 |
| Source Only | d02/04 accuracy 约 3.1%，stable 283/1661；d05–08 在 5000 条内无 stable | GE@10000 22.7/23.0；无 stable |
| 1 条均值 | 6.33–22.12 条（60 draw）；d02/04 为 24.6/27.0；N_total 7.33–28 | d50 GE@10000=100.67，d100=42.33；无 stable |
| MMD | stable NTGE 9–24；accuracy/ECE 仅在 d02/04 明显改善，其他目标不一致；同预算 λ=0 为 156/920，MMD 6/6 更好但仍不及 mean1 | d50 6333；d100 9233 |
| 增广 | 仅增广弱且不稳定 | desync50 增广主增益；desync100 增广+MMD 缺一不可 |
| 最合适的简单基线 | 目标全局均值校正 | 平移增广与 MMD 按偏移强度组合 |

## 5. 可以写进论文的结论

1. 跨设备退化必须先分型：XMEGA 的全局 DC 偏置用 1 个标量即可大幅恢复 GE；ASCAD 的 desync 不能。
2. 在 device01 作为源设备的初始对 device02/04 上，CDPA-MMD 相对 1 条均值进一步降低 key rank；在 3 seeds 均值层面也改善单轨迹 accuracy/ECE，但不能写成每个 seed 都改善。C2 反向对 5 seeds 中，device02→device01 的 MMD 仍更低（9.8 vs 28.0，4/5 seeds），device04→device01 的均值反而更高（16.2 vs 12.7，Δ +3.5，3/5 seeds MMD 更低），因此不能称 d04 稳定打平或胜出。device05 仅有小幅 key-rank 收益，device06/07 的 key rank 反而更差，device08 的 MMD 比 mean1 多 0.83 条。d06/d07 的同预算 λ=0 为 156/920，MMD 6/6 更好，说明 MMD 不是相对无 MMD 训练的负迁移，而是没有追上 1 条均值。因此，MMD 的价值必须按目标、源设备和 seed 分别报告，不能概括为“在 XMEGA 上普遍改善分类器/校准”或“MMD 普遍负迁移”。
3. 在 ASCAD 上，仅 MMD 或仅增广都不如增广+MMD；desync100 尤其明显（9233/9967 → 1333）。
4. 评价必须同时报 N_total：MMD 用 25000/45000 条 target_adapt，1 条均值只用 1 条；即使 stable NTGE 只差十几条，总成本差 3–4 个数量级。
5. 除 C2 的 5-seed 定向补充外，3 seeds 下所有“方法排序”只能作描述性结论；C2 的 5 seeds 也只作描述性统计，不能宣称显著优于。

## 6. 不能写的结论

- 不能写“1 条轨迹解决所有跨设备问题”：ASCAD 上 1 条均值最差；device04 的 20 次单轨迹最差 67。
- 不能写“8 台设备全面验证”：只有 6 个有向设备对，device03 未进入矩阵。
- 不能写“MMD/DANN/CDAN 机制等价”：只在 device02/04 观察到 10–20 条打平；05–08 只补了 CDPA-MMD。
- 不能写“平移增广普遍无效”：XMEGA 上仅增广弱，但 ASCAD 上增广是有效成分。
- 不能写“首次提出均值去偏”：这是标准预处理；创新点只能是偏移类型诊断与收益归因。
- 不能写“MMD 相对无 MMD 续训是负迁移”：d06/d07 的 λ=0 为 156/920，6/6 个 seed 都差于 MMD 的 9/24；准确说法是“MMD 缓解坍塌，但未追上 1 条均值”。
- 不能把 XMEGA 的 9 类 HW NTGE 与 ASCAD 的 256 类 ID NTGE 直接比大小。

## 7. 实验状态（已完成/仍缺）

1. **已完成（A-E5 followup）**：device05–08 的 20 次 1 条均值重复，共 240 次推理；逐 target 60 draw 的 stable NTGE 均值为 16.97/6.33/22.12/15.50，240/240 stable，见 `results/followup/xmega_mean_stability_summary.csv`。这给出了抽样分布，但不是 worst-case 上界。
2. **已完成（C2，3-seed + 5-seed 定向）**：device02/04→device01；3-seed 为 6 源模型 + 6 MMD、144 次目标攻击集预测（120 mean1 + 6 Source + 6 mean10 + 6 mean100 + 6 MMD）；5-seed 新增 4 源 + 4 MMD、80 次 mean1 draws、Source/mean10/mean100/MMD 各 4 次目标攻击集预测；合计 20 个训练 run 与 240 次目标攻击集预测（200 mean1 + 10 Source + 10 mean10 + 10 mean100 + 10 MMD；Source/MMD 复用训练产物）。d02 上 5-seed MMD 9.8 vs mean1 28.0（Δ −18.2，4 胜 1 负），d04 上 16.2 vs 12.7（Δ +3.5，3 胜 2 负）；3-seed 的 d04 近似打平（−0.13）没有在 5-seed 保持，d02 的 H1 也从 False 变为 True。C2 的逐 seed 反转必须保留；排名变化由 mean1 的源设备依赖与 MMD 的逐 seed 方差共同造成。见 `results/c2_reverse/`、`results/c2_reverse_5seed/` 与 `reports/c2_reverse_5seed_report.md`。不能用来复核 d06/d07 的 MMD 反例。
3. **已完成（λ=0 对照）**：d06/d07 × 3 seeds，同 checkpoint、同数据、同 75 epoch，只把 λ_MMD 从 0.1 改为 0；λ=0 的 stable 为 156/920，MMD 为 9.0/24.0，6/6 MMD 更好；λ=0 严重坍塌。见 `results/lambda0/` 与 `reports/lambda0_anomaly_report.md`。
4. device05–08 的 DANN/CDAN-SCA full 对照；当前只有 CDPA-MMD。
5. 按设备估计噪声/抖动，分解 device04 的 lag −11 与幅度差异。
6. “先去均值再平移增广”的增广族 pilot；C2/λ0 已完成，但该 pilot 尚未做。
7. ASCAD 的 mean+aug 联合控制，判断均值去偏能否与增广叠加。
8. seeds：是否补 seed 是实验范围决策。未执行前不能断言新 seed 不会改变结论；λ=0 vs MMD 的 6/6 方向较一致，而 C2 的 attack NTGE 排名仍存在逐 seed 反转。C2 的 seeds 45/46 已完成定向补充；5-seed 后 d02 方向仍一致（4/5），d04 仍无稳定方向。d06/d07 不补 5 seeds。

## 8. 产物索引

- 主表：`results/xmega_step1_methods.csv`、`results/ascad_mean_controls_summary.csv`、`results/xmega_device_pairs.csv`、`results/c1_mmd_step1.csv`。
- 稳定性：`results/xmega_mean_stability.csv`（120 draw + 18 预算 + 6 仿射）；`results/followup/xmega_mean_stability_extended.csv`（240 draw）。
- MMD 反例：`results/followup/mmd_anomaly_metrics.csv`、`mmd_anomaly_curves.json`、`reports/followup_mmd_anomaly.md`。
- C2 3-seed：`results/c2_reverse/c2_methods_step1.csv`、`c2_mean_stability_summary.csv`、`c2_curves.json`（聚合）、`c2_curves_full.json.gz`（原始 120 draw 曲线）、`reports/c2_reverse_report.md`。
- C2 5-seed：`results/c2_reverse_5seed/c2_methods_step1.csv`、`c2_mean_stability_summary.csv`、`c2_paired.csv`、`c2_summary.json`、`reports/c2_reverse_5seed_report.md`。
- λ=0：`results/lambda0/lambda0_step1.csv`、`lambda0_vs_mmd.csv`、`reports/lambda0_anomaly_report.md`。
- 偏移统计：`results/offset_mechanism_summary.md`、`results/xmega_device_pairs.csv`。
- 图：`figures/a_e5_mean_stability.*`、`a_e5_offset_vs_effect.*`、`a_e5_n_total.*`、`a_e5_ge_new_devices.*`、`figures/c2_reverse_5seed_ge.*`、`c2_reverse_5seed_paired.*`、`c2_reverse_5seed_n_total.*`。
- 归档说明：`README.md` 8.1.1–8.1.17；报告：`reports/a_e5_report.md`。