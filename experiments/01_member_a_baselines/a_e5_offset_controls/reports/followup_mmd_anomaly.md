# A-E5 补证：device06/device07 的 CDPA-MMD 反例分析

> **历史说明（后补）**：本文是 λ=0 对照前的历史分析。其中关于“MMD 造成真实负迁移”的解释，已被后续同预算 λ=0 实验修正。当前结论以 `reports/lambda0_anomaly_report.md` 为准：MMD 相对同预算 λ=0 明显有益，但在部分设备上仍不及 mean1。本文正文与历史数值保留，不删除、不改写。

## 1. 范围与口径

本报告只分析已有产物，不重训、不调 `lambda_mmd`、不改数据划分，训练 run 数为 0。对象是 device01→device06、device01→device07 的 CDPA-MMD 与 1 条全局均值（mean1）对照，seeds 42/43/44，共 6 个 MMD run + 6 个 mean1 预测。

- 训练配方：Official CNN 主干，RMSprop 1e-5，batch 200，75 epochs，`lambda_mmd=0.1`，target_adapt=25000，params=53,057,673；单 run 训练 432.3–432.9 s。
- 数据划分沿用 A-E4：source_train / source_val 来自 device01，target_adapt 与 target_attack 来自目标设备，二者不混用。
- 主口径为 **step1**。`eval.json` 里的 `ntge_stable` 是 step10（d06/d07 为 100），不能用于本报告；step1 数值以 `results/c1_mmd_step1.csv` 和本次重算为准。
- mean1 的预测来自 `mean_scalar_n1_<target>_s<seed>/predictions_attack.npy`，用 `ge_curve(...,step=1)` 重算后与各自 `eval.json` 的 accuracy/NTGE 完全一致；MMD 同理。
- `results/followup/mmd_anomaly_curves.json` 保存 5000 点 step1 GE 曲线；`mmd_anomaly_metrics.csv` 保存 6 行逐 run 指标。

## 2. 逐 seed 事实

| target | seed | MMD first/stable | mean1 first/stable | stable gap | MMD acc | mean1 acc | MMD ECE | mean1 ECE | MMD top1 | mean1 top1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| device06 | 42 | 5 / 9 | 5 / 5 | +4 | .4516 | .5036 | .0752 | .0348 | .3310 | .3598 |
| device06 | 43 | 5 / 9 | 5 / 5 | +4 | .4910 | .5202 | .0552 | .0570 | .3778 | .3144 |
| device06 | 44 | 9 / 9 | 5 / 5 | +4 | .4614 | .5138 | .0899 | .0620 | .3436 | .3690 |
| device07 | 42 | 11 / 25 | 11 / 22 | +3 | .4762 | .4610 | .0443 | .0352 | .3360 | .3416 |
| device07 | 43 | 8 / 25 | 7 / 7 | +18 | .5050 | .5018 | .0418 | .0286 | .3874 | .3226 |
| device07 | 44 | 11 / 22 | 11 / 22 | 0 | .4920 | .4920 | .0567 | .0302 | .3304 | .3904 |

- **5/6 个 seed 的 MMD stable NTGE 更差**；只有 d07 s44 打平（22 vs 22）。
- **first 与 stable 经常不一致**：d06 s42/s43 first 都是 5，stable 却为 9；d07 s43 first 8、stable 25；d07 s42 first 11、stable 25。只看 first 会把 d06 误判为“与 mean1 相同”、把 d07 的差距从 18 条缩成 1 条。
- 没有任何 seed 出现 `confident-wrong(p>=0.9)>0`；因此不是“高置信错误”型坍塌。
- d06 的 accuracy 三个 seed 都低于 mean1（平均 .4680 vs .5125），ECE 平均 .0734 vs .0512；d07 accuracy 平均 .4911 vs .4849（略高/持平），但 ECE .0476 vs .0314 更高，key rank 仍更差。

## 3. 必须回答的问题

### 3.1 MMD loss 是否下降？下降后为什么 GE 仍可能变差？

**事实**：6 个 run 的 MMD loss 都从 9.44–10.16 降到 0.096–0.126（约 −98.8%），单 run 内基本单调；源域 CE 从 1.455–1.540 降到 0.999–1.043。

**解释（不是证明）**：MMD 目标被优化，不等于学到的表示对 9 类 key 的排序更有判别力。MMD 只约束边缘/条件分布的距离，可能把 target 特征拉向源域均值方向，却不改善类条件可分性；loss 下降与 key rank 改善之间没有必然关系。现有产物没有保存 feature norm、层间 MMD、类原型或中间表示，**无法判断具体是哪种几何变化**。

### 3.2 源域 CE/accuracy 是否因适应而明显受损？

**事实**：源域 val accuracy 从 0.386–0.478 升到 0.506–0.598；source attack accuracy 从 0.367–0.472 升到 0.451–0.505；源域 CE 下降。**没有观察到源域分类能力受损。**

**解释**：因此 d06/d07 的 key-rank 变差不能归因于“适应把源模型训坏”；更可能是 target 侧的目标函数/特征几何与 key rank 不一致。

### 3.3 target top1、预测熵是否显示坍塌或过度自信？

**事实**：target top1 的 run 均值 .279–.335 → .304–.358，历史最大值 .3915–.4370；预测熵 1.43–1.50 → 1.02–1.07 nats。`collapse_flags` 只有 WARN（30% 阈值）63–73 次，**COLLAPSE（50% 阈值）0 次**；confident-wrong≥0.9 全为 0。

**解释**：target 预测有一定“锐化”（熵下降、top1 略升），但没有 50% 单类坍塌，也没有高置信错误。**不能用“预测坍塌”解释 MMD 的 key-rank 反例。**

### 3.4 MMD 从哪个轨迹区间开始落后？first 与 stable 是否一致？

**事实**：没有单一“开始落后”的点；逐点 GE 曲线在早期有多次交叉，且 MMD 的零段不连续。例如：

- d06 s42：MMD 在 5 条出现零段 [5,5]，随后回升，9 条后稳定；mean1 从 5 条起稳定。
- d07 s42：MMD 的零段为 [11,12]、[14,14]、[16,20]、[25,5000]；mean1 为 [11,20]、[22,5000]。
- d07 s43：MMD 零段 [8,22]、[25,5000]；mean1 [7,5000]。
- d07 s44：两者零段相同，stable 打平。

**解释**：first 只记录“第一次触零”，stable 要求“末尾连续为零”，两者在 5/6 个 seed 上不一致；**应把 first 当过程指标、stable 当攻击成本指标，不能只报 first。** 由于曲线不是单调的，本报告不给出“统一落后起点”，只给出逐 run 的零段/交叉区间。

### 3.5 d06 与 d07 的 accuracy/ECE 有何异同？

- **d06**：MMD accuracy 全面低于 mean1（平均 −4.5 个百分点），ECE 全面更高（+0.022）；分类质量和校准都变差。
- **d07**：MMD accuracy 略高/持平（+0.6 个百分点），但 ECE 更高（+0.016），key rank 更差；更像“排序/置信度校准退化”，而不是分类精度退化。
- 二者共同点：都没有 confident-wrong≥0.9，都没有 50% 坍塌；MMD loss 都充分下降；源域都未受损。

### 3.6 现有证据更支持哪一种？

按用户给定的三种情况：

1. **mean1 已接近当前任务上限，MMD 没有足够上升空间**：部分支持。mean1 已到 5–22 条，MMD 只到 9–25 条；d07 s44 打平。但现有产物没有 oracle 上界或更多方法的上界，不能证明“上限”。
2. **MMD 造成真实负迁移**：**更支持这一项，但要限定在 key-rank 层面**。5/6 个 seed 的 stable NTGE 更差；d06 还伴随 accuracy 下降和 ECE 上升；源域没有受损、target 没有坍塌，因此不是“训练失败”，而是适应目标对 target 的 key 排序产生了负面影响。
3. **现有产物不足，不能区分两者**：对“机制”而言成立。没有 feature norm、层间 MMD、类原型/中间表示，无法区分“mean1 接近上限”与“MMD 的轻微几何负迁移”。

**本报告的结论**：现有证据足以支持“在 d06/d07 上，CDPA-MMD 相对 1 条均值没有 key-rank 收益，d06 还有分类质量下降；这不是源域损坏或预测坍塌”。但**不足以证明**具体机制，也不足以证明“mean1 是任务上限”。

## 4. 可以直接写入论文的反例事实

1. 在 device06 上，CDPA-MMD 的 step1 stable NTGE 为 9/9/9，mean1 为 5/5/5；MMD accuracy .468 vs .513，ECE .073 vs .051。
2. 在 device07 上，CDPA-MMD 的 step1 stable NTGE 为 25/25/22，mean1 为 22/7/22；其中 s43 的差距为 18 条；MMD accuracy .491 vs .485（不低），但 ECE .048 vs .031。
3. 6 个 run 的 MMD loss 均下降约 98.8%，源域 val/attack accuracy 均上升；target 没有 50% 坍塌，confident-wrong≥0.9 为 0。**“MMD 目标被优化”不能推出“key rank 改善”。**
4. 5/6 个 seed 的 MMD stable NTGE 比 mean1 差；仅 d07 s44 打平。first 与 stable 在 5/6 个 seed 上不一致，只报 first 会掩盖 4–18 条的 stable 差距。

## 5. 目前不能证明的机制解释

- 不能证明“MMD 把 target 特征拉向源域均值、破坏类条件结构”：没有保存 feature norm、类原型、层间 MMD 或中间表示。
- 不能证明“lambda_mmd 太大”：没有做 λ 扫描，也不允许在本轮调参。
- 不能证明“mean1 已到任务上限”：没有 oracle 上界、没有更多基线在同一 target 上的上界。
- 不能证明“d06 与 d07 的差异来自数据本身”：两 target 的样本量、噪声、类别分布与源域相似度都可能有关，现有产物没有逐类/逐样本几何。

## 6. 若必须进一步区分，最少还缺什么

1. **target 特征统计**：每个 run 的 feature norm、类原型、源/目标同类余弦、target 预测熵/置信度分布（已有部分）——用来判断是否发生“向源域均值收缩”。
2. **逐层 MMD / 条件 MMD**：conv/fc1/fc2 的 MMD 与类条件 MMD，判断哪一层开始“对齐过度”。
3. **key-score 分解**：正确 key 与最强错误 key 的分数差、rank 轨迹；判断 MMD 是压低了正确 key 还是抬高了错误 key。
4. **一个不调参的对照**：同一 checkpoint 只关掉 MMD（λ=0）或只做 mean1，已有 mean1；若要区分“MMD 本身”与“多训 75 epoch”，需要同 epoch 的 λ=0 对照，但本轮不启动新训练。
5. **更多 seed**：当前 3 seeds 只能描述，不能做显著性；若要把反例写进正式论文，至少 5 seeds。

## 7. 产物

- `results/followup/mmd_anomaly_metrics.csv`：6 行逐 run 指标（含 zero intervals、accuracy/ECE/top1、history 摘要）。
- `results/followup/mmd_anomaly_curves.json`：6 个 run 的 5000 点 step1 GE 曲线、metrics、history。
- `figures/a_e5_followup_mmd_anomaly.{png,pdf}`：上排 d06/d07 的 0–100 轨迹 GE 曲线，下排 3 seed stable NTGE 柱。
- 复现：`python scripts/13_followup_mmd_anomaly.py`；绘图 `MPLCONFIGDIR=.mplconfig python scripts/15_plot_followup_mmd_anomaly.py`。
