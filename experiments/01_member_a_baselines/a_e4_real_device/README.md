# A-E4：XMEGA 真实跨设备验证（device01 → device02 / device04）

> 一句话结论（结果回填）：在 8 块真实 XMEGA 设备上，跨设备失败主要表现为全局偏置而非类别结构丢失；只用目标域无标签波形做均值去偏、不做任何训练，就能把 GE 恢复到与 MMD 同量级，说明“真实跨设备”并没有想象中那么难，但也暴露了 9 类 HW 任务上 accuracy 与 GE 的严重脱节。

## 8.1.1 实验级别、目标与矩阵

本实验是 A 线（基线/真实设备）的 formal 级验证，回答五个问题：
1. Source Only 从 device01 直接攻击 device02/device04 时退化多少？
2. 源域平移增广在真实设备上是否仍然有效？
3. CDPA-MMD 在增广之外是否还有残余收益？
4. 增广 + MMD 是否是两档设备上的最优组合？
5. DANN / CDAN-SCA 这类对抗方法是否在某些设备上反而更好？

矩阵为 6 方法 × 2 目标设备 × 3 seeds（42/43/44），共 36 个 run：

| 方法 | 目标适应信号 | 增广 | 说明 |
|---|---|---|---|
| Source Only | 无 | 无 | 不重训，直接跨设备推理 |
| CDPA-MMD | conv/fc1/fc2 三层 MMD（5 核 RBF） | 无 | λ_MMD=0.1 |
| Shift aug only | 无（λ_MMD=0） | 源域随机 ±S 平移 | S=100，warmup 15 |
| Shift aug + MMD | 三层 MMD | 源域随机 ±S 平移 | λ_MMD=0.1，S=100 |
| DANN | 域判别器（特征 f） | 无 | λ_adv=0.1 |
| CDAN-SCA full | 条件对抗 + 熵权重 | 无 | λ_adv=0.1，proj=1024 |

所有适应方法从同一 seed 的 device01 源模型初始化；target_adapt 只使用波形 X，不使用标签 Y；target_attack 的 Y 只在评估与事后诊断中使用。

环境：服务器 ai4sci4（2×RTX 4090，共享），PyTorch 2.9.1+cu128；由于系统 NVML 版本不匹配，运行前必须执行 export LD_LIBRARY_PATH=/tmp/nv178/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH。本地 RTX 5060 只用于数据审计与绘图。

## 8.1.2 数据审计与标签校验

数据来自 D:/sca_project/CDPA_data/XMEGA/device01_dataset.zip ～ device08_dataset.zip。逐设备解压、检查 shape/dtype，并对 key=0..255 暴力搜索，逐条验证 Y = HW(Sbox[plaintext XOR key])；8 台设备的 train 与 attack 标签匹配率均为 1.0。

| 设备 | X_train | X_attack | key | train 匹配 | attack 匹配 | 均值 | 标准差 |
|---|---|---|---|---|---|---|---|
| device01 | (25000,500) | (5000,500) | 1 | 1.0 | 1.0 | -5392.43 | 6099.28 |
| device02 | (25000,500) | (5000,500) | 2 | 1.0 | 1.0 | -7446.18 | 6241.31 |
| device03 | (25000,500) | (5000,500) | 3 | 1.0 | 1.0 | -5248.92 | 6120.51 |
| device04 | (25000,500) | (5000,500) | 4 | 1.0 | 1.0 | -7635.03 | 6098.16 |
| device05 | (25000,500) | (5000,500) | 5 | 1.0 | 1.0 | -2105.68 | 6129.05 |
| device06 | (25000,500) | (5000,500) | 6 | 1.0 | 1.0 | -1494.76 | 6167.98 |
| device07 | (25000,500) | (5000,500) | 7 | 1.0 | 1.0 | -1334.19 | 6114.38 |
| device08 | (25000,500) | (5000,500) | 8 | 1.0 | 1.0 | -1698.06 | 6165.09 |

标签为 S 盒输出的汉明重量（HW），9 类（0～8），不是 ASCAD 的 256 类 ID 模型。以 device01 为例，train 标签计数为 [85,756,2784,5415,6945,5443,2743,741,88]，HW=4 占 27.8%，所以 9 类任务的多数类/随机基线约为 27%，不是 11%。

审计脚本：scripts/prepare_data.py；审计结果：results/data_audit.json。NPZ 缓存位于 outputs/data/xmega_npz/（已被 .gitignore 排除，不进 Git）。

## 8.1.3 数据划分、威胁模型与评价口径

| 划分 | device01（源） | device02/04（目标） | 用途 |
|---|---|---|---|
| source_train | X_train[0:20000]，带 Y | — | 源模型训练 |
| source_val | X_train[20000:25000]，带 Y | — | 仅监控/早停诊断，不参与梯度 |
| target_adapt | — | X_train[0:25000]，只用 X | 适应训练/统计量估计 |
| target_attack | — | X_attack[0:5000]，Y 仅评估 | GE/NTGE/SR/校准 |

target_adapt 与 target_attack 不重叠；target_adapt 的标签从未进入训练、模型选择或超参调整。

输入归一化使用源域全局仿射：x ← (x − μ_source_train) / σ_source_train。故意不做逐设备归一化，以保留设备偏置；target-only 统计量只出现在“目标偏置控制”中，作为对照明确标注。

GE 定义：对每个候选 key k，score(k) = Σ_t log P_model(HW(Sbox[p_t XOR k]))；真实 key 的排名为 GE，rank=0 表示恢复。并列名次按平均秩计算：rank = #{score > score_key} + 0.5·(#{score = score_key} − 1)。这修复了早期版本“全部并列时 rank=0”的伪 GE=0 问题。

NTGE 同时报 first 与 stable：first 是首次 GE=0 的轨迹数；stable 是末尾连续 GE=0 段的起点（触底后不再回升）。未达到则截尾 10000。另报 GE@5000、SR@5000、N_attack 与 N_total。N_total = N_attack + 25000（适应方法使用了 25000 条目标无标签轨迹）；Source Only 不使用 target_adapt，N_total = N_attack。

先验校正：为排除 HW 标签先验/常量分类器造成的伪 GE，另算 score(k) = Σ_t [log P_model(HW(p_t XOR k)) − log prior_source(HW(p_t XOR k))]。先验取 source_train 的 HW 分布，不使用目标标签。

## 8.1.4 方法实现与统一配方

主干为官方五层 CNN：Conv1D(64,128,256,512,512; k=11) + AvgPool2 ×5 → Flatten → Dense(4096) → Dense(4096) → Dense(9)。500 点输入经 5 次池化为 15，故 fc1 = Linear(15×512, 4096) = Linear(7680,4096)。参数量约 66.5M（源模型）。

统一配方沿用项目既有官方设置：RMSprop lr=1e-5、batch 200、75 epochs、原始幅度输入（仅做上述全局仿射），不做特征标准化。所有适应方法只更新主干/分类器（及各自的判别器/投影），不改变数据划分。

CDPA-MMD：在 conv、fc1、fc2 三个表示上计算 5 核 RBF MMD，带宽按批内平均平方距离估计，λ_MMD=0.1；距离用 ||x||²+||y||²−2xy 计算，避免 4096×200 的显存爆炸。

平移增广：对源域 batch 做随机方向、幅度均匀的 ±S 平移，S 在 warmup=15 内从 0 线性升到 100；边界用 edge 复制（XMEGA 波形有非零基线，零填充会制造 -5000→0 的悬崖）。

DANN：域判别器接在特征 f 上，梯度反转，λ_adv=0.1。CDAN-SCA full：条件映射 f⊗g（proj=1024），目标域熵权重 w=1−H(softmax(logits_t.detach()))/log(9)，目标对抗项为 (w·BCE(d_t,1)).mean()，λ_adv=0.1。

目标偏置控制（非主方法）：不做任何训练，仅用 target_adapt 25000 条的均值/标准差归一化 target_attack，再用源模型推理；用于判断 MMD 的收益是否只是全局偏置对齐。该控制同样消耗 25000 条目标无标签轨迹，N_total 口径与适应方法一致。

## 8.1.5 训练成本与运行记录

源模型 3 seeds 的 train_seconds 分别为 141.1 / 144.3 / 145.4 s，合计 430.8 s。适应训练每个 run 约 145～243 s（75 epochs，1.9～3.2 s/epoch；与方法有关，CDPA/Shift aug+MMD/CDAN 约 230～243 s，Shift aug only 约 145～148 s，DANN 约 212～215 s），30 个 run 合计 6455.3 s = 1.79 GPU·h；连同源模型与 S=50 pilot，总训练成本 2.20 GPU·h。目标偏置控制不训练（0 s），推理时间不计入训练成本。

所有 run 串行排队，GPU0/GPU1 各一条队列，禁止并发抢卡；每个 run 保存 history.json（逐 epoch 源 CE/acc、域判别 acc、目标 top1 占比、预测熵、GE 探针）、predictions_attack.npy、diag_target_adapt.npz、meta.json。

运行记录：logs/queue_adapt_gpu0.log、logs/queue_adapt_gpu1.log；每个 run 的 stdout 在 logs/<run>.log。失败或中断的 run 保留在原目录，不删除。

## 8.1.6 主结果

36 个 run（6 方法 × 2 目标设备 × 3 seeds）全部完成，30 个适应 run 的退出码均为 0；Source Only 不重训，直接加载同 seed 的 device01 源模型。所有 run 的 target_adapt 只使用波形 X，target_attack 的 Y 只在评估阶段读取。

主表使用 **step10 口径的 stable NTGE**（每 10 条攻击轨迹评估一次，stable = 末尾连续 GE=0 段的起点）。原因见 8.1.11 F5：step100 在 9 类 HW 任务上存在严重的 100 条地板效应，所有适应方法的 stable NTGE 都等于 100，无法区分方法。

**表 8.1.6-1 主结果（stable NTGE，3 seeds 均值 ± 标准差；k/3 为达到稳定 GE=0 的 seed 数）**

| 目标 | 方法 | NTGE step10 | NTGE step100 | accuracy | ECE(15-bin) | target top1 share | N_total@step10 |
|---|---|---:|---:|---:|---:|---:|---:|
| device02 | Source Only | 286.7 ± 160.7 (3/3) | 333.3 ± 152.8 (3/3) | 0.0316 | 0.422 | 0.487 | 286.7 |
| device02 | CDPA-MMD | 10.0 ± 0.0 (3/3) | 100.0 ± 0.0 (3/3) | 0.5078 | 0.040 | 0.333 | 25010.0 |
| device02 | Shift aug only | 120.0 ± 86.6 (3/3) | 133.3 ± 57.7 (3/3) | 0.2802 | 0.355 | 0.560 | 25120.0 |
| device02 | Shift aug + MMD | 30.0 ± 10.0 (3/3) | 100.0 ± 0.0 (3/3) | 0.2959 | 0.186 | 0.296 | 25030.0 |
| device02 | DANN | 10.0 ± 0.0 (3/3) | 100.0 ± 0.0 (3/3) | 0.5217 | 0.027 | 0.337 | 25010.0 |
| device02 | CDAN-SCA full | 10.0 ± 0.0 (3/3) | 100.0 ± 0.0 (3/3) | 0.5053 | 0.049 | 0.334 | 25010.0 |
| device04 | Source Only | 1653.3 ± 944.5 (3/3) | 1333.3 ± 650.6 (3/3) | 0.0310 | 0.419 | 0.912 | 1653.3 |
| device04 | CDPA-MMD | 16.7 ± 5.8 (3/3) | 100.0 ± 0.0 (3/3) | 0.5293 | 0.025 | 0.339 | 25016.7 |
| device04 | Shift aug only | 153.3 ± 188.2 (3/3) | 100.0 ± 0.0 (3/3) | 0.0246 | 0.534 | 0.461 | 25153.3 |
| device04 | Shift aug + MMD | 26.7 ± 5.8 (3/3) | 100.0 ± 0.0 (3/3) | 0.3819 | 0.104 | 0.300 | 25026.7 |
| device04 | DANN | 16.7 ± 5.8 (3/3) | 100.0 ± 0.0 (3/3) | 0.5041 | 0.031 | 0.341 | 25016.7 |
| device04 | CDAN-SCA full | 16.7 ± 5.8 (3/3) | 100.0 ± 0.0 (3/3) | 0.4966 | 0.069 | 0.362 | 25016.7 |

注：N_total = stable NTGE + 25000（适应方法读取了 25000 条目标无标签轨迹）；Source Only 不使用 target_adapt，N_total = NTGE。step100 列同样只对适应方法加 25000，Source Only 不加。所有 36 个 run 的 GE@5000 均为 0、SR@5000 均为 1.00；first 与 stable 在 step10 口径下逐 run 相同，因此表中只列 stable。

**表 8.1.6-2 逐 seed stable NTGE（step10，未取均值）**

| 方法 | device02 s42 / s43 / s44 | device04 s42 / s43 / s44 |
|---|---|---|
| Source Only | 220 / 170 / 470 | 2450 / 610 / 1900 |
| CDPA-MMD | 10 / 10 / 10 | 20 / 10 / 20 |
| Shift aug only | 170 / 20 / 170 | 370 / 30 / 60 |
| Shift aug + MMD | 40 / 20 / 30 | 30 / 20 / 30 |
| DANN | 10 / 10 / 10 | 20 / 10 / 20 |
| CDAN-SCA full | 10 / 10 / 10 | 20 / 10 / 20 |

逐 seed 表显示两点。第一，CDPA-MMD、DANN、CDAN-SCA full 在 6 个 cell 上几乎逐 seed 完全相同：device02 全为 10，device04 的 s42/s44 为 20、s43 为 10。第二，Source Only 的方差远大于适应方法，device04 的 s42 需要 2450 条，而 s43 只需 610 条；适应方法把这个方差压到了 0～20 条。Shift aug only 是唯一仍保留大 seed 方差的适应方法（device02 20～170，device04 30～370）。

## 8.1.7 图

论文标准图均位于 `figures/`，PNG 300 dpi + PDF 矢量，3.5 英寸单栏或双栏组合，衬线字体；GE 图 Y 轴 0–256 全量程，rank=0 在对数版映射到 0.5。

| 文件 | 内容 |
|---|---|
| `a_e4_ge_device02.{png,pdf}` | device01→device02 六方法 GE 曲线（线性，0–5000 条） |
| `a_e4_ge_device02_log.{png,pdf}` | 同上，对数 Y 轴，使用 step10 曲线以显示 10–40 条收敛 |
| `a_e4_ge_device04.{png,pdf}` | device01→device04 六方法 GE 曲线（线性） |
| `a_e4_ge_device04_log.{png,pdf}` | 同上，对数 Y 轴 |
| `a_e4_ntge.{png,pdf}` | 两目标设备的 stable NTGE@step10 柱图（log Y，柱内标 k/3） |
| `a_e4_control_bias.{png,pdf}` | 目标均值去偏控制（1 条轨迹）与五种训练方法的 NTGE 对比 |
| `a_e4_calibration.{png,pdf}` | 两目标设备的 ECE 与 confident-wrong(≥0.9) |
| `a_e4_monitor.{png,pdf}` | 训练监控：Shift aug only / CDPA-MMD / CDAN-SCA full 的目标 top1 占比与预测熵 |
| `a_e4_device_waveforms.{png,pdf}` | device01/02/04 平均波形、标准差剖面与成对差异 |

读图要点：线性 GE 图在 5000 条处六条曲线都接近 0，肉眼几乎无法区分方法；对数图才能看出 CDPA/DANN/CDAN 在 10～20 条就触底，Shift aug only 在 100～300 条，Source Only 在 300～2000 条。NTGE 柱图把 10 条的分辨率下限暴露出来：CDPA/DANN/CDAN 的柱高相同，差异只在 accuracy/ECE（8.1.6 表）中。

## 8.1.8 统计检验与配对比较

每个方法在每台目标设备上只有 3 个 seed。配对检验使用精确符号翻转检验（sign-flip，2^3=8 种符号组合），因此最小可达双尾 p 值为 0.25；本实验不能在 3 seed 上宣称 p<0.05。表中同时给出 b−a 的 step10 差值（负值表示 b 更好）与 b 胜/平/负的 seed 数。

**表 8.1.8-1 关键配对比较（step10 stable NTGE）**

| 比较（b − a） | device02 Δ | W/T/L | p | device04 Δ | W/T/L | p |
|---|---:|---|---:|---:|---|---:|
| Source Only → CDPA-MMD | −276.7 | 3/0/0 | 0.25 | −1636.7 | 3/0/0 | 0.25 |
| Source Only → DANN | −276.7 | 3/0/0 | 0.25 | −1636.7 | 3/0/0 | 0.25 |
| Source Only → CDAN-SCA | −276.7 | 3/0/0 | 0.25 | −1636.7 | 3/0/0 | 0.25 |
| CDPA-MMD → DANN | 0.0 | 0/3/0 | 1.00 | 0.0 | 0/3/0 | 1.00 |
| CDPA-MMD → CDAN-SCA | 0.0 | 0/3/0 | 1.00 | 0.0 | 0/3/0 | 1.00 |
| CDPA-MMD → Shift aug + MMD | +20.0 | 0/3/0 | 0.25 | +10.0 | 0/3/0 | 0.25 |
| Shift aug only → Shift aug + MMD | −90.0 | 1/2/0 | 0.50 | −126.7 | 0/3/0 | 0.25 |
| CDPA-MMD → Shift aug only | +110.0 | 0/2/1 | 0.25 | +136.7 | 0/3/0 | 0.25 |

解释：

- Source Only 与三种适应方法的差异在 6 个 cell 上方向一致（3/3 胜），但符号翻转检验只能给到 p=0.25；这属于“方向一致但样本量不足”，不能写成显著。
- CDPA-MMD、DANN、CDAN-SCA full 两两之间在每个 seed 上都打平（0/3/0），step10 与 step100 都是如此。
- Shift aug + MMD 相对 CDPA-MMD 在两档设备上都从未更好（0 胜 3 平 0 负），step10 分别多 20 与 10 条；因此“增广+MMD 最优”不成立。
- 目标均值去偏控制（表 8.1.10-2）不在上表中，因为它不是训练方法；它用 1 条 target_adapt 轨迹即可达到 20/26.7 条，N_total 仅 21/27.7，反而低于所有训练方法。

**置换与常量基线**：`controls_a_e4.py` 对全部 38 个 run 做 10 次明文置换与 10 次轨迹顺序置换。明文置换后 stable GE=0 的计数为 0（个别 run 为 1），轨迹置换后同样为 0（个别为 1）；说明 GE=0 不是“随机标签/常量输出”造成的伪影。常量类与源域 HW 先验基线不能稳定 GE=0（`results/table_constant_baselines.csv`），进一步排除了“只预测多数类”的解释。

**先验校正**：减去 source_train 的 HW 先验后，Source Only 的 step10 NTGE 变为 233.3/1833.3（比未校正更差）；CDPA/DANN/CDAN 仍为 10～16.7；Shift aug + MMD 为 20/20；Shift aug only 为 100/300。校正没有改变排序，说明结论不是 HW 先验造成的。

## 8.1.9 核心问题回答

**Q1：Source Only 在真实设备上退化多少？**

退化很大，但“退化”要分指标说。同域 source_val 的 top-1 accuracy 约 51%，跨设备到 device02/04 只剩 3.16%/3.10%，接近 9 类随机（11.1%）以下；标准 GE 却在 5000 条内仍能达到 0（step10 NTGE 286.7/1653.3）。原因不是模型仍有秘密恢复能力，而是 GE 的 256 个 key 假设由 9 个 HW 概率映射得到，5000 条轨迹的分数聚合可以把很弱的 HW 排序放大成正确的 key 排序；accuracy 看单条轨迹，GE 看聚合排序，两者在 9 类 HW 任务上严重脱节。因此本实验不能只用 GE 判断“跨设备成功”，必须同时看 accuracy/ECE。

**Q2：平移增广在真实设备上是否仍有效？**

只在 GE 上部分有效，不能单独使用。Shift aug only 的 step10 NTGE 为 120/153，低于 Source Only 的 286.7/1653.3，但远高于 CDPA-MMD 的 10/16.7；更严重的是它的 accuracy 只有 28.0%/2.46%，target top1 占比 0.560/0.461，ECE 0.355/0.534，且 3/3 seed 都出现预测坍塌（device02 的 max top1 达 0.633～0.885，device04 达 0.973～1.000）。它把 key rank 拉下来了，但分类器本身已经不可用。S=50 pilot 更差（device02 280、device04 610，top1 0.992/0.588），说明不是 S=100 过大；真正的问题是“只做平移、不做分布对齐”在 XMEGA 上不稳定。

**Q3：MMD 是否仍有残余收益？**

有，而且相对增广 alone 很大：CDPA-MMD 10/16.7 vs Shift aug only 120/153，6 个 cell 全部更低；相对 Source Only 也全部更低。把 MMD 关掉、只保留增广（Shift aug only）会同时损失 accuracy 与稳定性，因此 MMD 不是“可有可无的正则”，而是把目标表示拉到可用区域的主要力量。

**Q4：增广 + MMD 是否最优？**

不是。Shift aug + MMD 为 30/26.7，CDPA-MMD 为 10/16.7；配对比较中前者 0 胜 3 平 0 负，即从未更好，step10 多 20/10 条，N_total 也更高。在 XMEGA 500 点、9 类 HW 任务上，纯 MMD 已经足够；加平移增广没有带来 GE 收益，反而略微变差。一个可检验的解释是 XMEGA 波形有非零基线，edge 复制平移改变了局部形状，而 MMD 已经能对齐全局偏置；该解释尚未做消融验证，只能作为假设。

**Q5：DANN / CDAN-SCA 是否在某些设备上反而更好？**

GE 上没有。DANN、CDAN-SCA full 与 CDPA-MMD 在 6 个 cell 上逐 seed 打平（10/10/10 与 20/10/20），step100 也全部 100。accuracy 上 DANN 在 device02 略高（0.5217 vs 0.5078），CDPA 在 device04 略高（0.5293 vs 0.5041），差距都在 1～3 个百分点；CDAN-SCA 两档都不占优（0.5053/0.4966），ECE 反而更高（0.049/0.069），device04 还出现 15/3/3 次 COLLAPSE 记录。结论：在真实 XMEGA 上，对抗方法没有表现出“某些设备更好”的系统性优势，CDAN-SCA 也不优于 CDPA-MMD/DANN。

**最重要的负结果：全局偏置去偏就够了。** 不做任何训练，只用 1 条 target_adapt 轨迹估计目标均值并从 target_attack 中减去，step10 NTGE 就是 20/26.7（N_total 21/27.7）；用 25000 条估计均值是 20/30（N_total 25020/25030）；用目标均值+标准差做仿射是 20/30（N_total 25020/25030）。MMD/DANN/CDAN 只比“1 条轨迹去偏”快 10 条（device02）或 10 条（device04），却要多消耗 25000 条无标签轨迹。按 N_total 计，1 条轨迹去偏是压倒性最优。

这说明 XMEGA 的 device01→02/04 跨设备差异主要是**全局直流偏置**，不是类别条件结构丢失；一旦把偏置去掉，源模型的 HW 排序就恢复。CDPA-MMD 等方法的真正作用，很大程度上是在特征空间里隐式做同一件事。

## 8.1.10 设备差异分析

**表 8.1.10-1 设备统计与成对差异**

| 指标 | device01（源） | device02（目标） | device04（目标） |
|---|---:|---:|---:|
| 原始均值 | −5392.43 | −7446.18 | −7635.03 |
| 原始标准差 | 6099.28 | 6241.31 | 6098.16 |
| 相对源均值偏移（原始 ADC） | — | −2053.75 | −2242.60 |
| 偏移 / 源标准差 | — | −0.337 | −0.368 |
| 标准差比（目标/源） | — | 1.023 | 1.000 |
| 平均波形原始相关 | — | 0.768 | −0.112 |
| 去均值后平均波形相关 | — | 0.770 | 0.811 |
| 最佳时移（正=目标右移） | — | −1 | −11 |
| 标准差剖面相关 | — | 0.638 | −0.169 |
| 标签分布 JS 散度 | — | 1.14e−4 | 7.73e−5 |

三台设备的标签分布几乎相同（JS 散度约 1e−4），因此 GE 差异不可能来自类别先验。device02 的原始平均波形与源相关 0.768，去均值后 0.770，几乎没有变化；device04 的原始相关是 −0.112，去均值后升到 0.811，说明它的原始波形被一个与源相反的全局偏置主导，去掉均值后才露出与源相似的结构。device04 的最佳时移为 −11（约 2.2% 的 500 点），标准差剖面相关 −0.169，说明它比 device02 多了一点形状/时序差异；device02 的时移只有 −1，标准差剖面相关 0.638。

这与实验结果一致：device04 的 Source Only 更难（1653 vs 287），但去偏后两者都恢复到 20～27 条；device04 的 MMD 只比 device02 多 6.7 条。也就是说，**偏置是主因，形状/时移是次因**；形状差异没有大到让类条件对齐失效。

**表 8.1.10-2 目标均值去偏控制（无训练，只用 target_adapt 的 X）**

| 目标 | 使用轨迹数 | accuracy | stable NTGE@step10 | N_total |
|---|---:|---:|---:|---:|
| device02 | 1 | 0.2125 | 20.0 ± 0.0 (3/3) | 21.0 |
| device02 | 25000 | 0.2120 | 20.0 ± 0.0 (3/3) | 25020.0 |
| device04 | 1 | 0.3823 | 26.7 ± 11.5 (3/3) | 27.7 |
| device04 | 25000 | 0.3534 | 30.0 ± 10.0 (3/3) | 25030.0 |

注：该控制不是分类器训练，只是把 target_attack 减去目标均值（1 条或 25000 条），再送源模型；accuracy 仍按 9 类 HW 计算，因此只有 21%～38%，但 key rank 已经恢复到与 MMD 同量级。这说明 accuracy 与 GE 的脱节在真实设备上非常严重，也说明“无标签目标均值”是一个必须报告的强基线。

## 8.1.11 成本、失败与异常

**成本**：源模型 3 seeds 合计 430.8 s（141.1/144.3/145.4 s）。30 个适应 run 合计 6455.3 s；按方法分，CDPA-MMD 1431.0 s、Shift aug only 879.7 s、Shift aug + MMD 1432.9 s、DANN 1282.5 s、CDAN-SCA 1429.2 s。S=50 pilot 4 个 run 合计 1023.2 s。总训练成本 7909.3 s = 2.20 GPU·h（不含推理与评估）。单 run 约 145～243 s（75 epochs，1.9～3.2 s/epoch）；GPU 与他人共享，墙钟时间会波动。

**训练前 smoke**：正式队列前跑过 4 个 1 epoch 的 smoke run（source_s42_smoke、cdpa_mmd_device02_s42_smoke、dann_device02_s42_smoke、cdan_sca_device02_s42_smoke 等），仅用于确认 9 类任务能学习、显存与输入尺度正常；它们不进入主矩阵，保留在 `results/runs/*_smoke` 与 `results/source/*_smoke`，不参与任何汇总。

**失败与异常（全部保留，不删除）**：

| 编号 | 现象 | 处理与解释 |
|---|---|---|
| F1 | S=50 pilot 的 Shift aug only 更差（device02 280、device04 610；top1 0.992/0.588） | 说明 S=100 不是“过大”，增广 alone 的失败不是幅度问题；pilot 单独存放 `results/eval_aug50/`，不进入主矩阵 |
| F2 | Shift aug only 3/3 seed 坍塌（device04 max top1 0.973～1.000，COLLAPSE 46～75 次） | 作为负结果保留；这是 Q2 的核心证据，不能因为 GE 尚可就把它当成功 |
| F3 | CDAN-SCA full 在 device04 出现 15/3/3 次 COLLAPSE，device02 也各有 0～1 次 | 与 ASCAD 上的结论一致：熵权重会放大自信错误；本实验不再为它调参 |
| F4 | Source Only accuracy 3.1%，但 GE 仍在 5000 条内到 0 | 不是“跨设备成功”，而是 9 类 HW 的软排序 + 5000 条聚合导致的指标脱节；报告同时给 accuracy/ECE |
| F5 | step100 的 stable NTGE 对 5 种适应方法全为 100（地板） | 主表改用 step10；step100 仅作为与 ASCAD 文献口径的对照，不能用于方法排序 |
| F6 | n=3 的符号翻转检验最小 p=0.25 | 不宣称 p<0.05；只报告方向一致性（3/3）与效应量，下一步补 5～10 seed |
| E1 | `run_aug50.sh` 把 `$TARGET_s42` 解析成空变量，shell 日志名缺目标设备 | run 目录与结果本身正确（脚本后续用显式变量），仅日志名异常；已在 README 记录 |
| E2 | 监控图最初把 `results/runs/*_smoke` 与 `*_aug50` 计入，n=min 变成 1 | 已改为排除 smoke/pilot，并要求 history≥10 epoch；重跑后正常 |
| E3 | GPU0/GPU1 与他人共享，单 run 时间波动（145～243 s） | 成本表用 run_meta 的 train_seconds，不用墙钟；不据此比较方法效率 |

## 8.1.12 结论边界

1. **数据集边界**：XMEGA 是 9 类 HW 任务，attack 只有 5000 条，target_adapt 25000 条；不能把这里的 NTGE 与 ASCAD 256 类 ID 任务的 NTGE 直接横比。本实验的 10～30 条是“9 类 HW + 5000 条聚合”的口径，不是 256 类 ID 的 10 条。
2. **设备对边界**：只做了 device01→device02 与 device01→device04 两个方向，没有做反向、多源、device05～08；不能声称“8 台设备全面验证”。device02/04 恰好是均值差异较大的两台，结论不能外推到所有设备对。
3. **指标边界**：GE=0 与低 accuracy 同时出现，说明单一 GE 会高估跨设备可用性；本实验的“成功”只表示 key rank 恢复，不表示单轨迹分类可用。报告必须同时给 accuracy/ECE/top1。
4. **控制边界**：目标均值控制使用了 target_adapt 的无标签 X，1 条轨迹的结果依赖“目标均值估计”这一强假设；它证明了偏置是主因，但不等于“任何真实设备都能用 1 条轨迹解决”。25000 条均值的结果与 1 条接近，说明该设备对的均值很稳定；换设备/换采集条件需要重新验证。
5. **方法边界**：所有方法使用同一官方配方，没有在目标域上调超参；CDPA/DANN/CDAN 的打平不能解释为“三种对齐机制等价”，只能解释为“在这个任务/这个偏置主导的场景下，它们达到同一上限”。
6. **统计边界**：3 seeds，符号翻转 p 最小 0.25；所有“更好/更差”都是描述性效应量，不是显著性结论。
7. **增广边界**：S=100 由源域敏感度规则 R2b 给出（R1=50、R2=400、R2b=100），不是穷举最优；S=50 pilot 只做了 aug_only/aug_mmd 各 1 seed，不能据此画完整 S 曲线。

## 8.1.13 下一步实验

1. **扩展设备对**：补 device01→05/06/07/08，以及 device02/04→01 的反向；至少 4 个目标设备 × 3 seeds，检验“偏置主导”是否普遍。
2. **把目标均值/仿射控制设为强制基线**：任何跨设备实验都同时报告 1 条、10 条、100 条、25000 条目标均值的 NTGE 与 N_total；否则无法判断 MMD 的收益是否只是隐式去偏。
3. **提高 GE 分辨率**：在 5000 条 attack 上补 step1/step5 曲线，或用 GE@1/5/10/50 代替单一 NTGE，解决 10 条地板效应；同时报告 key rank 的置信区间。
4. **在 ASCAD desync 上复验偏置假设**：对 desync50/100 做同样的目标均值控制，判断“真实设备偏置主导”与“仿真 desync 形状主导”是否是两类不同的问题。
5. **增广的再设计**：先做目标均值对齐再做平移，或改用随机裁剪/循环平移而不是 edge 复制；在 XMEGA 上重跑 S=50/100/200 × 3 seeds，检验“增广+MMD 不变差”的条件。
6. **统计强度**：关键比较补到 5～10 seeds；若仍打平，改用配对效应量与等效性检验（TOST），而不是继续增加 seed 追 p 值。
7. **报告规范**：后续所有真实设备实验同时给 accuracy、ECE、confident-wrong、top1 share 与 GE/NTGE；禁止只报 GE=0。
