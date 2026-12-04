# A-E3 报告：CDPA-MMD 领域强基线（ASCAD fixed-key → desync50 / desync100）

- 实验编号：A-E3
- 实验级别：formal（主结果）+ pilot（8.1.15 Gated Center-CMMD，3 个 run、单 seed）
- 主结果：6 次 CDPA-MMD 微调训练；Source Only / DANN / CDAN 复用前序预测
- 归档目录：experiments/01_member_a_baselines/a_e3_cdpa_or_adabn/
- 主干：Official CNN（B-E1 同 seed 权重做预训练初始化）
- 本报告由 README.md 的 8.1.1–8.1.15 自动生成，内容与 README 一致（8.1.14 为 Center-CMMD oracle 上限测试 5 seed；8.1.15 为 Gated Center-CMMD：伪标签+一致性门控，去掉 oracle）。

本目录把侧信道领域的强基线 CDPA-MMD（Cross-Device Profiled Attack 的 MMD 变体）移植到
本项目冻结的 Official CNN 与官方训练配方上，与 Source Only / DANN / CDAN 在同一数据划分、
同一评估脚本下对照，回答“领域专用对齐方法是否真的比通用 UDA 强”。

**一句话结论**：desync50 上 CDPA-MMD 是唯一 3/3 稳定 GE=0 的方法（NTGE 5700 ± 625，SR 100%），明确强于 Source Only / DANN / CDAN；desync100 上其 NTGE 与 Source Only 打平（3700），但 GE@10k 最低（4.0）、无负迁移，且校准（ECE 0.73、confident-wrong 0.36）明显好于 DANN/CDAN。

**目录约定**：configs/ 配置，scripts/ 代码，results/ 逐 run 产物与评估，figures/ 论文图，
logs/ 训练与编排日志，reports/ 报告与表，manifests/ 清单。

#### 8.1.1 实验级别与运行清单

- 级别：**formal**（主结果 6 次微调训练）；另有 smoke / λ=0 / lr 诊断 3 个 pilot（见 8.1.11，不计入主矩阵）。
- 矩阵：CDPA-MMD × 目标域 {desync50, desync100} × seed {42, 43, 44} = 6 次训练。
  Source Only 复用 B-E2 的 `results/predictions/<shift>/cnn_s<seed>.npy`；DANN / CDAN 复用
  A-E2 的 `results/<run>/predictions_attack.npy`。三种基线的预测**不重训**，只在本实验的
  GE 实现下重新评估，保证四方法同一把尺子。
- 每次训练 1726–1951 s（75 epoch，25–26 s/epoch，RTX 5060 Laptop），6 次合计 11239 s ≈ 3.12 GPU 小时。
- 运行环境：Windows 11，venv Python 3.12，torch 2.9.1+cu128，CUDA 可用；TF32 开启；
  其余超参与官方配方一致（见 8.1.5）。
- 编排：`scripts/run_cdpa_queue.bat` 串行跑 6 个 run（Windows 计划任务 AE3_CDPA_queue），
  每 run 独立日志 `logs/cdpa_<shift>_s<seed>.log`，总状态 `logs/queue.log`，完成写 `logs/QUEUE_DONE.txt`。

复现命令：

    python scripts/train_cdpa.py --shift desync50 --seed 42     # 其余 5 个同理
    python scripts/evaluate_a_e3.py
    python scripts/aggregate_a_e3.py
    python scripts/analyze_confidence_a_e3.py
    python scripts/plot_a_e3.py
    python scripts/plot_cdpa_dynamics.py
    python scripts/make_manifest.py

#### 8.1.2 目标与假设

1. **H1（领域专用对齐更强）**：CDPA-MMD 用“预训练 + 微调”两阶段，并在多个全连接层上做多核
   RBF MMD，理论上比 DANN（单层边缘对齐）、CDAN（条件化对齐）更贴近 SCA 的跨设备差异。
   若 H1 成立，desync50/desync100 的 NTGE 应低于 Source Only，且在四方法中最好（或至少不差于 DANN/CDAN）。
2. **H2（强基线门槛）**：若 CDPA-MMD 并未超过通用 UDA，则说明“领域专用”并不自动更强，
   后续 CDAN-SCA 主方法的门槛应取四方法在每个偏移上的最好成绩，而不是只盯 DANN/CDAN。
3. **H3（对齐强度）**：在 RMSprop lr=1e-5 + 75 epoch 的官方配方下，λ_mmd=0.1 的 MMD 梯度只占
   分类梯度的约 1%（8.1.4 的梯度探针），可能不足以改变表示；若结果与分析一致，则
   “对齐强度不足”是 CDPA-MMD 在本协议下的主要限制之一。

评估只看 GE/NTGE/SR 与总轨迹成本；accuracy 仅作辅助诊断。

#### 8.1.3 数据与划分

与 B-E2 / A-E2 完全一致，标签按 Sbox[plaintext[2] xor key[2]] 现算（B-E2 已对三个数据集
50000 条 Profiling 标签做过 0 mismatch 校验）。

| 划分 | 来源 | 条数 | 用途 |
|---|---|---|---|
| source_train | ASCAD.h5 Profiling_traces[0:45000] | 45000 | 有标签 CE（微调阶段仍保留） |
| source_val | ASCAD.h5 Profiling_traces[45000:50000] | 5000 | 源域验证曲线（只记录） |
| target_adapt | 目标数据集 Profiling_traces[0:45000] | 45000 | 无标签，**仅**进入 MMD 损失 |
| target_domain_val | 目标数据集 Profiling_traces[45000:50000] | 5000 | 不参与训练（本实验未使用） |
| target_attack | 目标数据集 Attack_traces[0:10000] | 10000 | GE/NTGE/SR 评估 |

关键约束：target_adapt 与 target_attack 严格分离；攻击集不参与训练或模型选择
（GE probe 每 2 epoch 记录 500 条攻击轨迹，只写入 history，不早停、不选模型）。
适应轨迹计入总成本：N_total@GE=1 = N_attack@GE=1 + 45000（Source Only 无适应轨迹，N_total = N_attack）。

#### 8.1.4 方法与实现

##### 官方实现与本项目移植的对应关系

官方代码：`sca_repo/baselines/cdpa/CDPA/Cross-Device-Profiled-Attack-main/Different_Implementations/ASCAD_addDesync100_Demo.ipynb`
（只有 notebook，无 .py）。其网络 `Net` / `CDP_Net` 为：

    Conv1d(1,32,k=1)+SELU+BN1d+AvgPool1d(2,2)
    Conv1d(32,64,k=50)+SELU+BN1d+AvgPool1d(50,50)
    Conv1d(64,128,k=3)+SELU+BN1d+AvgPool1d(2,2)+Flatten      # 256 维
    Linear(256,20)+SELU  ->  Linear(20,20)+SELU  ->  Linear(20,20)+SELU  ->  Linear(20,256)

微调时 `CDP_Net.forward(source, target)` 在三个全连接表示上累加 MMD：
flatten 后 256 维、过 classifier_1 后的 20 维、过 classifier_2 后的 20 维；
**不含** classifier_3 之后、也不在卷积特征上做 MMD。损失 = 分类 CE + `lambda_ * mmd_loss`，
官方 `lambda_ = 0.1`、Adam lr=1e-3、`total_epoch=100`（预训练）、`finetune_epoch=15`、
批 200，微调阶段每步取一个 source batch + 一个 batch 目标轨迹（官方只缓存 `target_finetune_num=200` 条
目标轨迹循环使用），且 `model.eval()` 冻结 BN 与 dropout。

本项目的 `scripts/cdpa_common.py` 把同一套 MMD 目标移植到 **Official CNN**（B-E1 冻结结构）：

- 分类主干：convs（64/128/256/512/512，k=11，AvgPool）+ fc1(10752→4096) + fc2(4096→4096) + fc3(4096→256)；
- MMD 作用在三个表示上：`conv`（flatten 后 10752 维）、`fc1`（ReLU 后 4096 维）、`fc2`（ReLU 后 4096 维），
  与官方“多个全连接层、由浅到深”的设计动机一致（逐层对齐，而不是只对齐最后特征）；
- `mmd_rbf(source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None)` 与官方数值等价：
  带宽取批内平均平方距离 `/(n^2-n)`，再除以 `kernel_mul ** (kernel_num // 2)`，5 个核累加；
  损失 = `mean(XX + YY - XY - YX)`；
- 距离用 `||x||^2 + ||y||^2 - 2xy` 计算。官方 notebook 用 `x.expand(...)` 显式展开，
  在 4096 维、batch 200 时单项约 400×400×4096 float32 ≈ 2.6 GB，会 OOM；改成矩阵乘法后
  数值相同（同核函数、同带宽），只避免显存爆炸。这一点写入 `run_meta.json` 的 `mmd_impl_note`。

**预训练阶段**：直接以 B-E1 同 seed 的 source-only checkpoint 作为预训练模型
（`outputs/models/b_e1/cnn_s<seed>/ckpt.pt`），不在本实验重训预训练——B-E1 与 E0 已有
同配方、同 seed 的 75 epoch 结果，重训只会引入不必要的差异。官方是 100 epoch 从头预训练，
这里用“同配方同 seed 的 source-only”替代，属于**有意的协议对齐**，不是遗漏。

**微调阶段**：只使用 target_adapt 的无标签轨迹做 MMD；CE 仍用 source_train 标签；
target 标签不出现任何地方。每步 = 一个 source batch（200）+ 一个 target batch（200），
target 轨迹每 epoch 重新打乱采样（官方是 200 条循环，本实验用全部 45000 条，见下表差异 4）。

##### 与官方实现的差异（全部显式记录，见 `run_meta.json.official_deviations`）

| # | 项目 | 官方 | 本实验 | 理由 |
|---|---|---|---|---|
| 1 | 主干 | 小型 3 层 CNN（256 维 flatten） | Official CNN（10752 维 flatten） | 任务要求主干与前序任务完全一致 |
| 2 | 优化器/学习率 | Adam, lr=1e-3 | RMSprop, lr=1e-5 | 项目冻结的官方 SCA 配方（Adam 会“记忆训练集”假收敛） |
| 3 | 微调 epoch | 15 | 75 | 与 Source Only / DANN / CDAN 的控制变量一致（同样多训 75 epoch） |
| 4 | 目标轨迹用法 | 缓存 200 条循环使用 | 45000 条 target_adapt 每 epoch 重采样 | 用满无标签适应集，避免“只适应 200 条”的偶然性 |
| 5 | BN 冻结 | `model.eval()` 冻结 BN | 无 BN 可冻（Official CNN 无 BN） | 结构决定；MMD 对齐承担全部域适应职责 |
| 6 | 预训练 | 100 epoch 从头训练 | B-E1 同 seed 75 epoch checkpoint | 复用已验证配方，减少变量 |

保留官方 `lambda_ = 0.1`、多核 RBF（5 核，mult 2.0）与“逐层 MMD”设计。
**为什么没有降级为 AdaBN**：Official CNN 没有 BatchNorm（E0/B-E1 已冻结结构），
AdaBN 需要 BN 统计量，在不改结构的前提下无法实现；改结构会破坏“主干与前序任务一致”的约束。
因此 AdaBN 不是“成本高”而是“协议上不可用”，本实验按首选路线实现 CDPA-MMD。

##### 实现自检（smoke / 诊断，不计入主矩阵）

- 2 epoch、2000 条 source 的 smoke：MMD 数值稳定，3 层 MMD 均在 [0.2, 1.1]，无 NaN/Inf。
- λ_mmd=0 与 lr=0 诊断：确认 MMD 项可关闭、断点续训可复现；首轮 CE 的尖峰
  （3.44 → 20.4 → 数步内回落）来自 RMSprop 首步按 sign 更新乘以特征范数，
  A-E2 的 λ_adv=0 诊断同样出现（首 10 batch 均值 6.81，225 batch 首轮 3.87），
  属于配方本身的瞬态，不是 CDPA 的 bug（详见 8.1.11）。
- 梯度探针（epoch 1，`grad_probe.json`）：λ_mmd·MMD 的参数梯度范数 / CE 的参数梯度范数 = **0.0099**（约 1%）；
  三层 MMD 值 conv 0.932 / fc1 0.584 / fc2 0.230（越深越小，说明域差异主要在浅层卷积特征）。

#### 8.1.5 训练配方与成本

| 项目 | 值 |
|---|---|
| 预训练 | B-E1 source-only checkpoint（RMSprop lr=1e-5，batch 200，75 epoch，同 seed） |
| 微调优化器 | RMSprop，lr=1e-5，alpha=0.99，eps=1e-8，weight_decay=0 |
| batch size | 200（source）+ 200（target） |
| epochs | 75 |
| 输入 | 原始 int8 幅度，不归一化 |
| λ_mmd | 0.1（官方值） |
| MMD 层 | conv（10752）、fc1（4096）、fc2（4096） |
| MMD 核 | RBF，kernel_num=5，kernel_mul=2.0，批内中位数带宽 |
| checkpoint | 每 5 epoch 覆盖写 outputs/models/a_e3/<run>/ckpt.pt（约 533 MB/run，含 optimizer） |
| GE probe | 每 2 epoch，500 条攻击轨迹，step=100（只记录，不早停、不选模型） |
| attack acc | 每 5 epoch 与训练结束 |

单 run 实测：75 epoch / 1726–1951 s（25–26 s/epoch）；6 run 合计 11239 s ≈ 3.12 GPU 小时。
推理与评估：每 run 10000 条攻击轨迹前向约 5 s；GE 评估（CPU）每 run 约 1 s。

#### 8.1.6 主结果：GE、NTGE 与 SR

口径：NTGE 主口径为**首次 GE=0** 的攻击轨迹数（step=100），未达成的 run 截尾记 10000；
`stable` 口径要求首次 GE=0 之后一直保持 0，用于识别“短暂触底又弹回”。SR@10k 指
GE@10000=0 的 run 比例。所有数字来自 `results/metrics.csv`、`results/summary.json`，
逐 run 原始评估在 `results/eval/`（24 个 JSON）。

##### desync50

| 方法 | NTGE（首次） | 达成 | 稳定达成 | GE@1k | GE@10k | SR@10k | attack acc | N_total@GE=1 |
|---|---|---|---|---|---|---|---|---|
| Source Only | 10000 ± 0 | 0/3 | 0/3 | 96.3 | 22.7 ± 11.4 | 0.00 | 0.0040 | 10000 |
| DANN | 9166.7 ± 1443.4 | 1/3 | 1/3 | 68.7 | 4.0 ± 5.3 | 0.33 | 0.0051 | 54166.7 |
| CDAN | 10000 ± 0 | 0/3 | 0/3 | 15.0 | 9.3 ± 6.4 | 0.00 | 0.0042 | 55000 |
| **CDPA-MMD** | **5700.0 ± 624.5** | **3/3** | **3/3** | 30.7 | **0.0 ± 0.0** | **1.00** | 0.0043 | 50700 |

逐 run（GE@10k，seed 42/43/44）：SO 32/10/26（均未到 0）；DANN 0/10/2（仅 s42 在 7500 条触底，稳定点同为 7500）；
CDAN 2/13/13（均未到 0）；CDPA **0/0/0**（首次 6400/5200/5500，稳定 8000/5500/5500）。

desync50 上 CDPA-MMD 是**唯一三个 seed 都稳定达到 GE=0** 的方法：NTGE 5700 ± 625，
相对 10k 评估上限节省 43% 攻击轨迹（相对 DANN 的 7500 节省 24%）；SR@10k = 100%。DANN 只有 s42 达成
（且直到 7500 条才触底），CDAN 的三个 seed 在 10k 内都未触底，尽管其 GE@1k（15.0）明显
低于 CDPA-MMD（30.7）——即 CDAN 早期排序更好，但尾部无法收敛到 0。

##### desync100

| 方法 | NTGE（首次） | 达成 | 稳定达成 | GE@1k | GE@10k | SR@10k | attack acc | N_total@GE=1 |
|---|---|---|---|---|---|---|---|---|
| Source Only | 3700.0 ± 5461.7 | 2/3 | 0/3 | 3.0 | 23.0 ± 10.6 | 0.00 | 0.0047 | 3700 |
| DANN | 8300.0 ± 2944.5 | 1/3 | 0/3 | 19.0 | 11.0 ± 6.1 | 0.00 | 0.0042 | 53300 |
| CDAN | 6566.7 ± 5105.2 | 2/3 | 1/3 | 29.7 | 13.7 ± 13.1 | 0.33 | 0.0038 | 51566.7 |
| **CDPA-MMD** | **3700.0 ± 5461.7** | 2/3 | 1/3 | 12.7 | **4.0 ± 4.6** | 0.33 | 0.0040 | 48700 |

逐 run：SO 800/300/未达（GE@10k 15/19/35）；DANN 4900/未达/未达（7/8/18）；
CDAN 9000（稳定 9000）/700/未达（0/26/15）；CDPA **300（稳定 7700）/800（稳定未达）/未达**（0/9/3）。

desync100 上三种适应方法的 NTGE 都**没有超过** Source Only：CDPA 均值相同（3700），
配对差值 -500/+500/0；DANN/CDAN 反而更差（+4600/+2867，负迁移）。但 CDPA 的 GE@10k
最低（4.0 ± 4.6，SO 为 23.0 ± 10.6），且只有它把末态 GE 压在个位数——说明适应并非完全无效，
只是在这个偏移上不足以让排序优势稳定跨过 0 点。

##### 一句话读法

desync50：**CDPA-MMD 明显更强**（3/3 稳定 GE=0，NTGE 5700）。
desync100：**CDPA-MMD 与 Source Only 打平（NTGE），但尾部 rank 更低、更稳**；
通用 UDA 的 DANN/CDAN 在该偏移上出现负迁移。

#### 8.1.7 图

全部为 3.5 英寸单栏宽、300 dpi、PNG + PDF 矢量、衬线字体；Y 轴 0–256 全量程，
对数版将 rank=0 映射为 0.5 触底（与 E0/B-E1/A-E2 一致）。

| 图 | 文件 | 内容与观察 |
|---|---|---|
| desync50 线性 | `figures/a_e3_ge_desync50.{png,pdf}` | CDPA-MMD（红）约 5700 条触底并保持 0；DANN 在 7500 触底；CDAN 尾部约 10、SO 约 20 |
| desync50 对数 | `figures/a_e3_ge_desync50_log.{png,pdf}` | 同上，可分辨 1–10 量级的尾部差异；CDPA 触底后无回升 |
| desync100 线性 | `figures/a_e3_ge_desync100.{png,pdf}` | CDPA 均值最低（约 3–4）；SO 在 4000–8000 条区间回升到 40+；CDAN/DANN 中段 10–20 |
| desync100 对数 | `figures/a_e3_ge_desync100_log.{png,pdf}` | 同上；SO 的“先降后升”在 log 轴上更清楚（域偏移导致的排序震荡） |
| NTGE 柱状 | `figures/a_e3_ntge.{png,pdf}` | 四方法 × 两偏移，柱内标注稳定达成 seed 数（如 3/3、1/3）；误差棒为 3 seed 标准差，截尾 10000 |
| GE@10k 柱状 | `figures/a_e3_ge10k.{png,pdf}` | desync50：CDPA=0、DANN=4.0、CDAN=9.3、SO=22.7；desync100：CDPA=4.0 最低；虚线为随机猜测 127.5 |
| 训练动力学 | `figures/a_e3_cdpa_dynamics.{png,pdf}` | 四联图：CE（3.6→0.35）、MMD（d50 2.3→0.80；d100 3.4→1.23–1.44）、500 条 GE probe、源域 val acc |

MMD 曲线显示对齐损失在前 10 epoch 快速下降后进入平台；desync100 的残余 MMD（1.23–1.44）
明显高于 desync50（0.80–0.89），与“d100 适应更难”的结论一致。

#### 8.1.8 汇总表：四方法 × 两偏移

完整表见 `results/table_methods.csv`；以下为论文用精简版（均值 ± 标准差，3 seeds）。

| 方法 | desync50 NTGE | desync50 GE@10k | desync100 NTGE | desync100 GE@10k |
|---|---|---|---|---|
| Source Only | 10000 ± 0（0/3） | 22.7 ± 11.4 | 3700 ± 5462（2/3） | 23.0 ± 10.6 |
| DANN | 9167 ± 1443（1/3） | 4.0 ± 5.3 | 8300 ± 2944（1/3） | 11.0 ± 6.1 |
| CDAN | 10000 ± 0（0/3） | 9.3 ± 6.4 | 6567 ± 5105（2/3） | 13.7 ± 13.1 |
| **CDPA-MMD** | **5700 ± 625（3/3）** | **0.0 ± 0.0** | **3700 ± 5462（2/3）** | **4.0 ± 4.6** |

配对比较（逐 seed 的 NTGE，未达成按 10000）：
- CDPA vs DANN：desync50 3 胜 0 负；desync100 2 胜 1 平。
- CDPA vs CDAN：desync50 3 胜 0 负；desync100 1 胜 1 平 1 负。
- CDPA vs Source Only：desync50 3 个 seed 全部更优（delta -3600/-4800/-4500）；
  desync100 delta -500/+500/0（净 0）。

#### 8.1.9 置信度与校准诊断

沿用 A-E2 的口径：`mean_max_softmax`、`mean_entropy_nats`、15-bin ECE，
以及“confident wrong”比例 = 预测错误且 max softmax ≥ 0.9 的轨迹占比（3 seed 均值）。

| 偏移 | 方法 | attack acc | ECE | confident-wrong (≥0.9) | 平均熵 (nats) |
|---|---|---|---|---|---|
| desync50 | Source Only | 0.0040 | 0.556 | 0.193 | 1.62 |
| desync50 | DANN | 0.0051 | 0.822 | 0.539 | 0.50 |
| desync50 | CDAN | 0.0042 | 0.846 | 0.597 | 0.43 |
| desync50 | **CDPA-MMD** | 0.0043 | **0.718** | **0.333** | 0.85 |
| desync100 | Source Only | 0.0047 | 0.704 | 0.388 | 1.00 |
| desync100 | DANN | 0.0042 | 0.889 | 0.702 | 0.29 |
| desync100 | CDAN | 0.0038 | 0.944 | 0.857 | 0.15 |
| desync100 | **CDPA-MMD** | 0.0040 | **0.732** | **0.355** | 0.80 |

读法：attack acc 都在 0.4% 左右（256 类随机猜测 0.39%），但置信度分布差异极大。
DANN/CDAN 把绝大多数轨迹压到接近 one-hot（熵 0.15–0.50 nats），其中约 54%–86% 是
“高置信度错误”——这正好对应 GE 曲线尾部上翘（尤其是 SO/DANN/CDAN 在 desync100 中段
回升）以及“早期排序好、后期无法收敛到 0”的行为。CDPA-MMD 是三种适应方法里校准最好的
（ECE 0.72–0.73、confident-wrong 0.33–0.36），但仍明显差于同域 Source Only 的 0.19/0.39。
因此 CDPA 的优势至少有一部分来自“没有把错误密钥过度自信化”，而不是纯粹的特征可分性。

#### 8.1.10 攻击成本

- 每次适应训练：75 epoch，1726–1951 s（均值 1873 s ≈ 31.2 min，25–26 s/epoch）；
  6 次合计 **11239 s = 3.12 GPU 小时**（RTX 5060 Laptop，含每 2 epoch 的 500 条 GE probe）。
- 适应轨迹成本：三种适应方法各使用 45000 条 target_adapt 无标签轨迹；Source Only 为 0。
- 攻击成本双口径（desync50 / desync100，均值）：
  - N_attack@GE=1 = NTGE：CDPA 5700 / 3700；DANN 9167 / 8300；CDAN 10000 / 6567；SO 10000 / 3700。
  - N_total@GE=1 = N_attack + 45000：CDPA 50700 / 48700；DANN 54167 / 53300；CDAN 55000 / 51567；SO 10000 / 3700。
- 评估成本：每 run 10000 条前向约 5 s（GPU）+ GE 计算约 1 s（CPU）；24 个评估合计 < 3 min。
- 结论：若只按攻击轨迹计，CDPA 在 desync50 上以 5700 条优于所有基线；若把 45000 条
  无标签适应轨迹计入总成本，则 CDPA 的总成本（≈5.1 万条）高于 Source Only 的 1 万条，
  只有在“适应数据可免费获得”的场景下才划算——这一点必须在论文中明写。

#### 8.1.11 失败、限制与异常

| 编号 | 现象 | 处理与解释 |
|---|---|---|
| F1 | desync100 s44 在 10k 内未达 GE=0（末态 3，GE@1k 38） | 保留；d100 残余 MMD 1.44 最高、seed 间方差大（NTGE 300/800/未达），不剔除 |
| F2 | desync50 s42 首次 6400 触底，但 6400–8000 之间回升，稳定点 8000 | 主口径记 6400、稳健口径记 8000；两口径都报，不择优 |
| F3 | desync100 s42 在 300 条“侥幸”触底后回升到 7700 才稳定 | 同上；说明单点 GE=0 不等于攻击成功，必须看稳定口径 |
| F4 | DANN/CDAN 在 desync100 负迁移（NTGE 比 SO 差 +4600/+2867） | 保留并归因：对抗对齐在小 λ/无 BN 配方下压不过域差异，且过自信放大错误排序 |
| F5 | 官方 MMD 实现 `x.expand` 在 4096×200 下需 ~2.6 GB，smoke 时 OOM | 改为 `||x||²+||y||²-2xy` 的矩阵乘等价式，数值一致；写入 `run_meta.mmd_impl_note` |
| F6 | AdaBN 备选路线不可用 | Official CNN 无 BatchNorm，不改结构无法实现；理由已写入 8.1.4，未强行改结构 |
| F7 | `ops_bash` 在本机多次 `EXECUTOR_UNAVAILABLE`（niubash hardlink awk.exe） | 全部命令改走 run_code 内 node `child_process.spawnSync`；监控与收尾用 Windows 计划任务 |
| F8 | `analyze_confidence_a_e3.py` 初次运行路径错误（REPO=parents[3]）与 cdpa run 名生成错误 | 修为 parents[2] 与 `cdpa_<shift>_s<seed>`，重跑后 24 行完整；不删除错误版本痕迹，日志保留 |

其它限制：单数据集家族（ASCAD v1 fixed-key）、单源域、3 seeds；GE probe 仅 500 条
（不参与选模型）；MMD 带宽用批内统计，batch=200 时估计有噪声；Official CNN 无 BN，
无法实现 AdaBN / 无法用 BN 统计量做域对齐。

#### 8.1.12 结论边界

回答两个问题：

1. **领域专用 vs 通用 UDA 谁更强？** 在 desync50 上 CDPA-MMD 明确更强：唯一 3/3 稳定 GE=0，
   NTGE 5700 ± 625，GE@10k=0，SR=100%；DANN 仅 1/3、CDAN 0/3、SO 0/3。在 desync100 上
   CDPA 的 NTGE 与 SO 打平（3700），但 GE@10k 最低（4.0），且没有出现 DANN/CDAN 的负迁移。
   因此“领域专用更强”只在中等偏移上成立，强偏移上优势退化为“更稳的尾部”。
2. **为 CDAN-SCA 树立的门槛**：desync50 必须超过 **NTGE ≤ 5700 且 3/3 稳定 GE=0**；
   desync100 必须超过 **GE@10k ≤ 4.0、NTGE ≤ 3700（至少 2/3 达成）**，同时不得出现
   DANN/CDAN 式负迁移（NTGE 不得高于 SO）。校准门槛：ECE ≤ 0.73、confident-wrong ≤ 0.36
   （CDPA 的水平），否则即使 GE 略好也可能只是“更自信的错误”。

边界：结论绑定于本协议（Official CNN、RMSprop 1e-5、75 epoch、45000 条适应轨迹、
ASCAD v1 fixed-key → desync50/100）；CDPA 的成本口径依赖“适应轨迹免费”的假设；
3 seeds 的 NTGE 方差在 desync100 上很大（±5462），均值排序需谨慎。

#### 8.1.13 下一步实验

1. **CDAN-SCA 主方法对照**：把 CDPA 的多层 MMD（conv+fc1+fc2）作为正则项并入 CDAN-SCA
   （条件对抗 + 熵加权 + 多层 MMD），在完全相同的 6 个 run 上对比 8.1.12 的门槛。
2. **λ_mmd 单变量扫描**：desync100 上取 λ ∈ {0.03, 0.1, 0.3}（每档 2 seeds），检验
   “残余 MMD 1.2–1.4 是否因对齐强度不足”，其余配方不变。
3. **desync100 的适应长度/学习率调度**：在 75 epoch 基础上加 cosine 或后 25 epoch 降 lr，
   检验 F1/F3 的尾部震荡是否来自优化末期步长过大。
4. **校准后处理**：对 DANN/CDAN/CDPA 统一做 temperature scaling（用 target_adapt 拟合，
   不用 attack），看 ECE/confident-wrong 改善是否能转化为 GE 尾部改善。
5. **跨数据集验证**：在 CDPA 官方 ASCAD_desync100 或 ASCAD variable-key 上复跑
   CDPA-MMD 与 Source Only，确认“中等偏移强、强偏移打平”的结论是否可迁移。

#### 8.1.14 Center-CMMD：去公共分量的类条件对齐（oracle 上限测试，5 seed）

##### 8.1.14.1 实验级别与动机

级别：**pilot（上限测试）**——5 seed × 2 偏移，oracle 类标签不可部署，只用于回答
8.1.12 / 8.1.15 留下的唯一未验证分支：**类条件对齐到底该在哪个特征空间做**。

行程：s42 在本地 RTX 5060（2026-12-03），s43/s44 在服务器 2×RTX 4090（2026-12-03 22:20–23:26），
s45/s46 在服务器补跑（2026-12-04 17:02–18:09）。

8.1.15 的 P-CMMD 把类原型项加在原始归一化特征空间：desync50 NTGE 6233（2/3 稳定）、
desync100 6733（0/3），都差于 base CDPA-MMD（5700 3/3、3700 2/3）。8.1.15-2 的几何解释是：
256 个源类原型两两余弦 0.977（几乎共线），去全局均值后降到 −0.004（正交），
源/目标同类原型去均值后仍有 0.309/0.185——类信息存在，但被公共分量淹没。
因此在原始空间里 `||f − mu_c^S||^2` 退化成「把目标样本拉向源域全局均值」，与全局 MMD 互相拆台。

##### 8.1.14.2 假设

- **H1（值得对齐）**：去掉公共分量的残差空间里做类条件对齐，类原型项才有独立于全局 MMD
  的作用，NTGE 应低于 P-CMMD-oracle（d50 6667、d100 6733）。
- **H0（无事可做）**：类信息本来由公共分量承载，去掉后两域同类残差方向已一致，类条件项
  恒为常数，NTGE 与 base 持平或更差。

判定门槛沿用 8.1.12：d50 stable NTGE ≤ 5000 且 d100 GE@10k ≤ 8 才算 H1 成立、才值得继续投入。

##### 8.1.14.3 方法：Center-CMMD

只改一处几何处理，其余（主干、MMD、优化器、数据、epoch）与 P-CMMD 完全相同：

1. 按原 `compute_prototypes` 算归一化类原型 `mu_s_n`、`mu_t_n`（256 × 4096）；
2. `center = mean_c mu_s_n[c]`（256 个源类原型的平均方向 ≈ 公共分量）；
3. 残差原型 `mu_c = normalize(mu_s_n - center)`、`mu_t^c = normalize(mu_t_n - center)`；
4. 训练时目标特征 `f_c = normalize(normalize(f) - center)`，损失仍为
   `L_proto = mean_j sum_c Q_jc (2 - 2 <f_c^j, mu_c^c>)`。

第 3/4 步的重新单位化是必要的：残差只占约 2% 的能量，不归一化时 `d2` 会缩到 1e-4 量级，
`beta=0.05` 的实际梯度比 P-CMMD 弱两个数量级，就不是单变量对照了。
实现见 `scripts/train_cdpa_center.py`（`compute_prototypes_centered`）。

##### 8.1.14.4 协议与成本（5 seed）

| 项 | 值 |
|---|---|
| run | `cdpa_center_{desync50,desync100}_s{42,43,44,45,46}`（10 个）|
| 类标签 | **oracle**（目标侧 Q 用真实标签 one-hot）——只测上限，不进主表 |
| 其余 | Official CNN、RMSprop 1e-5、batch 200、75 epoch、原始 int8、lambda_mmd=0.1、beta=0.05（warmup 12）、tau=0.1、proto_layer=fc2 |
| 初始化 | B-E1 同 seed checkpoint |
| 数据 | 与 A-E3 完全一致（target_adapt 45000 不参与攻击成本，N_total 单列）|
| 成本 | s42–s44 六个 run 14520.6 s（4.03 GPU·h）；s45/s46 的 4 个 center run + 4 个 base 对照 run 共 7569 s（2.10 GPU·h）；5 seed 合计 22089.6 s ≈ **6.14 GPU·h** |

补跑说明（2026-12-04）：`scripts/run_pair_5seed.sh` 在 `/data/ai4sci4/uda_sca_2026/work` 下启动，
GPU0 串行 desync50、GPU1 串行 desync100，每路 s45 base → s45 center → s46 base → s46 center；
17:02:19 起、18:09:52 写 `PAIR_DONE.txt`，墙钟 68 min，8 个 run 全部 exit=0。
服务器 2026-12-04 06:50 的自动升级造成 NVML driver/library mismatch（用户态 580.196.07 vs 内核模块 580.178.04），
用同版本旧库（`/data/ai4sci4/uda_sca_2026/nv178`，由 Ubuntu security 源 `libnvidia-compute-580 580.178.04` 解包）
经 `LD_LIBRARY_PATH` 绕过，无需重启；GPU 空闲时 7.2–18.4 s/epoch。日志在 `logs/pair_srv_base_*`、`logs/pair_srv_center_*`。

##### 8.1.14.5 结果（5 seed）

逐 seed（stable 为空 = 未达稳定 GE=0；transient = 触 0 后回升）：

| 偏移 | 方法 | seed | NTGE first | NTGE stable | GE@1k | GE@2k | GE@5k | GE@10k | 零点数 | attack acc |
|---|---|---|---|---|---|---|---|---|---|---|
| desync50 | base | 42 | 6400 | 8000 | 25 | 7 | 2 | 0 | 25 | 0.0046 |
| desync50 | base | 43 | 5200 | 5500 | 17 | 10 | 1 | 0 | 48 | 0.0046 |
| desync50 | base | 44 | 5500 | 5500 | 50 | 37 | 1 | 0 | 46 | 0.0037 |
| desync50 | base | 45 | 5200 | 5200 | 25 | 40 | 1 | 0 | 49 | 0.0051 |
| desync50 | base | 46 | 2900 | 4400 | 12 | 12 | 0 | 0 | 67 | 0.0046 |
| desync50 | center | 42 | 4100 | 5000 | 6 | 2 | 0 | 0 | 56 | 0.0045 |
| desync50 | center | 43 | 5500 | 5500 | 34 | 22 | 6 | 0 | 46 | 0.0039 |
| desync50 | center | 44 | 3500 | 3700 | 29 | 9 | 0 | 0 | 65 | 0.0043 |
| desync50 | center | 45 | 2500 | 4600 | 5 | 18 | 0 | 0 | 66 | 0.0053 |
| desync50 | center | 46 | 2300 | 2800 | 7 | 4 | 0 | 0 | 76 | 0.0054 |
| desync100 | base | 42 | 300 | 7700 | 0 | 1 | 0 | 0 | 83 | 0.0034 |
| desync100 | base | 43 | 800 | transient | 0 | 18 | 3 | 9 | 5 | 0.0043 |
| desync100 | base | 44 | — | 未达 | 38 | 19 | 4 | 3 | 0 | 0.0043 |
| desync100 | base | 45 | 900 | transient | 0 | 25 | 37 | 55 | 2 | 0.0038 |
| desync100 | base | 46 | — | 未达 | 34 | 52 | 3 | 26 | 0 | 0.0045 |
| desync100 | center | 42 | 300 | 7200 | 0 | 2 | 0 | 0 | 82 | 0.0046 |
| desync100 | center | 43 | 800 | transient | 1 | 23 | 3 | 1 | 1 | 0.0047 |
| desync100 | center | 44 | 3200 | 3200 | 12 | 6 | 0 | 0 | 69 | 0.0048 |
| desync100 | center | 45 | 700 | transient | 0 | 0 | 0 | 2 | 32 | 0.0051 |
| desync100 | center | 46 | — | 未达 | 9 | 32 | 4 | 12 | 0 | 0.0049 |

5 seed 汇总（stable 截尾 10000）：

| 偏移 | 方法 | NTGE first（均值±sd）| NTGE stable（均值±sd）| 稳定 GE=0 | GE@10k（均值±sd）| attack acc |
|---|---|---|---|---|---|---|
| desync50 | base CDPA-MMD | 5040±1293 | 5720±1352 | 5/5 | 0.00±0.00 | 0.0045 |
| desync50 | **Center-CMMD + oracle** | **3580±1301** | **4320±1076** | **5/5** | 0.00±0.00 | 0.0047 |
| desync100 | base CDPA-MMD | 4400±5117 | 9540±1029 | 1/5 | 18.60±22.70 | 0.0041 |
| desync100 | **Center-CMMD + oracle** | **3000±4076** | **8080±2985** | **2/5** | **3.00±5.10** | 0.0048 |

##### 8.1.14.6 5 seed 配对对照（同 seed 相减）

| 偏移 | seed | base stable | center stable | 差（center − base）|
|---|---|---|---|---|
| desync50 | 42 | 8000 | 5000 | **−3000** |
| desync50 | 43 | 5500 | 5500 | 0 |
| desync50 | 44 | 5500 | 3700 | **−1800** |
| desync50 | 45 | 5200 | 4600 | **−600** |
| desync50 | 46 | 4400 | 2800 | **−1600** |
| **desync50 配对均值** | — | 5720 | 4320 | **−1400 ± 1158**（t = −2.70，df=4，双尾 p = 0.054；4 胜 1 平 0 负）|
| desync100 | 42 | 7700 | 7200 | −500 |
| desync100 | 43 | 10000 | 10000 | 0（两边都 transient）|
| desync100 | 44 | 10000 | 3200 | **−6800** |
| desync100 | 45 | 10000 | 10000 | 0（两边都 transient）|
| desync100 | 46 | 10000 | 10000 | 0（两边都未达）|
| **desync100 配对均值** | — | 9540 | 8080 | **−1460 ± 2993**（t = −1.09，df=4，双尾 p = 0.34；2 胜 3 平 0 负）|

读法：

- **desync50：补到 5 seed 后方向被证实，幅度略收窄，处于显著边缘。** 4 胜 1 平 0 负、−1400 条（−24.5%）、
  t = −2.70、双尾 p = 0.054。3 seed 版的 −1600（p = 0.21，2 胜 1 平）不是噪声，但也谈不上 5% 水平显著；
  可以说「方向一致、幅度约 25%」，不能说「显著优于 base」。added seed 的方差同时变小（sd 1352 → 1076）。
- **desync100：−1460 全部来自 s44 一个 seed（−6800）**；s43/s45 两边都 transient、s46 两边都未达，配对差为 0。
  t = −1.09、p = 0.34，不显著。唯一稳健的正面信号是稳定率 1/5 → 2/5、GE@10k 18.6 → 3.0。
- **相对 P-CMMD oracle（同一 oracle 设定的直接前身，3 seed 均值 d50 7300、d100 7967）**，center 的 4320 / 8080
  都更低；这是「去公共分量」这一改动本身更可靠的证据，不依赖 base 的 seed 波动。仍不能写成
  「Center-CMMD 全面优于 P-CMMD」——d100 s42 同 seed 下它 7200，比 P-CMMD oracle 的 3900 差 3300。

##### 8.1.14.7 图（5 seed）

- `figures/center_cmmd5s_ge_desync50.png` / `.pdf`（线性）、`figures/center_cmmd5s_ge_desync50_log.png` / `.pdf`（对数）
- `figures/center_cmmd5s_ge_desync100.png` / `.pdf`、`figures/center_cmmd5s_ge_desync100_log.png` / `.pdf`
- `figures/center_cmmd5s_ntge.png` / `.pdf`（stable NTGE 柱，柱内标注 k/5 稳定数）
- `figures/center_cmmd5s_paired.png` / `.pdf`（逐 seed slope：base → center；空心 = 未稳定，虚线 = 10k 截尾）

图规格沿用论文标准（3.5 in 单栏、300 dpi、serif、Y 轴 0–256、对数版 rank=0 映射 0.5）。
GE 曲线是 **5 seed 均值 + ±1 sd 阴影**。3 seed 旧图（`center_cmmd3s_*`）与单 seed 旧图（`center_cmmd_*`，s42）保留用于回看，
不与新图混用。P-CMMD oracle 只有 6 个稀疏采样点，仍只进柱图、不进 GE 曲线图。

##### 8.1.14.8 结论、机制与限制

**门槛判定（5 seed）**：d50 stable 均值 4320 ≤ 5000、d100 GE@10k 均值 3.0 ≤ 8，形式上 H1 成立；
d50 配对 p = 0.054 处于显著边缘，d100 不显著。拆开看：

- **desync50 是「方向稳定、幅度有限」的改善**：5720 → 4320（−1400 条，−24.5%），4 胜 1 平 0 负，
  方差同时变小（sd 1352 → 1076）。补到 5 seed 后 p 从 0.21 降到 0.054，说明 3 seed 的结论不是噪声。
- **desync100 是「均值变好但方差爆炸」**：9540 → 8080，sd 从 1029 涨到 2985，改善全部来自 s44；
  s43/s45 两边都 transient、s46 两边都未达。稳定率 2/5 vs 1/5、GE@10k 3.0 vs 18.6 是唯一稳健的正面信号，
  不足以说 d100 被解决。

因此 H1 的正确表述是：**「去公共分量」在中偏移（d50）上带来约 25%、方向一致的稳定改善；在强偏移（d100）
上只提高了「至少一个 seed 能收敛」的概率，没有解决域崩溃本身。** 不能写成「Center-CMMD 全面优于 P-CMMD」。

**机制证据（`proto_diag.json` + 曲线形态）**：

| 量 | d50 | d100 | 读法 |
|---|---|---|---|
| `center_norm` | 0.9730 | 0.9731 | 公共分量占归一化原型的 97%，与 8.1.15-2 的 0.977 一致 |
| `inter_class_cos`（去中心后）| −0.0039 | −0.0039 | 类原型在残差空间两两正交，类信息确实被释放 |
| `proto_dist_mean`（源/目标同类原型 d2）| 3.31e-4 | 3.69e-4 | cos > 0.9998：类原型层面对齐已经完成 |
| `final_proto_loss` | 1.955 | 1.966 | 但单个样本到原型的 d2 ≈ 1.95（cos ≈ 0.02）：样本层面完全没拉紧 |
| `pseudo_acc` / `q_entropy` | 1.0 / 0 | 1.0 / 0 | oracle 标签，Sinkhorn 退化为硬分配 |

（表中 d50/d100 是 s42 的值；s43–s46 的几何诊断与之一致：`center_norm` 0.9719–0.9731、
`inter_class_cos` 全 −0.0039、`proto_dist_mean` 2.7e-4–3.7e-4、`pseudo_acc` 全部 1.0——几何层结论不随 seed 变，
随 seed 变的是下游的样本级拉力效果。）

这个组合给出一个干净的诊断：**去中心后，源域与目标域的「类均值」在残差空间几乎重合，但目标样本围着类均值散得很开
（cos ≈ 0.02）。** 类条件项于是只在类原型这一层「无事可做」，真正作用的是对每个样本的残差方向施加一个弱而持续的拉力——
这解释了 d50 只把稳定点从 5720 提前到 4320（量级有限），而不是直接压到几十条。

**限制**：

1. **oracle 类标签**。用目标真实标签算 Q，只测几何上限，不能与无监督的 P-CMMD（伪标签）直接并列进主表。
2. **d100 仍不稳定**。2/5 稳定，s43/s45 transient，s46 未达；强偏移下的域崩溃没有被解决。
3. **p = 0.054 不是显著**。若要把「−1400 条」写成显著结论，需扩到 8–10 个 seed。
4. **置信度诊断仍是 3 seed**。8.1.9 的 ECE / confident-wrong 只覆盖 s42–s44，s45/s46 未纳入（需 ckpt + adapt 前 5000 条重算）；
   结论口径不受影响，但表里的 n 应理解为 3。
5. **成本与硬件混合**。5 seed 合计 22089.6 s = 6.14 GPU·h，其中本地 5060 的 2 个 run 占 2.13 h（60.9 / 41.2 s/ep），
   4090 空闲时 7.2–18.4 s/ep；混合硬件的 s/epoch 不能直接比较。

**异常（F14）**：`train_cdpa_center.py` 生成时 `protocol_note` 字符串被截断成 `本次在去公共分量的残差空间计算该??`
（U+FFFD 替换字符，源码第 290 行）。已修源码并回写两个 `run_meta.json` 的该字段；不影响训练与评估数值，仅影响元数据可读性。

**异常（F15）**：2026-12-04 06:50 系统自动升级造成 NVML driver/library mismatch，两台同名账号均无 sudo、无法重启；
用 580.178.04 旧用户态库经 `LD_LIBRARY_PATH` 绕过（见 8.1.14.4）。s45/s46 的 8 个 run 在修复后的 GPU 上完成，结果有效。

#### 8.1.15 Gated Center-CMMD：把 oracle 换成可部署的伪标签 + 一致性门控（pilot）

##### 8.1.15.1 实验级别与动机

级别：**pilot（可部署性验证）**——2 个 run（desync50/desync100 × seed 42）。先决诊断显示门控的
可用信号极弱，因此不直接铺 3/5 seed，先用 1 seed × 2 偏移判断「伪标签能否替代 oracle」，
结果明确后再决定是否扩 seed。

8.1.14 的 Center-CMMD 把类条件项的目标侧分配换成 oracle 真标签，desync50 stable NTGE 从
5720 降到 4320（配对 −1400，t=−2.70，p=0.054），是这条线上唯一方向一致的正增益；但 oracle
不可部署——真实攻击没有目标域标签。要让「去公共分量 → 类条件对齐」成为方法，必须回答：
**没有标签时，目标侧的类别分配从哪里来？**

两条候选路径：

- **Sinkhorn 软分配**（8.1.15 的 P-CMMD 做法）：不需要标签，但分配由模型自己的 logits 决定；
  在 per-trace acc≈随机（0.4%）时，软分配会被模型的系统性偏置主导，P-CMMD 实测输给 base
  （d50 6233 vs 5700、d100 6733 vs 3700）。
- **伪标签 + 平移一致性门控**（本实验）：同一目标 batch 做两次独立的随机平移，只有
  「两视图 argmax 一致且平均置信度 ≥ τ」的样本才参与类条件项。思路是：平移是 desync 的
  物理成因，对平移稳健的样本更可能是真信号而不是噪声。

本实验还叠加了 **P345 的源域平移增广**（`--shift-aug-max 100 --shift-aug-warmup 15
--shift-aug-frac 1.0 --mode zero`，与 CDPA-MMD+aug100w15 完全同配方），因为增广本身就是
这条线上最强的单一组件（5 seed 10/10 稳定、d50 1960、d100 940）；用户要求把门控版与增广串联，
而不是单独再跑一遍无增广的门控版。

##### 8.1.15.2 先决诊断：门控在未增广模型上筛不出可用样本

在写训练代码之前，先用已训练好的 base CDPA-MMD（A-E3 的 `cdpa_{shift}_s42` checkpoint）
在 target_adapt 前 5000 条上做**不训练**的门控可行性诊断：对每条轨迹做 5 次独立的 ±100
零填充平移，统计一致性、置信度与门控样本的真实准确率（真实标签只统计，不参与筛选）。
脚本 `scripts/diag_gate.py`，结果 `results_center/gate_diag/*.json`。

| 指标 | desync50 | desync100 | 说明 |
|---|---|---|---|
| 源域参照准确率 | 97.9% | 97.9% | 同一 checkpoint 在 source_train 前 2000 条上——模型本身正常 |
| 单视图（平移后）准确率 | 0.86% | 0.72% | 随机基线 1/256 = 0.39% |
| 单视图平均最大概率 | 0.869 | 0.867 | 高度自信 |
| 两视图 argmax 一致率 | 8.5–9.1% | — | 平移直接打乱预测 |
| 5 视图全一致样本 | 6 / 5000（0.12%） | 1 / 5000 | 门控几乎全关 |
| 平均概率（5 视图 TTA）准确率 | 0.60% | — | TTA 也救不回来 |
| 门控（平均置信 ≥ 0.9）筛选 | 39.3% 样本，acc 0.66% | 25.7%，acc 0.70% | 留下来的仍是「自信但错」 |

**结论（作为先验）**：在**未增广**的模型上，一致性门控筛出的样本准确率与随机无实质差异
（0.66% vs 0.39%，样本量 1963），伪标签不可用。但这不能直接外推到本实验：训练中叠加
±100 平移增广后，模型对平移的稳定性会显著提高（这正是 P345 增广有效的原因），
门控的一致率与门控准确率可能同时改善。**这一点只能由训练后的 gate 诊断回答**，
因此训练脚本每个 epoch 记录 `gate_frac`、`gated_acc`（门控样本的真实准确率）、
`gate_top1_share`（门控样本的预测集中度，诊断坍缩），训练结束再在 target_adapt 前 5000 条上
做一次终局门控诊断。

##### 8.1.15.3 方法：Gated Center-CMMD

与 Center-CMMD 只差「目标侧类别分配从 oracle 换成伪标签 + 门控」，其余完全不动：

1. **源域增广**（P345 同配方）：每个源 batch 做逐轨迹独立随机整数平移
   `shift ~ U[-S, S]`（S 从 0 线性 ramp 到 100，warmup 15 epoch），越界补 0；
2. **目标域双视图**：同一目标 batch 再各做一次独立平移得到 `t1`、`t2`（不参与梯度）；
3. **门控**：`g_j = 1[argmax p1_j == argmax p2_j 且 0.5(max p1_j + max p2_j) >= tau_gate]`，
   `tau_gate = 0.9`；伪标签 `c_j = argmax (p1_j + p2_j)`；
4. **类条件项**（只对门控样本，特征用原始目标输入，与原型同分布）：
   `L_gated = sum_j g_j (2 - 2 cos(f_c_j, mu_c^{c_j})) / sum_j g_j`，
   其中 `f_c = normalize(normalize(f) - center)`、`mu_c = normalize(normalize(mu) - center)`，
   `center` 为 256 个源类原型归一化后的平均方向（每 epoch 用当前模型重算）；
5. **总损失**：`CE(source) + lambda_mmd * sum_layers MMD + beta(t) * L_gated`，
   `beta(t) = 0.05 * min(1, epoch/12)`。

实现见 `scripts/train_cdpa_gated.py`。与 Center-CMMD 的原型估计相比，这里不需要目标侧
Sinkhorn（每 epoch 只扫 15000 条源数据），因此原型开销显著降低；代价是每个 batch 多两次
目标 forward（算门控），净训练时间约 45 s/epoch。

##### 8.1.15.4 协议与成本

| 项 | 值 |
|---|---|
| run | `cdpa_gated_hard_{desync50,desync100}_s42`（2 个）|
| 目标侧分配 | **伪标签 + 双视图一致性门控**（tau_gate=0.9），无 oracle |
| 源域增广 | S=100、warmup=15、frac=1.0、mode=zero（与 P345 CDPA-MMD+aug100w15 同配方）|
| 其余 | Official CNN、RMSprop 1e-5、batch 200、75 epoch、原始 int8、lambda_mmd=0.1、beta=0.05（warmup 12）、proto_layer=fc2、B-E1 同 seed 初始化 |
| 数据 | 与 A-E3 完全一致（target_adapt 45000 不参与攻击成本，N_total 单列）|
| 成本 | 约 45 s/epoch × 75 = 56 min/run，2 个 run 约 1.9 GPU·h（RTX 5060 Laptop，单卡串行）|


##### 8.1.15.5 结果（desync50 pilot）

先跑 desync50（seed 42），因为它同时有 base、oracle、纯增广三种参照。

| 指标 | 值 |
|---|---|
| NTGE（首次 GE=0）| **1300** |
| NTGE（稳定 GE=0）| **2600** |
| GE@1000 / @2000 / @5000 / @10000 | 6 / 1 / 0 / 0 |
| SR@10000 | 1.0 |
| attack 准确率 | 0.50% |
| 门控样本占比（75 epoch 均值）| 0.25% |
| 门控样本伪标签准确率（均值）| 3.86% |
| 训练时间 | 2942 s（49 min，39.2 s/epoch）|

与四个参照的同 seed（42）对比：

| 方法 | NTGE first | NTGE stable | 相对 gated |
|---|---|---|---|
| CDPA-MMD（无对齐基线）| 6400 | 8000 | gated 少 5400 |
| Center-CMMD + oracle（8.1.14）| 4100 | 5000 | gated 少 2400 |
| CDPA-MMD + shift aug（P345）| 100 | 1200 | **gated 多 1400** |
| **Gated Center-CMMD（本实验）** | **1300** | **2600** | — |

即：伪标签门控版**明显优于无对齐的 base，也优于 oracle 版**（5000 → 2600），
但**不如纯增广**（1200 → 2600）。要判断这是「伪标签的代价」还是「类条件项在增广之上本来就没有增量」，
还需要 oracle + aug 的对照（见 8.1.15.7）。

##### 8.1.15.6 门控机制：三个阶段的自我矛盾

`figures/gated_diag.png` 给出 75 个 epoch 的门控统计，呈现清晰的三段式：

| 阶段 | epoch | gate_frac | gated_acc | 解释 |
|---|---|---|---|---|
| 早期 | 1–5 | 3.29% → 0.49% | 0.3–1.9% | 模型输出平坦，两视图 argmax 偶然一致，但伪标签≈随机 |
| 中期 | 6–45 | 0.00–0.47%（多数为 0）| 0–1.9% | 增广 ramp 到 ±100 后一致率崩溃，**类条件项完全失效** |
| 后期 | 46–75 | 0.2–0.6%（回抬）| 5–17% | 模型在目标域学到部分结构，一致率与准确率同时回升 |

终局诊断（训练结束后在 target_adapt 前 5000 条上，`results_gated/cdpa_gated_hard_desync50_s42/gate_diag_final.json`）：

| 指标 | 值 |
|---|---|
| 两视图 argmax 一致率 | 16.6% |
| 平均最大概率（单视图）| **0.19** |
| 全伪标签准确率（不门控）| 8.4% |
| 单视图伪标签准确率 | 6.8% |
| 门控后样本数 | 10 / 5000（0.2%）|
| 门控样本准确率 | 30%（3/10，样本太少无统计意义）|

**关键发现：门控被置信度阈值卡死，而不是被一致性卡死。** 一致率有 16.6%，但模型的平均最大概率只有 0.19，
`tau_gate=0.9` 对这样的模型几乎不可达——通过的 0.2% 全是分布尾部的偶然样本。这解释了为什么
`gate_frac` 在中后期趋近于 0：不是「模型学不会平移不变性」，而是「模型在目标域上从不自信」。
这与 8.1.13 的校准结果一致：CDPA-MMD 在目标域上 ECE 0.71–0.73，且 8.1.15.2 的先决诊断显示
「自信但错」的比例极高。

由于门控在 6–45 epoch 几乎全关，这段时间的训练等价于**纯增广**；而 1–5 epoch 又有 3% 的低质量伪标签
参与类条件项，这可能是 gated 比纯增广慢 1400 条的原因之一（单 seed，尚不能定论）。

##### 8.1.15.7 归因对照：oracle + 增广，与小平移门控

d50 pilot 暴露了两个必须分开的问题：

1. **是伪标签太差，还是有标签也没用？** gated（2600）输给纯增广（1200），可能因为前期 3% 的低质量
   伪标签污染了训练，也可能因为「类条件项在增广之上本来就没有增量」。用 `--oracle` 把分配换回真标签、
   但保留同一套平移增广，就能把这两种解释分开：若 oracle+aug 也退化到 ≈1200，则类条件项在增广之上无增量；
   若明显低于 1200，则瓶颈是标签；
2. **是门控太严，还是门控无效？** 8.1.15.6 显示 `tau_gate=0.9` 与模型实际置信度（平均最大概率 0.19）
   严重错配，门控被置信度而非一致性卡死。把门控视图改成 ±10（信息损失只有 1.4%，几乎保信息）并降到
   `tau_gate=0.3`，门控会显著开放，可以观察「伪标签开放后准确率是否仍接近随机」。

两个对照都只在 desync50、seed 42 上跑（各 75 epoch，约 49 min），与前面的 gated 版严格同配方：

| run | 分配来源 | 门控视图 | tau_gate | 用途 |
|---|---|---|---|---|
| `cdpa_gated_hard_desync50_s42_oracle` | target_adapt 真标签 | 无（全开）| — | 有标签上界 |
| `cdpa_gated_hard_desync50_s42_gsh10t30` | 伪标签 | ±10 小平移双视图 | 0.3 | 门控是否可救 |

##### 8.1.15.8 对照结果：oracle 与伪标签打出同一个数

`cdpa_gated_hard_desync50_s42_oracle`（真标签分配 + 同一套 ±100 平移增广，75 epoch）：

| 指标 | 伪标签 + 门控 | **oracle 真标签** | 纯增广（P345, s42）| 无对齐（base, s42）|
|---|---|---|---|---|
| NTGE first | 1300 | **2600** | 100 | 6400 |
| NTGE stable | 2600 | **2600** | **1200** | 8000 |
| GE@1000 | 6 | 9 | — | — |
| GE@10000 | 0 | 0 | 0 | 0 |
| attack 准确率 | 0.50% | 0.53% | — | 0.45% |
| 训练时间 | 2942 s | 3495 s（含与 d100 抢卡）| — | — |

**oracle 与伪标签门控的 stable NTGE 完全相同（2600），而纯增广是 1200。** 这个巧合本身就是结论：

1. **伪标签门控没有把方法做得更差**——尽管门控平均只放行 0.25% 的样本、伪标签准确率只有 3.9%，
   结果与用真标签严格对齐完全一致。原因是类条件项本来就没有提供增量，伪标签的误差没有可伤害的对象；
2. **真正的瓶颈不是 oracle，而是类条件项与平移增广不兼容**。8.1.14 里 Center-CMMD+oracle 相对 base
   的 −1400（稳定 NTGE 5000 vs 8000）是在**没有增广**的设定下取得的；一旦把 P345 的增广（这是本线上
   最强的单一组件，5 seed 10/10 稳定、1200/400）加进来，类条件项就把结果从 1200 拉回到 2600，
   无论分配来自真标签还是伪标签；
3. 这与 8.1.15.6 的门控机制互为印证：模型在目标域上的平均最大概率只有 0.19，说明增广训练出的表示
   **在目标域上整体是平坦/不确定的**；在这种表示上再做「去公共分量 → 拉近类原型」，等于把一个
   平移鲁棒但类别模糊的特征强行推向源域类原型，反而破坏增广带来的鲁棒性。

因此「去掉 oracle 用伪标签」这个改法在工程上成功了（不需要标签也能复现 oracle 的结果），
但在方法上**没有产生任何增益**：该问的问题不是「伪标签能不能替代 oracle」，而是「在增广已经解决问题的
设定下，类条件对齐还有没有存在意义」。本组对照给出的答案是：**没有**。

##### 8.1.15.9 小平移门控：门控越开，结果越差

把门控视图从 ±100 改到 ±10（信息损失 1.4%，几乎保信息），`tau_gate` 从 0.9 降到 0.3，门控通过率从 0.25%
升到 17.2%（75 epoch 均值），伪标签准确率从 3.86% 升到 5.85%，但结果**变差**：

| 配置 | gate 通过率 | gated_acc | NTGE first | NTGE stable | GE@1000 |
|---|---|---|---|---|---|
| 门控 ±100，tau=0.9 | 0.25% | 3.86% | 1300 | **2600** | 6 |
| 门控 ±10，tau=0.3 | 17.2% | 5.85% | 1400 | **4500** | 4 |
| oracle（100% 真标签）| 100% | 100% | 2600 | **2600** | 9 |
| 纯增广（无类条件项）| — | — | 100 | **1200** | — |

终局诊断（5000 条）显示小平移门控的 `gate_frac` 8.3%、`gated_acc` 12.3%、`mean_conf` 0.30（±100 门控的
`mean_conf` 只有 0.19）——门控确实按设计开放了，但放进来的是 12% 准确率的伪标签。

这组三点归因把问题彻底钉住：

1. **分配质量不是瓶颈**：oracle 用 100% 正确的标签，结果与 3.9% 准确率的伪标签**完全相同**（2600）。
   说明类条件项的效果不取决于分配是否正确；
2. **门控开放度是负相关**：0.25% → 17.2% 时 stable NTGE 从 2600 恶化到 4500。低质量伪标签参与得越多越差，
   说明门控在早期关闭**反而是保护**，不是失效；
3. **纯增广（1200）仍然最好**：任何形式的类条件对齐（真标签、严门控、松门控）都把结果从 1200 拖到 2600–4500。

##### 8.1.15.10 结论：这个改法在工程上成立，在方法上不成立

用户要求的「去掉 oracle → 用伪标签 + 一致性门控 → 在去公共分量子空间做类条件对齐 → 与平移增广串联」
完整实现了，结论分两层：

**工程层（成立）**：不需要目标域标签也能复现 oracle 版的结果（2600 vs 2600），门控机制可运行、可监控、可调控（0.25% → 17.2%），
脚本 `scripts/train_cdpa_gated.py` 支持 `--assign {hard,sinkhorn}`、`--gate-shift`、`--tau-gate`、`--oracle` 四种模式，
三种配置都在 ASCAD 上跑通（75 epoch，45–48 s/epoch，3 个 run 合计 9850 s ≈ 2.7 GPU·h）。

**方法层（不成立）**：设计这条路线时的隐含假设是「oracle 不可部署，所以 oracle−base 的 −1400 是拿不到的收益；
换成伪标签能保住大部分」。实测推翻了这个假设——**在有平移增广的设定下，oracle 版相对纯增广本身就是 −1400 的损失**：

| 设定 | d50 stable NTGE（s42）|
|---|---|
| base CDPA-MMD（无对齐，无增广）| 8000 |
| Center-CMMD + oracle（无增广）| 5000 |
| CDPA-MMD + 平移增广（无类条件项）| **1200** |
| 增广 + 类条件项（oracle）| 2600 |
| 增广 + 类条件项（伪标签门控）| 2600 |

8.1.14 的 −1400 改善只存在于「没有增广」的坐标系里；一旦上增广，类条件项就从 1200 反向拉到 2600。
所以问题不是「伪标签能不能替代 oracle」，而是「增广已经解决了问题时，类条件对齐是否还有存在意义」——
答案是没有。

**机制假设**（与 8.1.15.6/8.1.15.8 的门控诊断一致）：增广训练出的目标域表示整体是平坦的（平均最大概率 0.19–0.30），
类条件项要求「去公共分量后的特征靠近源域类原型」，等于给一个平移鲁棒但类别模糊的表示施加与增广方向冲突的约束；
分配是否准确不影响这个冲突，因为冲突来自类条件项本身对表示的塑形。

**对本线方法定位的影响**：Center-CMMD 不再作为候选主方法。若要继续类条件路线，唯一未试的组合是
「小增广（±10~±25）+ 类条件项」（让增广不承担全部不变性、类条件项才有作用空间），但预期收益有限，
且与 8.1.15.7 的 C-E4 预算敏感性结论（预算 5000 以上才有明显收益）叠加后不构成主线。

**本节图**（`figures/`，PNG 300 dpi + PDF 矢量，3.5 英寸单栏）：

- `gated_ge_desync50.{png,pdf}` / `gated_ge_desync50_log.{png,pdf}`：五条曲线——base（5 seed 均值±sd）、纯平移增广（5 seed）、伪标签门控、oracle 标签门控、±10 门控 tau=0.3；
- `gated_ntge.{png,pdf}`：stable NTGE 柱；desync100 的门控柱为空心斜线并标 not run，不是 10000 截尾值；
- `gated_diag.{png,pdf}`：门控通过率与门控样本准确率随 epoch 变化（desync50 三种配置）。

desync100 的门控 pilot 在 epoch 11 被中止、没有预测，因此**不生成 desync100 的门控 GE 图**——只画 base 与纯增广会让人误以为门控也跑了。

##### 8.1.15.11 限制与未完成项

1. **只有 desync50、只有 seed 42**：3 个 run 全部是单 seed，stable NTGE 的 seed 间 sd 在 P345 中为 737–1030，
   2600 vs 1200 的差距（1400）接近 2 sd，方向上稳健但没有做 3/5 seed 确认；
2. **desync100 未跑完**：pilot1 的 d100 在 epoch 11 被调度中止（为给 oracle 对照让出 GPU），results_gated 下保留了它的 history.json 与日志但不含 predictions_attack.npy，因此没有 GE 曲线、也没有 desync100 的门控图；
   d100 的门控机制与 d50 同源（同一模型族、同增广配方），但严格说本节的结论只对 d50 成立；
3. **oracle run 的训练时间被污染**：3495 s 中包含约 7 min 与 d100 抢卡的时段，不代表干净成本；
4. 三种配置的 gate_frac 差异极大（0.25%/17.2%/100%），无法用同一条「门控更严更好」的线性叙事概括，
   只能说「门控更开更差」。
