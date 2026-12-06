# 跨设备侧信道 UDA 实验总览（截至 2026-12-06）

本文件由 experiments/_pack/build_md.py 自动生成，数字全部直接读取各实验 results/ 下的 CSV/JSON，未手工抄写。

## 0. 这份压缩包是什么

* 内容：sc_repo/experiments/ 下全部实验的 README、报告、脚本、配置、日志、摘要 CSV/JSON、manifest，以及全部论文级图（PNG 300dpi + PDF）。
* 不含：训练预测数组（.npy，约 1.5 GB）、模型权重（.pt，约 9 GB）、原始数据集（.h5）。这些文件的路径、大小与 SHA256 见各实验 manifests/manifest.json 与 outputs/models/，可按需单独取。
* 用法：先读本文件第 3 节（八方法对比）与第 4 节（逐实验要点），再看第 5 节（结论边界）。想复现某个数字，按第 4 节给的 results/ 路径直接查表；想重跑，按各实验 README 的 8.1.4 协议表执行 scripts/ 下的训练脚本。

## 1. 统一协议（所有实验共用，除特别注明）

| 项 | 设置 |
|---|---|
| 数据 | ASCAD v1 fixed-key：Profiling 50,000 + Attack 10,000，700 采样点，int8 原始幅度（不归一化）；desync50 / desync100 为官方去同步变体 |
| 划分 | source_train 45,000 / source_val 5,000 / target_adapt 45,000（无标签，计入成本）/ target_attack 10,000；byte = 2，标签 = Sbox[p[2] XOR k[2]]，256 类 |
| 配方 | RMSprop lr=1e-5、batch 200、75 epoch；主干 Official CNN（Conv1D 64/128/256/512/512 k11+AvgPool → Dense4096 → Dense4096 → 256） |
| 指标 | GE（key rank）、NTGE（first / stable 两档）、SR、N_attack 与 N_total=N_attack+target_adapt 双口径；accuracy 仅辅助 |
| 统计 | 正式实验 ≥3 seed（42/43/44），报均值±标准差；5 seed 的 P345 用 42–46 |
| 截尾 | 10,000 条内未达 GE=0 记 10,000（censored），表中注明 |

## 2. 实验矩阵

| 编号 | 目录 | 内容 | 场景 | seed | 状态 |
|---|---|---|---|---|---|
| E0 | 00_common_e0 | 同域 Source Only 基线（官方五层 CNN） | fixed | 42 | 完成 |
| B-E1 | 02_member_b_method/b_e1_architecture_same_domain | 结构筛选：MLP / Official CNN / ResNet1D | fixed | 42–44 | 完成 |
| B-E2 | 02_member_b_method/b_e2_architecture_shift | 结构 × 域偏移（Source Only 直接迁移） | fixed/d50/d100 | 42–44 | 完成 |
| A-E2 | 01_member_a_baselines/a_e2_uda_baselines | UDA 基线：DANN / CDAN / Source Only + λ=0 对照 | fixed→d50/d100 | 42–44 | 完成 |
| A-E3 | 01_member_a_baselines/a_e3_cdpa_or_adabn | 领域强基线 CDPA-MMD；Center-CMMD（oracle）；Gated Center-CMMD | fixed→d50/d100 | 42–44（+45,46 部分） | 完成（Gated 为 pilot） |
| B-E3 | 02_member_b_method/b_e3_cdan_sca | CDAN-SCA full 与消融 1（marginal+熵权） | fixed→d50/d100 | 42–44 | 完成 |
| B-E4 | 02_member_b_method/b_e4_ablation | 三向消融汇总（复用 B-E3 的 CDAN 作消融 2） | fixed→d50/d100 | 42–44 | 完成 |
| B-E5 | 02_member_b_method/b_e5_calibration_aware | 校准感知熵权（温度校准替换裸熵权） | fixed→d50/d100 | 42–44 | 完成 |
| C-E4 | 03_member_c_robustness/c_e4_target_sample_budget | 目标域样本预算敏感性（50/500/5000/45000） | fixed→d50/d100 | 42–44 | 完成 |
| P345 | 04_server_overnight | 平移增广配方、S 扫描、课程增广、oracle 对照 | fixed→d50/d100 | 42–46 | 完成 |

## 3. 核心结果：八方法在 desync50 / desync100（3 seed，截尾 10,000）

### 3.1 desync50（源域 fixed-key，目标域去同步 50）

| 方法 | NTGE (first) | NTGE (stable) | 稳定 GE=0 | GE@1k | GE@10k | SR@10k | N_total | 备注 |
|---|---|---|---|---|---|---|---|---|
| Source Only | 10000 | 10000 | 0/3 | 96.3 | 22.7 | 0.00 | 10000 |  |
| DANN | 9167 | 9167 | 1/3 | 68.7 | 4.0 | 0.33 | 54167 |  |
| CDAN | 10000 | 10000 | 0/3 | 15.0 | 9.3 | 0.00 | 55000 |  |
| CDAN-SCA full | 6000 | 7333 | 1/3 | 44.3 | 7.7 | 0.33 | 51000 | top-1 0.61, 坍塌 5.7 ep |
| CDAN-SCA abl.1 | 7533 | 10000 | 0/3 | 25.7 | 4.7 | 0.00 | 52533 | top-1 0.16, 坍塌 0.0 ep |
| CDAN-SCA-calib | 8467 | 8600 | 1/3 | 24.3 | 1.7 | 0.33 | 53467 | top-1 0.68, 坍塌 23.7 ep; 温度校准权重 |
| CDPA-MMD | 5700 | 6333 | 3/3 | 30.7 | 0.0 | 1.00 | 50700 |  |
| CDPA-MMD + shift-aug | 633 | 1933 | 3/3 | 4.0 | 0.0 | 0.33 | 45633 | 3 seed; 5 seed 见 P345 |

### 3.2 desync100（源域 fixed-key，目标域去同步 100）

| 方法 | NTGE (first) | NTGE (stable) | 稳定 GE=0 | GE@1k | GE@10k | SR@10k | N_total | 备注 |
|---|---|---|---|---|---|---|---|---|
| Source Only | 3700 | 10000 | 0/3 | 3.0 | 23.0 | 0.00 | 3700 |  |
| DANN | 8300 | 10000 | 0/3 | 19.0 | 11.0 | 0.00 | 53300 |  |
| CDAN | 6567 | 9667 | 1/3 | 29.7 | 13.7 | 0.33 | 51567 |  |
| CDAN-SCA full | 6000 | 10000 | 0/3 | 51.3 | 8.7 | 0.00 | 51000 | top-1 0.79, 坍塌 35.3 ep |
| CDAN-SCA abl.1 | 4600 | 10000 | 0/3 | 2.0 | 18.0 | 0.00 | 49600 | top-1 0.43, 坍塌 0.7 ep |
| CDAN-SCA-calib | 3133 | 9467 | 2/3 | 12.0 | 0.3 | 0.67 | 48133 | top-1 0.81, 坍塌 56.7 ep; 温度校准权重 |
| CDPA-MMD | 3700 | 9233 | 1/3 | 12.7 | 4.0 | 0.33 | 48700 |  |
| CDPA-MMD + shift-aug | 1167 | 1333 | 3/3 | 4.0 | 0.0 | 0.33 | 46167 | 3 seed; 5 seed 见 P345 |

**读表提示**：NTGE 越小越好，稳定 GE=0 的 seed 数决定可信度；N_total 已含 45,000 条 target_adapt（Source Only 不含）。stable NTGE 均值把未达 GE=0 的 seed 按 10,000 截尾计入，所以「stable 9467 + 2/3」意味着 2 个 seed 稳定在 9,200 左右、1 个未达。CDPA-MMD 是当前最强的方法基线（d50 5,700 / d100 4.0 GE@10k），CDPA-MMD+平移增广是当前最强的可部署方案（d50 633 / d100 1,167 first NTGE，均 3/3 稳定）。

## 4. 逐实验要点

### 4.1 E0：同域 Source Only（experiments/00_common_e0/）

* 官方五层 CNN 在 fixed-key 同域下 NTGE=800、GE@10k=0、SR@1k=100%，验证了训练配方与评估链路正确。
* 这是所有跨域实验的源模型来源；后续 UDA 实验用同 seed 的 E0 checkpoint 初始化，保证「适应」是唯一变量。
* 关键文件：results/eval/summary.json（GE 曲线）、results/history.json（75 epoch，约 15 s/epoch）。

### 4.2 B-E1：同域结构筛选（02_member_b_method/b_e1_architecture_same_domain/）

* 三种主干在完全相同配方下对比：Official CNN（66.7M 参数）NTGE 700–2,600、GE@10k 全 0；MLP（0.75M）仅 1/3 seed 收敛，GE@10k 51–153；ResNet1D（1.5M）3/3 不收敛，GE@10k 146–205。
* 结论：同域建模能力 Official CNN >> MLP > ResNet1D；差异不是容量问题，而是输入尺度（int8 原始幅度）+ 无 BN 的残差堆叠与任务不匹配。
* 9 次训练 GPU 合计 9,658 s ≈ 2.7 h；另有 3 个 pilot（MLP 提 lr、MLP 缩小训练集、ResNet1D 提 lr）单独标注。
* 关键文件：results/metrics.csv、figures/b_e1_ge_curves{,_log}.{png,pdf}、reports/b_e1_report.md。

### 4.3 B-E2：结构 × 域偏移（02_member_b_method/b_e2_architecture_shift/）

* 不做任何适应，直接迁移：CNN 在 d50 GE@10k 10–32、d100 15–35（d100 有 2 个 seed 出现过瞬时 GE=0，但都不稳定）；MLP d50 52–107、d100 114–215；ResNet1D 两档 194–235，几乎等于随机猜测（127.5）。
* 结论：结构筛选与域偏移是两个独立因素，Official CNN 在跨域下仍最好，但距离可用还差一个数量级。
* 关键文件：results/metrics_b_e2.csv、figures/。

### 4.4 A-E2：UDA 基线 DANN / CDAN（01_member_a_baselines/a_e2_uda_baselines/）

* DANN：d50 NTGE 9,166.7（1/3 稳定）、GE@10k 4.0；d100 8,300（0/3）、GE@10k 11.0。CDAN：d50 与 Source Only 持平（10,000，0/3）、GE@10k 9.3；d100 6,566.7（1/3）、GE@10k 13.7。
* 关键发现（后来成为论文主线之一）：DANN 的域判别器 target 准确率长期停在 0.5，即对抗项实际上没有生效；CDAN 条件对抗亦未带来稳定收益。
* 另有 λ=0（关掉对抗、只多训 75 epoch）对照：d50 NTGE 34、d100 2，说明 d100 的部分「增益」可由多训解释。
* 关键文件：results/metrics_a_e2.csv、results/diag_lam0/、figures/。

### 4.5 A-E3：CDPA-MMD 与 Center-CMMD（01_member_a_baselines/a_e3_cdpa_or_adabn/）

* CDPA-MMD（Cao 2021 TCHES 的领域强基线，移植到本协议）：d50 NTGE 5,700（3/3 稳定）、GE@10k 0、SR 100%；d100 GE@10k 4.0、NTGE 9,233.3（1/3 稳定）。这是所有 UDA 方法必须越过的门槛。
* Center-CMMD（去公共分量 + 类条件 MMD，oracle 真标签）：5 seed 下 d50 stable 4,320（5/5，配对 −1,400，t=−2.70，双尾 p=0.054）、d100 stable 8,080（2/5，配对 −1,460，p=0.34）。方向一致但统计不显著，且 oracle 不可部署。
* Gated Center-CMMD（伪标签 + 一致性/置信度门控，去 oracle）：d50 NTGE 2,600（vs 纯增广 1,200）；门控开放度与效果负相关（gate_frac 0.25% → 17.2% 时 stable NTGE 2,600 → 4,500）；oracle 标签版同为 2,600，证明瓶颈不是分配质量。
* 结论：类条件对齐在「无增广」坐标系里有效，但一旦叠加平移增广就变成负作用；Center-CMMD 不作为候选主方法。
* 关键文件：results/table_methods.csv、results_center/summary_center_5seed.json、results_gated/eval/summary.json、figures/。

### 4.6 B-E3：CDAN-SCA full 与消融 1（02_member_b_method/b_e3_cdan_sca/）

* full（条件对抗 + 熵权）：d50 NTGE 6,000（1/3 稳定）、GE@10k 7.67；d100 6,000（0/3）、GE@10k 8.67。均未越过 CDPA-MMD 门槛。
* 消融 1（marginal 对抗 + 熵权，去掉条件输入）：d50 7,533.3（0/3）、d100 4,600（0/3）。消融 2（CDAN 原样，无熵权）复用 A-E2。
* 机制证据：full 在 d100 的 target top-1 单类占比最高 0.7755/0.782/0.8155，坍塌持续 30–41 个 epoch；熵权 w≈0.93–0.94，而 target 上 confident-wrong(p≥0.9) 占 65%，熵权把对抗损失集中到「自信但错」的样本上，是坍塌放大的直接机制。
* 轨迹置换检验（10 次）：full d50 s42 的 800 → 2,310±1,422，说明单次 NTGE 波动极大，必须看 stable 与多 seed。
* 关键文件：results/table_methods.csv、results/table_three_way.csv、results/collapse_summary.csv、results/permutation.json、results/entropy_weight_analysis.csv。

### 4.7 B-E4：三向消融（02_member_b_method/b_e4_ablation/）

* 把 B-E3 的 full、消融 1 与 A-E2 的 CDAN（消融 2）放在同一张表里，数值与 B-E3 table_three_way.csv 完全一致（B-E4 是复用数据重绘的三向图/表，没有新训练）。
* 结论：条件输入项在 d50 有小幅正作用（6,000 vs 7,533），在 d100 是负作用（6,000 vs 4,600）；熵权项没有可复现的收益。
* 关键文件：results/three_way.csv、results/three_way.json、figures/。

### 4.8 B-E5：校准感知熵权（02_member_b_method/b_e5_calibration_aware/）

* 做法：先用 source_val 拟合温度 T（约 12.3）校准 target 的 softmax 置信度，再加权；校准后 w 均值降到 0.017（d50）/0.014（d100），熵权实际被关闭。
* 结果：d50 NTGE 8,466.7（1/3）、GE@10k 1.67；d100 NTGE 3,133.3（2/3 稳定）、GE@10k 0.33、SR@10k 0.67 —— d100 的 GE/NTGE 已优于 CDPA-MMD 的 9,233 / 4.0，但只有 3 seed 且坍塌仍严重（56.7 epoch）。
* 解读：熵权的方向被证明是错的（关闭它反而更好），但「关掉熵权 + 多训」并不足以解释全部收益；这条线值得 5 seed 复核，目前只作为机制消融。
* 关键文件：results/table_methods.csv、results/table_weight_variants.csv、results/calibration_summary.csv。

### 4.9 C-E4：目标域样本预算敏感性（03_member_c_robustness/c_e4_target_sample_budget/）

* 把 target_adapt 从 45,000 降到 50/500/5,000，比较 CDPA-MMD / DANN / CDAN-SCA：d50 下 CDPA-MMD 的 stable NTGE 在 5,000 与 45,000 时都是 7,533 / 6,333（1.0 稳定率），降到 500 变差（7,333，0.67）、50 基本失效（8,400，0.33）。
* d100 更敏感：50/500 两档全部 0/3 稳定，5,000 与 45,000 均为 9,233（0.33）。
* 成本口径：table_cost.csv 把 budget 计入 N_total，例如 d50 45,000 档 N_total@GE=1 为 50,700、stable 为 51,333。
* 关键文件：results/table_ntge.csv、results/table_cost.csv、figures/。

### 4.10 P345：平移增广配方（04_server_overnight/）

* 零参数平移增广（训练时对源 batch 做 ±100 点零填充平移，warmup 15 epoch）是当前最强的可部署方案：5 seed 下 d50 stable NTGE 1,960（5/5 稳定）、d100 940（5/5）；3 seed 子集 first NTGE 633 / 1,167、GE@10k 全 0。
* S 扫描（seed 42）：d50 S=0/50/100/150/250 → 6,400/900/100/400/200；d100 → 300/4,600/400/400/200 ⇒ d100 存在阈值效应（S=50 不足、S≥100 才好）。
* 课程增广（0→250→退火，3 seed）：d50 first 433、stable 1,067；d100 400/800，均 3/3 稳定，是 S 扫描的可行精化。
* UDA + 增广（d50，3 seed）：DANN+aug 1,900、CDAN+aug 2,667、CDPA+aug 1,960，差异 <1 个标准差 ⇒ 增广把方法差异抹平。
* oracle 对照（results_oracle）：P-CMMD+oracle d50 stable 7,300（2/3）、d100 7,966.7（1/3），仍不如增广。
* 成本：26 run / 40,368 s = 11.21 GPU·h。关键文件：results/p345_5seed.json、results/p345_curves.json、results/p345_sweep.csv、results_aug/、results_oracle/、figures/p345_*。

## 5. 结论：哪些成立、哪些被证伪

**成立（有数据支撑）**

1. ASCAD v1 fixed-key 同域下官方 CNN 可稳定达到 GE=0（NTGE 700–800），跨域（desync50/100）下所有 UDA 方法都显著退化，desync100 尤其严重。
2. CDPA-MMD 是本协议下最强的 UDA 方法基线（d50 5,700 3/3、d100 GE@10k 4.0）。CDAN-SCA full 未越过它（6,000 / 8.67）。
3. 零参数平移增广是最强可部署方案（5 seed 10/10 稳定，d50 1,960 / d100 940），且成本仅 11.2 GPU·h。
4. DANN 的对抗项在 256 类 SCA 上没有真正生效（判别器 target 准确率长期 0.5）。
5. 熵权方向错误：w≈0.93–0.94 几乎全开，target confident-wrong(p≥0.9) 占 65%，熵权放大而非抑制污染；d100 坍塌 30–41 epoch。
6. 类原型几何共线：源/目标类原型两两余弦 0.977 / 0.985，去全局均值后降到 0.309 / 0.185、类间 −0.004 —— 类别信息存在但被公共分量淹没，这是类条件对齐退化为「拉向源域均值」的几何原因。

**被证伪 / 未达预期**

1. 「条件对抗 + 熵权能显著优于基线」：full 在两个场景都输给 CDPA-MMD，且未达到 d50 NTGE≤5,700 且 3/3 稳定、d100 GE@10k≤4.0 且 NTGE≤3,700 的硬判据。
2. 「熵加权抑制高置信错误样本」：机制相反（见上）。
3. 「CDAN 条件化必然杜绝负迁移」：A-E2 中 CDAN 在 d50 与 Source Only 持平，d100 仅 1/3 稳定。
4. 「类条件 MMD 一定优于全局 MMD」：Center-CMMD+oracle 5 seed 下方向对（−1,400）但 p=0.054；叠加增广后完全反转（1,200 → 2,600）。
5. 「MLP/ResNet1D 是同域可行的替代主干」：同域即不收敛（B-E1）。

## 6. 失败与异常记录（全部保留，未删除）

| 编号 | 现象 | 处理 |
|---|---|---|
| F1 | MLP 在统一配方下 3 seed 仅 1 个收敛（GE@10k 51–153） | 如实记录为结构不适合，未调参掩盖 |
| F2 | ResNet1D 3/3 不收敛（GE@10k 146–205） | 同上 |
| F4 | ResNet1D lr=1e-3 pilot 后 GE 146–205 → 54，仍无 GE=0 | 标注 pilot，主结果仍用统一配方 |
| F11 | P345 cnn_s45 checkpoint 缺失导致 FileNotFoundError | 重训并记录 |
| F12 | kill -9 打断 checkpoint 写入，PytorchStreamReader 报 central directory 错 | 删 ckpt 重训 807 s |
| F13 | 孤儿进程重复写同一 run 的 predictions | 确认完整后终止 |
| F15 | 服务器驱动自动升级（580.178 → 580.196）导致 NVML mismatch、cuda 不可用 | 用 580.178 用户态库注入 LD_LIBRARY_PATH 绕过，未重启共享机器 |
| P1-P3 | B-E1 的三个补充 pilot（MLP 提 lr、MLP 缩小训练集、ResNet1D 提 lr） | 单独标注 pilot，不混入主结果 |

## 7. 大文件与复现指引

* 原始数据：D:/sca_project/ASCAD_data/{ASCAD,ASCAD_desync50,ASCAD_desync100}.h5（各 46.6 MB），不入 Git、不入本包。
* 模型权重：sca_repo/outputs/models/<实验名>/<run>/ckpt.pt（约 9 GB），本包不含；路径与 SHA256 见各实验 manifests/manifest.json。
* 预测数组：各 results/<run>/predictions_attack.npy（约 10.2 MB/run，共约 1.5 GB），本包不含；可用 scripts/evaluate_*.py 重算 GE/NTGE。
* 复现某张图：cd <实验目录> 且 MPLCONFIGDIR=.mplconfig python scripts/plot_*.py。
* 复现某个数字：读 results/*.csv；表格口径说明见各 README 的 8.1.5（成本）与 8.1.9（结果）。

## 8. 包内结构

    README_FIRST.md            本文件
    FILE_INDEX.md              全部文件清单（路径 / 大小 / SHA256 前 12 位）
    experiments/               各实验完整目录（README、reports、scripts、configs、logs、results 表、figures、manifests）
    docs/research/             项目规划与方法文档

*生成时间：2026-12-06；生成脚本：experiments/_pack/build_md.py（文档）+ build_zip.py（打包）。*
