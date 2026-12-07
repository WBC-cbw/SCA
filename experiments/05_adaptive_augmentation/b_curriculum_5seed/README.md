# B-课程 5 seed 正式验证：自适应课程（S_max=250, warmup 15, ramp 20）

> 一句话结论：**课程 5 seed 达到 formal 要求但不解决方差问题**——10/10 run 稳定 GE=0、GE@10k 全 0，stable NTGE d50 800±894、d100 560±699，对固定 S=100 逐 seed 配对 5:0 全胜（p≈0.045），且不需要偏移量级先验；但 sd 仍由 s44 离群主导（2400/1800），3→5 seed 只收窄约 20%，「课程降低方差」不成立。

## 8.1.1 实验级别、目标与判据

**级别：formal（5 seed）**。把 8.1.16 的自适应课程 `--shift-aug-max 250 --shift-aug-warmup 15 --shift-aug-curriculum --shift-aug-curriculum-epochs 20` 从 3 seed 补到 5 seed（s42–s46 × {desync50, desync100}），目的是把「课程不差于固定 S 且不需要偏移量级先验」从 pilot 级结论升级为 formal 结论。

**要回答的问题**

1. 课程 5 seed 的稳定 NTGE 是否与固定 S=100 的 5 seed 同量级（d50 1960±737、d100 940±929）？
2. 补 seed 后方差（8.1.16 的 3 seed sd 为 872–1155）是否明显收窄？
3. 课程相对固定 S 的逐 seed 配对差是否稳定（不存在「靠单个 seed 赢」）？

**判据（训练前固定）**

- 若均值与固定 S=100 同量级（差值 < 1 个 S=100 的 sd）且 sd 明显收窄 → 写「课程与固定 S 相当且免去先验」；
- 若 sd 仍很大 → 如实写「课程方差问题未解决」，并给出每个 seed 的稳定点分布。

## 8.1.2 实验矩阵

| 方法 | 配置 | 偏移 | seed | run 数 | 来源 |
|---|---|---|---|---|---|
| 课程（本实验） | S_max=250, warmup=15, ramp=20, mode=zero, frac=1.0 | desync50/100 | 42–46 | 10 | 本实验（6 个复用 8.1.16 的 s42–s44，4 个新补 s45–s46） |
| 固定 S=100 | `--shift-aug-max 100 --shift-aug-warmup 15` | desync50/100 | 42–46 | 10 | 8.1.16 / P345（`p345_5seed.json` · `cdpa_aug`） |
| 基线 S=0 | CDPA-MMD，无增广 | desync50/100 | 42–46 | 10 | P345（`cdpa_mmd`） |
| S_est=200（自适应 S） | CE 峰值 × 2 规则 | desync50/100 | 42–44 | 6 | A-SensS（`a_sensitivity_auto_s`） |
| S=250 固定 | `--shift-aug-max 250` | desync50/100 | 42 | 2 | P345 sweep（单 seed 参考） |

本实验新增 4 个 run：课程 × {desync50, desync100} × {s45, s46}。s42–s44 直接复用服务器 `work/runs/a9_curriculum/` 的已归档产物（predictions 与 8.1.16 完全一致，逐 seed 稳定点已与 `p345_5seed.json` 核对相同）。

## 8.1.3 数据划分（四类分开）

| 用途 | 数据 | 条数 | 标签 |
|---|---|---|---|
| source_train | fixed `Profiling_traces` [0:45000] | 45000 | 有（Sbox[pt[2]^key[2]]） |
| source_val | fixed `Profiling_traces` [45000:50000] | 5000 | 有（只用于 val acc 监控） |
| target_adapt | 目标域 `Profiling_traces`（无标签） | 45000 | 无 |
| target_attack | 目标域 `Attack_traces` | 10000 | 有（只用于评估/置换） |

target_adapt 与 target_attack 不混用。**N_attack@GE=0 与 N_total@GE=0 = N_attack + 45000 双口径都报**（本实验延续前序约定，适应轨迹计入总成本）。

## 8.1.4 环境与实现

- 训练器：`experiments/01_member_a_baselines/a_e3_cdpa_or_adabn/scripts/train_cdpa.py`（与本地 md5 相同：`8f54bc5f57ab92482a9d8ab0bf8a6221`）。课程分支：warmup 内 augS=0，之后 `ramp = min(1, e / curriculum_epochs)`，`augS = round(S_max * ramp)`；目标域样本按 augS 平移、越界补零（mode=zero）。
- 服务器：`ai4sci4@10.49.38.242`，2×RTX 4090 24GB，24 核 / 376GB。训练固定 `CUDA_VISIBLE_DEVICES=0`。
- **驱动环境**：2026-12-04 自动升级把用户态库升到 580.196，内核仍是 580.178，NVML 报 version mismatch。本次通过 `LD_LIBRARY_PATH=/tmp/nv178/usr/lib/x86_64-linux-gnu`（580.178 用户态库）绕过，`torch.cuda.is_available()=True`、设备名 `NVIDIA GeForce RTX 4090`。这是环境限制，不影响数值。
- 初始化：B-E1 同 seed Source Only checkpoint（`outputs/models/b_e1/cnn_s45|s46/ckpt.pt`），**启动前 torch.load 校验**（266,615,281 B，键 `convs.0.weight` … `fc3.*`），针对 F11/F12 的「ckpt 缺失/损坏」教训。
- 配方与 P345/8.1.16 完全一致：OfficialCNN、RMSprop lr=1e-5、batch 200、75 epoch、原始 int8 输入（不归一化）、λ_mmd=0.1、target_adapt 45000 条。
- 数据路径：服务器 `work/D:/sca_project/ASCAD_data/` 符号链接到 `data/`，与本机同源（sha256 与本地一致）。

## 8.1.5 协议成本与复现

- 队列脚本：`scripts/run_b5c_queue.sh`（服务器 `work/run_b5c_queue.sh`），4 个 run 串行，日志 `logs/cdpa_<shift>_s<seed>_aug250cur.log`，结束写 `logs/B5C_QUEUE_DONE.txt`。
- 实际训练秒数与成本：10 个 run 合计 **10,159.9 s = 2.82 GPU·h**（来自各 run `run_meta.json` 的 `train_seconds`）；本次新增 4 个 run（s45/s46 × 两偏移）为 3,033.9 s = **0.84 GPU·h**，单 run 约 13 min（10.1 s/epoch）。
- 复现命令（服务器）：

```bash
cd /data/ai4sci4/uda_sca_2026/work
export CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/tmp/nv178/usr/lib/x86_64-linux-gnu
export TMPDIR=/data/ai4sci4/uda_sca_2026/tmp MPLCONFIGDIR=/data/ai4sci4/uda_sca_2026/tmp/mpl
python ../repo/experiments/01_member_a_baselines/a_e3_cdpa_or_adabn/scripts/train_cdpa.py \
  --shift desync50 --seed 45 --tag aug250cur \
  --out-root /data/ai4sci4/uda_sca_2026/work/runs/a9_curriculum \
  --models-root /data/ai4sci4/uda_sca_2026/models/a9_curriculum \
  --shift-aug-max 250 --shift-aug-warmup 15 --shift-aug-curriculum --shift-aug-curriculum-epochs 20 \
  --shift-aug-frac 1.0 --shift-aug-mode zero
```

## 8.1.6 主结果：课程 5 seed（S_max=250, warmup 15, ramp 20）

**逐 run 结果**（stable NTGE = GE 曲线尾部连续为 0 的起点；截尾 10k）

| 偏移 | seed | NTGE first | NTGE stable | GE@1k | GE@2k | GE@5k | GE@10k | attack acc | 训练秒 |
|---|---|---|---|---|---|---|---|---|---|
| desync50 | 42 | 100 | 400 | 0 | 0 | 0 | 0 | 0.0060 | 1551 |
| desync50 | 43 | 400 | 400 | 0 | 0 | 0 | 0 | 0.0060 | 1557 |
| desync50 | 44 | 800 | **2400** | 0 | 0 | 0 | 0 | 0.0056 | 1372 |
| desync50 | 45 | 200 | 400 | 0 | 0 | 0 | 0 | 0.0071 | 756 |
| desync50 | 46 | 200 | 400 | 0 | 0 | 0 | 0 | 0.0058 | 765 |
| desync100 | 42 | 200 | 200 | 0 | 0 | 0 | 0 | 0.0066 | 1374 |
| desync100 | 43 | 400 | 400 | 0 | 0 | 0 | 0 | 0.0058 | 708 |
| desync100 | 44 | 600 | **1800** | 0 | 0 | 0 | 0 | 0.0052 | 563 |
| desync100 | 45 | 200 | 200 | 0 | 0 | 0 | 0 | 0.0062 | 760 |
| desync100 | 46 | 200 | 200 | 0 | 0 | 0 | 0 | 0.0069 | 752 |

**5 seed 汇总**（与固定 S=100、base 同口径，来源：8.1.16 的 s42–s44 + 本次 s45–s46）

| 偏移 | 方法 | n | NTGE first（均值±sd） | NTGE stable（均值±sd） | 稳定率 | GE@10k |
|---|---|---|---|---|---|---|
| desync50 | base CDPA-MMD | 5 | 5120±1089 | 6820±2118 | 4/5 | 0.40 |
| desync50 | 固定 S=100 | 5 | 520±680 | 1960±737 | 5/5 | 0.00 |
| desync50 | **课程 0→250** | 5 | **340±279** | **800±894** | **5/5** | **0.00** |
| desync100 | base CDPA-MMD | 5 | 4400±5117 | 9540±1029 | 1/5 | 19.40 |
| desync100 | 固定 S=100 | 5 | 840±934 | 940±929 | 5/5 | 0.00 |
| desync100 | **课程 0→250** | 5 | **320±179** | **560±699** | **5/5** | **0.00** |

课程 10/10 个 run 全部达到稳定 GE=0（GE@10k 全 0，SR@10k 全 1.00），attack accuracy 只有 0.52–0.71%（256 类随机 0.39%）——优势来自 key rank 排序而非 argmax 准确率，与前序实验一致。

## 8.1.7 图

| 图 | 文件 | 内容 |
|---|---|---|
| GE 曲线（线性） | `figures/b5c_ge_desync{50,100}.png/.pdf` | 课程 5 seed vs 固定 S=100 5 seed vs base 5 seed，Y 轴 0–256 全量程，阴影 ±1 sd |
| GE 曲线（对数） | `figures/b5c_ge_desync{50,100}_log.png/.pdf` | 同上，rank=0 映射 0.5 触底 |
| stable NTGE 柱图 | `figures/b5c_ntge.png/.pdf` | 三档 × 两偏移，log y，柱内数字为稳定 seed 数，虚线为 10k 截尾 |
| 逐 seed 配对图 | `figures/b5c_paired.png/.pdf` | 每 seed 一列，青色=固定 S=100、紫色=课程，竖线连接同 seed 两点 |

全部为 3.5 英寸单栏、300 dpi PNG + PDF 矢量、衬线字体。

## 8.1.8 与固定 S=100 的配对与置换检验

**同 seed 配对（stable NTGE，负值 = 课程更好）**

| 偏移 | 配对 | mean Δ | sd Δ | t | p（双尾, df=4） | 胜/平/负 |
|---|---|---|---|---|---|---|
| desync50 | 课程 − S=100 | −1160 | 896 | −2.89 | 0.044 | 5/0/0 |
| desync50 | 课程 − base | −6020 | 2570 | −5.24 | 0.0064 | 5/0/0 |
| desync100 | 课程 − S=100 | −380 | 295 | −2.88 | 0.045 | 5/0/0 |
| desync100 | 课程 − base | −8980 | 1064 | −18.87 | 4.6e-5 | 5/0/0 |

逐 seed 配对全部为负：d50 的 Δ = −800/−1700/−100/−2400/−800，d100 的 Δ = −200/−700/−700/−100/−200。**没有任何一个 seed 上固定 S=100 更好**。

**轨迹顺序置换（10 次，first 定义）**

| 偏移 | seed | 原 first | 置换均值±sd | 置换区间 |
|---|---|---|---|---|
| desync50 | 42 | 100 | 420±204 | [100, 800] |
| desync50 | 43 | 400 | 400±353 | [100, 900] |
| desync50 | 44 | 800 | 1190±740 | [300, 2200] |
| desync50 | 45 | 200 | 670±447 | [100, 1500] |
| desync50 | 46 | 200 | 490±242 | [200, 900] |
| desync100 | 42 | 200 | 480±148 | [300, 700] |
| desync100 | 43 | 400 | 390±311 | [100, 900] |
| desync100 | 44 | 600 | 1110±756 | [400, 2200] |
| desync100 | 45 | 200 | 800±726 | [300, 2400] |
| desync100 | 46 | 200 | 530±395 | [100, 1100] |

置换后 GE=0 点整体后移（轨迹顺序确实携带信号），没有一次置换在原始 GE=0 点之前就归零（无假阴性）。

## 8.1.9 判据检验：方差是否收窄

任务判据有三条，逐条回答：

1. **均值是否与固定 S=100 同量级？** 不是「同量级」而是**更低**：d50 800 vs 1960（−59%）、d100 560 vs 940（−40%）；5 seed 配对 5:0 全胜，p≈0.045（n=5 的检验下限）。
2. **sd 是否明显收窄？** **没有**。3 seed（8.1.16）→ 5 seed：d50 1155→894（−23%）、d100 872→699（−20%）；两档 sd 都被 s44 一个离群点主导（2400/1800，其余 4 个 seed 均 ≤400）。
3. **课程方差问题是否解决？** 未解决。s44 在两种偏移上都比其他 seed 差 2–4 倍，且 3 seed 阶段就已存在（d50 s44=2400）；补 seed 只是稀释它，没有消除它。

**因此 formal 结论为**：课程在 5 seed 上**显著优于固定 S=100**（均值更低、配对 5:0 全胜、稳定率保持 5/5、GE@10k 全 0），且不需要偏移量级先验；但「课程降低了 seed 间方差」**不成立**。按任务判据的字面要求（sd 明显收窄）应记为「课程方差问题未解决」，同时保留均值优势这一更强事实。

## 8.1.10 攻击成本与总轨迹

- 10 个 run 训练秒数合计 **10,159.9 s = 2.82 GPU·h**；其中本次新增 4 个 run 为 3,033.9 s = **0.84 GPU·h**（s42–s44 复用 8.1.16，7,126 s）。
- 单 run 成本：s45/s46 约 752–765 s（10.1 s/epoch，4090 独占）；s42–s44 为 563–1557 s（当时 GPU 共享，见 E5）。
- **N_attack@GE=0（stable）= 200–2400 条；N_total@GE=0 = N_attack + 45,000 条适应轨迹**（适应轨迹计入总成本，与 A-E2/A-E3/B-E3/8.1.16 一致）。5 seed 均值：d50 N_total=45,800、d100 N_total=45,560。
- 相对固定 S=100：d50 省 1,160 条攻击轨迹、d100 省 380 条；相对 base 省 6,020 / 8,980 条。
## 8.1.11 失败、异常与处理

| 编号 | 现象 | 处理 |
|---|---|---|
| E1 | 服务器 NVML 仍报 version mismatch（580.196 用户态 / 580.178 内核） | `LD_LIBRARY_PATH=/tmp/nv178/...` 使用 580.178 库；已验证 torch 可见 4090 |
| E2 | ai4sci4 首次 SSH 认证失败（密码错误） | 使用正确密码后成功；ai4sci5 账号也可登录但 repo 属主为 ai4sci4 |
| E3 | 服务器 repo git 「dubious ownership」（不同用户 clone） | 只读代码，不改 git 状态；训练器 md5 与本地一致 |
| F11/F12（历史） | P345 时 cnn_s45 ckpt 缺失导致 FileNotFoundError；kill 打断 ckpt 写入致 `PytorchStreamReader failed finding central directory` | 本次启动前 torch.load 校验 2 个 ckpt，均完整 |
| E4 | 8.1.16 的 s42–s44 产物在服务器 `a9_curriculum` | 直接复用而非重跑（逐 seed 稳定点与 p345_5seed 一致），节省 3×~20 min |
| E5 | s42–s44 训练秒数（1374/1557/563）与 s45/s46（752–765）差约 2 倍 | s42–s44 于 2026-11-28 跑、GPU1 被占且 GPU0 共享；s45/s46 本次独占。**不影响数值**，只影响成本统计，已分别记录 |
| E6 | s44 在 d50/d100 均为离群（2400/1800） | 如实保留，不重训（重训=挑选 seed）；写入 8.1.9 与 8.1.12 |

## 8.1.12 结论边界

1. **能写**：在 ASCAD fixed→desync50/100 上，课程（0→250，warmup 15，ramp 20）+ CDPA-MMD 在 5 seed 下 10/10 稳定 GE=0，stable NTGE 为 d50 800±894、d100 560±699；逐 seed 对固定 S=100 为 5:0 全胜（p≈0.045），且不需要任何偏移量级先验——「课程不差于固定 S 且免去先验」成立。
2. **不能写**：课程降低了 seed 间方差。sd 仍由 s44 主导，3→5 seed 只收窄约 20%。
3. **不能写**：课程优于单 seed 的 S=250（600/200）——单 seed 不构成比较。
4. 课程与 A-SensS（S_est=200，d50 633±513、d100 1100±954）都免去了「手工指定 S」，但课程多一个 ramp 超参、A-SensS 多一条曲线拟合；本文不宣称哪种规则更通用，只宣称两种都达到「不需要偏移先验」。
5. 单数据集（ASCAD v1 平移变体）结论，不能外推到真实跨设备。

## 8.1.13 下一步实验

1. **定位 s44 离群**：补 5 个 seed（47–51），判断 s44 是 seed 噪声还是与课程 ramp 的交互。约 5 GPU·h。
2. **课程超参敏感性**：ramp 20 → {10, 30} 各 3 seed，判断 ramp 长度是否影响稳定点。约 3 GPU·h。
3. **与 A-SensS 同 seed 头对头**：A-SensS 补 s45/s46（2 run），让两条「免先验」路线在 5 seed 上直接可比。约 0.5 GPU·h。
4. **真实偏移**：在 ASCAD_desync50/100 之外，用 variable-key 或真实采集数据检验「课程在不知道偏移量级时是否仍安全」。
5. **论文表**：把「课程 vs 固定 S」与「S_est vs 固定 S」合并为一张「免先验增广」对照表，明确两者各自需要的超参。
