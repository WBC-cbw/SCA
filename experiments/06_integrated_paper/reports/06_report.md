# 报告：06 论文材料包：统一复核、机制补证与主图表

> 一句话结论：把 146 个 run 放到同一评估口径后，可以进正文的主线只有一条——在 ASCAD 平移场景里，对抗式与 MMD 式无监督域适应都不稳定，唯一稳定的增益来自源域平移增广；条件对抗与熵加权（CDAN-SCA）没有可复现的收益，只有可复现的坍塌。

### 8.1.1 材料包级别与交付物

- 级别：**formal 复核级集成包**。不引入新方法，除 6 个「仅增广、去 MMD」补充 run 外，全部复用 00–05 已训练模型与预测。
- 目的：把分散在各实验目录、口径不一（first / stable、3 seed / 5 seed、截尾 / 不截尾）的结果收敛成一套可直接引用的主表、主图、机制表与索引。
- 交付物：

| 类别 | 文件 | 说明 |
| --- | --- | --- |
| 注册表 | results/registry.json | 146 个 run 的方法、shift、seed、预测路径、checkpoint、训练秒数 |
| 统一复核 | results/reeval/{runs/*.json,summary.csv,curves.json,mismatches.json} | 全部用同一 ranks(byte=2, step=100) 重算 |
| 主表 | results/tables_main.{csv,md} | 7 方法 × 2 shift，first + stable + N_total |
| 预算表 | results/tables_budget.csv | target_adapt ∈ {50,500,5000,45000} |
| 2×2 表 | results/aug_2x2_raw.csv, aug_2x2_summary.json | 增广 × MMD |
| 机制表 | results/table_mechanisms.md | 9 条机制/诊断证据 |
| 位置敏感度 | results/position_sensitivity.json | 三结构 × ±s × 3 seed |
| 主图 | ../figures/ | 6 组论文图（PNG 300 dpi + PDF） |
| 图注 | ../figures/captions.md | 英文 Fig.1–Fig.6 |
| 索引 | 论文材料索引.md | 图表→文件→数据源、不一致清单、真实设备待办 |

### 8.1.2 统一复核协议

- 预测文件：每个 run 一个 `predictions_attack.npy`（10000×256，float32），与归档评估所用的文件逐字节一致（SHA-256 记入 registry）。
- 评估：`experiments/cdan-sca-diagnosis/scripts/evaluate_ascad.py` 的 `ranks(step=100, byte=2)`，与 E0 以来所有实验完全一致。
- 三个口径：
  - **first**：攻击轨迹前缀中第一次出现 GE=0 的轨迹数（历史报告常用口径）。
  - **stable**：从该点起 GE 一直保持 0 到 10000（末尾连续 0 段的起点）；论文正文统一用这个口径。
  - **N_total**：N_attack@GE=1 + 适应轨迹预算（45000，除非该 run 用更少预算）。
- 截尾：未达到 GE=0 的 run 记 10000（10k 截尾），均值±标准差在截尾后计算；同时给出达到 stable GE=0 的 seed 数 k/n。
- 结果：**146 个 run，0 个 mismatch**；P-CMMD 只有归档评估 JSON、没有预测文件，无法复核，主表中标 `no`。

复现命令（工作目录为仓库根目录，Python 用 venv_exp）：

```
python experiments/06_integrated_paper/scripts/01_build_registry.py
python experiments/06_integrated_paper/scripts/02_reeval.py
python experiments/06_integrated_paper/scripts/04_tables.py
python experiments/06_integrated_paper/scripts/05_figures.py
```

### 8.1.3 注册表覆盖范围

| 方法 | run 数 | seed | 来源 |
| --- | --- | --- | --- |
| Source Only | 6 | 42/43/44 × 2 shift | 02_member_b_method/b_e2_architecture_shift |
| DANN | 6 | 同上 | 01_member_a_baselines/a_e2_uda_baselines |
| CDAN | 6 | 同上 | 同上 |
| CDPA-MMD | 6 | 同上 | 01_member_a_baselines/a_e3_cdpa_or_adabn |
| CDAN-SCA full | 6 | 同上 | 02_member_b_method/b_e3_cdan_sca |
| CDAN-SCA-calib | 6 | 同上 | 02_member_b_method/b_e5_calibration_aware |
| CDPA-MMD + shift aug (S=100) | 10 | 42–46 × 2 shift（6 + s45/46 4） | 06/results/server_a5 + server_a6 |
| Curriculum 0→250 | 10 | 42–46 × 2 shift | 05_adaptive_augmentation/b_curriculum_5seed |
| S 扫描 50/100/150/250 | 24 | 42–44 × 2 shift（S=100 为独立复跑） | 05_adaptive_augmentation/c_s_sweep_3seed |
| S=200 (S_est) | 6 | 42–44 × 2 shift | 05_adaptive_augmentation/a_sensitivity_auto_s |
| 预算 50/500/5000 | 54 | 42–44 × 2 shift × 3 方法（CDPA / DANN / CDAN-SCA）× 3 档 | 03_member_c_robustness/c_e4_target_sample_budget |
| 增广 + DANN / CDAN | 6 | 42–44 × 2 shift | 06/results/server_a7 |
| **合计** | **146** | | |

大文件不入库：预测（每个 10.2 MB）与 checkpoint 均只在本地/服务器，registry 记录路径与 SHA-256。

### 8.1.4 主表（Table 1）

stable NTGE（10k 截尾，均值±标准差，k/n 为 stable GE=0 的 seed 数）：

| 方法 | desync50 | desync100 |
| --- | --- | --- |
| Source Only | 10000±0 (0/3) | 10000±0 (0/3) |
| DANN | 9167±1443 (1/3) | 10000±0 (0/3) |
| CDAN | 10000±0 (0/3) | 9667±577 (1/3) |
| CDPA-MMD | 6333±1443 (3/3) | 9233±1328 (1/3) |
| CDAN-SCA full | 7333±4619 (1/3) | 10000±0 (0/3) |
| CDPA-MMD + shift aug (S=100) | 1933±666 (3/3) | 1333±1069 (3/3) |
| Curriculum 0→250 | 800±894 (5/5) | 560±699 (5/5) |

first NTGE（同一批 run，历史口径）：

| 方法 | desync50 | desync100 |
| --- | --- | --- |
| Source Only | 10000±0 | 3700±5462 |
| DANN | 9167±1443 | 8300±2944 |
| CDAN | 10000±0 | 6567±5105 |
| CDPA-MMD | 5700±625 | 3700±5462 |
| CDAN-SCA full | 6000±4716 | 6000±4583 |
| CDPA-MMD + shift aug | 633±924 | 1167±1159 |
| Curriculum 0→250 | 340±279 | 320±179 |

三条读法：

1. **没有一种 UDA 方法在同一口径下超过 CDPA-MMD**：d50 上 CDPA 3/3 稳定，CDAN-SCA 只有 1/3；d100 上二者都只有 1/3 与 0/3。
2. **d100 的 first 与 stable 差一个数量级**（CDPA 3700 → 9233，Source Only 3700 → 10000）：d100 的「早清零」多数是一次瞬态，之后 GE 会回升。论文必须报 stable，否则会系统性地高估所有方法。
3. **增广把量级改掉了**：CDPA+aug 与课程在 3/3、5/5 上稳定，stable 比 CDPA 低 3–16 倍，且 d100 的 GE@10k 全部归零；代价是 0 个额外参数、0 条额外标签。

### 8.1.5 主图（Fig. 1）

- 文件：`../figures/fig_main_ge_desync50.{png,pdf}`、`fig_main_ge_desync100.{png,pdf}`、对应 `_log` 版本。
- 六条曲线：Source Only、DANN、CDAN、CDPA-MMD、CDAN-SCA full、CDPA-MMD+shift aug、Curriculum（课程为 5 seed，其余 3 seed；图例标注 n）。
- 样式：3.5 in 单栏、衬线字体、Y 轴 0–256 全量程；log 版 rank=0 映射到 0.5；阴影为 seed 间 min–max；300 dpi PNG + PDF。
- 数据源：results/reeval/curves.json（逐 100 条轨迹的均值与 min/max）。

### 8.1.6 增广 × MMD 四格（2×2）

四格是 2（是否加源域平移增广 S=100）× 2（是否保留 CDPA-MMD），其余配方全部相同（Official CNN、RMSprop 1e-5、75 epoch、45000 条 target_adapt、3 seed）。stable NTGE（截尾 10k）：

| 格 | desync50 | desync100 | 稳定 seed 数（d50 / d100） |
| --- | --- | --- | --- |
| Source Only（无增广、无 MMD） | 10000±0 | 10000±0 | 0/3 / 0/3 |
| MMD only（CDPA-MMD） | 6333±1443 | 9233±1328 | 3/3 / 1/3 |
| Aug only（仅增广，λ_MMD=0） | 3233±1550 | 9967±58 | 3/3 / 1/3 |
| Aug + MMD | 1933±666 | 1333±1069 | 3/3 / 3/3 |

first NTGE 对照（同一批 run）：Source Only 10000/3700；MMD only 5700/3700；Aug only 2267/6000；Aug+MMD 633/1167。

两条结论：

1. **desync50：增广单独就吃掉了大部分收益**（10000→3233），再叠 MMD 到 1933（1.7×）；MMD 是加分项。
2. **desync100：两个组件缺一不可**。只增广 9967（1/3，且唯一的「成功」是 9900 条），只 MMD 9233（1/3），只有 Aug+MMD 到 1333（3/3）。也就是说，d100 才是方法真正起作用的场景；只报 d50 会高估增广、低估 MMD。

成本：6 个仅增广 run 合计 train_seconds 4394.3 s = **1.22 GPU·h**（d50 1047/1064/647 s，d100 545/546/546 s）；预测文件不入库，manifest 记录路径。

### 8.1.7 增广前后对照图

- 文件：`../figures/fig_aug_before_after.{png,pdf}`。
- 设计：1×2 面板（d50/d100），Y 轴 log 100–12000，灰虚线为 10k 截尾；柱为 stable NTGE 均值，误差棒为 3 seed 标准差，柱内白字 k/3 为达到 stable GE=0 的 seed 数；横轴 SO=Source Only、MMD=CDPA-MMD、Aug=仅增广（λ_MMD=0）、A+M=Aug+MMD。
- 读法：d50 上 Aug 已经把 SO 的 10k 压到 3.2k，A+M 再压到 1.9k；d100 上 Aug 单独停在 10k，A+M 才到 1.3k——两档的「增广够不够」结论相反，这是 2×2 最重要的信息。
- 数据源：results/aug_2x2_summary.json、aug_2x2_raw.csv；图注见 ../figures/captions.md Fig.2。

### 8.1.8 机制表

`results/table_mechanisms.md` 汇总 9 条可复核的机制证据（数值均来自对应实验归档）：

| # | 机制 | 证据 | 含义 |
| --- | --- | --- | --- |
| 1 | DANN 域判别器 | balanced acc 0.446→0.871（d50）、0.442→0.915（d100）；target 侧 0.93/0.94 | 判别器没被「骗到 0.5」，对抗项实际在把目标域判开 |
| 2 | CDAN 条件判别器 | 0.516→0.732（d50）、0.528→0.649（d100） | 条件化只延缓、没有阻止域可分 |
| 3 | λ=0 对照 | DANN λ=0：d50 GE@10k=34、无零点；d100 瞬态 400 后回到 2 | 「多训 75 epoch」本身不产生稳定 GE=0 |
| 4 | 熵权重 | full 目标域 w=0.940/0.976，H=0.332/0.132 nats；attack confident-wrong=0.655/0.861 | 权重把对抗损失集中到「自信但错」的样本，放大坍塌 |
| 5 | 预测坍塌 | full d100 top-1 单类占比峰值 0.78–0.82，COLLAPSE 持续 30–41 epoch | 不是收敛，是退化解 |
| 6 | 温度校准 | B-E5 bare ECE 0.913/0.950 → calibrated 0.029/0.031，但 stable NTGE 8600/9467，坍塌 23.7/56.7 | 校准只修概率，不修特征 |
| 7 | oracle 上界 | Center-CMMD+oracle 5 seed：d50 4320±1076（5/5）、d100 8080±2985（2/5），差于 CDPA 5720/9540 | 即使给真标签，类条件对齐也不是免费午餐 |
| 8 | 类原型几何 | 源/目标类原型两两余弦 0.977/0.985；去全局均值后 0.309/0.185，类间 −0.004 | 类信息存在，但被公共分量淹没 |
| 9 | 位置敏感度 | 官方 CNN：s=10 时 acc 0.587%→0.423%，s=100 时 CE 7.9→46.9；MLP/ResNet 全程近随机 | 只有 CNN 学到位置结构；不能用 MLP/ResNet 的失败反推「位置锁定」 |

### 8.1.9 位置锁定（2A）

- 做法：对 B-E1 的 9 个 checkpoint（官方 CNN / ResNet1D / MLP × 3 seed）在 source_val 5000 条上做 ±{0,5,10,25,50,75,100,150,200,250} 零填充平移，测 top-1 acc、CE、mean rank。
- 官方 CNN：acc 0.587%（s=0）→ 0.423%（s=10）→ 0.400%（s=100）；CE 7.92 → 11.36 → 46.87。三 seed 方向一致。
- MLP：acc 0.407%→0.393%→0.470%，CE 5.57→9.81→7.17；ResNet1D：acc 0.400%→0.423%→0.413%，CE 恒 5.55（近均匀输出）。二者在 s=0 就已接近随机（0.39%），不能作为「位置锁定」的证据。
- 结论只写：**在官方 CNN 上存在随位移的系统性退化**；「三结构普遍位置锁定」不成立。GE@5000 在弱模型上会被偶然提前归零主导，未作为主判据。

### 8.1.10 预算实验

| target_adapt（desync50） | CDPA stable | CDPA first | N_total@GE=1 | DANN stable | CDAN-SCA full stable |
| --- | --- | --- | --- | --- | --- |
| 50 | 8400 | 8000 | 8050 | 10000 | 10000 |
| 500 | 7333 | 4733 | 5233 | 10000 | 10000 |
| 5000 | 7533 | 5167 | 10167 | 9933 | 9933 |
| 45000 | 6333 | 5700 | 50700 | 9167 | 7333 |

读法（desync50，CDPA-MMD）：**N_total 口径下 500 条适应轨迹最优**（4733+500=5233），全量 45000 条是 50700——多 90 倍成本只把 stable 从 7333 压到 6333。DANN 与 CDAN-SCA full 在任何预算下都没有更低的 N_total。这条对「UDA 到底值不值」比 NTGE 本身更有说服力；d100 的对应值是 7233（500 条）与 48700（全量）。

### 8.1.11 S 扫描与课程（引用 05，不重复）

- d100 的阈值规律很硬：S=50（低于真实 100）stable 4867±2146，S≥100 最好 433±208，3/3 seed 无反转。
- d50 无法检验「阈值=50」：网格最低点就是 50（stable 1500±794），S=150/250 更低（900/733），只能写「S=50 已进入低 NTGE 区」。
- 过覆盖无代价：S=250 两档都最低（733/433）、sd 最小；S 从 50 到 250 没有单调恶化。
- 课程 0→250 五 seed：d50 800±894、d100 560±699，5/5 稳定；相对固定 S=100 配对差 −1160±896（p=0.044）与 −380±295（p=0.045）。

### 8.1.12 不一致清单

这一节是给论文写作和答辩用的：所有「历史上出现过但正文不该直接引用」的数字都在这里。

| # | 历史说法 | 06 复核值 | 原因 | 处理 |
| --- | --- | --- | --- | --- |
| D1 | A-E3：CDPA d100 NTGE 3700 | stable 9233±1328（first 3700） | first 口径被 s42 的 300 条瞬态零点主导，s42 的 stable 是 7700 | 正文用 stable，first 只作辅助列 |
| D2 | B-E3：CDAN-SCA full d50 NTGE 6000 | stable 7333±4619（first 6000） | 同上，first vs stable | 同上 |
| D3 | A-E3：CDPA d50 NTGE 5700 | stable 6333±1443（first 5700） | 同上；d50 差距小，因为 3/3 都稳定 | 同上 |
| D4 | A-E2：DANN d100 NTGE 8300 | stable 10000±0（first 8300） | d100 的 DANN 没有任何 stable GE=0 | 正文写 10000（截尾） |
| D5 | A-E2：Source Only d100 NTGE 3700 | stable 10000±0 | 早期瞬态，之后回升到 23（GE@10k） | 正文写 10000 |
| D6 | 05：S=100 五 seed stable 1960/940 | 三 seed 1933/1333 | 五 seed 含 s45=300、s46=400，把 d100 均值拉低 | 主表标 3 seed；五 seed 值只在 05/附录 |
| D7 | P-CMMD 历史 6233/6733 | 未复核 | 无 predictions 文件 | 主表标 no，结论只引用其归档 JSON 并注明 |
| D8 | 早期报告把 CDAN-SCA 的「GE=0」当成功 | full d50 仅 1/3 stable、d100 0/3 | 瞬态 + 坍塌 | 正文只认 stable |

一致性说明：146 个 run 的逐 run 评估与各实验归档 JSON **完全一致（0 mismatch）**；上表差异全部来自口径（first/stable、3/5 seed），不是重算误差。

### 8.1.13 真实设备待办与投稿缺口

按影响排序：

1. **真实跨设备数据（最大缺口）**：目前全部是 ASCAD fixed-key 的平移代理。需要 ChipWhisperer + 两块同型号板（或 ASCAD variable-key）采一组真正的 device-to-device 数据，至少 2 个目标设备。没有这一条，TIFS/ToSC 的「跨设备」主张站不住。
2. **方法新颖性**：平移增广在 Cagli 2017、Benadjila 2018 已有先例；需要把贡献重写成「UDA 在 SCA 失效的系统性诊断 + 被忽视的强基线」，而不是「新 UDA 方法」。
3. **统计强度**：正文方法 5 seed；课程已 5 seed，其余主线仍 3 seed；S 扫描 3 seed（n=3 无 p<0.05，只报方向与 3/3 一致性）。
4. **数据集广度**：ASCAD variable-key、掩码、CDPA 系列至少各一组；XMEGA 8 设备已下载校验，可直接作为跨设备补充。
5. **英文写作与工具化**：报告与图注已英文；代码需整理成可一键复现的脚本（当前依赖本地绝对路径与服务器）。

预计：JCEN 还差 3–4 个月（真实设备小实验 + 英文写作），ToSC 6–8 个月（第二数据集 + 全 5 seed + 成本分析）。

### 附：目录结构

```
06_integrated_paper/
  README.md
  论文材料索引.md
  configs/
  scripts/01_build_registry.py ... 09_mechanisms.py
  results/{registry.json,reeval/,tables_main.*,tables_budget.csv,aug_2x2_*,table_mechanisms.md,position_sensitivity.json}
  ../figures/{fig_main_ge_*,fig_aug_before_after,fig_s_sweep,fig_curriculum_paired,fig_budget,fig_position_sensitivity,captions.md}
  manifests/manifest.json
```
