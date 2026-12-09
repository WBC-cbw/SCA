# A-E5：跨设备偏移类型与简单强基线复核

> 一句话结论（结果回填）：XMEGA 真实设备对的跨设备退化主要可由一个全局标量 DC 偏置解释——只用 1 条 target_adapt 轨迹估计均值、不做任何训练，六个设备对的 stable NTGE 就从 283–1661（或无 GE=0）降到 6.33–27.0（device05–08 为 240 次重复的 60-draw 均值）。CDPA-MMD 的收益是目标依赖的：device02/04 把 stable NTGE 再降到 10.3/10.7、accuracy 提到 50–53%，device05 只有 14.67 vs 16.97（小幅更好），device06 9.0 vs 6.33、device07 24.0 vs 22.12、device08 16.33 vs 15.50（略差 0.83）；后三者不呈现稳定收益。ASCAD desync50/100 则不同：均值/仿射去偏最多把 GE@10000 从 22.7/23.0 降到 6/14.7，仍无 GE=0，说明位置型偏移需要增广/MMD。

## 8.1.1 实验级别、目标与矩阵

本实验是 A 线的 formal 级诊断/复核，不提出新域适应方法，也不继续调 CDAN-SCA。目标是把“跨设备为什么失效”拆成可审计的偏移类型，并回答“复杂 UDA 相对最简单偏置校正还多提供什么”。

五个问题：
1. A-E4 的“目标均值控制”到底是全局标量还是逐点向量？均值是否只来自 target_adapt？
2. 把 XMEGA 主评估从 step10 换成 step1 后，10–20 条打平是否仍是真，还是评估分辨率造成的？
3. 随机抽 1 条 target_adapt 轨迹估均值，结果稳不稳？最差会坏到什么程度？
4. ASCAD 与 XMEGA 的偏移类型是否不同？如果是，简单基线是否也应不同？
5. 在 device05–08 上，CDPA-MMD 相对“1 条均值去偏”是否还有 GE/NTGE 收益？8.1.15 的回答：d05 有 2.30 条的小幅收益，d06/d07/d08 分别差 2.67/1.88/0.83 条。

矩阵如下（所有新实验串行，GPU 不并发）：

| 工作项 | 内容 | 是否训练 | 规模 |
|---|---|---|---|
| A1 审计 | A-E4 `target_mean_control.py` / `target_affine_control.py` 的数据流、标量/向量、target_attack 独立性、仿射顺序、GE 单测 | 否 | 1 个审计脚本 + 5 个单测 |
| A2 重算 | A-E4 已有 36 个 XMEGA run 的预测，按 step1 主、step5/10 对照重算 | 否 | 36 run × 3 个 step |
| A3 稳定性 | device02/04 × seed42/43/44，每格随机 20 条 target_adapt 单轨迹，独立估计均值并推理 | 否 | 120 draw + 18 预算对照 + 6 仿射 |
| B ASCAD | fixed→desync50/100 × 3 seeds；Source、mean 1/10/100/500/45000、affine 1/45000 | 否 | 48 个推理配置 |
| C1 新设备 | device01→05/06/07/08 × 3 seeds；Source、mean 1/10/100/25000、affine 25000 | 否 | 72 个推理配置 |
| C1 MMD | 同上 4 目标 × 3 seeds，CDPA-MMD（λ_MMD=0.1，75 epoch） | 是 | 12 个新 run |

没有新增 DANN / CDAN-SCA full 的 05–08 run；它们在 device02/04 的旧结果只用于 A2 的 step1 复核，不能外推到 05–08。C2（反向 device02/04→01）未做，原因见 8.1.11。

## 8.1.2 数据与审计

XMEGA 数据位于 `D:/sca_project/CDPA_data/XMEGA/device01_dataset.zip` ～ `device08_dataset.zip`；每个包含 `X_train (25000,500) float32`、`X_attack (5000,500) float32`、`Y_train/Y_attack (uint8)`、`plaintexts_train/attack`。标签为 `HW(Sbox[plaintext XOR key])` 的 9 类（0–8），不是 ASCAD 的 256 类 ID 模型。A-E4 已对 8 台设备逐条暴力搜 key 并验证 train/attack 标签匹配率为 1.0；A-E5 直接复用该审计，不重复解压/校验。

| 设备 | key | 均值 | 标准差 | 本实验角色 |
|---|---:|---:|---:|---|
| device01 | 1 | −5392.43 | 6099.28 | 源设备（source_train 20000 / source_val 5000） |
| device02 | 2 | −7446.18 | 6241.31 | 目标（A-E4 旧 run + A3 稳定性） |
| device03 | 3 | −5248.92 | 6120.51 | 已审计，未进入本实验矩阵 |
| device04 | 4 | −7635.03 | 6098.16 | 目标（A-E4 旧 run + A3 稳定性） |
| device05 | 5 | −2105.68 | 6129.05 | 目标（C1 新增） |
| device06 | 6 | −1494.76 | 6167.98 | 目标（C1 新增） |
| device07 | 7 | −1334.19 | 6114.38 | 目标（C1 新增） |
| device08 | 8 | −1698.06 | 6165.09 | 目标（C1 新增） |

ASCAD 数据为 `D:/sca_project/ASCAD_data/ASCAD.h5`（v1 fixed-key，50000 profiling + 10000 attack，700 点，int8，256 类 ID）。B 部分复用 B-E1 的官方 CNN 源模型（seed42/43/44）与既有 desync50/100 测试集，不重新训练。

**A1 审计结论（必须先读）**：A-E4 的“目标均值”是 1 个全局标量，不是 500 点均值向量，也不是逐轨迹归一化。

```
mu_t = float(target_adapt_X[:n].mean())          # 1 个标量
x'   = (x - mu_t) / sd_source_train              # 广播到 500 点
```

`mu_t` 只来自 target_adapt 的无标签 X；target_attack 的 X/Y/plaintext/key 不参与估计。A-E4 的 transductive 分支 `mu = target_attack.mean()` 单独标记，未进入 A-E4 主表，也未进入 A-E5。仿射控制 `x' = (x - mu_t) / sd_t` 同样是两个全局标量。A-E4 的 `target_mean_control.py` docstring 写“逐点均值”，与实现不符；这是文档错误，不改变 A-E4 已归档数值。A-E5 起统一称“目标全局标量 DC 去偏”。审计脚本 `scripts/test_a5_controls.py` 覆盖 `scalar_vs_vector`、`attack_independence`、`affine_order`、`ge_true_hw_rank_zero`，全部通过；输出 `results/a1_mean_control_audit.json`、`reports/a1_audit_mean_control.md`。

## 8.1.3 数据划分、威胁模型与评价口径

| 划分 | XMEGA | ASCAD | 用途 |
|---|---|---|---|
| source_train | device01 X_train[0:20000] + Y | ASCAD Profiling[:45000] + Y | 源模型训练（本实验不重训） |
| source_val | device01 X_train[20000:25000] + Y | ASCAD Profiling[45000:50000] | 仅监控/平移敏感度分析 |
| target_adapt | 目标 X_train[0:25000]，只用 X | 目标 desync Profiling[:45000]，只用 X | 估计均值/仿射；MMD 适应 |
| target_attack | 目标 X_attack[0:5000]，Y 仅评估 | 目标 Attack 10000，Y 仅评估 | GE/NTGE/SR/校准 |

target_adapt 与 target_attack 不重叠；target_adapt 的标签从未进入训练、模型选择或超参调整。均值/仿射的预算 n 只决定用 target_adapt 的前 n 条，不按结果挑选；A3 的 20 次抽样使用固定 RNG 种子（每个 target×source seed 一个 base seed，记录每次抽中的 `adapt_index`），不按 GE 挑最好。

XMEGA 输入：源模型使用 `(x - mu_source_train)/sd_source_train`。均值控制 `(x - mu_t)/sd_source_train`；仿射控制 `(x - mu_t)/sd_t`。ASCAD 保持原始 int8 幅度，不归一化；均值控制公式 `x' = x - (mu_t - mu_s)`，仿射 `x' = (x - mu_t)/sd_t * sd_s + mu_s`，`mu_s/sd_s` 来自 ASCAD Profiling[:45000]。

GE 定义：对每个候选 key k，`score(k) = Σ_t log P_model(HW(Sbox[p_t XOR k]))`；真实 key 的排名为 GE，rank=0 表示恢复；并列名次用平均秩 `rank = #{score > score_key} + 0.5·(#{score = score_key} − 1)`，避免全并列时伪 rank=0。HW 概率映射到 256 个 key 假设。

NTGE 同时报 first/stable：first 是首次 GE=0 的轨迹数；stable 是末尾连续 GE=0 段的起点（触底后不再回升）；未达到则截尾 5000（XMEGA）/10000（ASCAD）。XMEGA 主口径为 **step1 stable**，附 step5/10；ASCAD 沿用 step100（与 B-E1 一致）。**XMEGA 与 ASCAD 的 NTGE 不可横比**：前者 9 类 HW，后者 256 类 ID，且轨迹长度/采样率不同。

`N_total@stable = stable NTGE + 实际使用的 target_adapt 条数`：Source Only 用 0，均值预算 n 用 n，MMD 用 25000（XMEGA）/45000（ASCAD）。历史 A-E4 的 `N_total@GE=1` 不与本表同列；A-E5 只报本定义。

另报 GE@5000（XMEGA）/GE@10000（ASCAD）、SR、accuracy、ECE(15-bin)、target top1 share、confident-wrong(≥0.9)、seed、训练时间；预测文件 SHA256 写入 manifest。

## 8.1.4 方法/控制实现

- **Source Only**：直接加载 device01 源模型（seed42/43/44）或 B-E1 ASCAD 源 ckpt，跨设备推理；不读取 target_adapt。
- **目标全局标量均值（mean n）**：`mu_t = float(target_adapt_X[:n].mean())`，`x' = (x - mu_t)/sd_s`；n=1/10/100/25000（XMEGA），n=1/10/100/500/45000（ASCAD）。
- **目标均值+标准差仿射（affine）**：`mu_t, sd_t = float(adapt.mean()), float(adapt.std())`，`x' = (x - mu_t)/sd_t`（XMEGA）或 `x' = (x - mu_t)/sd_t * sd_s + mu_s`（ASCAD）。
- **CDPA-MMD**：与 A-E4 完全相同的 CDPANet/5 核 RBF/λ_MMD=0.1/75 epoch/RMSprop 1e-5/batch 200；从同 seed 的 device01 源模型初始化；target_adapt 只用 X。A-E5 只在 device05–08 新增 12 个 run，不重跑 device02/04。
- **ASCAD 既有方法**：B-E1 源 ckpt + 既有 CDPA-MMD / 仅平移增广 / 增广+MMD 的结果只用于联合解读；本实验不重训，也不改配方。

目标均值/仿射的 n 预算只改变统计量，不改变源模型参数。A-E5 没有把“目标全集一个均值”实现成“每条攻击轨迹去自身均值”；后者会破坏 GE 的聚合语义，未做。

## 8.1.5 训练成本与运行记录

C1 MMD 共 12 个新 run，实际 train_seconds 合计 4677.6 s = **1.30 GPU·h**；单 run 195.7–434.6 s（2.6–5.8 s/epoch，GPU1 被他人占用后变慢）。其余 A/B/C 控制均为推理或统计，不产生训练成本（推理时间未计入训练秒数）。A-E4 的 36 个 run 与 B-E1 的 3 个源模型复用，不重复计费；A-E4 全部训练成本 2.20 GPU·h，本实验在其上新增 1.30 GPU·h。

所有 run 在服务器 ai4sci4（2×RTX 4090，共享）串行执行；GPU0 被他人占用约 11.8 GB，C1 MMD 走 GPU1。运行前必须 `export LD_LIBRARY_PATH=/tmp/nv178/usr/lib/x86_64-linux-gnu` 绕开 NVML mismatch；不重启共享机、不改驱动。日志：`logs/c1_mmd.log`；每个 run 的 stdout 在 `logs/`，`results/runs/<run>/` 保存 `predictions_attack.npy`、`eval.json`、`meta.json`、`history.json`。大文件不入 Git。

## 8.1.6 主要结果

### 8.1.6.1 device02/04：六方法 step1 主表

下表为 A-E4 的 36 个 run 统一按 step1 重算的结果（3 seed 均值；stable NTGE 单位为攻击轨迹；N_total 按本实验定义，Source Only 不计 target_adapt，其余方法计 25000）。

| 方法 | d02 stable | d02 first | d02 acc | d02 ECE | d02 N_total | d04 stable | d04 first | d04 acc | d04 ECE | d04 N_total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Source Only | 282.7 | 178.3 | .0316 | .4217 | 282.7 | 1660.7 | 64.0 | .0310 | .4194 | 1660.7 |
| CDPA-MMD | 10.3 | 6.0 | .5078 | .0402 | 25010.3 | 10.7 | 10.7 | .5293 | .0252 | 25010.7 |
| DANN | 9.3 | 7.3 | .5217 | .0275 | 25009.3 | 10.7 | 10.0 | .5041 | .0311 | 25010.7 |
| CDAN-SCA full | 10.0 | 7.7 | .5053 | .0490 | 25010.0 | 13.0 | 10.7 | .4966 | .0691 | 25013.0 |
| Shift aug only | 117.7 | 70.7 | .2802 | .3554 | 25117.7 | 153.0 | 47.3 | .0246 | .5342 | 25153.0 |
| Shift aug + MMD | 32.7 | 23.0 | .2959 | .1863 | 25032.7 | 25.3 | 15.7 | .3819 | .1036 | 25025.3 |

注意 d04 的 Source Only first=64 与 stable=1660.7 相差 26 倍：64 条时出现过一次瞬态 GE=0，随后又回升。这正是本实验坚持同时报 first/stable 的原因；只看 first 会把 Source Only 误判为“64 条即可恢复”。

### 8.1.6.2 device05–08：Source、均值/仿射控制与 MMD

下表为 3 seed 均值（stable NTGE，截尾 5000；mean 1 是第 0 条 target_adapt 轨迹，不是 20 次随机抽样；N_total 已把实际使用的 target_adapt 条数计入）。

| 目标 | Source | mean 1（首条） | mean 10 | mean 100 | mean 25k | affine 25k | CDPA-MMD |
|---|---:|---:|---:|---:|---:|---:|---:|
| device05 | >5000 | 16.3 | 16.7 | 16.7 | 16.7 | 16.7 | 14.7 |
| device06 | >5000 | 5.0 | 5.0 | 5.0 | 5.0 | 5.0 | 9.0 |
| device07 | >5000 | 17.0 | 17.0 | 17.0 | 22.7 | 22.3 | 24.0 |
| device08 | >5000 | 17.0 | 12.0 | 12.0 | 16.0 | 15.3 | 16.3 |

对应的 N_total：mean 1 为 17.3/6/18/18；MMD 为 25014.7/25009/25024/25016.3；Source Only 为 0。表中的 `>5000` 表示在 5000 条内没有稳定 GE=0，不是“5000 条就能恢复”。**本表 mean 1 是首条轨迹，不是 240 次重复的 60-draw 均值；主结论以 8.1.15 的 16.97/6.33/22.12/15.50 为准。**

注意：`05_train_mmd.py` 的训练日志 `RESULT` 用 step10；d06–08 的 step10 都是 100，而本表是 step1 重算的 9.0/24.0/16.3。两者不能混用（见 F10）。

### 8.1.6.3 1 条均值的稳定性（device02/04）

| target | seed 42 | seed 43 | seed 44 | 全部 60 draw |
|---|---:|---:|---:|---:|
| device02 | 28.3（27–33） | 17.25（14–19） | 28.2（19–31） | 24.58±5.80，median 28，range 14–33 |
| device04 | 36.3（21–67） | 19.55（9–34） | 25.05（20–34） | 26.97±10.59，median 21，range 9–67 |

每个 cell 20 条随机 target_adapt 轨迹，3 seed 共 60 draw；60/60 都达到 stable GE=0。device04 seed42 的最差 67 条仍远低于 Source Only 的 1660.7；但这不是“最坏情况上界”，只是这 60 次抽样的范围。

### 8.1.6.4 ASCAD：均值/仿射去偏不足以恢复 GE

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

16 个配置中 stable GE=0 为 0 个；best 仍是 GE@10000 6.0/14.67。`mean 1` 在 ASCAD 上最差（100.67/42.33），说明单条轨迹估的全局均值不能替代位置对齐。

## 8.1.7 图

| 图 | 内容 |
|---|---|
| `figures/a_e5_mean_stability.{png,pdf}` | device02/04 每个 seed 的 20 次 1 条均值 stable NTGE 箱线+散点；虚线为 CDPA-MMD |
| `figures/a_e5_offset_vs_effect.{png,pdf}` | offset/source sd 与 Source Only / 1 条均值 stable NTGE 的关系；空心=5000 内无 GE=0 |
| `figures/a_e5_n_total.{png,pdf}` | device02/04 的 N_total 对比（Source、mean 1/10/100/25k、affine、MMD、DANN、CDAN） |
| `figures/a_e5_ascad_controls.{png,pdf}` | ASCAD d50/d100 的 GE@10000 条形图（Source、mean、affine） |
| `figures/a_e5_ge_new_devices.{png,pdf}` | device05–08 的 step1 GE 曲线（Source、mean 1、mean 25k、MMD） |

## 8.1.8 配对与控制

- **Source → mean 1**：d02 282.7→24.6（−258.1），d04 1660.7→27.0（−1633.7），d05 >5000→16.3，d06 >5000→5.0，d07 >5000→17.0，d08 >5000→17.0。六个目标全部恢复，且只用 1 条无标签轨迹。
- **mean 1 → MMD**：d02 24.6→10.3（−14.3），d04 27.0→10.7（−16.3）；d05 16.97→14.67（−2.30），d06 6.33→9.0（+2.67），d07 22.12→24.0（+1.88），d08 15.50→16.33（+0.83）。d05–08 的 mean1 是 60 draw 均值（8.1.15）；MMD 的 key-rank 收益只出现在 d02/04/d05，d06/d07/d08 反向。
- **N_total**：mean 1 为 d02 25.58（20 draw 均值）/d04 27.97（20 draw 均值）/d05 17.97/d06 7.33/d07 23.12/d08 16.50（60 draw 均值）；MMD 为 25009–25024；Source Only 为 282.7/1660.7/>5000。8.1.6.2 的 d05–08 列是首条轨迹，不能直接与 8.1.15 的 60 draw 比较。
- **ASCAD 对照**：d50 Source GE@10000 22.67 → mean 500 6.00（−16.67），但 stable 仍无；d100 23.00 → affine 45000 14.67（−8.33），stable 仍无。均值控制只改善聚合排序，不产生稳定 GE=0。

## 8.1.9 机制对照（事实 vs 假设）

**事实 H1（XMEGA 全局 DC 偏置）**：六个设备对 |offset| 0.34–0.67 source sd；去均值后平均波形相关从 0.42–0.93 升到 0.77–0.95；标签 JS 2.4e−5～1.56e−4；best lag −11～+1。1 个全局标量均值即可把 stable NTGE 降到 5–27。

**事实 H2（MMD 的收益是目标依赖的，不能写成通用分类器质量）**：d02/d04 的 MMD stable NTGE 10.3/10.7 相对 mean 1 24.6/27.0 快 14–16 条，accuracy 从 21–35% 升到 50–53%、ECE 从 .16–.29 降到 .025–.040；d05 16.97→14.67（−2.30），accuracy .394→.491、ECE .103→.052；但 d06 6.33→9.0（+2.67）、d07 22.12→24.0（+1.88），accuracy/ECE 没有同步改善（d06 .468/.073 vs .466/.040；d07 .491/.048 vs .443/.054）；d08 15.50→16.33（+0.83），accuracy .460 vs .454，ECE .083 vs .045。因此 H2 只能保留“在 mean1 仍差的 d02/04 上，MMD 可能用分类器质量换 key rank”；在 mean1 已恢复到 5–22 条时，MMD 的 key rank 收益消失，甚至在 d06/d07/d08 反向。

**事实 H3（ASCAD 是位置型偏移）**：均值/仿射 16 个配置无稳定 GE=0；best GE@10000 6.0/14.67；而 ASCAD 的 2×2 中增广+MMD 把 desync100 从 10000 降到 1333（3/3）。这说明 ASCAD 需要时间对齐/增广，不是全局 DC。

**仍是假设**：XMEGA 的 device04 有 lag −11 的残余时移，但不是主因；没有做噪声/抖动分解，不能宣称“XMEGA 只有 DC”。ASCAD 也可能同时有幅度/噪声差异，不能宣称“只有平移”。

## 8.1.10 成本与 N_attack/N_total

- C1 新增 12 个 CDPA-MMD run：train_seconds 合计 4677.6 s = **1.30 GPU·h**；单 run 195.7–434.6 s，平均 389.8 s。A-E4 的 36 个 run 与 B-E1 的源模型复用，不重复计费；A-E4 训练成本 2.20 GPU·h。
- A3 的 120 draw + 18 预算 + 6 仿射、B 的 48 个推理配置、C1 的 72 个控制配置都是推理，不计训练 GPU·h；推理时间与预测哈希见 manifest。
- **N_attack@GE=1**：本实验统一用 stable NTGE 作为攻击轨迹数；**N_total@stable = stable NTGE + 实际 target_adapt 条数**。Source Only 用 0；mean n 用 n；affine 用 n；MMD 用 25000（XMEGA）或 45000（ASCAD）。
- 例：d05 mean 1 stable 16.3、N_total 17.3；d05 MMD stable 14.7、N_total 25014.7。key rank 只差 1.6 条，总成本多 25000 条。
- **N_attack@GE=1 与 N_total@GE=1 必须同时报**：若只报 N_attack，MMD 看起来“更好”；加上适应预算后，1 条均值在总成本上低 3–4 个数量级。

## 8.1.11 失败与异常

| 编号 | 现象 | 处理 |
|---|---|---|
| F1 | A-E4 `target_mean_control.py` docstring 写“逐点均值”，实现是全局标量 | 不修改 A-E4 已提交数值；A-E5 在 8.1.2/`reports/a1_audit_mean_control.md` 更正，并加单测 |
| F2 | d04 Source first=64、stable=1660.7 | 同时报 first/stable；不把 64 当恢复 |
| F3 | ASCAD mean 1 反而最差（GE@10000 100.67/42.33） | 保留；说明单条轨迹不能替代位置对齐，不删失败配置 |
| F4 | device05–08 Source Only 5000 内无 GE=0、top1 .775–.999 | 保留；作为“Source Only 严重退化/坍塌”的证据，不隐藏 |
| F5 | C1 MMD 在 GPU1 上从 2.6 s/ep 降到 5.7 s/ep（共享机占用） | 只影响墙钟/成本，不影响数值；实际 train_seconds 逐 run 记录，按实际值报告 |
| F6 | device05–08 的 mean 1 只有首条轨迹，没有 20 次重复 | 原为存在性证据；本轮已补 240 次（8.1.15），仍不写“最坏情况上界” |
| F7 | 反向 device02/04→01（C2）未做 | 如实列为未完成；不外推“8 台全面验证” |
| F8 | 3 seeds 无显著性 | 只报均值±sd/逐 seed；不写“显著优于” |
| F9 | device06/07 的 CDPA-MMD step1 stable NTGE 9.0/24.0，反而比 60 draw 的 1 条均值 6.33/22.12 更差；device08 16.33 vs 15.50 也略差；5/6 个 seed 的 MMD 更差 | 保留为 H2 的反例；不把 d02/04 的 MMD 收益外推到 05–08，也不先调 λ_MMD 掩盖 |
| F10 | 训练日志 `RESULT` 的 step10 对 d06–08 都是 100，但 A-E5 主表用 step1 重算为 9.0/24.0/16.3；若直接抄 `RESULT` 会把 MMD 误判成“100 条” | 主表统一 step1，日志只作训练参考；README/报告明确标注，避免混用 |

## 8.1.12 结论边界

1. 本实验只回答“现有方法在真实设备上谁有效、是否稳定、差异来自哪里”，不提出新方法；CDAN-SCA 不再调参。
2. XMEGA 只有 6 个有向设备对（device01→02/04/05/06/07/08），device03 未进入矩阵；不能写“8 台全面验证”。
3. XMEGA 9 类 HW 与 ASCAD 256 类 ID 的 NTGE 不可横比；两类数据上的“最好方法”不能直接排名。
4. 3 seeds 是描述性统计；所有“更好/更差”都指本实验的 3 个 seed，不作显著性宣称。
5. MMD 的收益是目标依赖的：d02/04 的 key rank 10.3/10.7 vs mean 24.6/27.0，accuracy 50–53% vs 21–35%；d05 14.67 vs 16.97（小幅更好）；d06 9.0 vs 6.33、d07 24.0 vs 22.12、d08 16.33 vs 15.50（更差）。论文必须按目标报告，不能把 d02/04 的 accuracy 收益写成 GE 收益，也不能外推成“MMD 普遍有效”。
6. 1 条均值是“无训练、只用 1 条无标签 target_adapt”的强基线；它恢复 GE 不等于恢复单轨迹分类，也不等于解决所有设备。

## 8.1.13 下一步

1. **已完成（本轮）**：device05–08 的 20 次 1 条均值重复，240 次推理；结果见 8.1.15。它是抽样分布，不是 worst-case 上界。
2. **C2 反向设备对（device02/04→01）**：检验“源设备选择”是否改变偏置结论；这是“设备差异来自哪里”的直接对照。
3. **device05–08 的 DANN/CDAN-SCA full**：确认“MMD 的剩余价值”是否被对抗方法复制；只在有 GPU 预算时做。
4. **噪声/抖动分解**：按设备估计噪声水平与 lag，解释 device04 的 −11 与 device05–08 的差异；不做则不能宣称“只有 DC”。
5. **增广族 pilot**：不建议现在铺开。20 次重复已完成；先做 C2；若 device04 的 lag 是稳定主因，再做“先去均值再平移/循环平移”的小 pilot（2 目标×2 seed）即可，不需要全矩阵。
6. **ASCAD mean+aug 联合控制**：检验均值去偏能否与增广叠加；这是唯一可能把“简单基线”与“位置型偏移”连接的实验。
7. **d06/d07 的 MMD 反例第一轮已完成（本轮）**：已检查 3 seeds 的 MMD loss、源域 CE/acc、target top1/熵、first/stable GE；结论见 `reports/followup_mmd_anomaly.md`。feature norm/层间 MMD/中间表示未保存，机制仍无法分解。
8. **5 seeds**：若要把 d02/d04 的 10 条 vs 24–27 条写进正式论文，补到 5 seeds；3 seeds 只适合诊断报告。

## 8.1.14 复现命令（摘要）

```bash
# 服务器（NVML mismatch 时）
export LD_LIBRARY_PATH=/tmp/nv178/usr/lib/x86_64-linux-gnu
python scripts/05_train_mmd.py --method cdpa_mmd --target device05 --seed 42
python scripts/06_eval_c1_mmd.py
python scripts/07_summarize_a5.py
# 本地绘图
MPLCONFIGDIR=.mplconfig python scripts/08_plot_a5.py
MPLCONFIGDIR=.mplconfig python scripts/09_plot_ge_c1.py
MPLCONFIGDIR=.mplconfig python scripts/10_plot_ascad_controls.py
python scripts/make_report.py
python scripts/make_manifest.py
```


## 8.1.15 本轮补证：240 次单轨迹均值重复与 MMD 反例

### 8.1.15.1 设置与完整性

- **训练 run 数 = 0**。只做推理：device05–08 × source seeds 42/43/44 × 20 draws = 240 次。
- 每次 draw 从该 target 的 `target_adapt` X_train 独立随机抽 1 条轨迹，`mu = float(target_adapt_X[adapt_index].mean())`，再 `(target_attack_X - mu) / source_std`；不使用 target_attack、不使用 target_adapt 的 Y、不使用 500 点向量、不对每条 attack 轨迹各自减均值。
- `sampling_seed = 500000 + source_seed*100 + int(target[-2:])*1000`；抽样种子与训练 seed 分开；有放回、按 draw 保留，不按 GE 选轨迹。
- 240 行唯一记录；240/240 stable GE=0；0 censored；每 cell 20 个不同 mu。单测检查“改变 target_attack 不改变 mu”。
- 统计口径：240 次是**重复抽样稳定性**，不是 240 个独立训练 seed，不作显著性宣称。

### 8.1.15.2 每个 target 的 60 draw 汇总（step1 stable NTGE）

| target | mean | median | std | min | max | stable |
|---|---:|---:|---:|---:|---:|---:|
| device05 | 16.967 | 18 | 1.677 | 14 | 18 | 60/60 |
| device06 | 6.333 | 5 | 2.549 | 5 | 20 | 60/60 |
| device07 | 22.117 | 23 | 2.532 | 7 | 23 | 60/60 |
| device08 | 15.500 | 17 | 3.089 | 12 | 25 | 60/60 |

### 8.1.15.3 每个 target×seed 的 20 draw

| target | seed | mean | median | std | min | max |
|---|---:|---:|---:|---:|---:|---:|
| device05 | 42 | 18.0 | 18 | 0.00 | 18 | 18 |
| device05 | 43 | 18.0 | 18 | 0.00 | 18 | 18 |
| device05 | 44 | 14.9 | 14 | 1.41 | 14 | 17 |
| device06 | 42 | 5.2 | 5 | 0.894 | 5 | 9 |
| device06 | 43 | 6.45 | 5 | 2.038 | 5 | 10 |
| device06 | 44 | 7.35 | 5 | 3.573 | 5 | 20 |
| device07 | 42 | 23.0 | 23 | 0.00 | 23 | 23 |
| device07 | 43 | 21.25 | 22 | 3.354 | 7 | 22 |
| device07 | 44 | 22.1 | 23 | 2.654 | 11 | 23 |
| device08 | 42 | 15.6 | 17 | 3.119 | 12 | 24 |
| device08 | 43 | 14.3 | 14 | 2.364 | 12 | 17 |
| device08 | 44 | 16.6 | 17 | 3.393 | 12 | 25 |

### 8.1.15.4 与既有 mean1/预算控制/MMD 的对照

| target | 旧 first-trace | 60-draw mean1 | mean10 | mean100 | mean25k | CDPA-MMD |
|---|---:|---:|---:|---:|---:|---:|
| device05 | 16.33 | 16.97 | 16.67 | 16.67 | 16.67 | 14.67 |
| device06 | 5.00 | 6.33 | 5.00 | 5.00 | 5.00 | 9.00 |
| device07 | 17.00 | 22.12 | 17.00 | 17.00 | 22.67 | 24.00 |
| device08 | 17.00 | 15.50 | 12.00 | 12.00 | 16.00 | 16.33 |

`mean10/100/25000` 仍是首条轨迹的预算控制，不是 20 次抽样；不能与 60-draw 当成同一统计。

关键修正：

- **d07 的旧 first-trace 17.0 有偏**：s43 首条只有 7，但 20 draw 均值 21.25；s42/s44 为 23/22.1，60 draw 均值 22.12。旧值不能当 d07 的典型值。
- d05 从 16.33 到 16.97，d06 从 5.00 到 6.33，d08 从 17.00 到 15.50；变化都在 1–2 条量级，说明首条轨迹有抽样波动。
- 与 60-draw 均值相比，MMD 在 d05 好 2.30 条，在 d06/d07/d08 差 2.67/1.88/0.83 条；**MMD 只在 d02/d04/d05 更好**。

### 8.1.15.5 d06/d07 的 MMD 反例（3 seeds）

| target | seed | MMD first/stable | mean1 first/stable | stable gap |
|---|---:|---:|---:|---:|
| device06 | 42 | 5 / 9 | 5 / 5 | +4 |
| device06 | 43 | 5 / 9 | 5 / 5 | +4 |
| device06 | 44 | 9 / 9 | 5 / 5 | +4 |
| device07 | 42 | 11 / 25 | 11 / 22 | +3 |
| device07 | 43 | 8 / 25 | 7 / 7 | +18 |
| device07 | 44 | 11 / 22 | 11 / 22 | 0 |

- 5/6 个 seed 的 MMD stable 更差；d07 s44 打平。first 在 5/6 个 seed 上与 stable 不一致，只报 first 会掩盖 4–18 条差距。
- d06：MMD accuracy .468 vs mean1 .513，ECE .073 vs .051；d07：accuracy .491 vs .485（略高），ECE .048 vs .031（更差），key rank 仍更差。
- 6 个 run 的 MMD loss 均从 9.44–10.16 降到 0.096–0.126；源域 val/attack accuracy 均上升；target top1 .30–.36、熵 1.02–1.07 nats；只有 WARN（30%）63–73 次，COLLAPSE（50%）0 次；confident-wrong≥0.9 全 0。
- 即：**MMD 目标被优化、源域未受损、target 未坍塌，但 key rank 仍可更差**。现有产物没有 feature norm/层间 MMD/中间表示，不能证明具体机制；“mean1 接近上限”与“轻微几何负迁移”不能完全区分。

### 8.1.15.6 产物

- `results/followup/xmega_mean_stability_extended.csv` / `.json`：240 行逐 draw。
- `results/followup/xmega_mean_stability_summary.csv`：12 行 target×seed 聚合。
- `results/followup/mmd_anomaly_metrics.csv` / `mmd_anomaly_curves.json`：6 run 指标与 5000 点 GE 曲线。
- `reports/followup_mmd_anomaly.md`：反例报告。
- `figures/a_e5_followup_mean_stability.{png,pdf}`、`figures/a_e5_followup_mmd_anomaly.{png,pdf}`。