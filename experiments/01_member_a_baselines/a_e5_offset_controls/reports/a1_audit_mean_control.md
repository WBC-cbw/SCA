# A1：A-E4 目标均值控制审计

审计对象：`experiments/01_member_a_baselines/a_e4_real_device/scripts/target_mean_control.py`
与 `target_affine_control.py`。审计时间：2026-12-08。

## 结论（必须先读）

1. **A-E4 的“目标均值”是 1 个全局标量，不是 500 点均值向量。**
   代码为 `mu = float(adapt[:n].mean())`；`adapt` 是 target_adapt 的 `(25000, 500)` 数组，
   对整块取 `.mean()` 得到 1 个数。变换为 `(x - mu) / source_std`，该标量被广播到全部 500 个采样点。
2. **均值只来自 target_adapt。** target_attack 的 X/Y/plaintext/key 只用于推理后的
   accuracy/GE 计算，不参与 `mu` 估计。代码里另有一个 **transductive 分支**
   `mu = attack_mean`（用 target_attack 自身的均值），它单独写入 `source="target_attack_mean_transductive"`，
   不进入主表；本报告不复用该分支。
3. **仿射控制同样是全局标量**：`mu, sd = float(xtr.mean()), float(xtr.std())`，
   其中 `xtr = target_adapt X_train`。不是逐点均值/标准差。
4. 因此 A-E4 报告中“目标均值去偏”“目标仿射”的数值是有效的，但文字如果不写“全局标量 DC”，
   会被误读成逐点波形均值。A-E5 起统一改称 **目标全局标量 DC 去偏**（global scalar DC debias）。

## 数据流

```
device01 X_train[:20000] --mean/std--> src_mean, src_std (标量)
target_adapt X_train[:n] --float(数组均值)--> mu_t (标量, 1 个 DC)
target_attack X --(X - mu_t) / src_std--> [N,1,500] --> 源模型 --> probs(5000,9)
target_attack Y/plaintext/key ----------------------------> 仅事后 accuracy/GE
```

与源模型输入的衔接：源模型训练时输入 `(x - src_mean) / src_std`，所以
`(x - mu_t) / src_std = (x - src_mean)/src_std - (mu_t - src_mean)/src_std`，
等价于在源标准化空间里减一个常数。它不会改变波形的形状或时间结构。
仿射控制再除以目标标准差：`(x - mu_t)/sd_t`，把目标整体尺度拉到源模型训练尺度附近。

## 单元测试

脚本：`scripts/test_a5_controls.py`；结果：`results/a1_mean_control_audit.json`。

- `scalar_vs_vector`：通过。合成 `(25000,500)` 数组上，`float(adapt[:1].mean())` 是 0 维标量；
  与 `adapt[:1].mean(axis=0)` 的 500 维向量在去偏结果上明显不同。
- `attack_independence`：通过。改变 target_attack 的数值不改变由 target_adapt 得到的 `mu`；
  且 `mu != attack.mean()`。
- `affine_order`：通过。先减目标均值、再除目标标准差、再乘回源标准差的顺序与逆序不相等。
- `ge_true_hw_rank_zero`：通过。模型输出真实 HW 的 one-hot 时，真实 key 在 256 个假设中 rank=0。
- 代码行与 SHA256 已记录在 JSON 中，防止后续被静默改动。

## 需要修正的表述（不是改数字）

- A-E4 README 8.1.4 / 8.1.10 的“用 target_adapt 的均值/标准差归一化”应补一句：
  **均值和标准差都是全数据集标量**；不是逐采样点均值向量，也不是逐轨迹归一化。
- A-E4 的 `target_mean_control.py` docstring 写“逐点均值”，与实际实现不符；
  A-E5 不修改 A-E4 已提交产物，在此记录并以本报告的标量定义为准。
- 论文/报告中禁止把该操作写成“逐轨迹减去自身均值”。target_attack 的每条轨迹不单独估计均值。

## 对 A-E5 的含义

- 任务 A3 的“随机抽 1 条轨迹估计均值”：`mu = float(该条轨迹.mean())`，仍是 1 个标量。
- 任务 B 的 ASCAD 均值控制：为保持与 A-E4 同构，主定义用**全局标量 DC**；
  公式 `x' = x - (mu_t - mu_s)`，仿射 `x' = (x - mu_t)/sd_t * sd_s + mu_s`。
  target_adapt 是 desync Profiling[:45000]，budget 1/10/100/500/45000。
- 任何“逐点均值向量”实验只能作为附加诊断，必须单独命名，不能混进本表。
