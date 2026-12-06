#!/usr/bin/env python3
"""Generate reports/a_sensitivity_auto_s_report.md from README.md (same rule as E0/A-E3)."""
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
readme = (HERE / "README.md").read_text(encoding="utf-8").splitlines()

out = []
for i, line in enumerate(readme):
    if i == 0 and line.startswith("# "):
        continue
    if line.startswith("## "):
        out.append("#### " + line[3:])
    elif line.startswith("### "):
        out.append("##### " + line[4:])
    else:
        out.append(line.replace("](figures/", "](../figures/"))

header = """# A-SensS 报告：偏移量级自动估计（平移敏感度曲线驱动的增广强度选择）

- 实验编号：05_adaptive_augmentation / a_sensitivity_auto_s
- 实验级别：formal（规则验证，6 run）
- 规则：R2（CE 峰值 x2）-> S_est = 200，训练前固定
- 对照：固定 S=100（5 seed）/ S=250（1 seed）/ 课程 0->250（3 seed）
- 归档目录：experiments/05_adaptive_augmentation/a_sensitivity_auto_s/
- 本报告由 README.md 的 8.1.1-8.1.13 自动生成，内容与 README 一致。

"""
text = header + "\n".join(out).strip() + "\n"
(HERE / "reports").mkdir(exist_ok=True)
dest = HERE / "reports/a_sensitivity_auto_s_report.md"
dest.write_text(text, encoding="utf-8", newline="\n")
print(f"wrote {dest} ({len(text)} chars)")
