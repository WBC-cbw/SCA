#!/usr/bin/env python3
"""由 README 的 8.1.x 小节生成 reports/a_e4_report.md。"""
from __future__ import annotations

import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
text = (HERE / "README.md").read_text(encoding="utf-8")
lines = text.splitlines()
out = ["# A-E4：XMEGA 真实跨设备验证（device01 → device02/device04）", ""]
in_body = False
for line in lines:
    if line.startswith("## 8.1."):
        in_body = True
        out.append("### " + line[3:])
    elif in_body:
        if line.startswith("## "):
            break
        # 图片路径从 figures/ 改为 ../figures/
        line = line.replace("](figures/", "](../figures/")
        line = line.replace("`figures/", "`../figures/")
        out.append(line)
body = "\n".join(out).rstrip() + "\n"
(HERE / "reports").mkdir(exist_ok=True)
(HERE / "reports/a_e4_report.md").write_text(body, encoding="utf-8")
print("wrote reports/a_e4_report.md", len(body), "chars")
