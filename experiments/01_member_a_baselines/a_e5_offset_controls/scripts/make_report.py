#!/usr/bin/env python3
"""由 README 的 8.1.x 小节生成 reports/a_e5_report.md。"""
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
text = (HERE / "README.md").read_text(encoding="utf-8")
out = ["# A-E5：跨设备偏移类型与简单强基线复核", ""]
in_body = False
for line in text.splitlines():
    if line.startswith("## 8.1."):
        in_body = True
        out.append("### " + line[3:])
    elif in_body:
        if line.startswith("## "):
            break
        line = line.replace("](figures/", "](../figures/")
        line = line.replace("\`figures/", "\`../figures/")
        out.append(line)
body = "\n".join(out).rstrip() + "\n"
(HERE / "reports").mkdir(exist_ok=True)
(HERE / "reports/a_e5_report.md").write_text(body, encoding="utf-8")
print("wrote reports/a_e5_report.md", len(body), "chars")
