#!/usr/bin/env python3
"""Build reports/b_curriculum_5seed_report.md from README.md sections 8.1.1-8.1.13."""
from pathlib import Path
import re

HERE = Path(__file__).resolve().parents[1]
md = (HERE / "README.md").read_text(encoding="utf-8")
m = re.search(r"## 8\.1\.1 .*", md, re.S)
if not m:
    raise SystemExit("no 8.1.x section")
body = m.group(0)
body = re.sub(r"^## (8\.1\.[0-9]+)", r"#### \1", body, flags=re.M)
# rewrite relative image links figures/x -> ../figures/x
body = body.replace("](figures/", "](../figures/")
head = """# B-课程 5 seed 正式验证报告

> 自动由 README.md 生成（scripts/make_report.py）。图表见 ../figures/。

"""
out = HERE / "reports/b_curriculum_5seed_report.md"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(head + body, encoding="utf-8")
print("wrote", out, len(head + body), "chars")
