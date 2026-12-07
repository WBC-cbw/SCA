#!/usr/bin/env python3
"""Generate reports/06_report.md from README.md (single source of truth)."""
from __future__ import annotations
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "reports"

def main():
    lines = (HERE / "README.md").read_text(encoding="utf-8").splitlines()
    body = []
    for line in lines:
        if line.startswith("# "):
            body.append("# 报告：" + line[2:])
        elif line.startswith("## "):
            body.append("### " + line[3:])
        elif line.startswith("### "):
            body.append("#### " + line[4:])
        else:
            body.append(line.replace("figures/", "../figures/"))
    OUT.mkdir(exist_ok=True)
    (OUT / "06_report.md").write_text("\n".join(body) + "\n", encoding="utf-8")
    print("reports/06_report.md", len("\n".join(body)))

if __name__ == "__main__":
    main()
