#!/usr/bin/env python3
"""Render reports/oo_report.md from README.md (same convention as the other experiments)
and write manifests/manifest.json (sha256 of every archived file + server-side pointers)."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
README = HERE / "README.md"
REPORT = HERE / "reports" / "oo_report.md"
MANIFEST = HERE / "manifests" / "manifest.json"


def render():
    text = README.read_text(encoding="utf-8")
    lines = []
    for ln in text.splitlines():
        if ln.startswith("# "):
            lines.append("## " + ln[2:])
        elif ln.startswith("## "):
            lines.append("### " + ln[3:])
        elif ln.startswith("### "):
            lines.append("#### " + ln[4:])
        elif ln.startswith("!["):
            ln = ln.replace("](figures/", "](../figures/")
            lines.append(ln)
        else:
            lines.append(ln)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[report] {REPORT} {len('\n'.join(lines))} chars")


def sha256(p: Path):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest():
    files = []
    for p in sorted(HERE.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(HERE).as_posix()
        if rel.startswith((".mplconfig", "manifests/")) or rel.endswith(".pyc") or "__pycache__" in rel:
            continue
        files.append({"path": rel, "bytes": p.stat().st_size, "sha256": sha256(p)})
    payload = {
        "experiment": "04_server_overnight",
        "note": ("本地只归档评估数值/曲线/图与脚本；predictions_attack.npy、ckpt 体积大，"
                 "保留在服务器 /data/ai4sci4/uda_sca_2026/work/runs/<run>/ 与 models/<group>/，不入库。"),
        "files": files,
        "n_files": len(files),
        "total_bytes": sum(f["bytes"] for f in files),
        "server_artifacts": {
            "root": "/data/ai4sci4/uda_sca_2026",
            "runs": ["work/runs/a4 (P-CMMD 6)", "work/runs/a2b_v2 (DANN base/A/C 7)",
                     "work/runs/a2b (DANN B 3, v1 其余 7 个作废)",
                     "work/runs/a4_oracle (oracle 上限 6)",
                     "work/runs/a5_aug (CDPA-MMD + shift aug 6)",
                     "work/runs/a6_seed5 (5 seed base/aug d50+d100 s45/s46 共 8)",
                     "work/runs/a7_uda_aug (DANN/CDAN + aug d50 各 3)",
                     "work/runs/a8_sweep (S=50/150/250 × d50/d100, seed42 共 6)",
                     "work/runs/a9_curriculum (课程 S:0→250→退火 6)"],
            "exports": ["work/overnight_export_v2.json", "work/overnight_export.json",
                        "work/runs/a5_aug/server_export_aug.json",
                        "work/runs/a5_aug/permutation_aug.json",
                        "work/p345_export.json"],
        },
        "costs": {"a4_seconds": 8707, "a2b_v2_seconds": 6108, "a2b_v1_invalid_seconds": 13038,
                  "oracle_seconds": 15759, "aug_seconds": 7095, "p345_seconds": 40368},
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[manifest] {payload['n_files']} files, {payload['total_bytes']/1e6:.1f} MB")


if __name__ == "__main__":
    render()
    manifest()
