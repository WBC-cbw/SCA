#!/usr/bin/env python3
"""A-E4：从 history 汇总目标 top-1 占比/熵/坍塌区间。"""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
rows = []
for rd in sorted((HERE / "results/runs").iterdir()):
    hp = rd / "history.json"
    ep = rd / "eval.json"
    if not hp.exists() or not ep.exists():
        continue
    h = json.loads(hp.read_text())
    e = json.loads(ep.read_text())
    top1 = [m.get("top1_share") for m in h.get("monitor", []) if m.get("top1_share") is not None]
    ent = [m.get("mean_entropy_nats") for m in h.get("monitor", []) if m.get("mean_entropy_nats") is not None]
    flags = h.get("collapse_flags") or []
    warn = [i + 1 for i, f in enumerate(flags) if f == "WARN"]
    coll = [i + 1 for i, f in enumerate(flags) if f == "COLLAPSE"]
    rows.append({
        "run": rd.name, "method": e["method"], "target": e["target_device"], "seed": e["seed"],
        "max_top1": round(max(top1), 4) if top1 else None,
        "max_top1_epoch": int(1 + top1.index(max(top1))) if top1 else None,
        "final_top1": round(top1[-1], 4) if top1 else None,
        "mean_entropy": round(sum(ent) / len(ent), 4) if ent else None,
        "final_entropy": round(ent[-1], 4) if ent else None,
        "warn_count": len(warn), "collapse_count": len(coll),
        "first_warn": warn[0] if warn else None,
        "first_collapse": coll[0] if coll else None,
        "accuracy": round(e.get("accuracy", float("nan")), 4),
        "train_seconds": e.get("train_seconds"),
    })
out = HERE / "results/collapse_summary.csv"
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("wrote", out, len(rows), "runs")
