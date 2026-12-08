#!/usr/bin/env python3
"""汇总 source_val 平移敏感度，给出三条 S 估计规则。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
data = json.loads((HERE / "results/sensitivity.json").read_text())
rows = data["rows"]
shifts = data["shifts"]
seeds = data["seeds"]
out = {"shifts": shifts, "per_shift": [], "rules": {}}
acc0 = np.mean([r["accuracy"] for r in rows if r["s"] == 0])
for s in shifts:
    rs = [r for r in rows if r["s"] == s]
    out["per_shift"].append({
        "s": s,
        "acc_mean": float(np.mean([r["accuracy"] for r in rs])),
        "acc_sd": float(np.std([r["accuracy"] for r in rs], ddof=1)),
        "ce_mean": float(np.mean([r["ce"] for r in rs])),
        "ce_sd": float(np.std([r["ce"] for r in rs], ddof=1)),
        "rank_mean": float(np.mean([r["rank_final"] for r in rs])),
    })
# R1: accuracy drops to half of s=0 mean
thr = 0.5 * acc0
r1 = next((p["s"] for p in out["per_shift"] if p["s"] > 0 and p["acc_mean"] <= thr), None)
# R2: CE peak
r2 = max(out["per_shift"], key=lambda p: p["ce_mean"])["s"]
# R2b: rank saturates (mean final rank >= 100)
r2b = next((p["s"] for p in out["per_shift"] if p["s"] > 0 and p["rank_mean"] >= 100), None)
out["rules"] = {
    "acc_s0_mean": float(acc0), "r1_threshold": float(thr),
    "R1_s_star": r1, "R1_S_est": 2 * r1 if r1 else None,
    "R2_s_star": r2, "R2_S_est": 2 * r2,
    "R2b_s_star": r2b, "R2b_S_est": 2 * r2b if r2b else None,
    "S_used": 100,
}
print(json.dumps(out["rules"], indent=2))
(HERE / "results/sensitivity_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
