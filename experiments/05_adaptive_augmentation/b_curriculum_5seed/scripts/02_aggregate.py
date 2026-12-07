# -*- coding: utf-8 -*-
"""Aggregate the 5-seed curriculum (S_max=250, warmup 15, ramp 20) against fixed S=100.

Curriculum:   results/eval/summary.csv of this directory (5 seeds x 2 shifts).
Fixed S=100:  experiments/04_server_overnight/results/p345_5seed.json -> cdpa_aug (5 seeds).
Base S=0:     same file -> cdpa_mmd (5 seeds).
Unstable runs are censored at 10k, the convention used in every previous table.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
P345 = ROOT / "experiments/04_server_overnight/results/p345_5seed.json"
EVAL = HERE / "results/eval/summary.csv"
OUT = HERE / "results/compare"
CENSOR = 10000
SHIFTS = ["desync50", "desync100"]
SEEDS = [42, 43, 44, 45, 46]
def betacf(a, b, x):
    MAXIT, EPS, FPMIN = 200, 3e-16, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < EPS:
            break
    return h


def betai(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                  + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * betacf(a, b, x) / a
    return 1.0 - bt * betacf(b, a, 1.0 - x) / b


def t_test(deltas):
    n = len(deltas)
    if n < 2:
        return None, None
    m = sum(deltas) / n
    var = sum((d - m) ** 2 for d in deltas) / (n - 1)
    if var <= 0:
        return (0.0, 1.0) if m == 0 else (float("inf"), 0.0)
    sd = math.sqrt(var)
    t = m / (sd / math.sqrt(n))
    p = betai(0.5 * (n - 1), 0.5, (n - 1) / ((n - 1) + t * t))
    return t, p


def mean_sd(vals):
    n = len(vals)
    if not n:
        return None, None
    m = sum(vals) / n
    if n < 2:
        return m, None
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1))
    return m, sd


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p345 = json.loads(P345.read_text(encoding="utf-8"))
    rows = []

    ours = {}
    with EVAL.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            st = int(r["ntge_stable"]) if r.get("ntge_stable") not in ("", "None") else CENSOR
            fi = int(r["ntge_first"]) if r.get("ntge_first") not in ("", "None") else CENSOR
            g10 = int(r["ge_at_10000"]) if r.get("ge_at_10000") not in ("", "None") else 255
            ours.setdefault(r["shift"], {})[int(r["seed"])] = dict(stable=st, first=fi, ge10=g10)

    ARMS = [
        ("S=0 (base CDPA-MMD)", 0, "cdpa_mmd"),
        ("S=100 (fixed)", 100, "cdpa_aug"),
        ("curriculum 0->250 (this work)", 250, "curriculum"),
    ]
    for shift in SHIFTS:
        for arm, S, key in ARMS:
            if key == "curriculum":
                recs = [ours[shift][s] for s in SEEDS if s in ours.get(shift, {})]
                st = [x["stable"] for x in recs]; fi = [x["first"] for x in recs]; g10 = [x["ge10"] for x in recs]
            else:
                d = p345[key][shift]
                st = [d["per_seed_stable"][str(s)] for s in SEEDS]
                fi = [d["per_seed_first"][str(s)] for s in SEEDS]
                g10 = [d["per_seed_ge10k"][str(s)] for s in SEEDS]
            sm, ss = mean_sd(st); fm, fsd = mean_sd(fi); gm, gs = mean_sd(g10)
            rows.append(dict(arm=arm, S=S, shift=shift, n=len(st),
                             first_mean=fm, first_sd=fsd, stable_mean=sm, stable_sd=ss,
                             stable_rate=sum(1 for v in st if v < CENSOR) / len(st),
                             ge10k_mean=gm, ge10k_sd=gs,
                             per_seed_stable=json.dumps({str(s): v for s, v in zip(SEEDS, st)}),
                             per_seed_first=json.dumps({str(s): v for s, v in zip(SEEDS, fi)})))
    with (OUT / "table_curriculum_vs_s100.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    paired_rows, paired_summary = [], []
    for shift in SHIFTS:
        cur = {s: ours[shift][s]["stable"] for s in SEEDS if s in ours.get(shift, {})}
        for other_name, other_key in [("S=100", "cdpa_aug"), ("S=0", "cdpa_mmd")]:
            per = p345[other_key][shift]["per_seed_stable"]
            deltas = []
            for s in SEEDS:
                if s not in cur or str(s) not in per:
                    continue
                d = cur[s] - per[str(s)]
                deltas.append(d)
                paired_rows.append(dict(shift=shift, pair=f"curriculum vs {other_name}", seed=s,
                                        a=cur[s], b=per[str(s)], delta=d,
                                        winner="curriculum" if d < 0 else ("tie" if d == 0 else other_name)))
            if deltas:
                t, p = t_test(deltas); m, sd = mean_sd(deltas)
                paired_summary.append(dict(shift=shift, pair=f"curriculum vs {other_name}", n=len(deltas),
                                           mean_delta=m, sd_delta=sd, t=t, p=p,
                                           wins=sum(1 for d in deltas if d < 0),
                                           ties=sum(1 for d in deltas if d == 0),
                                           losses=sum(1 for d in deltas if d > 0)))
    with (OUT / "paired_curriculum.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["shift", "pair", "seed", "a", "b", "delta", "winner"])
        w.writeheader(); w.writerows(paired_rows)
    (OUT / "paired_summary.json").write_text(json.dumps(paired_summary, indent=2), encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print("rows", len(rows), "paired", len(paired_rows))
    for r in rows:
        print(f"{r['shift']:9s} {r['arm']:32s} n={r['n']} first={r['first_mean']:.0f}+-{r['first_sd'] or 0:.0f} "
              f"stable={r['stable_mean']:.0f}+-{r['stable_sd'] or 0:.0f} rate={r['stable_rate']:.2f} ge10k={r['ge10k_mean']:.2f}")
    for r in paired_summary:
        print(r)


if __name__ == "__main__":
    main()
