# -*- coding: utf-8 -*-
"""Aggregate S_est=200 results against the fixed-S and curriculum controls.

Controls come from experiments/04_server_overnight/results/p345_5seed.json
(same protocol, same seeds where available). Unstable runs are censored at 10k,
the convention used in every previous table.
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
SEEDS = [42, 43, 44]

ARMS = [
    ("S=0 (base CDPA-MMD)", 0, "cdpa_mmd", "5 seed (P345)"),
    ("S=50", 50, "sweep_aug50w15", "1 seed (P345 sweep)"),
    ("S=100 (fixed)", 100, "cdpa_aug", "5 seed (P345)"),
    ("S=150", 150, "sweep_aug150w15", "1 seed (P345 sweep)"),
    ("S=200 (S_est, this work)", 200, None, "3 seed (this experiment)"),
    ("S=250", 250, "sweep_aug250w15", "1 seed (P345 sweep)"),
    ("curriculum 0->250", 250, "curriculum", "3 seed (P345)"),
]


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
    if EVAL.exists():
        with EVAL.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                st = int(r["ntge_stable"]) if r.get("ntge_stable") not in ("", "None") else CENSOR
                fi = int(r["ntge_first"]) if r.get("ntge_first") not in ("", "None") else CENSOR
                g10 = int(r["ge_at_10000"]) if r.get("ge_at_10000") not in ("", "None") else 255
                ours.setdefault(r["shift"], []).append(
                    dict(seed=int(r["seed"]), stable=st, first=fi, ge10=g10))
    for shift in SHIFTS:
        for arm, S, key, src in ARMS:
            if key is None:
                recs = ours.get(shift, [])
                st = [x["stable"] for x in recs]
                fi = [x["first"] for x in recs]
                g10 = [x["ge10"] for x in recs]
            else:
                d = p345[key][shift]
                per_st = d.get("per_seed_stable", {})
                per_fi = d.get("per_seed_first", {})
                per_g10 = d.get("per_seed_ge10k", {})
                seeds = [int(s) for s in per_st]
                st = [per_st[str(s)] for s in seeds]
                fi = [per_fi[str(s)] for s in seeds]
                g10 = [per_g10[str(s)] for s in seeds]
            if not st:
                print(f"[skip] {shift} {arm}: no data")
                continue
            sm, ss = mean_sd(st)
            fm, fsd = mean_sd(fi)
            gm, gs = mean_sd(g10)
            rows.append(dict(arm=arm, S=S, shift=shift, n=len(st),
                             first_mean=fm, first_sd=fsd,
                             stable_mean=sm, stable_sd=ss,
                             stable_rate=sum(1 for v in st if v < CENSOR) / len(st),
                             ge10k_mean=gm, ge10k_sd=gs, source=src))
    with (OUT / "table_controls.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["arm", "S", "shift", "n", "first_mean", "first_sd",
                                          "stable_mean", "stable_sd", "stable_rate",
                                          "ge10k_mean", "ge10k_sd", "source"])
        w.writeheader()
        w.writerows(rows)

    # paired comparisons on identical seeds
    paired_rows, paired_summary = [], []
    for shift in SHIFTS:
        ours_seed = {x["seed"]: x["stable"] for x in ours.get(shift, [])}
        for other_name, other_key in [("S=100", "cdpa_aug"), ("curriculum", "curriculum")]:
            per = p345[other_key][shift].get("per_seed_stable", {})
            deltas, details = [], []
            for s in SEEDS:
                if s not in ours_seed or str(s) not in per:
                    continue
                d = ours_seed[s] - per[str(s)]
                deltas.append(d)
                details.append(dict(shift=shift, pair=f"S=200 vs {other_name}", seed=s,
                                    a=ours_seed[s], b=per[str(s)], delta=d,
                                    winner="S=200" if d < 0 else ("tie" if d == 0 else other_name)))
            for row in details:
                paired_rows.append(row)
            if deltas:
                t, p = t_test(deltas)
                m, sd = mean_sd(deltas)
                wins = sum(1 for d in deltas if d < 0)
                ties = sum(1 for d in deltas if d == 0)
                losses = sum(1 for d in deltas if d > 0)
                paired_summary.append(dict(shift=shift, pair=f"S=200 vs {other_name}", n=len(deltas),
                                           mean_delta=m, sd_delta=sd, t=t, p=p,
                                           wins=wins, ties=ties, losses=losses))
    with (OUT / "paired.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["shift", "pair", "seed", "a", "b", "delta", "winner"])
        w.writeheader()
        w.writerows(paired_rows)
    (OUT / "paired_summary.json").write_text(json.dumps(paired_summary, indent=2), encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print("rows", len(rows), "paired", len(paired_rows))
    for r in paired_summary:
        print(r)


if __name__ == "__main__":
    main()
