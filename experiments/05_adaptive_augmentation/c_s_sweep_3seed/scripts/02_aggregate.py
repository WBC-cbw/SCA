# -*- coding: utf-8 -*-
"""Aggregate the S-sweep grid: S in {50,100,150,250} x {desync50,desync100} x {42,43,44}.

Input : results/eval/summary.csv (s42 rows evaluated from the archived a8_sweep runs,
        s43/s44 trained for this experiment).
Output: results/compare/{grid.csv,summary_S.csv,paired_S.csv,threshold.json,summary.json}
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
EVAL = HERE / "results/eval/summary.csv"
OUT = HERE / "results/compare"
CENSOR = 10000
SHIFTS = ["desync50", "desync100"]
SEEDS = [42, 43, 44]
SS = [50, 100, 150, 250]
REAL_SHIFT = {"desync50": 50, "desync100": 100}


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
        return (0.0, 1.0) if m == 0 else (math.inf, 0.0)
    t = m / math.sqrt(var / n)
    p = betai((n - 1) / 2.0, 0.5, (n - 1) / ((n - 1) + t * t))
    return t, p


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def sd(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return None
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def load():
    rows = []
    with EVAL.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                r["seed"] = int(r["seed"])
                r["aug_S"] = int(r["aug_S"])
            except Exception:
                continue
            for k in ("ntge_first", "ntge_stable"):
                v = r.get(k, "")
                r[k] = None if v in ("", "None", "null") else int(v)
            for k in ("ge_at_10000", "val_acc_final", "val_acc_max", "train_seconds"):
                v = r.get(k, "")
                try:
                    r[k] = None if v in ("", "None", "null") else float(v)
                except Exception:
                    r[k] = None
            r["stable"] = r["ntge_stable"] is not None
            r["censored_stable"] = r["ntge_stable"] if r["ntge_stable"] is not None else CENSOR
            r["censored_first"] = r["ntge_first"] if r["ntge_first"] is not None else CENSOR
            rows.append(r)
    return [r for r in rows if r["shift"] in SHIFTS and r["aug_S"] in SS and r["seed"] in SEEDS]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load()
    rows.sort(key=lambda r: (r["shift"], r["aug_S"], r["seed"]))

    gfields = ["shift", "aug_S", "seed", "run", "ntge_first", "ntge_stable", "stable", "censored_stable",
               "ge_at_1000", "ge_at_2000", "ge_at_5000", "ge_at_10000", "attack_accuracy",
               "val_acc_final", "val_acc_max", "train_seconds"]
    with (OUT / "grid.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=gfields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in gfields})

    summary = []
    for sh in SHIFTS:
        for S in SS:
            g = [r for r in rows if r["shift"] == sh and r["aug_S"] == S]
            if not g:
                continue
            rec = {
                "shift": sh,
                "S": S,
                "n": len(g),
                "real_shift": REAL_SHIFT[sh],
                "covers_real_shift": S >= REAL_SHIFT[sh],
                "seeds": [r["seed"] for r in g],
                "first_mean": mean([r["censored_first"] for r in g]),
                "first_sd": sd([r["censored_first"] for r in g]),
                "stable_mean": mean([r["censored_stable"] for r in g]),
                "stable_sd": sd([r["censored_stable"] for r in g]),
                "stable_rate": sum(1 for r in g if r["stable"]) / len(g),
                "per_seed_stable": {r["seed"]: r["ntge_stable"] for r in g},
                "ge10k_mean": mean([r["ge_at_10000"] for r in g]),
                "val_acc_mean": mean([r["val_acc_final"] for r in g]),
                "val_acc_sd": sd([r["val_acc_final"] for r in g]),
            }
            summary.append(rec)
    with (OUT / "summary_S.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["shift", "S", "n", "real_shift", "covers_real_shift", "first_mean", "first_sd",
                    "stable_mean", "stable_sd", "stable_rate", "ge10k_mean", "val_acc_mean", "val_acc_sd",
                    "per_seed_stable"])
        for r in summary:
            w.writerow([r["shift"], r["S"], r["n"], r["real_shift"], r["covers_real_shift"],
                        f"{r['first_mean']:.1f}", f"{r['first_sd']:.1f}",
                        f"{r['stable_mean']:.1f}", f"{r['stable_sd']:.1f}", f"{r['stable_rate']:.2f}",
                        f"{r['ge10k_mean']:.2f}", f"{r['val_acc_mean']:.5f}", f"{r['val_acc_sd']:.5f}",
                        json.dumps(r["per_seed_stable"])])

    # same-seed paired comparisons between S levels
    pairs = [(50, 100), (50, 150), (150, 250), (100, 250), (150, 100)]
    paired = []
    for sh in SHIFTS:
        for a, b in pairs:
            ga = {r["seed"]: r for r in rows if r["shift"] == sh and r["aug_S"] == a}
            gb = {r["seed"]: r for r in rows if r["shift"] == sh and r["aug_S"] == b}
            common = sorted(set(ga) & set(gb))
            if len(common) < 2:
                continue
            d = [gb[s]["censored_stable"] - ga[s]["censored_stable"] for s in common]
            t, p = t_test(d)
            paired.append({
                "shift": sh, "S_a": a, "S_b": b, "n": len(common), "seeds": common,
                "delta_mean": mean(d), "delta_sd": sd(d), "t": t, "p": p,
                "win": sum(1 for x in d if x < 0), "tie": sum(1 for x in d if x == 0),
                "lose": sum(1 for x in d if x > 0),
                "deltas": {s: gb[s]["censored_stable"] - ga[s]["censored_stable"] for s in common},
            })
    with (OUT / "paired_S.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["shift", "S_a", "S_b", "n", "delta_mean", "delta_sd", "t", "p", "win", "tie", "lose", "deltas"])
        for r in paired:
            w.writerow([r["shift"], r["S_a"], r["S_b"], r["n"], f"{r['delta_mean']:.1f}",
                        f"{r['delta_sd']:.1f}", f"{r['t']:.3f}", f"{r['p']:.4f}",
                        r["win"], r["tie"], r["lose"], json.dumps(r["deltas"])])

    # threshold-rule and over-coverage verdicts
    def get(sh, S):
        return next((x for x in summary if x["shift"] == sh and x["S"] == S), None)

    verdict = {}
    for sh in SHIFTS:
        real = REAL_SHIFT[sh]
        below = [S for S in SS if S < real]
        above = [S for S in SS if S >= real]
        v = {"shift": sh, "real_shift": real, "below": None, "at_or_above": None}
        if below:
            b = get(sh, below[-1])
            above_recs = [get(sh, S) for S in above]
            v["below"] = {"S": below[-1], "stable_mean": b["stable_mean"], "stable_rate": b["stable_rate"],
                          "per_seed_stable": b["per_seed_stable"]}
            v["at_or_above"] = [{"S": S, "stable_mean": r["stable_mean"], "stable_rate": r["stable_rate"],
                                 "per_seed_stable": r["per_seed_stable"]} for S, r in zip(above, above_recs)]
            best_above = min(above_recs, key=lambda r: r["stable_mean"])
            ratio = b["stable_mean"] / best_above["stable_mean"] if best_above["stable_mean"] else None
            v["ratio_below_over_best_above"] = ratio
            v["below_much_worse"] = ratio is not None and ratio >= 2.0
        # over-coverage: does S=250 keep improving, and at what val-acc cost?
        s250, s150, s100 = get(sh, 250), get(sh, 150), get(sh, 100)
        if s250 and s150 and s100:
            v["overcover"] = {
                "stable_250": s250["stable_mean"], "stable_150": s150["stable_mean"],
                "stable_100": s100["stable_mean"],
                "val_acc_250": s250["val_acc_mean"], "val_acc_100": s100["val_acc_mean"],
                "val_acc_rel_drop_250_vs_100": (s100["val_acc_mean"] - s250["val_acc_mean"]) / s100["val_acc_mean"],
                "still_improving_250_vs_150": s250["stable_mean"] < s150["stable_mean"],
            }
        verdict[sh] = v

    payload = {"generated_by": "02_aggregate.py", "censor": CENSOR, "seeds": SEEDS,
               "summary": summary, "paired": paired, "threshold": verdict}
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "threshold.json").write_text(json.dumps(verdict, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{len(rows)} runs, {len(summary)} cells, {len(paired)} paired tests -> {OUT}")
    for sh in SHIFTS:
        print(f"\n[{sh}] real shift = {REAL_SHIFT[sh]}")
        for r in [x for x in summary if x["shift"] == sh]:
            print(f"  S={r['S']:3d} n={r['n']} first={r['first_mean']:7.1f}+-{r['first_sd']:6.1f} "
                  f"stable={r['stable_mean']:7.1f}+-{r['stable_sd']:6.1f} rate={r['stable_rate']:.2f} "
                  f"valacc={r['val_acc_mean']:.4f} seeds={r['per_seed_stable']}")


if __name__ == "__main__":
    main()
