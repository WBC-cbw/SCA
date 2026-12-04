#!/usr/bin/env python3
"""n-seed（默认 5）汇总：Center-CMMD vs base CDPA-MMD，含配对 t 检验。

读 results_center/eval/<shift>/cdpa_center_<shift>_s<seed>.json 与
   results/eval/<shift>/cdpa_<shift>_s<seed>.json
输出 results_center/table_center_<n>seed.csv 与 summary_center_<n>seed.json
（stable 用 10000 截尾；配对差 = center - base，负值表示 center 更好）
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
CENSOR = 10000.0


def load(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def agg(vals):
    n = len(vals)
    m = sum(vals) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1)) if n > 1 else 0.0
    return m, sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,43,44,45,46")
    ap.add_argument("--shifts", default="desync50,desync100")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    shifts = [s for s in args.shifts.split(",") if s]
    CE = HERE / "results_center" / "eval"
    AE = HERE / "results" / "eval"

    def path(root, prefix, shift, seed):
        return root / shift / f"{prefix}_{shift}_s{seed}.json"

    rows = []
    for shift in shifts:
        for seed in seeds:
            for method, root, prefix in (("cdpa_mmd", AE, "cdpa"),
                                         ("center_cmmd", CE, "cdpa_center")):
                j = load(path(root, prefix, shift, seed))
                if j is None:
                    print(f"[miss] {shift} s{seed} {method}")
                    continue
                rows.append(j)

    cols = ["shift", "method", "seed", "ntge_first", "ntge_stable", "transient_only",
            "ge_at_1000", "ge_at_2000", "ge_at_5000", "ge_at_10000", "min_ge",
            "n_zero_points", "attack_accuracy", "train_seconds", "sec_per_epoch_mean",
            "mean_max_softmax", "mean_entropy_nats"]
    out = HERE / "results_center" / f"table_center_{len(seeds)}seed.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})
    print("wrote", out)

    def summarize(root, prefix, shift):
        fs_, ss_, g10, accs, secs, n_stable = [], [], [], [], [], 0
        for s in seeds:
            r = load(path(root, prefix, shift, s))
            if r is None:
                continue
            fv = r.get("ntge_first")
            fs_.append(CENSOR if fv is None else float(fv))
            sv = r.get("ntge_stable")
            if sv is None:
                ss_.append(CENSOR)
            else:
                ss_.append(float(sv))
                n_stable += 1 if float(sv) <= CENSOR else 0
            g10.append(float(r["ge_at_10000"]))
            accs.append(float(r["attack_accuracy"]))
            secs.append(float(r.get("sec_per_epoch_mean") or 0.0))
        mf, sf = agg(fs_)
        ms, sd = agg(ss_)
        mg, sg = agg(g10)
        ma, _ = agg(accs)
        mc, _ = agg(secs)
        return dict(n=len(fs_), ntge_first_mean=mf, ntge_first_sd=sf,
                    ntge_stable_mean=ms, ntge_stable_sd=sd,
                    stable_rate=f"{n_stable}/{len(fs_)}",
                    ge10_mean=mg, ge10_sd=sg, acc=ma, sec=mc)

    res = {}
    for shift in shifts:
        res[shift] = {
            "center_cmmd_oracle": summarize(CE, "cdpa_center", shift),
            "cdpa_mmd_base": summarize(AE, "cdpa", shift),
        }

    print(f"\n=== {len(seeds)}-seed summary (stable censored at 10k) ===")
    for shift, d in res.items():
        for k, v in d.items():
            print(f"{shift:10s} {k:22s} n={v['n']} first={v['ntge_first_mean']:.0f}+-{v['ntge_first_sd']:.0f} "
                  f"stable={v['ntge_stable_mean']:.0f}+-{v['ntge_stable_sd']:.0f} rate={v['stable_rate']} "
                  f"GE@10k={v['ge10_mean']:.2f}+-{v['ge10_sd']:.2f} acc={v['acc']:.4f} {v['sec']:.1f}s/ep")

    print("\n=== paired diff center - base (stable, negative = center better) ===")
    pairs = {}
    for shift in shifts:
        diffs, firsts, wins = [], [], {"win": 0, "tie": 0, "lose": 0}
        for s in seeds:
            a = load(path(CE, "cdpa_center", shift, s))
            b = load(path(AE, "cdpa", shift, s))
            if a is None or b is None:
                continue
            av = CENSOR if a.get("ntge_stable") is None else float(a["ntge_stable"])
            bv = CENSOR if b.get("ntge_stable") is None else float(b["ntge_stable"])
            af = CENSOR if a.get("ntge_first") is None else float(a["ntge_first"])
            bf = CENSOR if b.get("ntge_first") is None else float(b["ntge_first"])
            diffs.append(av - bv)
            firsts.append(af - bf)
            if av < bv:
                wins["win"] += 1
            elif av > bv:
                wins["lose"] += 1
            else:
                wins["tie"] += 1
        if not diffs:
            continue
        m, sd = agg(diffs)
        t = m / (sd / math.sqrt(len(diffs))) if sd > 0 else float("nan")
        mf, sdf = agg(firsts)
        pairs[shift] = dict(n=len(diffs), diff_mean=m, diff_sd=sd, t=t,
                            diff_first_mean=mf, diff_first_sd=sdf, wins=wins)
        print(f"{shift}: stable diff={m:+.0f}+-{sd:.0f} t={t:+.2f} n={len(diffs)} "
              f"W/T/L={wins['win']}/{wins['tie']}/{wins['lose']}  first diff={mf:+.0f}+-{sdf:.0f}")
        print(f"   per-seed stable center/base = " +
              ", ".join(f"s{s}:{int(CENSOR if load(path(CE,'cdpa_center',shift,s)) is None else (load(path(CE,'cdpa_center',shift,s)).get('ntge_stable') or CENSOR))}"
                        f"/{int(CENSOR if load(path(AE,'cdpa',shift,s)) is None else (load(path(AE,'cdpa',shift,s)).get('ntge_stable') or CENSOR))}"
                        for s in seeds))

    payload = dict(seeds=seeds, shifts=shifts, summary=res, paired=pairs)
    outp = HERE / "results_center" / f"summary_center_{len(seeds)}seed.json"
    outp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nwrote", outp)


if __name__ == "__main__":
    main()
