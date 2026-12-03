#!/usr/bin/env python3
"""P345 combine: merge the 3-seed baseline curves with the new server runs.

Inputs
  results/curves.json                3-seed baselines (cdpa_mmd/dann/source_only/p_cmmd/cdpa_aug)
  results/p345_export.json           output of export_p345.py on the new server run dirs
Outputs
  results/p345_curves.json  {arm: {shift: {seed: [[t, rank], ...]}}}
  results/p345_5seed.json   per-arm per-shift aggregates (n, NTGE first/stable, GE@1k/10k, stability)
  results/p345_runs.csv     one row per run
  results/p345_sweep.csv    S sweep table (one row per S)
Tables are also printed to stdout for a quick look.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
RES = HERE / "results"
CENSOR = 10000
SHIFTS = ("desync50", "desync100")
LABEL = {
    "source_only": "Source Only", "dann": "DANN", "dann_aug": "DANN + shift aug",
    "cdan": "CDAN", "cdan_aug": "CDAN + shift aug",
    "cdpa_mmd": "CDPA-MMD", "cdpa_aug": "CDPA-MMD + shift aug",
    "p_cmmd": "P-CMMD", "curriculum": "CDPA-MMD + aug curriculum",
}
ORDER = ["source_only", "dann", "dann_aug", "cdan", "cdan_aug", "cdpa_mmd", "cdpa_aug",
         "p_cmmd", "curriculum"]


def arm_of(method, tag):
    tag = (tag or "").strip()
    if method == "cdpa_mmd":
        if tag in ("", "base", "none"):
            return "cdpa_mmd"
        if tag.endswith("cur"):
            return "curriculum"
        if tag in ("aug100w15",):
            return "cdpa_aug"
        return "sweep_" + tag
    if method in ("dann", "cdan"):
        return method if tag in ("", "base", "none") else method + "_aug"
    return method or "unknown"


def curve_stats(curve):
    pts = sorted((int(t), int(r)) for t, r in curve)
    first = next((t for t, r in pts if r == 0), CENSOR)
    stable = CENSOR
    for i, (t, r) in enumerate(pts):
        if r == 0 and all(rr == 0 for _, rr in pts[i:]):
            stable = t
            break
    at = {k: dict(pts).get(k) for k in (100, 500, 1000, 2000, 5000, 10000)}
    return {"ntge_first": first, "ntge_stable": stable,
            "min_ge": min(r for _, r in pts), **{f"ge@{k}": v for k, v in at.items()}}


def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None, 0
    return (st.mean(xs), st.pstdev(xs) if len(xs) < 2 else st.stdev(xs), len(xs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(RES / "curves.json"))
    ap.add_argument("--new", default=str(RES / "p345_export.json"))
    ap.add_argument("--extra", nargs="*", default=[],
                    help="extra export json files (e.g. results_oracle exports)")
    args = ap.parse_args()

    curves, run_rows = {}, []
    base = json.loads(Path(args.base).read_text(encoding="utf-8"))
    for m, sh_map in base.items():
        for sh, seeds in sh_map.items():
            for sd, cv in seeds.items():
                curves.setdefault(m, {}).setdefault(sh, {})[str(sd)] = [[int(t), int(r)] for t, r in cv]
                row = {"run": f"{m}_{sh}_s{sd}", "method": m, "arm": m, "shift": sh, "seed": int(sd),
                       "tag": "base", "source": "local curves.json", "train_seconds": None,
                       "attack_acc": None}
                row.update(curve_stats(cv))
                run_rows.append(row)

    seen = set()
    for fp in [args.new] + list(args.extra):
        p = Path(fp)
        if not p.exists():
            print(f"[warn] missing {p}")
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        for run, rec in data.items():
            arm = arm_of(rec.get("method"), rec.get("tag"))
            sh, sd = rec.get("shift"), str(rec.get("seed"))
            key = (arm, sh, sd)
            if key in seen:
                continue
            seen.add(key)
            curves.setdefault(arm, {}).setdefault(sh, {})[sd] = rec["curve"]
            row = {"run": run, "method": rec.get("method"), "arm": arm, "shift": sh,
                   "seed": int(rec["seed"]), "tag": rec.get("tag"), "source": "server",
                   "train_seconds": rec.get("train_seconds"), "attack_acc": rec.get("attack_acc")}
            row.update(curve_stats(rec["curve"]))
            run_rows.append(row)

    RES.mkdir(parents=True, exist_ok=True)
    (RES / "p345_curves.json").write_text(json.dumps(curves, ensure_ascii=False, indent=0), encoding="utf-8")

    fields = ["run", "arm", "method", "shift", "seed", "tag", "source", "ntge_first", "ntge_stable",
              "min_ge", "ge@100", "ge@500", "ge@1000", "ge@2000", "ge@5000", "ge@10000",
              "attack_acc", "train_seconds"]
    run_rows.sort(key=lambda r: (ORDER.index(r["arm"]) if r["arm"] in ORDER else 99, r["shift"], r["seed"]))
    with (RES / "p345_runs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(run_rows)

    agg = {}
    for arm in curves:
        for sh in curves[arm]:
            seeds = curves[arm][sh]
            stats = [curve_stats(cv) for cv in seeds.values()]
            first = [s["ntge_first"] for s in stats]
            stab = [s["ntge_stable"] for s in stats]
            g10 = [s["ge@10000"] for s in stats]
            g1 = [s["ge@1000"] for s in stats]
            rec = {
                "label": LABEL.get(arm, arm),
                "n": len(seeds),
                "ntge_first": mean_sd(first), "ntge_stable": mean_sd(stab),
                "ge@1000": mean_sd(g1), "ge@10000": mean_sd(g10),
                "stable_rate": sum(1 for x in stab if x < CENSOR) / len(stab),
                "reached_rate": sum(1 for x in first if x < CENSOR) / len(first),
                "per_seed_first": {k: curve_stats(v)["ntge_first"] for k, v in seeds.items()},
                "per_seed_stable": {k: curve_stats(v)["ntge_stable"] for k, v in seeds.items()},
                "per_seed_ge10k": {k: curve_stats(v)["ge@10000"] for k, v in seeds.items()},
            }
            agg.setdefault(arm, {})[sh] = rec
    (RES / "p345_5seed.json").write_text(json.dumps(agg, ensure_ascii=False, indent=1), encoding="utf-8")

    # S sweep table
    sweep = []
    for arm, sh_map in curves.items():
        if not arm.startswith("sweep_") and arm not in ("cdpa_mmd", "cdpa_aug", "curriculum"):
            continue
        tag = arm.replace("sweep_", "")
        S = 0 if arm == "cdpa_mmd" else (100 if arm == "cdpa_aug" else (250 if arm == "curriculum" else None))
        if S is None:
            import re as _re
            _m = _re.search(r"aug(\d+)w", tag)
            S = int(_m.group(1)) if _m else None
        if S is None:
            continue
        for sh, seeds in sh_map.items():
            stats = [curve_stats(cv) for cv in seeds.values()]
            sweep.append({
                "arm": arm, "S": S, "shift": sh, "n": len(seeds),
                "ntge_first_mean": mean_sd([s["ntge_first"] for s in stats])[0],
                "ntge_first_sd": mean_sd([s["ntge_first"] for s in stats])[1],
                "ntge_stable_mean": mean_sd([s["ntge_stable"] for s in stats])[0],
                "stable_rate": sum(1 for s in stats if s["ntge_stable"] < CENSOR) / len(stats),
                "ge10k_mean": mean_sd([s["ge@10000"] for s in stats])[0],
            })
    sweep.sort(key=lambda r: (r["shift"], r["S"]))
    with (RES / "p345_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep[0].keys()) if sweep else ["arm"])
        w.writeheader()
        w.writerows(sweep)

    # print summary
    print(f"{'arm':<26}{'shift':<11}{'n':>2}{'NTGEfirst':>12}{'NTGEstable':>12}"
          f"{'stable':>8}{'GE@1k':>9}{'GE@10k':>9}")
    for arm in ORDER + [a for a in agg if a not in ORDER]:
        for sh in SHIFTS:
            r = agg.get(arm, {}).get(sh)
            if not r:
                continue
            f_, fsd = r["ntge_first"][0], r["ntge_first"][1]
            s_, ssd = r["ntge_stable"][0], r["ntge_stable"][1]
            print(f"{arm:<26}{sh:<11}{r['n']:>2}{f_:>8.0f}+-{fsd:<3.0f}{s_:>8.0f}+-{ssd:<3.0f}"
                  f"{r['stable_rate']:>7.0%}{r['ge@1000'][0]:>9.1f}{r['ge@10000'][0]:>9.1f}")
    if sweep:
        print("\nS sweep")
        print(f"{'shift':<11}{'S':>5}{'n':>4}{'NTGEfirst':>12}{'stable':>8}{'GE@10k':>9}")
        for r in sweep:
            print(f"{r['shift']:<11}{r['S']:>5}{r['n']:>4}{r['ntge_first_mean']:>9.0f}+-{r['ntge_first_sd']:<3.0f}"
                  f"{r['stable_rate']:>7.0%}{r['ge10k_mean']:>9.1f}")
    print(f"\n[wrote] p345_curves.json, p345_5seed.json, p345_runs.csv, p345_sweep.csv -> {RES}")


if __name__ == "__main__":
    main()
