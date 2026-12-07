# -*- coding: utf-8 -*-
"""Aggregate unified re-evaluation into paper tables (main / supplementary / budget)."""
from __future__ import annotations
import csv, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1]
RES = HERE / "results"
CENSOR = 10000

def load():
    rows = []
    with (RES / "reeval/summary.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k in ("seed", "n_adapt", "ntge_first", "ntge_stable", "stable", "n_zero", "min_ge",
                      "ge_at_1000", "ge_at_2000", "ge_at_5000", "ge_at_10000", "sr_at_1000", "sr_at_10000",
                      "n_attack", "n_total", "train_seconds"):
                if r.get(k) not in (None, ""):
                    r[k] = int(float(r[k])) if k not in ("train_seconds",) else float(r[k])
                else:
                    r[k] = None
            rows.append(r)
    return rows

def stat(vals, censor=False):
    v = [CENSOR if x is None else x for x in vals] if censor else [x for x in vals if x is not None]
    if not v: return None, None
    a = np.array(v, dtype=float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0

def agg(rows, label, method, shift, sources, n_expected=None):
    sub = [r for r in rows if r["method"] == method and r["shift"] == shift]
    if not sub: return None
    st_m, st_sd = stat([r["ntge_stable"] for r in sub], censor=True)
    fi_m, fi_sd = stat([r["ntge_first"] for r in sub], censor=True)
    g10_m, g10_sd = stat([r["ge_at_10000"] for r in sub])
    sr_m, _ = stat([r["sr_at_10000"] for r in sub])
    ntotal = [((CENSOR if r["ntge_first"] is None else r["ntge_first"]) + r["n_adapt"]) for r in sub]
    return dict(label=label, method=method, shift=shift, n_seeds=len(sub),
                ntge_first=f"{fi_m:.0f}±{fi_sd:.0f}", ntge_first_mean=round(fi_m, 1), ntge_first_sd=round(fi_sd, 1),
                ntge_stable=f"{st_m:.0f}±{st_sd:.0f}", ntge_stable_mean=round(st_m, 1), ntge_stable_sd=round(st_sd, 1),
                stable_rate=f"{sum(1 for r in sub if r['ntge_stable'] is not None)}/{len(sub)}",
                ge10k=f"{g10_m:.1f}±{g10_sd:.1f}", sr10k=f"{sr_m:.2f}",
                n_adapt=sub[0]["n_adapt"], n_total=f"{np.mean(ntotal):.0f}",
                train_seconds=f"{np.mean([r['train_seconds'] for r in sub if r['train_seconds']]):.0f}" if any(r["train_seconds"] for r in sub) else "",
                verified="yes (146-run uniform re-eval)", source=sources)

def main():
    rows = load()
    methods = [("source_only", "Source Only", "B-E2 (02_member_b_method/b_e2_architecture_shift)"),
               ("dann", "DANN", "A-E2 (01_member_a_baselines/a_e2_uda_baselines)"),
               ("cdan", "CDAN", "A-E2"),
               ("cdpa_mmd", "CDPA-MMD", "A-E3 (01_member_a_baselines/a_e3_cdpa_or_adabn)"),
               ("cdan_sca_full", "CDAN-SCA full", "B-E3 (02_member_b_method/b_e3_cdan_sca)"),
               ("cdpa_aug", "CDPA-MMD + shift aug", "04_server_overnight/results_aug (predictions fetched to 06/results/server_a5)"),
               ("curriculum", "Curriculum 0->250", "05_adaptive_augmentation/b_curriculum_5seed")]
    out = []
    for sh in ("desync50", "desync100"):
        for m, lab, src in methods:
            r = agg(rows, lab, m, sh, src)
            if r: out.append(r)
    # historical P-CMMD row (no retained predictions)
    hist = {}
    with (Path(__file__).resolve().parents[3] / "experiments/04_server_overnight/results_aug/table_aug_vs_baselines.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["method"] == "p_cmmd": hist[r["shift"]] = r
    for sh in ("desync50", "desync100"):
        h = hist[sh]
        out.append(dict(label="P-CMMD (historical, no preds)", method="p_cmmd", shift=sh, n_seeds=int(h["n_runs"]),
                        ntge_first=f"{float(h['ntge_first_mean']):.0f}±{float(h['ntge_first_sd']):.0f}",
                        ntge_first_mean=float(h["ntge_first_mean"]), ntge_first_sd=float(h["ntge_first_sd"]),
                        ntge_stable=f"{float(h['ntge_stable_mean']):.0f}±—", ntge_stable_mean=float(h["ntge_stable_mean"]), ntge_stable_sd=None,
                        verified="no (predictions not retained)", stable_rate=f"{float(h['stable_rate'])*int(h['n_runs']):.0f}/{h['n_runs']}",
                        ge10k=f"{float(h['ge@10000_mean']):.1f}", sr10k="—",
                        n_adapt=45000, n_total=h["n_total@ge1"], train_seconds="",
                        source="04_server_overnight/results_aug/table_aug_vs_baselines.csv (historical)"))
    RES.mkdir(exist_ok=True)
    with (RES / "tables_main.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    # markdown
    lines = ["# Table 1. Main results (unified re-evaluation, 10k attack traces, censor at 10k)", "",
             "| shift | method | seeds | NTGE first (mean±sd) | NTGE stable (mean±sd) | stable GE=0 | GE@10k | SR@10k | N_adapt | N_total@GE=1 | source | re-evaluated |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in out:
        lines.append(f"| {r['shift']} | {r['label']} | {r['n_seeds']} | {r['ntge_first']} | {r['ntge_stable']} | {r['stable_rate']} | {r['ge10k']} | {r['sr10k']} | {r['n_adapt']} | {r['n_total']} | {r['source']} | {r['verified']} |")
    (RES / "tables_main.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # ---- budget table ----
    bud = []
    for m, lab in (("cdpa_b50", "CDPA-MMD"), ("cdpa_b500", "CDPA-MMD"), ("cdpa_b5000", "CDPA-MMD"),
                   ("dann_b50", "DANN"), ("dann_b500", "DANN"), ("dann_b5000", "DANN"),
                   ("cdan_sca_b50", "CDAN-SCA full"), ("cdan_sca_b500", "CDAN-SCA full"), ("cdan_sca_b5000", "CDAN-SCA full")):
        for sh in ("desync50", "desync100"):
            r = agg(rows, lab, m, sh, "C-E4 (03_member_c_robustness/c_e4_target_sample_budget)")
            if r: bud.append(r)
    for m, lab in (("cdpa_mmd", "CDPA-MMD"), ("dann", "DANN"), ("cdan_sca_full", "CDAN-SCA full")):
        for sh in ("desync50", "desync100"):
            r = agg(rows, lab, m, sh, "full 45k budget (main runs)")
            if r: bud.append(r)
    for r in bud:
        r["budget"] = r["n_adapt"]
    with (RES / "tables_budget.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(bud[0].keys())); w.writeheader(); w.writerows(bud)
    print("budget rows", len(bud))

if __name__ == "__main__":
    main()
