# -*- coding: utf-8 -*-
"""Build the run registry for the integrated paper package (06_integrated_paper).

One registry row = one evaluated prediction file. Every row carries: method label,
shift, seed, prediction path, archived per-run eval JSON (for cross-checking),
adaptation budget, and provenance directory.
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"

RUNS = []

def add(run, method, label, shift, seed, pred, n_adapt=45000, reported=None,
        exp_dir="", role="main", ckpt=None, note=""):
    RUNS.append(dict(run=run, method=method, label=label, shift=shift, seed=seed,
                     pred=str(pred), n_adapt=n_adapt,
                     reported=str(reported) if reported else None,
                     exp_dir=str(exp_dir), role=role,
                     ckpt=str(ckpt) if ckpt else None, note=note))

# 1) Source Only: B-E1 CNN zero-shot on shifted target (no adaptation, n_adapt=0)
b2 = EXP / "02_member_b_method/b_e2_architecture_shift"
for sh in ("desync50", "desync100"):
    for s in (42, 43, 44):
        add(f"cnn_s{s}", "source_only", "Source Only", sh, s,
            b2 / f"results/predictions/{sh}/cnn_s{s}.npy", n_adapt=0,
            reported=b2 / f"results/eval/{sh}/cnn_s{s}.json", exp_dir=b2, role="main")

# 2/3) DANN and CDAN: A-E2
a2 = EXP / "01_member_a_baselines/a_e2_uda_baselines"
for m, label in (("dann", "DANN"), ("cdan", "CDAN")):
    for sh in ("desync50", "desync100"):
        for s in (42, 43, 44):
            run = f"{m}_{sh}_s{s}"
            add(run, m, label, sh, s, a2 / f"results/{run}/predictions_attack.npy",
                reported=a2 / f"results/eval/{sh}/{run}.json", exp_dir=a2, role="main")

# 4) CDPA-MMD: A-E3
a3 = EXP / "01_member_a_baselines/a_e3_cdpa_or_adabn"
for sh in ("desync50", "desync100"):
    for s in (42, 43, 44):
        run = f"cdpa_{sh}_s{s}"
        add(run, "cdpa_mmd", "CDPA-MMD", sh, s, a3 / f"results/{run}/predictions_attack.npy",
            reported=a3 / f"results/eval/{sh}/{run}.json", exp_dir=a3, role="main",
            ckpt=ROOT / f"outputs/models/a_e3/{run}/ckpt.pt")

# 5) CDAN-SCA full: B-E3
b3 = EXP / "02_member_b_method/b_e3_cdan_sca"
for sh in ("desync50", "desync100"):
    for s in (42, 43, 44):
        run = f"cdan_sca_full_{sh}_s{s}"
        add(run, "cdan_sca_full", "CDAN-SCA full", sh, s, b3 / f"results/{run}/predictions_attack.npy",
            reported=b3 / f"results/eval/{sh}/{run}.json", exp_dir=b3, role="main",
            ckpt=ROOT / f"outputs/models/b_e3/{run}/ckpt.pt")

# 6) CDPA-MMD + shift augmentation (S=100): archived server run a5 (predictions fetched into 06)
a5 = HERE / "results/server_a5"
a5rep = EXP / "04_server_overnight/results/server_export_aug.json"
for sh in ("desync50", "desync100"):
    for s in (42, 43, 44):
        run = f"cdpa_{sh}_s{s}_aug100w15"
        add(run, "cdpa_aug", "CDPA-MMD + shift aug", sh, s,
            a5 / run / "predictions_attack.npy", reported=a5rep, exp_dir=a5, role="main")

# 7) Adaptive curriculum (0 -> 250): 05 b_curriculum_5seed
b5 = EXP / "05_adaptive_augmentation/b_curriculum_5seed"
for sh in ("desync50", "desync100"):
    for s in (42, 43, 44, 45, 46):
        run = f"cdpa_{sh}_s{s}_aug250cur"
        add(run, "curriculum", "Curriculum 0->250", sh, s,
            b5 / f"results/runs/{run}/predictions_attack.npy",
            reported=b5 / f"results/eval/{sh}/{run}.json", exp_dir=b5, role="main")

# 6b) 5-seed extension of fixed S=100 (s45/s46 from 04 a6_seed5)
a6 = HERE / "results/server_a6"
for sh in ("desync50", "desync100"):
    for s in (45, 46):
        run = f"cdpa_{sh}_s{s}_aug100w15"
        add(run, "cdpa_aug5", "CDPA-MMD + aug S=100 (5-seed ext.)", sh, s,
            a6 / run / "predictions_attack.npy", exp_dir=a6, role="supp5")

# ---- supplementary / mechanism / sweep runs ----
# DANN+aug and CDAN+aug (d50 only), archived server a7
a7 = HERE / "results/server_a7"
for m, label in (("dann", "DANN + shift aug"), ("cdan", "CDAN + shift aug")):
    for s in (42, 43, 44):
        run = f"{m}_desync50_s{s}_aug100w15"
        add(run, f"{m}_aug", label, "desync50", s,
            a7 / run / "predictions_attack.npy", exp_dir=a7, role="supp", note="no archived eval JSON; recomputed")

# calibration-aware CDAN-SCA: B-E5
b5c = EXP / "02_member_b_method/b_e5_calibration_aware"
for sh in ("desync50", "desync100"):
    for s in (42, 43, 44):
        run = f"cdan_sca_calib_{sh}_s{s}"
        add(run, "cdan_sca_calib", "CDAN-SCA calib", sh, s,
            b5c / f"results/{run}/predictions_attack.npy",
            reported=b5c / f"results/eval/{sh}/{run}.json", exp_dir=b5c, role="supp")

# adaptive S_est = 200: 05 a_sensitivity_auto_s
asens = EXP / "05_adaptive_augmentation/a_sensitivity_auto_s"
for sh in ("desync50", "desync100"):
    for s in (42, 43, 44):
        run = f"cdpa_{sh}_s{s}_augS200"
        add(run, "cdpa_aug200", "CDPA-MMD + aug S=200", sh, s,
            asens / f"results/{run}/predictions_attack.npy",
            reported=asens / f"results/eval/{sh}/{run}.json", exp_dir=asens, role="supp")

# S sweep (3 seeds x {50,100,150,250}): 05 c_s_sweep_3seed
cs = EXP / "05_adaptive_augmentation/c_s_sweep_3seed"
for sh in ("desync50", "desync100"):
    for s in (42, 43, 44):
        for S in (50, 100, 150, 250):
            run = f"cdpa_{sh}_s{s}_aug{S}w15"
            sub = "runs_s100" if S == 100 else ("runs_s42" if s == 42 else "runs")
            p = cs / f"results/{sub}/{run}/predictions_attack.npy"
            if p.exists():
                add(run, f"cdpa_aug{S}_sweep", f"CDPA-MMD + aug S={S}", sh, s, p,
                    reported=cs / f"results/eval/{sh}/{run}.json", exp_dir=cs, role="sweep")

# target-budget C-E4: 3 methods x {50,500,5000} x 2 shifts x 3 seeds
ce = EXP / "03_member_c_robustness/c_e4_target_sample_budget"
for m, label in (("cdpa", "CDPA-MMD"), ("dann", "DANN"), ("cdan_sca", "CDAN-SCA full")):
    for sh in ("desync50", "desync100"):
        for b in (50, 500, 5000):
            for s in (42, 43, 44):
                run = f"{m}_{sh}_b{b}_s{s}"
                add(run, f"{m}_b{b}", label, sh, s,
                    ce / f"results/{run}/predictions_attack.npy", n_adapt=b,
                    reported=ce / f"results/eval/{sh}/{run}.json", exp_dir=ce, role="budget")

meta = dict(root=str(ROOT), here=str(HERE), n_runs=len(RUNS),
            note="P-CMMD has no retained predictions; its numbers are historical only (04_server_overnight/results_aug/table_aug_vs_baselines.csv).")
out = HERE / "results/registry.json"
out.write_text(json.dumps(dict(meta=meta, runs=RUNS), indent=1), encoding="utf-8")
print("registry", len(RUNS), "->", out)
for r in RUNS[:3]:
    print(r["run"], r["method"], r["shift"], r["seed"])
missing = [r["run"] for r in RUNS if not Path(r["pred"]).exists()]
print("missing predictions:", missing)
