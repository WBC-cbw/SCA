#!/usr/bin/env python3
"""Generate reports/lambda0_anomaly_report.md from lambda0_step1.csv."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "reports"
OUT.mkdir(parents=True, exist_ok=True)
METHODS = ["source_only", "mean1", "lambda0", "cdpa_mmd"]


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def mean(rows, key):
    vals = [float(r[key]) for r in rows if r[key] not in ("", None)]
    return float(np.mean(vals)) if vals else float("nan")


def sd(rows, key):
    vals = [float(r[key]) for r in rows if r[key] not in ("", None)]
    return float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0


def main():
    rows = read_csv(HERE / "results/lambda0/lambda0_step1.csv")
    lines = []
    lines.append("# A-E5 lambda=0 control: same-budget training without MMD vs CDPA-MMD vs one-trace mean\n")
    lines.append("This report uses the six new lambda=0 runs plus existing A-E4/A-E5 results. No A-E4 retraining, no lambda_MMD sweep, no augmentation-family expansion. All numbers are attack 5000, step-1 key rank, censored at 5000.\n")
    lines.append("## 1. Question and pre-registered comparison\n")
    lines.append("The question: is the worse key rank of CDPA-MMD on d06/d07 caused by MMD itself, or by the extra 75 epochs of training? lambda=0 and CDPA-MMD use the same source checkpoint, the same 25000 target_adapt traces, RMSprop lr=1e-5, batch 200, 75 epochs and raw int8 input. The only difference is lambda_MMD=0 vs 0.1. lambda=0 is neither Source Only nor mean1.\n")
    lines.append("Pre-registered rule: if lambda=0 is clearly worse than MMD, MMD is at least beneficial relative to same-budget training and the d06/d07 degradation cannot be attributed to MMD itself. If lambda=0 is comparable to or better than MMD, MMD negative transfer holds. mean1 is a simple baseline only and does not participate in this binary decision.\n")
    lines.append("## 2. Per-seed stable NTGE (step 1, censored at 5000)\n")
    lines.append("| target | seed | Source Only | mean1 (20-draw mean) | lambda=0 | CDPA-MMD | lambda0-MMD |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for target in ("device06", "device07"):
        for seed in (42, 43, 44):
            r = {m: next(x for x in rows if x["target"] == target and x["method"] == m and int(x["seed"]) == seed) for m in METHODS}
            lines.append(f"| {target} | {seed} | {r['source_only']['n_attack_stable']} | {float(r['mean1']['n_attack_stable']):.1f} | {r['lambda0']['n_attack_stable']} | {r['cdpa_mmd']['n_attack_stable']} | {float(r['lambda0']['n_attack_stable'])-float(r['cdpa_mmd']['n_attack_stable']):+.1f} |")
    lines.append("\nSource Only does not reach stable GE=0 within 5000 traces on either device (6/6), so it is recorded as 5000. Each mean1 entry is the mean of 20 random one-trace draws for that source model, not one draw.\n")
    lines.append("## 3. Three-seed summary\n")
    lines.append("| target | method | stable NTGE mean +- sd | N_total@stable mean | accuracy mean | ECE(15-bin) mean | top-1 share mean |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for target in ("device06", "device07"):
        for method in METHODS:
            rs = [r for r in rows if r["target"] == target and r["method"] == method]
            lines.append(f"| {target} | {method} | {mean(rs,'n_attack_stable'):.2f} +- {sd(rs,'n_attack_stable'):.2f} | {mean(rs,'n_total_stable'):.1f} | {mean(rs,'accuracy'):.4f} | {mean(rs,'ece_15bin'):.4f} | {mean(rs,'top1_share'):.4f} |")
    lines.append("\nN_total@stable = stable NTGE + accessed target_adapt traces (Source 0, mean1 1, lambda=0 and MMD 25000). This is a conservative upper bound; GPU training time is not converted into traces.\n")
    lines.append("## 4. Results\n")
    lines.append("### 4.1 lambda=0 collapses; MMD clearly mitigates it\n")
    lines.append("lambda=0 reaches target top-1 class shares of 0.72-1.00 (d06 mean 0.865, d07 0.948), prediction entropies 0.0001-0.334 nats, accuracies 0.19-0.31 and ECE 0.56-0.79; its stable NTGE is 31/113/324 on d06 and 182/302/2276 on d07. MMD has top-1 share 0.33-0.39, ECE 0.04-0.09 and stable NTGE 9/9/9 on d06 and 25/25/22 on d07. All 6/6 lambda=0 seeds are worse than MMD, by 22-2251 traces.\n")
    lines.append("Therefore the d06/d07 MMD degradation cannot be explained as MMD itself causing negative transfer. With the same budget, initialization and data, removing MMD pushes the model into a much more severe single-class collapse; MMD at least suppresses collapse on these two devices.\n")
    lines.append("### 4.2 MMD still does not beat one-trace mean debiasing\n")
    lines.append("The three-seed mean1 NTGE is 6.33 on d06 and 22.12 on d07; MMD is 9.00 and 24.00. Per seed: all three d06 seeds have mean1 lower (5.2<9, 6.45<9, 7.35<9); d07 s42 is 23<25, s43 is 21.25<25, s44 is 22.1>22 (MMD lower by 0.1, essentially a tie). Thus 5/6 seeds favour mean1 and one is a tie; MMD does not exceed the simple mean baseline.\n")
    lines.append("This is not 'MMD is useless'; it is 'MMD fixes the more severe collapse but not the remaining offset'. A global MMD term with lambda=0.1 is not a substitute for one target trace's global mean debiasing.\n")
    lines.append("### 4.3 Relation to C2\n")
    lines.append("C2 (device02/04 to device01) found MMD 13.67 vs mean1 33.80 on d02, MMD better; on d04 MMD 14.33 vs mean1 14.47, essentially a tie. d06/d07 go the other way: mean1 is better. Across the three reverse-transfer pairs, the gain/loss of MMD relative to mean1 depends on the source device. Neither 'MMD universally beats the mean' nor 'MMD universally causes negative transfer' is supported.\n")
    lines.append("## 5. Five-seed decision\n")
    lines.append("No five-seed extension in this round. Reasons: (i) lambda=0 vs MMD is already 6/6 in one direction, with a minimum gap of 22 traces; more seeds cannot change the qualitative result. (ii) mean1 vs MMD is 5/6 lower plus one 0.1-trace tie; the direction is stable, and more seeds would only narrow the interval, not turn MMD into the winner. (iii) A full five-seed matrix would add 14 training runs and 160 mean1 inferences, with no change to the paper's claim. If a reviewer requests significance, add five seeds with a pre-registered two-sided paired test for mean1 vs MMD.\n")
    lines.append("## 6. What can and cannot be claimed\n")
    lines.append("Can claim: on XMEGA device06/07, same-budget lambda=0 training suffers severe single-class collapse; CDPA-MMD clearly mitigates collapse (6/6 seeds) but still does not beat one-trace mean debiasing (5/6 lower, one tie). Together with C2's d02/d04 reversal, the win/loss of MMD relative to mean1 depends on the source device.\n")
    lines.append("Cannot claim: MMD causes negative transfer on all devices; MMD is universally better than mean1; lambda=0 equals Source Only; the benefit of MMD has a proven mechanism; these results generalise to eight devices or ASCAD. The evidence is four XMEGA targets, three seeds, with no feature-norm or layer-wise MMD mechanism data.\n")
    lines.append("## 7. Anomalies and limits\n")
    lines.append("- d07 s42 lambda=0 has stable 2276, far worse than s43/s44 (182/302); all three are far worse than MMD (25), so the direction is unchanged.\n")
    lines.append("- lambda=0 first-vs-stable gaps are large (d06 s42 58 to 324; d07 s42 382 to 2276); reporting only first NTGE would severely understate the post-collapse rebound.\n")
    lines.append("- This is a descriptive three-seed analysis with no significance test; N_total counts target_adapt but not GPU training cost.\n")
    lines.append("## 8. Artifacts\n")
    lines.append("- results/lambda0/lambda0_step1.csv (24 rows: 4 methods x 2 devices x 3 seeds)\n- results/lambda0/lambda0_vs_mmd.csv (6 paired rows)\n- results/lambda0/eval/*_step1.json (six lambda=0 runs)\n- results/lambda0/lambda0_curves.json (lambda=0 step-1 GE curves)\n- figures/lambda0_vs_mmd.{png,pdf}\n- scripts: 30_eval_lambda0.py, 31_plot_lambda0.py, 32_report_lambda0.py\n")
    text = "\n".join(lines)
    (OUT / "lambda0_anomaly_report.md").write_text(text, encoding="utf-8")
    print("wrote", OUT / "lambda0_anomaly_report.md", len(text))


if __name__ == "__main__":
    main()
