# A-E5 lambda=0 control: same-budget training without MMD vs CDPA-MMD vs one-trace mean

This report uses the six new lambda=0 runs plus existing A-E4/A-E5 results. No A-E4 retraining, no lambda_MMD sweep, no augmentation-family expansion. All numbers are attack 5000, step-1 key rank, censored at 5000.

## 1. Question and pre-registered comparison

The question: is the worse key rank of CDPA-MMD on d06/d07 caused by MMD itself, or by the extra 75 epochs of training? lambda=0 and CDPA-MMD use the same source checkpoint, the same 25000 target_adapt traces, RMSprop lr=1e-5, batch 200, 75 epochs and raw int8 input. The only difference is lambda_MMD=0 vs 0.1. lambda=0 is neither Source Only nor mean1.

Pre-registered rule: if lambda=0 is clearly worse than MMD, MMD is at least beneficial relative to same-budget training and the d06/d07 degradation cannot be attributed to MMD itself. If lambda=0 is comparable to or better than MMD, MMD negative transfer holds. mean1 is a simple baseline only and does not participate in this binary decision.

## 2. Per-seed stable NTGE (step 1, censored at 5000)

| target | seed | Source Only | mean1 (20-draw mean) | lambda=0 | CDPA-MMD | lambda0-MMD |
|---|---:|---:|---:|---:|---:|---:|
| device06 | 42 | 5000 | 5.2 | 324 | 9 | +315.0 |
| device06 | 43 | 5000 | 6.5 | 31 | 9 | +22.0 |
| device06 | 44 | 5000 | 7.3 | 113 | 9 | +104.0 |
| device07 | 42 | 5000 | 23.0 | 2276 | 25 | +2251.0 |
| device07 | 43 | 5000 | 21.2 | 182 | 25 | +157.0 |
| device07 | 44 | 5000 | 22.1 | 302 | 22 | +280.0 |

Source Only does not reach stable GE=0 within 5000 traces on either device (6/6), so it is recorded as 5000. Each mean1 entry is the mean of 20 random one-trace draws for that source model, not one draw.

## 3. Three-seed summary

| target | method | stable NTGE mean +- sd | N_total@stable mean | accuracy mean | ECE(15-bin) mean | top-1 share mean |
|---|---:|---:|---:|---:|---:|---:|
| device06 | source_only | 5000.00 +- 0.00 | 5000.0 | 0.0525 | 0.7689 | 0.9552 |
| device06 | mean1 | 6.33 +- 1.08 | 7.3 | 0.4665 | 0.0405 | 0.3383 |
| device06 | lambda0 | 156.00 +- 151.16 | 25156.0 | 0.2655 | 0.6643 | 0.8652 |
| device06 | cdpa_mmd | 9.00 +- 0.00 | 25009.0 | 0.4680 | 0.0734 | 0.3508 |
| device07 | source_only | 5000.00 +- 0.00 | 5000.0 | 0.0555 | 0.7893 | 0.9991 |
| device07 | mean1 | 22.12 +- 0.88 | 23.1 | 0.4433 | 0.0538 | 0.3438 |
| device07 | lambda0 | 920.00 +- 1175.86 | 25920.0 | 0.2055 | 0.7734 | 0.9477 |
| device07 | cdpa_mmd | 24.00 +- 1.73 | 25024.0 | 0.4911 | 0.0476 | 0.3513 |

N_total@stable = stable NTGE + accessed target_adapt traces (Source 0, mean1 1, lambda=0 and MMD 25000). This is a conservative upper bound; GPU training time is not converted into traces.

## 4. Results

### 4.1 lambda=0 collapses; MMD clearly mitigates it

lambda=0 reaches target top-1 class shares of 0.72-1.00 (d06 mean 0.865, d07 0.948), prediction entropies 0.0001-0.334 nats, accuracies 0.19-0.31 and ECE 0.56-0.79; its stable NTGE is 31/113/324 on d06 and 182/302/2276 on d07. MMD has top-1 share 0.33-0.39, ECE 0.04-0.09 and stable NTGE 9/9/9 on d06 and 25/25/22 on d07. All 6/6 lambda=0 seeds are worse than MMD, by 22-2251 traces.

Therefore the d06/d07 MMD degradation cannot be explained as MMD itself causing negative transfer. With the same budget, initialization and data, removing MMD pushes the model into a much more severe single-class collapse; MMD at least suppresses collapse on these two devices.

### 4.2 MMD still does not beat one-trace mean debiasing

The three-seed mean1 NTGE is 6.33 on d06 and 22.12 on d07; MMD is 9.00 and 24.00. Per seed: all three d06 seeds have mean1 lower (5.2<9, 6.45<9, 7.35<9); d07 s42 is 23<25, s43 is 21.25<25, s44 is 22.1>22 (MMD lower by 0.1, essentially a tie). Thus 5/6 seeds favour mean1 and one is a tie; MMD does not exceed the simple mean baseline.

This is not 'MMD is useless'; it is 'MMD fixes the more severe collapse but not the remaining offset'. A global MMD term with lambda=0.1 is not a substitute for one target trace's global mean debiasing.

### 4.3 Relation to C2

C2 (device02/04 to device01) was extended to 5 seeds (seeds 45/46 added). On d02, MMD 9.80 vs mean1 28.00 (delta -18.20; 4 wins/1 loss); on d04, MMD 16.20 vs mean1 12.71 (delta +3.49; 3 wins/2 losses). The 3-seed d04 tie (14.33 vs 14.47) did not persist, and the per-seed direction is not stable. Across the two C2 reverse-transfer pairs, the gain/loss of MMD relative to mean1 depends on the source device; neither 'MMD universally beats the mean' nor 'MMD universally causes negative transfer' is supported.

## 5. Five-seed decision

No five-seed extension for d06/d07 in this round. Whether to add seeds is a scope decision; before running new seeds one cannot assert that the conclusion would not change. lambda=0 vs MMD is 6/6 in one direction with a minimum gap of 22 traces. C2 seeds 45/46 are now complete and change the C2 picture: d02 MMD is still lower (4/5 seeds), while d04 MMD is now higher on average (3/5 seeds lower); C2 is not used to re-interpret this lambda=0 anomaly. A full d06/d07 five-seed matrix would add 14 training runs and 160 mean1 draws, with no pre-registered evidence that it would change the qualitative result; if a reviewer requests significance, use a pre-registered two-sided paired test for mean1 vs MMD.

## 6. What can and cannot be claimed

Can claim: on XMEGA device06/07, same-budget lambda=0 training suffers severe single-class collapse; CDPA-MMD clearly mitigates collapse (6/6 seeds) but still does not beat one-trace mean debiasing (5/6 lower, one tie). Together with C2's device-dependent d02/d04 results (5 seeds: 4/5 vs 3/5 seeds MMD lower), the win/loss of MMD relative to mean1 depends on the source device.

Cannot claim: MMD causes negative transfer on all devices; MMD is universally better than mean1; lambda=0 equals Source Only; the benefit of MMD has a proven mechanism; these results generalise to eight devices or ASCAD. The evidence is four XMEGA targets, three seeds, with no feature-norm or layer-wise MMD mechanism data.

## 7. Anomalies and limits

- d07 s42 lambda=0 has stable 2276, far worse than s43/s44 (182/302); all three are far worse than MMD (25), so the direction is unchanged.

- lambda=0 first-vs-stable gaps are large (d06 s42 58 to 324; d07 s42 382 to 2276); reporting only first NTGE would severely understate the post-collapse rebound.

- This is a descriptive three-seed analysis with no significance test; N_total counts target_adapt but not GPU training cost.

## 8. Artifacts

- results/lambda0/lambda0_step1.csv (24 rows: 4 methods x 2 devices x 3 seeds)
- results/lambda0/lambda0_vs_mmd.csv (6 paired rows)
- results/lambda0/eval/*_step1.json (six lambda=0 runs)
- results/lambda0/lambda0_curves.json (lambda=0 step-1 GE curves)
- figures/lambda0_vs_mmd.{png,pdf}
- scripts: 30_eval_lambda0.py, 31_plot_lambda0.py, 32_report_lambda0.py
