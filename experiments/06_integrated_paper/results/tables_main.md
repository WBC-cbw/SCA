# Table 1. Main results (unified re-evaluation, 10k attack traces, censor at 10k)

| shift | method | seeds | NTGE first (mean±sd) | NTGE stable (mean±sd) | stable GE=0 | GE@10k | SR@10k | N_adapt | N_total@GE=1 | source | re-evaluated |
|---|---|---|---|---|---|---|---|---|---|---|---|
| desync50 | Source Only | 3 | 10000±0 | 10000±0 | 0/3 | 22.7±11.4 | 0.00 | 0 | 10000 | B-E2 (02_member_b_method/b_e2_architecture_shift) | yes (146-run uniform re-eval) |
| desync50 | DANN | 3 | 9167±1443 | 9167±1443 | 1/3 | 4.0±5.3 | 0.33 | 45000 | 54167 | A-E2 (01_member_a_baselines/a_e2_uda_baselines) | yes (146-run uniform re-eval) |
| desync50 | CDAN | 3 | 10000±0 | 10000±0 | 0/3 | 9.3±6.4 | 0.00 | 45000 | 55000 | A-E2 | yes (146-run uniform re-eval) |
| desync50 | CDPA-MMD | 3 | 5700±624 | 6333±1443 | 3/3 | 0.0±0.0 | 1.00 | 45000 | 50700 | A-E3 (01_member_a_baselines/a_e3_cdpa_or_adabn) | yes (146-run uniform re-eval) |
| desync50 | CDAN-SCA full | 3 | 6000±4716 | 7333±4619 | 1/3 | 7.7±10.8 | 0.33 | 45000 | 51000 | B-E3 (02_member_b_method/b_e3_cdan_sca) | yes (146-run uniform re-eval) |
| desync50 | CDPA-MMD + shift aug | 3 | 633±924 | 1933±666 | 3/3 | 0.0±0.0 | 1.00 | 45000 | 45633 | 04_server_overnight/results_aug (predictions fetched to 06/results/server_a5) | yes (146-run uniform re-eval) |
| desync50 | Curriculum 0->250 | 5 | 340±279 | 800±894 | 5/5 | 0.0±0.0 | 1.00 | 45000 | 45340 | 05_adaptive_augmentation/b_curriculum_5seed | yes (146-run uniform re-eval) |
| desync100 | Source Only | 3 | 3700±5462 | 10000±0 | 0/3 | 23.0±10.6 | 0.00 | 0 | 3700 | B-E2 (02_member_b_method/b_e2_architecture_shift) | yes (146-run uniform re-eval) |
| desync100 | DANN | 3 | 8300±2944 | 10000±0 | 0/3 | 11.0±6.1 | 0.00 | 45000 | 53300 | A-E2 (01_member_a_baselines/a_e2_uda_baselines) | yes (146-run uniform re-eval) |
| desync100 | CDAN | 3 | 6567±5105 | 9667±577 | 1/3 | 13.7±13.1 | 0.33 | 45000 | 51567 | A-E2 | yes (146-run uniform re-eval) |
| desync100 | CDPA-MMD | 3 | 3700±5462 | 9233±1328 | 1/3 | 4.0±4.6 | 0.33 | 45000 | 48700 | A-E3 (01_member_a_baselines/a_e3_cdpa_or_adabn) | yes (146-run uniform re-eval) |
| desync100 | CDAN-SCA full | 3 | 6000±4583 | 10000±0 | 0/3 | 8.7±5.5 | 0.00 | 45000 | 51000 | B-E3 (02_member_b_method/b_e3_cdan_sca) | yes (146-run uniform re-eval) |
| desync100 | CDPA-MMD + shift aug | 3 | 1167±1159 | 1333±1069 | 3/3 | 0.0±0.0 | 1.00 | 45000 | 46167 | 04_server_overnight/results_aug (predictions fetched to 06/results/server_a5) | yes (146-run uniform re-eval) |
| desync100 | Curriculum 0->250 | 5 | 320±179 | 560±699 | 5/5 | 0.0±0.0 | 1.00 | 45000 | 45320 | 05_adaptive_augmentation/b_curriculum_5seed | yes (146-run uniform re-eval) |
| desync50 | P-CMMD (historical, no preds) | 3 | 6233±3281 | 6633±— | 2/3 | 0.3 | — | 45000 | 51233.33 | 04_server_overnight/results_aug/table_aug_vs_baselines.csv (historical) | no (predictions not retained) |
| desync100 | P-CMMD (historical, no preds) | 3 | 6733±5658 | 10000±— | 0/3 | 10.0 | — | 45000 | 51733.33 | 04_server_overnight/results_aug/table_aug_vs_baselines.csv (historical) | no (predictions not retained) |
