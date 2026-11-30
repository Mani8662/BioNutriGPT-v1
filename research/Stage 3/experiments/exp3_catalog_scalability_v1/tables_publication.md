# Publication Tables — Experiment 3 (`exp3_catalog_scalability_v1`)

## Table 1. Verified Multi-Source Food Catalog Hierarchy (`C0`, Exploratory `C_indian`, Nested `C1..C3`, and `C_max`)

| Catalog ID | Total Rows | Solver-Ready (`30/30` Active) | Sources (`C0-INDB / C0-USDA / New-INDB / New-USDA`) | Categories (`Cer / Dai / Dal / Fru / NV / Veg`) | Prep (`Cooked-INDB / Dairy / Egg / NV / Fru / Veg / Leg / Cer / Prox`) | Est. Basis (`Estimated-NoRet / Direct`) |
|---|---:|---:|---|---|---|---|
| `C0` | 49 | 43 | 20 / 29 / 0 / 0 | 7 / 5 / 7 / 9 / 6 / 9 | 2 states | 20 / 29 |
| `C_indian` | 74 | 68 | 20 / 29 / 25 / 0 | 17 / 5 / 13 / 9 / 6 / 18 | 2 states | 45 / 29 |
| `C1_rep1` | 100 | 94 | 20 / 29 / 3 / 48 | 9 / 12 / 10 / 14 / 25 / 24 | 8 states | 23 / 77 |
| `C1_rep2` | 100 | 94 | 20 / 29 / 0 / 51 | 9 / 12 / 10 / 14 / 25 / 24 | 8 states | 20 / 80 |
| `C2_rep1` | 250 | 244 | 20 / 29 / 8 / 193 | 16 / 34 / 18 / 29 / 79 / 68 | 9 states | 28 / 222 |
| `C2_rep2` | 250 | 244 | 20 / 29 / 6 / 195 | 15 / 34 / 18 / 29 / 79 / 69 | 8 states | 26 / 224 |
| `C3` | 500 | 494 | 20 / 29 / 20 / 431 | 27 / 70 / 31 / 54 / 170 / 142 | 9 states | 40 / 460 |
| `C_max` | 670 | 664 | 20 / 29 / 25 / 596 | 34 / 95 / 40 / 70 / 232 / 193 | 9 states | 45 / 625 |

## Table 2. Block 1 Confirmatory Scaling & Robustness (`N_eval = 100` Unused Profiles, `300` Pairs, Budget = `5.0 s`)

| Catalog | Arm | Nominal Valid | Budget Timeouts (`status=1`) | Median / P95 Wall (ms) | Mean Verified Time (ms) | Vars (Binary / Int / Cont) | Cond. $\rho^{\min}_{\text{U2}}$ Mean | `U1 +/-10%` Surv | `U2 +/-10%` Surv | `U3 +/-10%` Surv |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `C0` (43) | `arm_a_nominal_current` | 297/300 (99.00%) | 279 (93.00%) | 5026.1 / 5037.0 | 4928.1 | 166 (43/43/80) | 1.73% | 51.88% | 46.06% | 52.09% |
| `C0` (43) | `arm_b_nominal_target_aware` | 297/300 (99.00%) | 217 (72.33%) | 5033.8 / 5047.6 | 4556.4 | 224 (43/43/138) | 1.18% | 44.08% | 39.89% | 44.18% |
| `C0` (43) | `arm_c_exp2_margin_robust` | 297/300 (99.00%) | 268 (89.33%) | 5082.6 / 5109.4 | 4886.3 | 356 (43/43/270) | 4.69% | 89.36% | 89.62% | 94.00% |
| `C2_rep1` (244) | `arm_a_nominal_current` | 298/300 (99.33%) | 300 (100.00%) | 5044.1 / 5079.6 | 5115.9 | 568 (244/244/80) | 1.41% | 44.76% | 41.16% | 45.24% |
| `C2_rep1` (244) | `arm_b_nominal_target_aware` | 260/300 (86.67%) | 300 (100.00%) | 5056.9 / 5100.6 | 5136.8 | 626 (244/244/138) | 1.64% | 43.18% | 40.07% | 43.35% |
| `C2_rep1` (244) | `arm_c_exp2_margin_robust` | 291/300 (97.00%) | 300 (100.00%) | 5132.4 / 5261.4 | 5244.5 | 758 (244/244/270) | 4.48% | 84.45% | 83.48% | 88.59% |
| `C_max` (664) | `arm_a_nominal_current` | 238/300 (79.33%) | 300 (100.00%) | 5198.0 / 5324.4 | 5602.1 | 1408 (664/664/80) | 1.26% | 33.62% | 30.92% | 33.87% |
| `C_max` (664) | `arm_b_nominal_target_aware` | 109/300 (36.33%) | 300 (100.00%) | 5257.1 / 5409.4 | 5655.3 | 1466 (664/664/138) | 1.42% | 17.82% | 15.94% | 17.73% |
| `C_max` (664) | `arm_c_exp2_margin_robust` | 114/300 (38.00%) | 300 (100.00%) | 5716.0 / 6736.0 | 6224.4 | 1598 (664/664/270) | 2.79% | 25.25% | 24.37% | 26.26% |

## Table 3. Primary & Holm-Adjusted Confirmatory Paired Hypothesis Tests (Participant-Cluster Averaged)

| Family / Contrast | N Participants | Group A -> Group B | Diff (`B - A`) | 95% Cluster Bootstrap CI | Perm `p` | Holm `p` | Wilcoxon `p` / Sign `p` (Supp.) |
|---|---:|---:|---:|---|---:|---:|---|
| **Primary:** `Arm C @ C_max minus Arm C @ C0 (5.0s, N_eval=100)` | 100 | 89.62% -> 24.37% | -0.6525 | [-0.7045, -0.6002] | 9.9990e-05 | — | `4.0143e-18` / `1.5935e-28` |
| `S1_1_ArmC_vs_ArmA_Cmax_U2pm10` | 100 | 30.92% -> 24.37% | -0.0654 | [-0.1133, -0.0171] | 0.0103 | **0.0103** | `0.0027` / `1.2579e-05` |
| `S1_2_ArmC_vs_ArmA_Cmax_NomValid` | 100 | 79.33% -> 38.00% | -0.4133 | [-0.4733, -0.3500] | 9.9990e-05 | **5.9994e-04** | `9.9511e-14` / `2.0395e-20` |
| `S1_3_ArmC_Cmax_vs_C0_NomValid` | 100 | 99.00% -> 38.00% | -0.6100 | [-0.6733, -0.5467] | 9.9990e-05 | **5.9994e-04** | `5.6963e-17` / `7.4317e-26` |
| `S1_4_ArmA_Cmax_vs_C0_U2pm10` | 100 | 46.06% -> 30.92% | -0.1515 | [-0.1844, -0.1187] | 9.9990e-05 | **5.9994e-04** | `2.1256e-12` / `4.3940e-10` |
| `S1_5_ArmA_Cmax_vs_C0_NomValid` | 100 | 99.00% -> 79.33% | -0.1967 | [-0.2367, -0.1567] | 9.9990e-05 | **5.9994e-04** | `1.9656e-11` / `6.1062e-15` |
| `S1_6_ArmB_Cmax_vs_C0_U2pm10` | 100 | 39.89% -> 15.94% | -0.2395 | [-0.2793, -0.1987] | 9.9990e-05 | **5.9994e-04** | `4.1127e-15` / `1.9114e-15` |
| `S2_1_DairyExclZeroOK_ArmC_Cmax_vs_C0` | 20 | 66.67% -> 63.33% | -0.0333 | [-0.0833, +0.0000] | 0.5141 | **1.0000** | `0.5000` / `0.5000` |
| `S2_2_FishExcl_ArmC_Cmax_vs_C0` | 20 | 95.00% -> 90.00% | -0.0500 | [-0.1750, +0.0750] | 0.6909 | **1.0000** | `0.6875` / `0.6875` |

## Table 4. Block 3 Restriction Rescue (`N_sub = 20`) & Block 4 Exploratory `C_indian` (`N_sub = 20`)

| Condition ID | Cohort Pairs | Valid / N (%) | Struct. Skips | Solver Infeas (`status=2`) | Timeouts | `U2 +/-10%` Surv | Median Wall (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B3_dairy_excl_strict_C0_arm_a_nominal_current_5s` | 60 | 20/60 (33.33%) | 40 | 0 | 19 | 15.21% | 0.0 |
| `B3_dairy_excl_strict_C0_arm_c_exp2_margin_robust_5s` | 60 | 20/60 (33.33%) | 40 | 0 | 17 | 29.35% | 0.0 |
| `B3_dairy_excl_strict_C_max_arm_a_nominal_current_5s` | 60 | 18/60 (30.00%) | 40 | 0 | 20 | 11.16% | 0.0 |
| `B3_dairy_excl_strict_C_max_arm_c_exp2_margin_robust_5s` | 60 | 20/60 (33.33%) | 40 | 0 | 20 | 25.63% | 0.0 |
| `B3_dairy_excl_zero_dairy_ok_C0_arm_a_nominal_current_5s` | 60 | 40/60 (66.67%) | 0 | 20 | 35 | 30.62% | 5008.5 |
| `B3_dairy_excl_zero_dairy_ok_C0_arm_c_exp2_margin_robust_5s` | 60 | 40/60 (66.67%) | 0 | 20 | 32 | 58.60% | 5023.4 |
| `B3_dairy_excl_zero_dairy_ok_C_max_arm_a_nominal_current_5s` | 60 | 37/60 (61.67%) | 0 | 20 | 40 | 24.74% | 5081.6 |
| `B3_dairy_excl_zero_dairy_ok_C_max_arm_c_exp2_margin_robust_5s` | 60 | 38/60 (63.33%) | 0 | 20 | 40 | 52.74% | 5274.4 |
| `B3_legume_excl_strict_C0_arm_a_nominal_current_5s` | 60 | 20/60 (33.33%) | 40 | 0 | 19 | 14.59% | 0.0 |
| `B3_legume_excl_strict_C0_arm_c_exp2_margin_robust_5s` | 60 | 20/60 (33.33%) | 40 | 0 | 20 | 29.16% | 0.0 |
| `B3_legume_excl_strict_C_max_arm_a_nominal_current_5s` | 60 | 20/60 (33.33%) | 40 | 0 | 20 | 13.38% | 0.0 |
| `B3_legume_excl_strict_C_max_arm_c_exp2_margin_robust_5s` | 60 | 20/60 (33.33%) | 40 | 0 | 20 | 27.48% | 0.0 |
| `B3_fish_excl_strict_C0_arm_a_nominal_current_5s` | 40 | 38/40 (95.00%) | 0 | 2 | 31 | 39.75% | 5009.9 |
| `B3_fish_excl_strict_C0_arm_c_exp2_margin_robust_5s` | 40 | 38/40 (95.00%) | 0 | 2 | 32 | 81.96% | 5028.6 |
| `B3_fish_excl_strict_C_max_arm_a_nominal_current_5s` | 40 | 38/40 (95.00%) | 0 | 0 | 40 | 38.38% | 5102.6 |
| `B3_fish_excl_strict_C_max_arm_c_exp2_margin_robust_5s` | 40 | 36/40 (90.00%) | 0 | 0 | 40 | 68.66% | 5335.6 |
| `B4_C0_arm_a_nominal_current_5s` | 60 | 59/60 (98.33%) | 0 | 1 | 56 | 44.12% | 5025.2 |
| `B4_C0_arm_c_exp2_margin_robust_5s` | 60 | 59/60 (98.33%) | 0 | 1 | 55 | 85.34% | 5082.6 |
| `B4_C_indian_arm_a_nominal_current_5s` | 60 | 59/60 (98.33%) | 0 | 1 | 56 | 42.85% | 5014.0 |
| `B4_C_indian_arm_c_exp2_margin_robust_5s` | 60 | 59/60 (98.33%) | 0 | 1 | 53 | 84.77% | 5041.4 |

## Table 5. Exploratory Budget & Composition Scalability (`Block 2a / 2b` on `N_sub = 20`, `60` Pairs — No Equivalence Claims)

| Condition ID | Source Mode | Ready Foods | Nominal Valid (%) | Timeouts (`status=1`) | No-Incumbent Timeouts | Median Wall / Mean Verif. (ms) | Mean Heap / Max RSS (MB) | `U2 +/-10%` Surv |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `B2a_C0_arm_a_nominal_current_2s` | `unique_milp` | 43 | 59/60 (98.33%) | 59 | 0 | 2024.0 / 2025.8 | 0.23 / 972.1 | 49.20% |
| `B2a_C0_arm_b_nominal_target_aware_2s` | `unique_milp` | 43 | 56/60 (93.33%) | 59 | 3 | 2033.5 / 2044.1 | 0.33 / 972.1 | 41.31% |
| `B2a_C0_arm_c_exp2_margin_robust_2s` | `unique_milp` | 43 | 59/60 (98.33%) | 59 | 0 | 2076.9 / 2124.0 | 0.74 / 972.1 | 84.97% |
| `B2a_C1_rep1_arm_a_nominal_current_2s` | `unique_milp` | 94 | 56/60 (93.33%) | 60 | 4 | 2039.3 / 2094.9 | 0.41 / 972.1 | 40.83% |
| `B2a_C1_rep1_arm_b_nominal_target_aware_2s` | `unique_milp` | 94 | 54/60 (90.00%) | 60 | 6 | 2053.5 / 2122.0 | 0.59 / 972.1 | 36.87% |
| `B2a_C1_rep1_arm_c_exp2_margin_robust_2s` | `unique_milp` | 94 | 58/60 (96.67%) | 60 | 2 | 2124.8 / 2221.3 | 1.37 / 972.1 | 77.59% |
| `B2a_C2_rep1_arm_a_nominal_current_2s` | `unique_milp` | 244 | 45/60 (75.00%) | 60 | 15 | 2088.9 / 2217.9 | 0.92 / 972.1 | 28.26% |
| `B2a_C2_rep1_arm_b_nominal_target_aware_2s` | `unique_milp` | 244 | 18/60 (30.00%) | 60 | 42 | 2100.6 / 2244.2 | 1.34 / 972.1 | 16.88% |
| `B2a_C2_rep1_arm_c_exp2_margin_robust_2s` | `unique_milp` | 244 | 28/60 (46.67%) | 60 | 32 | 2295.5 / 2463.5 | 3.25 / 972.1 | 31.67% |
| `B2a_C3_arm_a_nominal_current_2s` | `unique_milp` | 494 | 33/60 (55.00%) | 60 | 27 | 2137.5 / 2451.5 | 1.76 / 972.1 | 20.90% |
| `B2a_C3_arm_b_nominal_target_aware_2s` | `unique_milp` | 494 | 0/60 (0.00%) | 60 | 60 | 2206.3 / 2506.9 | 2.60 / 972.1 | 0.00% |
| `B2a_C3_arm_c_exp2_margin_robust_2s` | `unique_milp` | 494 | 7/60 (11.67%) | 60 | 53 | 2566.6 / 2926.1 | 6.38 / 972.1 | 4.59% |
| `B2a_C_max_arm_a_nominal_current_2s` | `unique_milp` | 664 | 26/60 (43.33%) | 60 | 34 | 2140.0 / 2475.2 | 2.34 / 972.1 | 15.46% |
| `B2a_C_max_arm_b_nominal_target_aware_2s` | `unique_milp` | 664 | 3/60 (5.00%) | 60 | 57 | 2219.1 / 2655.1 | 3.45 / 972.1 | 2.25% |
| `B2a_C_max_arm_c_exp2_margin_robust_2s` | `unique_milp` | 664 | 5/60 (8.33%) | 60 | 55 | 2824.2 / 3279.2 | 8.51 / 972.1 | 5.12% |
| `B2a_C0_arm_a_nominal_current_5s` | `reused_from_block1_slice` | 43 | 59/60 (98.33%) | 56 | 0 | 5025.2 / 4923.7 | 0.23 / 972.1 | 44.12% |
| `B2a_C0_arm_b_nominal_target_aware_5s` | `reused_from_block1_slice` | 43 | 59/60 (98.33%) | 43 | 0 | 5033.7 / 4488.3 | 0.33 / 972.1 | 33.66% |
| `B2a_C0_arm_c_exp2_margin_robust_5s` | `reused_from_block1_slice` | 43 | 59/60 (98.33%) | 55 | 0 | 5082.6 / 4960.8 | 0.74 / 972.1 | 85.34% |
| `B2a_C1_rep1_arm_a_nominal_current_5s` | `unique_milp` | 94 | 59/60 (98.33%) | 59 | 0 | 5017.5 / 4981.9 | 0.41 / 972.1 | 45.46% |
| `B2a_C1_rep1_arm_b_nominal_target_aware_5s` | `unique_milp` | 94 | 59/60 (98.33%) | 55 | 0 | 5023.5 / 4890.6 | 0.59 / 972.1 | 35.84% |
| `B2a_C1_rep1_arm_c_exp2_margin_robust_5s` | `unique_milp` | 94 | 59/60 (98.33%) | 58 | 0 | 5053.7 / 5040.4 | 1.37 / 972.1 | 84.34% |
| `B2a_C2_rep1_arm_a_nominal_current_5s` | `reused_from_block1_slice` | 244 | 60/60 (100.00%) | 60 | 0 | 5043.6 / 5112.6 | 0.92 / 972.1 | 37.74% |
| `B2a_C2_rep1_arm_b_nominal_target_aware_5s` | `reused_from_block1_slice` | 244 | 51/60 (85.00%) | 60 | 9 | 5058.9 / 5140.1 | 1.34 / 972.1 | 37.08% |
| `B2a_C2_rep1_arm_c_exp2_margin_robust_5s` | `reused_from_block1_slice` | 244 | 57/60 (95.00%) | 60 | 3 | 5129.7 / 5239.4 | 3.25 / 972.1 | 77.76% |
| `B2a_C3_arm_a_nominal_current_5s` | `unique_milp` | 494 | 48/60 (80.00%) | 60 | 12 | 5188.8 / 5467.2 | 1.76 / 972.1 | 36.04% |
| `B2a_C3_arm_b_nominal_target_aware_5s` | `unique_milp` | 494 | 32/60 (53.33%) | 60 | 28 | 5210.4 / 5526.2 | 2.60 / 972.1 | 22.93% |
| `B2a_C3_arm_c_exp2_margin_robust_5s` | `unique_milp` | 494 | 39/60 (65.00%) | 60 | 21 | 5601.6 / 5895.6 | 6.38 / 972.1 | 47.88% |
| `B2a_C_max_arm_a_nominal_current_5s` | `reused_from_block1_slice` | 664 | 49/60 (81.67%) | 60 | 11 | 5246.7 / 5656.4 | 2.34 / 972.1 | 28.32% |
| `B2a_C_max_arm_b_nominal_target_aware_5s` | `reused_from_block1_slice` | 664 | 14/60 (23.33%) | 60 | 46 | 5273.9 / 5699.2 | 3.45 / 972.1 | 9.16% |
| `B2a_C_max_arm_c_exp2_margin_robust_5s` | `reused_from_block1_slice` | 664 | 21/60 (35.00%) | 60 | 39 | 5770.1 / 6308.3 | 8.51 / 972.1 | 21.28% |
| `B2a_C0_arm_a_nominal_current_10s` | `unique_milp` | 43 | 59/60 (98.33%) | 44 | 0 | 10012.2 / 8790.9 | 0.23 / 972.1 | 41.13% |
| `B2a_C0_arm_b_nominal_target_aware_10s` | `unique_milp` | 43 | 59/60 (98.33%) | 15 | 0 | 6435.1 / 6171.8 | 0.33 / 972.1 | 33.67% |
| `B2a_C0_arm_c_exp2_margin_robust_10s` | `unique_milp` | 43 | 59/60 (98.33%) | 45 | 0 | 10032.3 / 8758.4 | 0.74 / 972.1 | 84.59% |
| `B2a_C2_rep1_arm_a_nominal_current_10s` | `unique_milp` | 244 | 60/60 (100.00%) | 60 | 0 | 10038.5 / 10091.1 | 0.92 / 972.1 | 46.86% |
| `B2a_C2_rep1_arm_b_nominal_target_aware_10s` | `unique_milp` | 244 | 57/60 (95.00%) | 59 | 3 | 10050.3 / 10103.4 | 1.34 / 972.1 | 41.15% |
| `B2a_C2_rep1_arm_c_exp2_margin_robust_10s` | `unique_milp` | 244 | 60/60 (100.00%) | 60 | 0 | 10127.6 / 10196.0 | 3.25 / 972.1 | 83.62% |
| `B2a_C_max_arm_a_nominal_current_10s` | `unique_milp` | 664 | 59/60 (98.33%) | 59 | 1 | 10098.6 / 10206.6 | 2.34 / 972.1 | 32.36% |
| `B2a_C_max_arm_b_nominal_target_aware_10s` | `unique_milp` | 664 | 47/60 (78.33%) | 60 | 13 | 10134.4 / 10311.7 | 3.45 / 972.1 | 32.57% |
| `B2a_C_max_arm_c_exp2_margin_robust_10s` | `unique_milp` | 664 | 58/60 (96.67%) | 60 | 2 | 10334.0 / 10517.4 | 8.51 / 972.1 | 72.30% |
| `B2b_C1_rep1_arm_a_nominal_current_5s` | `reused_slice` | 94 | 59/60 (98.33%) | 59 | 0 | 5017.5 / 4981.9 | 0.41 / 972.1 | 45.46% |
| `B2b_C1_rep1_arm_b_nominal_target_aware_5s` | `reused_slice` | 94 | 59/60 (98.33%) | 55 | 0 | 5023.5 / 4890.6 | 0.59 / 972.1 | 35.84% |
| `B2b_C1_rep1_arm_c_exp2_margin_robust_5s` | `reused_slice` | 94 | 59/60 (98.33%) | 58 | 0 | 5053.7 / 5040.4 | 1.37 / 972.1 | 84.34% |
| `B2b_C1_rep2_arm_a_nominal_current_5s` | `unique_milp` | 94 | 59/60 (98.33%) | 59 | 0 | 5017.2 / 4990.5 | 0.41 / 972.1 | 39.67% |
| `B2b_C1_rep2_arm_b_nominal_target_aware_5s` | `unique_milp` | 94 | 58/60 (96.67%) | 58 | 1 | 5022.8 / 4987.1 | 0.59 / 972.1 | 35.36% |
| `B2b_C1_rep2_arm_c_exp2_margin_robust_5s` | `unique_milp` | 94 | 59/60 (98.33%) | 59 | 0 | 5053.8 / 5059.5 | 1.37 / 972.1 | 85.24% |
| `B2b_C2_rep1_arm_a_nominal_current_5s` | `reused_slice` | 244 | 60/60 (100.00%) | 60 | 0 | 5043.6 / 5112.6 | 0.92 / 972.1 | 37.74% |
| `B2b_C2_rep1_arm_b_nominal_target_aware_5s` | `reused_slice` | 244 | 51/60 (85.00%) | 60 | 9 | 5058.9 / 5140.1 | 1.34 / 972.1 | 37.08% |
| `B2b_C2_rep1_arm_c_exp2_margin_robust_5s` | `reused_slice` | 244 | 57/60 (95.00%) | 60 | 3 | 5129.7 / 5239.4 | 3.25 / 972.1 | 77.76% |
| `B2b_C2_rep2_arm_a_nominal_current_5s` | `unique_milp` | 244 | 59/60 (98.33%) | 60 | 1 | 5038.4 / 5089.9 | 0.92 / 972.1 | 37.40% |
| `B2b_C2_rep2_arm_b_nominal_target_aware_5s` | `unique_milp` | 244 | 49/60 (81.67%) | 60 | 11 | 5048.0 / 5102.9 | 1.34 / 972.1 | 28.50% |
| `B2b_C2_rep2_arm_c_exp2_margin_robust_5s` | `unique_milp` | 244 | 55/60 (91.67%) | 60 | 5 | 5126.1 / 5194.0 | 3.25 / 972.1 | 75.40% |

## Table 6. Block 1 Dietary-Mode Subgroup Breakdown (`N_eval = 100`, `100` Participants Per Mode, `5.0 s`)

| Condition ID | Dietary Mode | Nominal Valid Rate | Budget Timeout Rate | Mean Wall (ms) | `U2 +/-10%` Surv |
|---|---|---:|---:|---:|---:|
| `B1_C0_arm_a_nominal_current_5s` | `pure_vegetarian` | 97.00% | 84.00% | 4686.6 | 46.72% |
| `B1_C0_arm_a_nominal_current_5s` | `veg_nonveg_combo` | 100.00% | 96.00% | 4972.9 | 42.69% |
| `B1_C0_arm_a_nominal_current_5s` | `pure_non_vegetarian` | 100.00% | 99.00% | 5025.2 | 48.78% |
| `B1_C0_arm_b_nominal_target_aware_5s` | `pure_vegetarian` | 97.00% | 35.00% | 3756.4 | 33.83% |
| `B1_C0_arm_b_nominal_target_aware_5s` | `veg_nonveg_combo` | 100.00% | 86.00% | 4832.9 | 41.16% |
| `B1_C0_arm_b_nominal_target_aware_5s` | `pure_non_vegetarian` | 100.00% | 96.00% | 4956.1 | 44.68% |
| `B1_C0_arm_c_exp2_margin_robust_5s` | `pure_vegetarian` | 97.00% | 68.00% | 4282.5 | 88.06% |
| `B1_C0_arm_c_exp2_margin_robust_5s` | `veg_nonveg_combo` | 100.00% | 100.00% | 5077.4 | 90.79% |
| `B1_C0_arm_c_exp2_margin_robust_5s` | `pure_non_vegetarian` | 100.00% | 100.00% | 5078.8 | 90.01% |
| `B1_C2_rep1_arm_a_nominal_current_5s` | `pure_vegetarian` | 98.00% | 100.00% | 5039.0 | 37.85% |
| `B1_C2_rep1_arm_a_nominal_current_5s` | `veg_nonveg_combo` | 100.00% | 100.00% | 5054.3 | 40.73% |
| `B1_C2_rep1_arm_a_nominal_current_5s` | `pure_non_vegetarian` | 100.00% | 100.00% | 5054.6 | 44.89% |
| `B1_C2_rep1_arm_b_nominal_target_aware_5s` | `pure_vegetarian` | 92.00% | 100.00% | 5050.9 | 41.54% |
| `B1_C2_rep1_arm_b_nominal_target_aware_5s` | `veg_nonveg_combo` | 92.00% | 100.00% | 5069.2 | 42.89% |
| `B1_C2_rep1_arm_b_nominal_target_aware_5s` | `pure_non_vegetarian` | 76.00% | 100.00% | 5068.5 | 35.77% |
| `B1_C2_rep1_arm_c_exp2_margin_robust_5s` | `pure_vegetarian` | 99.00% | 100.00% | 5121.0 | 86.88% |
| `B1_C2_rep1_arm_c_exp2_margin_robust_5s` | `veg_nonveg_combo` | 92.00% | 100.00% | 5168.9 | 76.38% |
| `B1_C2_rep1_arm_c_exp2_margin_robust_5s` | `pure_non_vegetarian` | 100.00% | 100.00% | 5170.9 | 87.17% |
| `B1_C_max_arm_a_nominal_current_5s` | `pure_vegetarian` | 68.00% | 100.00% | 5157.5 | 19.46% |
| `B1_C_max_arm_a_nominal_current_5s` | `veg_nonveg_combo` | 76.00% | 100.00% | 5229.5 | 32.22% |
| `B1_C_max_arm_a_nominal_current_5s` | `pure_non_vegetarian` | 94.00% | 100.00% | 5233.1 | 41.07% |
| `B1_C_max_arm_b_nominal_target_aware_5s` | `pure_vegetarian` | 56.00% | 100.00% | 5194.7 | 23.11% |
| `B1_C_max_arm_b_nominal_target_aware_5s` | `veg_nonveg_combo` | 26.00% | 100.00% | 5282.1 | 12.94% |
| `B1_C_max_arm_b_nominal_target_aware_5s` | `pure_non_vegetarian` | 27.00% | 100.00% | 5276.7 | 11.76% |
| `B1_C_max_arm_c_exp2_margin_robust_5s` | `pure_vegetarian` | 51.00% | 100.00% | 5505.5 | 35.20% |
| `B1_C_max_arm_c_exp2_margin_robust_5s` | `veg_nonveg_combo` | 20.00% | 100.00% | 5889.0 | 11.86% |
| `B1_C_max_arm_c_exp2_margin_robust_5s` | `pure_non_vegetarian` | 43.00% | 100.00% | 5947.5 | 26.05% |
