# Experiment 2 Publication Tables (Verified Aggregate Outputs)

> **Scope & CI Note:** All perturbation survival rates assign `0.0` to failed/timed-out nominal instances (never conditional on nominal validity alone). Uncertainty suites `U1–U3` (`K = 200` vectorized draws/model/severity) represent engineering sensitivity scenarios rather than empirical composition distributions. All 95% CIs are conditional on the frozen `200`-draw evaluation catalogs.

## Table E2.0 — Calibration Weight Selection Summary (`N_calib = 25`, `75` Instances, Separate Seed `202611303`)

| Config ID | Nominal Valid (/75) | U2 ±5% Surv | U2 ±10% Surv | Cond. Mean $\rho_{\min}^{\text{U2}}$ | Cond. L1 Target Err | Selected |
|---|---:|---:|---:|---:|---:|---|
| baseline_arm_a | 75/75 | 72.81% | 48.98% | 0.018682 | 0.944958 | — |
| baseline_arm_b | 75/75 | 65.43% | 41.00% | 0.012887 | 0.441364 | — |
| arm_c_lb20_eta0p1 | 75/75 | 96.63% | 88.94% | 0.046524 | 0.930323 | — |
| arm_c_lb20_eta0p25 | 75/75 | 96.65% | 90.17% | 0.047655 | 0.949817 | — |
| arm_c_lb50_eta0p1 | 75/75 | 96.57% | 90.97% | 0.047708 | 0.962609 | — |
| arm_c_lb50_eta0p25 | 75/75 | 96.53% | 90.96% | 0.047578 | 0.97368 | — |
| arm_c_lb100_eta0p1 | 75/75 | 96.65% | 91.59% | 0.047443 | 0.947655 | — |
| arm_c_lb100_eta0p25 | 75/75 | 96.62% | 91.81% | 0.047592 | 0.919937 | **YES** |

## Table E2.1 — Locked Evaluation Summary (`N_eval = 100` Untouched NHANES Adults, `300` Instances/Arm)

| Arm | Nominal Valid (/300) | U1 ±5% | U1 ±10% | U2 ±5% | U2 ±10% | U3 ±5% | U3 ±10% | Cond. $\rho_{\min}^{\text{U1}}$ | Cond. $\rho_{\min}^{\text{U2}}$ | Cond. L1 Err | Wall / CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm_a_nominal_current` | 299/300 (99.67%) | 73.08% | 51.44% | 69.62% | 45.53% | 71.58% | 50.18% | 0.018896 (n=299) | 0.016962 (n=299) | 0.976122 (n=299) | 4732.192 / 5015.677 |
| `arm_b_nominal_target_aware` | 299/300 (99.67%) | 63.19% | 43.11% | 60.49% | 40.01% | 62.19% | 42.13% | 0.013183 (n=299) | 0.011983 (n=299) | 0.455091 (n=299) | 3986.157 / 4097.292 |
| `arm_c_margin_aware_robust` | 299/300 (99.67%) | 96.32% | 90.70% | 96.06% | 90.07% | 96.10% | 94.50% | 0.047263 (n=299) | 0.047196 (n=299) | 0.981597 (n=299) | 4714.17 / 4839.896 |
| `arm_d_hard_box_4p5kcal_5pctnutr` | 283/300 (94.33%) | 94.33% | 86.49% | 94.11% | 82.48% | 94.33% | 89.74% | 0.049767 (n=283) | 0.043626 (n=283) | 0.997965 (n=283) | 4274.023 / 4498.333 |

## Table E2.2 — Solver Outcome Classification & Optimality-Gap Audit (`300` Solves/Arm)

| Arm | Verified ≤1% Gap (`status=0`) | Time-Limit Incumbent (`status=1`) | Solver Infeasible (`status=2`) | Timeout No Plan (`status=1, x=None`) | Heuristic Accepted | Mean Gap (reported) |
|---|---:|---:|---:|---:|---:|---:|
| `arm_a_nominal_current` | 38 | 261 | 1 | 0 | 0 | 0.187986 (n=299) |
| `arm_b_nominal_target_aware` | 142 | 157 | 1 | 0 | 0 | 0.13087 (n=299) |
| `arm_c_margin_aware_robust` | 39 | 260 | 1 | 0 | 0 | 0.282829 (n=299) |
| `arm_d_hard_box_4p5kcal_5pctnutr` | 59 | 224 | 17 | 0 | 0 | 0.191134 (n=283) |

## Table E2.3 — Primary Mean Comparison & Holm-Bonferroni Secondary Families

> **Inferential & Equivalence Note:** Primary test evaluates participant-averaged arithmetic mean differences via 10,000-draw cluster bootstrap 95% CIs (`seed=20261130`) and paired mean-difference sign-flip permutation tests. Two-sided Wilcoxon signed-rank and exact sign tests are supplementary location-based sensitivity checks (reported in full scientific precision without zero rounding). Equal observed nominal acceptance (`299/300` for Arms A, B, C; `+0.0000 [+0.0000, +0.0000]`) reflects identical observed finite-sample counts (`0/100` discordant participants), **not** proof of statistical equivalence or non-inferiority.

| Family / Contrast | N (Pairs) | Mean A | Mean B | Diff (A−B) [95% Bootstrap CI] | Primary Mean Perm $p$ | Holm $p_{\text{adj}}$ | Supp. Wilcoxon $p$ | Supp. Sign $p$ | Concordance (+/=/−) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| PRIMARY: Arm C - Arm A on U2 +/-10% survival (N=100) | 100 (300) | 0.9007 | 0.4553 | +0.4454 [+0.4147, +0.4750] | 9.9990e-05 | 9.9990e-05 | 3.8957e-18 | 1.5777e-30 | 100/0/0 |
| S1.1: C - B on U2 +/-10% | 100 (300) | 0.9007 | 0.4001 | +0.5006 [+0.4635, +0.5367] | 9.9990e-05 | 0.00059994 | 4.0153e-18 | 1.5935e-28 | 99/0/1 |
| S1.2: C - A on U2 +/-5% | 100 (300) | 0.9606 | 0.6962 | +0.2644 [+0.2374, +0.2921] | 9.9990e-05 | 0.00059994 | 4.3934e-18 | 1.5935e-28 | 99/0/1 |
| S1.3: C - A on U1 +/-10% | 100 (300) | 0.9070 | 0.5144 | +0.3926 [+0.3648, +0.4206] | 9.9990e-05 | 0.00059994 | 4.0153e-18 | 1.5935e-28 | 99/0/1 |
| S1.4: C - B on U1 +/-10% | 100 (300) | 0.9070 | 0.4311 | +0.4759 [+0.4400, +0.5110] | 9.9990e-05 | 0.00059994 | 4.2651e-18 | 1.5935e-28 | 99/0/1 |
| S1.5: C - A on U3 +/-10% | 100 (300) | 0.9450 | 0.5018 | +0.4433 [+0.4130, +0.4731] | 9.9990e-05 | 0.00059994 | 4.0153e-18 | 1.5935e-28 | 99/0/1 |
| S1.6: C - B on U3 +/-10% | 100 (300) | 0.9450 | 0.4213 | +0.5238 [+0.4858, +0.5604] | 9.9990e-05 | 0.00059994 | 3.8939e-18 | 1.5777e-30 | 100/0/0 |
| S2.1: C - A nominal valid rate | 100 (300) | 0.9967 | 0.9967 | +0.0000 [+0.0000, +0.0000] | 1 | 1 | 1 | 1 | 0/100/0 |
| S2.2: C - B nominal valid rate | 100 (300) | 0.9967 | 0.9967 | +0.0000 [+0.0000, +0.0000] | 1 | 1 | 1 | 1 | 0/100/0 |
| S2.3: C - D nominal valid rate | 100 (300) | 0.9967 | 0.9433 | +0.0533 [+0.0167, +0.0967] | 0.0150985 | 0.0452955 | 0.015625 | 0.015625 | 7/93/0 |
| S3.1: C - A min robustness radius rho_U2 (jointly valid) | 100 (299) | 0.0470 | 0.0169 | +0.0301 [+0.0281, +0.0321] | 9.9990e-05 | 0.00029997 | 4.9610e-18 | 2.6309e-25 | 97/0/3 |
| S3.2: C - B min robustness radius rho_U2 (jointly valid) | 100 (299) | 0.0470 | 0.0119 | +0.0351 [+0.0328, +0.0372] | 9.9990e-05 | 0.00029997 | 5.2692e-18 | 2.6309e-25 | 97/0/3 |
| S3.3: C - B nominal L1 target error (jointly valid) | 100 (299) | 0.9822 | 0.4560 | +0.5263 [+0.5006, +0.5518] | 9.9990e-05 | 0.00029997 | 3.8966e-18 | 1.5777e-30 | 100/0/0 |
