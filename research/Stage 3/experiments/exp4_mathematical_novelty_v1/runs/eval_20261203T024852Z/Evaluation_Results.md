# Experiment 4 Locked Evaluation Results (`eval_20261203T024852Z`)

- **Participants:** `100` adults × `3` modes = `300` instances/configuration
- **Unique MILP Calls:** `2997` | **Configured Solver Allowance:** `13500.0 s` *(configured ceiling, distinct from measured runtime)*
- **Resampling Seed:** `20261202` (`10000` cluster bootstrap draws, `10000` paired sign-flip draws)

## 1. Per-Configuration Aggregate Performance (Failure-Inclusive)

| Configuration | Nom Valid | Uncond. `U1 ±10%` | Uncond. `U2 ±5%` | Uncond. `U2 ±10%` (95% CI) | Uncond. `U3 ±10%` | Cond. $\rho_{\min}^{\text{U2}}$ | Cond. $L_1$ | Mean Rob / Tot Wall (ms) |
|---|---:|---:|---:|---|---:|---:|---:|---|
| `arm_a_nominal_current` | 299/300 | 0.4889 | 0.6843 | **0.4383** (`[0.4046, 0.4720]`) | 0.4857 | 0.01544 | 0.9874 | 4712.4 / 4712.4 |
| `arm_b_nominal_target_aware` | 299/300 | 0.4483 | 0.5846 | **0.3583** (`[0.3289, 0.3877]`) | 0.3966 | 0.01074 | 0.4668 | 3790.1 / 3790.1 |
| `arm_c_margin_aware_robust_frozen` | 299/300 | 0.8926 | 0.9405 | **0.8842** (`[0.8398, 0.9239]`) | 0.9232 | 0.04602 | 0.9892 | 4484.8 / 4484.8 |
| `arm_d_hard_box_4p5kcal_5pctnutr` | 277/300 | 0.8552 | 0.9194 | **0.8160** (`[0.7685, 0.8585]`) | 0.8772 | 0.04255 | 1.0184 | 4067.7 / 4067.7 |
| `arm_e_single_tier_u2_calibrated_4p5_8p0_lb100_eta0p1` | 299/300 | 0.8910 | 0.9404 | **0.8844** (`[0.8398, 0.9239]`) | 0.9240 | 0.04567 | 0.9976 | 4258.4 / 4258.4 |
| `arm_f_hard_u2` | 277/300 | 0.8552 | 0.9233 | **0.8412** (`[0.7922, 0.8847]`) | 0.8827 | 0.04969 | 1.0058 | 4060.8 / 4060.8 |
| `arm_g_per_solve_5s_delta0p20` | 284/300 | 0.8249 | 0.8895 | **0.8094** (`[0.7607, 0.8533]`) | 0.8441 | 0.04368 | 0.9893 | 2643.1 / 7355.5 |
| `arm_g_matched_total_5s_split_1p5_3p5_delta0p20` | 292/300 | 0.8586 | 0.9186 | **0.8435** (`[0.7967, 0.8863]`) | 0.8771 | 0.04477 | 0.9969 | 1793.5 / 3289.6 |
| `arm_h_multitier_without_bottleneck` | 299/300 | 0.8838 | 0.9384 | **0.8703** (`[0.8259, 0.9102]`) | 0.9125 | 0.04552 | 0.9937 | 4526.8 / 4526.8 |

## 2. Primary Confirmatory Contrast (`alpha = 0.05`)
- **`C_vs_E_U2_10pct`:** mean diff = `-0.000250` (`Arm C = 0.8842` vs `Arm E = 0.8844`), 95% cluster CI `[-0.005283, +0.004550]`, sign-flip `p = 0.928507` (Wilcoxon `p = 0.890277`, sign `p = 0.835846`).
- *Scope Note:* Evaluates frozen multi-tier Arm C (100.0, 0.25) against a prespecified development-calibrated single-tier alternative Arm E (e45p_o80p, lambda=100, eta=0.10); this is NOT proof that every conceivable single-tier severity or penalty configuration has been eliminated.

## 3. Prespecified Holm-Bonferroni Secondary Family (`m = 7`, `alpha = 0.05`)

| Contrast | Mean Diff | 95% Cluster CI | Raw Sign-Flip `p` | Holm Adj. `p` | Wilcoxon `p` |
|---|---:|---|---:|---:|---:|
| `S1_C_vs_G_matched5s_U2_10pct` | +0.040717 | `[+0.026667, +0.056650]` | 9.999e-05 | 0.00069993 | 1.10534e-07 |
| `S2_C_vs_G_per5s_U2_10pct` | +0.074800 | `[+0.055383, +0.096067]` | 9.999e-05 | 0.00069993 | 1.73001e-13 |
| `S3_C_vs_H_U2_10pct` | +0.013850 | `[+0.008100, +0.019750]` | 9.999e-05 | 0.00069993 | 4.97697e-07 |
| `S4_C_vs_F_U2_10pct` | +0.042950 | `[+0.033716, +0.052467]` | 9.999e-05 | 0.00069993 | 2.58729e-13 |
| `S5_C_vs_F_nominal_valid` | +0.073333 | `[+0.030000, +0.123333]` | 0.00349965 | 0.0069993 | 0.00390625 |
| `S6_C_vs_G_matched5s_nominal_valid` | +0.023333 | `[+0.006667, +0.043333]` | 0.0291971 | 0.0291971 | 0.03125 |
| `S7_C_vs_D_U2_10pct` | +0.068150 | `[+0.058367, +0.078683]` | 9.999e-05 | 0.00069993 | 5.09455e-17 |

## 4. Methodological Assumptions & Interpretive Boundaries
- **Paired Sign-Flip Assumptions:** Exact finite-sample Type-I error control of the two-sided paired sign-flip test requires symmetry (sign-exchangeability) around zero of the paired participant difference distribution D_i = Y_bar_{i,A} - Y_bar_{i,B} under H_0. Under strongly skewed differences, finite-sample sign invariance does not hold exactly and inference relies on asymptotic mean behavior; supplementary two-sided Wilcoxon signed-rank and exact binomial sign tests are reported at full precision as sensitivity checks (noting their median/sign estimands differ from the arithmetic mean difference).
- **Nonsignificance Rule:** Confidence intervals crossing zero or p >= 0.05 indicate insufficient evidence of a difference and MUST NEVER be interpreted as evidence of equivalence, non-inferiority, or parity.
- **Shared Perturbation Suite:** All 100 participants share the frozen K=200 evaluation perturbation suites (eval_perturbations_LOCAL.npz, seed=202612023); participant-cluster bootstrap CIs reflect finite-sample participant variability conditional on those frozen perturbation draws rather than independent perturbation-catalog resampling variance.
