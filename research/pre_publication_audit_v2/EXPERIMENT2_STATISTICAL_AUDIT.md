# Experiment 2 Statistical Audit — Soft Margin-Aware Robust MILP (`exp2_robust_margin_milp_v1`)

- **Audit Date:** `2026-11-30`
- **Cohort:** Strictly disjoint temporal NHANES adults (`565`? No: `440` historical Stage 1–3 SEQNs excluded; `N_calib = 25` [`75` pairs] and `N_eval = 100` [`300` pairs], zero overlap).
- **Verification Reproducibility (`verify_exp2_results.py`):** **PASS (`rc=0`)**, `1,200` evaluation records (`300 × 4` arms), `1,440,000` plan-draw audits (`1,200 × 200 × 6` suites) recomputed vectorized + `72` scalar spot checks, `0` solver imports in verifier, `8/8` (`test_exp2_robust_milp.py` — `6` tests in Phase 1 log) adversarial unit tests passed.

---

## 1. Inferential Design & Corrections Verified

1. **Cluster Independence & Equal Participant Weighting:**
   - Dietary modes (`pure_vegetarian`, `veg_nonveg_combo`, `pure_non_vegetarian`) are repeated within-participant conditions (`3` modes/person), **not** `300` independent samples. Every primary and secondary test averages modes within participant ($N=100$ clusters) prior to bootstrap (`10,000` draws, seed `20261130`) and paired permutation testing.
2. **Unconditional Scoring Policy:**
   - Failed nominal solves receive `0.0` survival across every perturbation draw (never omitted or conditioned away), preventing selection bias toward easier profiles.
   - Conditional metrics (`rho_min_U1`, `rho_min_U2`, `L1 target error`) explicitly state `jointly_valid_pairs = 299` (or `n = 283` for `Arm D`).
3. **Corrections Confirmed (Compared to Preliminary v1):**
   - Earlier zero-rounded `Wilcoxon` and `exact sign` $p$-values were corrected to exact IEEE float precision (`3.8957e-18`, `1.5777e-30`, etc.).
   - Primary inference uses paired-mean permutation $p$-values (`minimum resolution = 1/(10000+1) = 9.9990e-05`) and cluster bootstrap CIs; Wilcoxon & exact sign tests are explicitly labeled supplementary location checks.
   - Equal finite-sample nominal counts (`299/300` across Arms A, B, C) explicitly prohibit equivalence/non-inferiority claims.

---

## 2. Exact Audited Quantitative Results (`N_eval = 100`)

### 2.1 Arm Performance Summary (`tables_publication.md`, `calibration_summary.json`)
- **Calibration (`N_calib = 25`, `75` instances):** Baseline `Arm A` `U2 ±10%` `48.98%`, `Arm B` `41.00%`; selected `arm_c_lb100_eta0p25`: `75/75` nominal valid, `U2 ±5%` `96.62%`, `U2 ±10%` `91.81%`, $\rho_{\min}^{\text{U2}} = 0.047592$, `L1` error `0.919937`.
- **Locked Evaluation (`N_eval = 100`, `300` instances/arm):**
  - `Arm A`: `299/300` (`99.67%`) nominal [`38` `status=0`, `261` `status=1`, `1` `status=2`]; `U1 ±5%/±10%` = `73.08% / 51.44%`; `U2 ±5%/±10%` = `69.62% / 45.53%`; `U3 ±5%/±10%` = `71.58% / 50.18%`; cond. $\rho_{\min}^{\text{U2}} = 0.016962$, `L1` error `0.976122`; wall `4732.2 ms` / CPU `5015.7 ms`.
  - `Arm B`: `299/300` (`99.67%`) [`142` `status=0`, `157` `status=1`, `1` `status=2`]; `U1 ±5%/±10%` = `63.19% / 43.11%`; `U2 ±5%/±10%` = `60.49% / 40.01%`; `U3 ±5%/±10%` = `62.19% / 42.13%`; cond. $\rho_{\min}^{\text{U2}} = 0.011983$, `L1` error `0.455091`; wall `3986.2 ms` / CPU `4097.3 ms`.
  - `Arm C`: `299/300` (`99.67%`) [`39` `status=0`, `260` `status=1`, `1` `status=2`]; `U1 ±5%/±10%` = `96.32% / 90.70%`; `U2 ±5%/±10%` = `96.06% / 90.07%`; `U3 ±5%/±10%` = `96.10% / 94.50%`; cond. $\rho_{\min}^{\text{U2}} = 0.047196$, `L1` error `0.981597`; wall `4714.2 ms` / CPU `4839.9 ms`.
  - `Arm D`: `283/300` (`94.33%`) [`59` `status=0`, `224` `status=1`, `17` `status=2`]; `U1 ±5%/±10%` = `94.33% / 86.49%`; `U2 ±5%/±10%` = `94.11% / 82.48%`; `U3 ±5%/±10%` = `94.33% / 89.74%`; cond. $\rho_{\min}^{\text{U2}} = 0.043626$ (`n=283`), `L1` error `0.997965`.

*(Minor audit precision note: `tables_publication.md` displays unconditional `n=299` means like `Arm C` $\rho_{\min}^{\text{U2}} = 0.047196$ and `L1 = 0.981597`, whereas `statistical_analysis.json` evaluates **participant-averaged** means over `N=100` matched pairs (`0.047041`, `0.982249`) — both are consistent arithmetic definitions and must carry explicit denominator/aggregation labels in the manuscript.)*

### 2.2 Confirmatory & Holm-Bonferroni Adjusted Contrasts (`statistical_analysis.json`)
- **Primary Endpoint (`Arm C - Arm A`, `U2 ±10%`):** **`+0.4454` (`+44.54 pp`)**, 95% conditional CI `[+0.4147, +0.4750]`, perm $p = 9.9990 \times 10^{-5}$, concordance `100 / 0 / 0` (Arm C higher in **all 100 participants**), supp. Wilcoxon $p = 3.8957 \times 10^{-18}$, sign $p = 1.5777 \times 10^{-30}$.
- **Secondary Family S1 ($m=6$, all Holm $p_{\text{adj}} = 5.9994 \times 10^{-4}$):**
  - `C - B` (`U2 ±10%`): `+0.5006 [+0.4635, +0.5367]` (`99/0/1`)
  - `C - A` (`U2 ±5%`): `+0.2644 [+0.2374, +0.2921]` (`99/0/1`)
  - `C - A` (`U1 ±10%`): `+0.3926 [+0.3648, +0.4206]` (`99/0/1`)
  - `C - B` (`U1 ±10%`): `+0.4759 [+0.4400, +0.5110]` (`99/0/1`)
  - `C - A` (`U3 ±10%`): `+0.4433 [+0.4130, +0.4731]` (`99/0/1`)
  - `C - B` (`U3 ±10%`): `+0.5238 [+0.4858, +0.5604]` (`100/0/0`)
- **Secondary Family S2 ($m=3$, Nominal Validity):**
  - `C - A`: `0.0000 [0.0000, 0.0000]`, $p_{\text{adj}} = 1.0$ (`0/100/0`)
  - `C - B`: `0.0000 [0.0000, 0.0000]`, $p_{\text{adj}} = 1.0$ (`0/100/0`)
  - `C - D`: **`+0.0533 [+0.0167, +0.0967]`**, perm $p = 0.0151$, **$p_{\text{adj}} = 0.0453$** (`7/93/0`, statistically significant reduction in nominal infeasibility).
- **Secondary Family S3 ($m=3$, Conditional `N=299`, all Holm $p_{\text{adj}} = 2.9997 \times 10^{-4}$):**
  - $\rho_{\min}^{\text{U2}}$ `C - A`: `+0.030128 [+0.028053, +0.032117]` (`0.047041` vs `0.016913`)
  - $\rho_{\min}^{\text{U2}}$ `C - B`: `+0.035097 [+0.032788, +0.037249]` (`0.047041` vs `0.011944`)
  - Nominal `L1` error `C - B`: **`+0.526270 [+0.500649, +0.551806]`** (`0.982249` vs `0.455979`; quantifies the exact "price of robustness").

---

## 3. Methodological Strengths & Limitations
1. **Multiprocessor / HiGHS Threading Disclosure:** Empirical `cpu_ms / wall_ms ≈ 1.03–1.06` shows SciPy's `milp()` ignores `OMP_NUM_THREADS=1` internally; balanced per-patient ordering prevents confounding, and both wall/CPU times plus optimality gaps (`Arm C` mean gap `0.283`, `260/300` `status=1`) are transparently reported.
2. **Scope Boundary:** High `status=1` rates on `C0` (`260/300` within `5.0 s`) signal that even at 43 foods, `Arm C` hits budget time limits and relies on feasible anytime incumbents — an early warning of the `C_max` breakdown discovered in Experiment 3.
