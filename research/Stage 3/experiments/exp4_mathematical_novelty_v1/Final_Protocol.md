# Final Frozen Evaluation Protocol — Experiment 4 (`exp4_mathematical_novelty_v1`)

- **Protocol Freeze Date:** `2026-12-02`
- **Status:** **`FROZEN_FOR_LOCKED_EVALUATION`** (Evaluation cohort untouched; zero evaluation outcomes inspected.)
- **Historical Protocol Preserved:** Original `Protocol.md` and `protocol.json` (`2026-12-01`) remain unmodified; this document locks all amendments resolved prior to execution.

---

## 1. Key Amendments Over Initial `Protocol.md` (and Justifications)
1. **Fair Multi-Severity `Arm E` Grid:** Expanded `Arm E` development grid from single severity `(4.5%, 5.0%)` to all 3 E2-derived pairs `{(2.5%, 2.5%), (4.5%, 5.0%), (4.5%, 8.0%)} × {20, 50, 100} × {0.10, 0.25}` (`18` configs), freezing `Arm E` at `(energy_rho=0.045, other_rho=0.080, lambda_base=100.0, eta=0.10)` without altering frozen `Arm C` (`100.0, 0.25`).
2. **Authoritative Linear Dietary Adaptation of `Arm G`:** Documented `dei.unipd.it` timeout / LNCS 5868 paywall; anchored `Arm G` explicitly in Lusby et al. (2018) EJOR Section 2 Equations `(2)`–`(4)` (`robustness_survey_6.pdf`); enforced missing shortfall upper bound $0 \le S_r \sigma_r \le \rho_r (d_r^{\text{U2}})^\top q$, near-zero-safe allowance $J_A(q) \le J_A^{\text{ref}} + \delta \max(|J_A^{\text{ref}}|, 1.0)$, and full dual-bound (`mip_dual_bound`) & reference optimality-status telemetry.
3. **Two-Budget Accounting for `Arm G`:** Separated **Matched Total 5.0 s Budget** (`1.5 s ref + 3.5 s rob`, $\delta = 0.20$ — **primary fair-compute `Arm C vs Arm G` comparison**) from **Equal Per-Solve 5.0 s Budget** (`5.0 s ref + 5.0 s rob`, $\delta = 0.20$ — **secondary algorithmic-depth comparison**, explicitly logging `actual` vs `uncached` calls).
4. **Disjoint 685-Excluded Cohorts & Reconciled Workload:** Reconstructed exact `685`-participant historical union, froze `N_calib = 25` and `N_eval = 100` (`0` overlap) externally under `exp4_mathematical_novelty_v1_LOCAL/`, and updated workload from the stale `3,900` figure to `Final_Workload_Reconciliation.json`.

---

## 2. Locked Evaluation Design & Statistical Analysis Plan (`N_eval = 100`)

- **Evaluation Cohort:** `100` previously unused NHANES 2017–2020 adult profiles (`eval_cases_LOCAL.json`, SHA-256 `35852b7f683d9bdc071fec218989ce65d202c8c77ea3360f53852ac1b7f9b9f9`, seed `202612021`), strictly disjoint from all `685` historical adults and `N_calib = 25`. *Disclosure:* Same previously inspected temporal pool; **not** untouched external clinical validation.
- **Repeated Measures Handling:** Each adult evaluated across `3` dietary modes (`pure_vegetarian`, `veg_nonveg_combo`, `pure_non_vegetarian` = `300` instances/arm). All primary/secondary hypothesis tests average the 3 modes **within each participant ($N=100$ clusters)** prior to statistical testing (`seed = 20261202`).
- **Failure Denominator Rule:** All `N × 3 = 300` instances enter primary/secondary survival endpoints cleanly; nominal-failed/timed-out instances score **`0.0`** perturbation survival (never excluded from denominators). Conditional $\rho_{\min}^{\text{U2}}$, conditional valid survival, and $L_1$ error are explicitly reported on jointly valid participant-mode subsets alongside `n_joint`.
- **Shared Perturbation Suite:** `eval_perturbations_LOCAL.npz` (`seed = 202612023`, `K = 200` vectorized draws across `U1`, `U2`, `U3` at `±5%` & `±10%`, identical frozen tensors shared across all evaluation arms).
- **Execution Ordering & Order-Preserving Reference Reuse:** Deterministic per-participant randomized arm permutation over all `9` frozen configurations seeded by `202612021` to prevent systematic CPU thermal/background drift. To resolve `Arm A` nominal reference dependencies for `Arm G_per5s` (`5.0 s`) **without** forcing `Arm A` to execute before `Arm G_per5s`, whichever of `{arm_a_nominal_current, arm_g_per_solve_5s_delta0p20}` occurs earlier in participant $i$'s permutation executes the single fresh `5.0 s` nominal solve; whichever occurs later reuses that exact `5.0 s` solve **only after verifying exact `catalog_and_case_fingerprint` parity**, yielding `3,000` unique MILP calls (`13,500.0 s` configured cumulative solver limit ceiling; `3,300` calls / `15,000.0 s` if reuse is disabled). `Arm G_matched5s` always executes its own separate `1.5 s` nominal solve (`300 × (1.5 s + 3.5 s) = 1,500.0 s`).
- **Primary Confirmatory Endpoint ($\alpha = 0.05$):**
  - **`C_vs_E_U2_10pct`:** Participant-averaged mean difference (`Arm C - Arm E` on unconditional `U2 ±10%` survival, $N=100$), tested via `10,000`-draw participant-cluster percentile bootstrap 95% CI and two-sided paired mean sign-flip permutation test (`10,000` draws). *Scope note:* This evaluates frozen `Arm C` against a prespecified **development-calibrated single-tier alternative** (`Arm E`, `e45p_o80p, lambda=100, eta=0.10`), not proof that every conceivable single-tier severity or penalty configuration has been eliminated.
- **Prespecified Holm-Bonferroni Secondary Family (`m = 7`, $\alpha = 0.05$):**
  1. `C - G_matched5s` (`U2 ±10%` unconditional survival — primary fair-compute Light Robustness contrast)
  2. `C - G_per5s` (`U2 ±10%` unconditional survival — secondary equal-per-solve Light Robustness contrast)
  3. `C - H` (`U2 ±10%` unconditional survival — fixed-weight bottleneck ablation contrast)
  4. `C - F` (`U2 ±10%` unconditional survival — matched-$U_2$ hard-box contrast)
  5. `C - F` (`nominal_valid_rate` — hard-$U_2$ nominal feasibility penalty)
  6. `C - G_matched5s` (`nominal_valid_rate` — Light Robustness quality-cap feasibility impact)
  7. `C - D` (`U2 ±10%` unconditional survival — legacy hard-$U_1$ comparator check)
- **Supplementary & Exploratory Checks:** Two-sided Wilcoxon signed-rank and exact sign tests reported at full floating precision alongside conditional $\rho_{\min}^{\text{U1}}$, $\rho_{\min}^{\text{U2}}$, `U1 ±10%`, `U3 ±10%`, nominal $L_1$ error (`C vs B`, `C vs E`, `C vs G`), and solver runtime/gap distributions.
- **Paired Sign-Flip Test Assumptions & Nonsignificance Rule:** Exact finite-sample Type-I error control of the paired sign-flip test requires exchangeability / symmetry around zero of the participant-level paired differences $D_i$ under $H_0$; under skewed differences it remains an asymptotic test for mean shift rather than exact finite-sample median invariance (motivating supplementary Wilcoxon and exact sign tests). All intervals are conditional on the frozen `200`-draw evaluation perturbation suites. Confidence intervals crossing zero or `p >= 0.05` denote insufficient evidence of difference — **never** statistical equivalence.

---

## 3. Environment & Frozen Bindings
- **OS / Python / Packages:** `Windows-11-10.0.26300-SP0`, Python `3.14.7`, SciPy `1.18.1` (HiGHS `milp`), NumPy `2.5.2`.
- **Execution Authorization Boundary:** Protocol is **FROZEN** and locked-evaluation infrastructure (`run_e4_evaluation.py`, `verify_e4_evaluation.py`, `e4_statistics.py`) is **PREFLIGHT-READY**; locked evaluation (`N_eval = 100`) remains **unexecuted** pending explicit user authorization.
