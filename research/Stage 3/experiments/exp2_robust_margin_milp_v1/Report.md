# Experiment 2 Scientific Report: Scale-Free Multi-Tier Uncertainty-Margin MILP

- **Verification Status:** Verified (`1200` evaluation records; `1440000` plan-draw audits recomputed vectorized + `72` scalar cross-checks; `0` solver-module imports in verifier).
- **Cohort Disjointness:** Excluded all `440` historical Stage 1–3 SEQNs (`5604` untouched adults remaining). Selected strictly disjoint `N_calib = 25` and `N_eval = 100` (`0` overlaps).
- **Frozen Calibration Weights (`N_calib = 25` Only):** Selected `arm_c_lb100_eta0p25` (`lambda_base = 100.0`, `eta = 0.25`, fallback_used = `False`). No tuning occurred on `N_eval = 100`.

## 1. Primary Hypothesis & Key Findings (`N_eval = 100`, `300` Instances/Arm)

- **Primary Endpoint — Simulated Sensitivity Compliance (`Arm C - Arm A` on Frozen `U2 ±10%`, `K=200` draws):** `Arm C = 90.07%` vs. `Arm A = 45.53%` -> paired difference **`+0.4454`** (`95%` conditional bootstrap CI `[0.41465, 0.475001]`, two-sided paired mean permutation `p = 9.9990e-05`; supplementary Wilcoxon `p = 3.8957e-18`, exact sign `p = 1.5777e-30`; concordance `100 / 0 / 0`).
- **Certified Worst-Case Box Radius (`rho_min_U2`) vs. Simulated Compliance:** Distinct from finite-draw Monte Carlo compliance, exact closed-form worst-case box robustness requires *zero* violation over the entire box hypercube and is bounded by energy's `[0.95T, 1.05T]` `±5%` half-width. On matched `299` jointly valid pairs, `Arm C` raises analytical certified worst-case radius `rho_min_U2` from `1.69%` (`Arm A`) to `4.70%` (diff `+0.0301`, CI `[0.028053, 0.032117]`), explaining why certified worst-case guarantees hold only up to `~4.7%` whereas random interior `±10%` draws achieve `90.07%` simulated compliance.
- **Nominal Acceptance & Non-Equivalence (`S2.1`, `S2.3`):** `Arm C`, `Arm A`, and `Arm B` each achieved `299/300` (`99.67%`) nominal validity (`S2.1`: `diff = +0.0000`, `p = 1`); equal observed finite-sample counts indicate no detected difference rather than formal statistical equivalence. Against hard-box ablation `Arm D` (`283/300`, `94.33%`), soft-buffered `Arm C` avoided `16` additional nominal infeasibilities (`diff = +0.0533`, CI `[0.016667, 0.096667]`, Holm `p_adj = 0.0452955`).
- **Price of Robustness (`S3.3` vs. Target-Aware `Arm B`):** Margin maximization moves menus away from active boundary walls (`Arm C` conditional `L1` target error `0.9822` vs `Arm B` `0.4560`, diff `+0.5263`), trading close point-target tracking for a `+50.06 pp` (`U2 ±10%`) simulated survival gain over `Arm B` (`90.07%` vs `40.01%`).

See [`tables_publication.md`](tables_publication.md) for all calibration, nominal validity, solver gap/timeout, U1/U2/U3 `±5%/±10%` survival, robustness-radius, and target-error tables, and [`exp2_robustness_comparison.png`](exp2_robustness_comparison.png) for the visual summary.

## 2. Methodological Limitations & Interpretation
1. **Simulated Sensitivity vs. Certified Worst-Case Guarantees:** `U1–U3` (`K = 200` draws) measure empirical compliance over bounded uniform engineering scenarios (`±5%`, `±10%`), not empirical food-composition distributions and not universal `±10%` worst-case guarantees (since energy's `5%` band limits uniform worst-case energy radius to `<=5%`). In `U3 ±5%`, coherently recomputing dish energy from perturbed macronutrients yielded relative energy shifts spanning `[-0.0546, +0.0576]` (`p05/p95: [-0.0360, +0.0358]`); in `U3 ±10%`, achieved relative energy shifts spanned `[-0.1149, +0.1081]` (`p05/p95: [-0.0723, +0.0714]`).
2. **Conditional Confidence Intervals:** Bootstrap 95% CIs capture finite-sample NHANES participant variability conditional on the fixed frozen `200`-draw evaluation catalogs.
3. **HiGHS Internal Threading:** Empirical testing on `scipy 1.18.1` confirmed `cpu/wall > 1.0` even under `OMP_NUM_THREADS=1` because `scipy.optimize.milp` does not expose HiGHS thread count; wall-clock ms, CPU ms, and `mip_gap` are therefore both reported alongside balanced per-patient arm ordering.
4. **Non-Clinical Proof Boundary:** Higher perturbation survival measures mathematical constraint margin against simulated food-table perturbations; it does not establish clinical bioavailability or patient outcomes.

## 3. Manuscript Integration Recommendations (`IJIES_Final/Manuscript.md` — Not Yet Modified)
1. Present Experiment 2's linear multi-tier scale-free margin formulation alongside Stage 3 nominal vs target-aware baselines, noting `D^U2 >= D^U1` weak dominance and why soft slack $\sigma_{r,\ell} \ge 0$ avoids the nominal infeasibility spike of hard-box constraints (`Arm D`).
2. Report `Table E2.1–E2.3` with explicit separation of `status=0` (`<=1%` gap), `status=1` incumbents, timeouts, and infeasibilities.
