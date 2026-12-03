# Execution Readiness Report — Experiment 4 (`exp4_mathematical_novelty_v1`)

- **Assessment Date:** `2026-12-03`
- **Verdict:** **`LOCKED_EVALUATION_INFRASTRUCTURE_READY_AWAITING_AUTHORIZATION`** *(Preflight verified; locked `N_eval = 100` execution NOT yet started)*

---

## 1. Gate-by-Gate Readiness Audit

| Gate | Requirement | Status | Verified Evidence |
|---|---|---|---|
| **G1. Mathematical & Adversarial Tests** | U1/U2 sensitivities, coupled rules, $0 \le S_r \sigma_r \le \rho_r d_r^{\text{U2}\top} q$, Arm G quality cap & dual bound, Arm H frozen ablation, vectorized vs scalar parity, corrupted hashes/foods rejected | **PASS (`16/16` + parity)** | `pytest tests/test_e4_math.py` (`16 passed`), `check_legacy_fairness.py` (`PASS`). |
| **G2. Arm E Fairness Fix** | Prespecified E2-derived severity grid `{2.5/2.5, 4.5/5.0, 4.5/8.0} × 6 penalties` calibrated on `N_calib = 25` only; frozen `Arm C (100.0, 0.25)` untouched | **PASS** | `arm_e_e45p_o80p_lb100_eta0p1` selected (`75/75`, `U2_10 = 0.8725`, `fallback = False`). |
| **G3. Arm G Source & Adaptation** | Direct verification of Lusby et al. (2018) EJOR Eq. `(2)–(4)`; `dei.unipd.it` timeout & Springer paywall explicitly disclosed; independent nominal ref & dual bound logged | **PASS (with disclosed limits)** | [`Updated_Light_Robustness_Source_Verification.md`](./Updated_Light_Robustness_Source_Verification.md). |
| **G4. Arm G Computational Fairness** | Both `per_solve_equal_5s` & `matched_total_5s` (`1.5s + 3.5s`) defined, calibrated cleanly (`delta = 0.20`), and separated in `Final_Protocol.md` | **PASS** | [`Final_Comparator_Fairness_Report.md`](./Final_Comparator_Fairness_Report.md), [`Calibration_Results.md`](./Calibration_Results.md). |
| **G5. Cohort Disjointness & Privacy** | `685` historical union reconstructed; `25` calib & `100` eval adults frozen with `0` overlap; restricted files strictly outside Git repo | **PASS** | [`Cohort_Freeze_Report.json`](./Cohort_Freeze_Report.json); `eval` untouched (`evaluation_outcomes_inspected = false`). |
| **G6. Development Calibration & Independent Oracle** | All `33` dev configs (`2,475` records, `2,369` valid baskets) verified by zero-solver-import oracle | **PASS (`0` failures)** | [`Independent_Verification_Report.json`](./Independent_Verification_Report.json). |
| **G7. Reconciled Workload & Frozen Hashes** | Corrected configured allowances (`13,500.0 s` reuse / `15,000.0 s` uncached) distinct from `~3.4 h` est. wall time; SHA-256 bindings verified | **PASS** | [`Final_Workload_Reconciliation.json`](./Final_Workload_Reconciliation.json), [`Frozen_Artifact_Manifest.json`](./Frozen_Artifact_Manifest.json). |
| **G8. Locked Evaluation Runner & Stats** | Dedicated `run_e4_evaluation.py` (preflight, order-preserving reuse, atomic ckpt/`--resume`, immutable dirs), zero-solver `verify_e4_evaluation.py`, & `e4_statistics.py` verified via synthetic/mocked tests | **PASS** | [`Locked_Evaluation_Handover.md`](./Locked_Evaluation_Handover.md), `tests/test_e4_evaluation.py`. |

---

## 2. Residual Scientific Limitations (Explicitly Preserved)
1. **Inaccessible Original 2009 Book Chapter:** Full Fischetti & Monaci (2009) Springer LNCS chapter could not be retrieved directly; `Arm G` is strictly claimed as a linear dietary adaptation of **Lusby et al. (2018) EJOR Section 2 Equations (2)–(4)**.
2. **`Arm G` Equal-Per-Solve Fallback Triggered on Dev:** Tighter `5.0 s` nominal reference incumbents caused `4/75` timeouts at `delta = 0.20` (`71/75 < 74/75`), triggering the deterministic fallback rule (`used_fallback_rule = True`); by contrast, `matched_total_5s` (`1.5s + 3.5s`) achieved `74/75` (`used_fallback_rule = False`). Both budget modes must be reported cleanly.
3. **Previously Inspected Temporal Pool & Engineering Stress Suite:** NHANES 2017–2020 adults represent previously unused profiles within a previously inspected dataset (not untouched external validation), and `U1/U2/U3` measure bounded uniform engineering sensitivity rather than measured Indian laboratory food-table error distributions.
4. **Full E4 Evaluation Not Yet Executed:** Locked evaluation (`N_eval = 100`, estimated ~`3.4 h` wall time) awaits explicit authorization.
