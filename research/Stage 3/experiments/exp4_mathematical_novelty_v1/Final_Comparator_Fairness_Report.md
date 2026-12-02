# Final Comparator Fairness Report — Experiment 4 (`exp4_mathematical_novelty_v1`)

- **Report Date:** `2026-12-02`
- **Status:** **`FINAL_VERIFIED_FOR_FROZEN_EVALUATION`**
- **Scope:** Documents structural, mathematical, calibration, and computational-budget parity across all Experiment 4 comparators (`Arm A`–`Arm H`, with explicit dual-budget evaluation for `Arm G`), while preserving frozen historical `E2` `Arm C`.

---

## 1. Shared Structural Invariants Across All Comparators
Every arm uses the exact same:
- Frozen food catalog: `Stage 3/food_composition_cooked_sourced.json` (`49` dishes, `43` active-30 complete; SHA-256 `a66b145f088f02c82ed9e8f81639a063bf3aed0bc44fcb2aab381e8bda24e64b`).
- Nominal feasible polytope $\mathcal{X}_{\text{MILP}}$: $q_i \in \{0,1,2,3\}$, binary dish flags $z_i \in \{0,1\}$, dish bounds $4 \le \sum z_i \le 8$, dietary-mode category/serving bounds (`allow_zero_dairy = False`), `30` active nutrient bounds with slack variables clamped to zero (`e_plus = e_minus = 0`), energy band $[0.95 T_E, 1.05 T_E]$, AMDR macro fractions, fiber density ($\ge 14\text{ g}/1000\text{ kcal}$), and Na/K ratio cap.
- MILP backend & tolerances: `scipy.optimize.milp` (HiGHS, SciPy `1.18.1`), `mip_rel_gap = 0.01`, `presolve = True`.
- Frozen `N_eval = 100` NHANES adults × `3` modes (`300` paired instances/arm) evaluated under identical shared `200`-draw `U1`, `U2`, and `U3` perturbation archives (`seed = 202612023`), assigning `0.0` survival unconditionally to any failed/timed-out nominal solve.

---

## 2. Comparator-by-Comparator Specification & Intentional Differences

| Arm / Condition | Nominal Set Preserved? | Uncertainty Model & Tiers | Penalty / Quality Parameters | Computational Budget (`Eval`) | Scientific Role in E4 |
|---|---|---|---|---|---|
| **`Arm A`** (`arm_a_nominal_current`) | Yes ($\mathcal{X}_{\text{MILP}}$) | None ($J_A$) | $\gamma = 0.10$, energy coeff $150/\max(T_E,1)$ | `5.0 s` | Nominal bounds-only baseline & reference source. |
| **`Arm B`** (`arm_b_nominal_target_aware`) | Yes ($\mathcal{X}_{\text{MILP}}$) | None ($J_A + \text{Stage 2 } L_1$) | E2 fixed target weight `1.0`, `DAILY_REFERENCE_SCALES` | `5.0 s` | Nominal target-aware baseline. |
| **`Arm C`** (`arm_c_margin_aware_robust`) | **Yes** ($\mathcal{X}_{\text{MILP}}$) | Soft multi-tier $U_2$: Energy `{2.5%, 4.5%}`, Other `{2.5%, 5.0%, 8.0%}` | **FROZEN E2:** $\tau = (0.50, 0.35, 0.15)$, $\lambda_{\text{base}} = 100.0$, $\eta = 0.25$ | `5.0 s` | **Frozen proposed method (NEVER retuned in E4).** |
| **`Arm D`** (`arm_d_hard_box_4p5kcal_5pctnutr`) | **No** (shrunk by hard $U_1$ box) | Hard $U_1$ (`4.5%` kcal, `5.0%` other) | $J_A$ | `5.0 s` | Legacy hard-box ablation (`U1`). |
| **`Arm E`** (`arm_e_single_tier_u2`) | **Yes** ($\mathcal{X}_{\text{MILP}}$) | **Fairly calibrated single-tier soft $U_2$** | Calibrated on `N_calib=25` over `3` severities × `6` penalties $\implies$ **`e45p_o80p` (`4.5%` kcal, `8.0%` other), $\lambda_{\text{base}} = 100.0$, $\eta = 0.10$** | `5.0 s` | **PRIMARY CONTROL COMPARATOR (`C vs E`):** isolates multi-tier design without confounding severity level! |
| **`Arm F`** (`arm_f_hard_u2`) | **No** (shrunk by hard $U_2$ box) | Hard $U_2$ (`4.5%` kcal, `5.0%` other) | $J_A$ | `5.0 s` | Exact $U_2$-matched counterpart to `Arm D`. |
| **`Arm G_matched5s`** (`matched_total_5s_split_1p5_3p5`) | **No** (shrunk by quality cap) | Single-tier linear Light Robustness ($U_2$, `4.5%` kcal / `5.0%` other, explicit bound $0 \le S_r \sigma_r \le \rho_r d_r^{\text{U2}\top} q$) | Calibrated on dev (`25` adults): **`delta = 0.20`**, `J_A <= J_A_ref + 0.20 * max(|J_A_ref|, 1)` | **`5.0 s` TOTAL (`1.5 s` ref + `3.5 s` rob)** | **Primary fair-compute comparison for adapted Light Robustness** (matching `5.0 s` total compute vs single-solve `Arm C`). |
| **`Arm G_per5s`** (`per_solve_equal_5s`) | **No** (shrunk by quality cap) | Same adapted Light Robustness linear counterpart | Dev fallback winner: **`delta = 0.20`** (`71/75` nominal valid on dev) | **`5.0 s` per call (`5.0 s` ref + `5.0 s` rob = `10.0 s` total uncached)** | **Secondary algorithmic-depth comparison** (reuses fingerprint-matched `Arm A` `5.0 s` solve in logs while crediting full `10.0 s` effective compute). |
| **`Arm H`** (`arm_h_multitier_without_bottleneck`) | **Yes** ($\mathcal{X}_{\text{MILP}}$) | Identical tiers/weights/scales to `Arm C`, **bottleneck epigraphs $w_\ell$ removed** | **FROZEN:** $\lambda_{\text{base}} = 100.0$, $\eta = 0.25$ | `5.0 s` | Fixed-parameter bottleneck ablation (`Arm C` minus `w_ell`). |

---

## 3. Fairness Resolutions Confirmed
1. **Severity-Unconfounded `Arm C vs Arm E`:** Legacy E4 restricted `Arm E` to `(4.5%, 5.0%)`, under-performing `Arm C` by `3.85 pp` on `dev` (`0.8357` vs `0.8742`). Allowing `Arm E` to select its severity from `{2.5/2.5, 4.5/5.0, 4.5/8.0}` on `N_calib = 25` lifted `Arm E` to `U2_10 = 0.8725` (`4.5% / 8.0%`, `lambda = 100, eta = 0.10`), turning `Arm C - Arm E` on locked `N_eval = 100` into a maximally rigorous, unbiased confirmatory test.
2. **Honest Two-Budget Accounting for `Arm G`:** Neither budget hides reference solves: `Arm G_matched5s` allocates exactly `5.0 s` across its reference + robust stages (`1.5 s + 3.5 s` selected on `N_calib = 25`), whereas `Arm G_per5s` evaluates equal per-call depth (`10.0 s` effective total compute). Optimal reference certification ($z^*$) is distinguished from `status=1` incumbents (`64/75` at `5.0 s`, `75/75` at `1.5 s`).
3. **Fixed-Parameter Scope of `Arm H`:** Evaluated strictly as a fixed-parameter bottleneck removal from `Arm C` (`100.0, 0.25`); never overclaimed against arbitrary recalibrated sum-only objectives.
