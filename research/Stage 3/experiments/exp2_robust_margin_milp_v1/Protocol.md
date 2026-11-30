# Research Protocol: Experiment 2 — Scale-Free Uncertainty-Margin MILP Meal Optimization (`exp2_robust_margin_milp_v1`)

- **Protocol Status:** Finalized & Frozen Prior to Calibration/Benchmark Execution
- **Date:** 2026-11-29
- **Versioned Repo Directory:** `research/Stage 3/experiments/exp2_robust_margin_milp_v1/`
- **Preservation Commitment:** Production code (`Stage 3/stage3_milp_solver.py`, `backend/`), checkpoints, prior verified archives (`stage3_budget_audit_v3`, `stage3_target_aware_audit_v2`, `stage3_robustness_margins_v1`, `stage3_robustness_v3`), and `Manuscript.md` remain completely untouched. Experiment 3 will not start until Experiment 2 is independently verified and reviewed.

---

## 1. Scientific Motivation & Audit of Prior Stage 3 Studies

Prior Stage 3 margin and perturbation audits (`stage3_robustness_margins_v1`, `stage3_robustness_v3`) revealed:
1. **Fragility Under Nutrient Perturbation:** Across `300` nominal patient-mode pairs, `Variant A` (`nominal_current`) dropped from `299/300` (`99.7%`) nominal validity to `236/300` (`78.7%`) under `±5%` and `192/300` (`64.0%`) under `±10%` nutrient scaling, while `Variant B` (`nominal_target_aware` L1) dropped further to `215/300` (`71.7%`) at `±5%` and `159/300` (`53.0%`) at `±10%` by pushing solutions flush against inequality walls (`DR1TPFAT:upper`, `DR1TCARB:upper`, `DR1TFDFE:lower`, `DR1TNIAC:lower`, `energy:upper`).
2. **Design Remedies in Experiment 2:**
   - Excludes all **`440` unique historical `SEQN`s** from Stage 1 downstream and Stage 2–3 studies (vs. only `237` previously excluded).
   - Evaluates **`K = 200` vectorized engineering sensitivity draws per uncertainty model × severity** (`6 × 200 = 1,200` frozen test catalogs shared identically across all arms, separate from `1,200` calibration catalogs with an independent seed).
   - Uses patient-prescription constraint normalization ($U_k, L_k, T, \text{Na}_{\text{base}}, 0.014 T$) inside the robust MILP rather than `DAILY_REFERENCE_SCALES`, enforces exact linear uncertainty bounds on both single-nutrient and cleared-denominator ratio constraints, separates calibration (`N_calib = 25`) from locked evaluation (`N_eval = 100`), logs wall time + CPU time + `mip_rel_gap`, and enforces zero test-set weight tuning.

---

## 2. Verified Cohort Disjointness & Leakage Control

- **Source Dataset:** Held-out 2017–2020 NHANES cycle (`Stage 1/Data/stage1_repaired_v2/temporal_clean.csv`, `7,004` rows; `6,033` adults passing `missing_flags == 0`, `RIDAGEYR >= 20`, `RIAGENDR in {1,2}`, `30 <= BMXWT <= 180`, `120 <= BMXHT <= 210`).
- **Complete Exclusion Audit (`440` Historical `SEQN`s):** Union of all Stage 1 downstream (`stage1_downstream_study_v1`) and Stage 2–3 cohorts (`stage2_ablation_v1/v2`, `stage2_comparison_study_v1/v2`, `stage2_constraint_audit_repaired_v1`, `stage2_cross_model_v1`, `stage2_joint_constraint_repair_v1/v2`, `stage2_research_adapter_pilot_v1`, `stage2_stability_repaired_v1`, `stage2_stage3_translation_study_v1`, `stage3_budget_experiment_v1`, `stage3_budget_audit_v2/v3`, `stage3_robustness_v2/v3`, `stage3_target_aware_experiment_v1`) contains `440` unique `SEQN`s (`429` inside eligible `temporal_clean`), leaving **`5,604` untouched NHANES 2017–2020 adults**.
- **Two Disjoint Cohorts (Zero Mutual or Historical Overlap):**
  1. **Calibration Cohort (`N_calib = 25` × `3` modes = `75` pairs, seed `202611300`):** Used strictly for the discrete weight-selection grid and sanity checks.
  2. **Evaluation Cohort (`N_eval = 100` × `3` modes = `300` pairs, seed `202611301`):** Sampled after excluding `all_used_440 | calib_25`. Evaluated **once** after all weights, test catalogs, and scripts are frozen by SHA-256.

---

## 3. Exact Mathematical Specification & Robust Formulation

### 3.1 Identical Nominal Polytope $X_{\text{MILP}}$
All arms share $q \in \{0,1,2,3\}^m$ (servings), $z \in \{0,1\}^m$ (active dish indicators) across `Stage 3/food_composition_cooked_sourced.json` (`49` dishes), linking $z_i \le q_i \le 3 z_i$, dish diversity $4 \le \sum_{i=1}^m z_i \le 8$, dietary-mode exclusions & category dish/serving rules (`allow_zero_dairy=False`), zero active nutrient slack ($e_k^+ = e_k^- = 0$), and nominal energy limits $[0.95 T, 1.05 T]$ (`nominal` energy constraints are **never** altered across `Arms A, B, C`, and `Arm D` preserves `[0.95T, 1.05T]` nominally before applying its explicit hard robustness constraints).

### 3.2 Canonical Linear Rules $a_r^\top q \le b_r$ & Positive Normalization Safeguards
Every continuous rule $r \in \mathcal{R}_{\text{cont}}$ is mapped to linear form $a_r^\top q \le b_r$ where $a_r^\top = \sum_k c_{r,k} F_k^\top$, with strictly positive safeguard denominator $S_r = \max(\text{raw\_scale}_r,\ \varepsilon_S)$ ($\varepsilon_S = 10^{-6}$):
1. **Active nutrient upper limits ($U_k < \infty$, excluding `DR1TKCAL`):** $F_k^\top q \le U_k$, $S_r = \max(U_k,\ T_k,\ 10^{-6})$.
2. **Active nutrient non-zero lower limits ($L_k > 0$, excluding `DR1TKCAL`):** $-F_k^\top q \le -L_k$, $S_r = \max(L_k,\ T_k,\ 10^{-6})$. *(Note: for $L_k \le 0$, non-negative $F_{k,i}, q_i \ge 0$ guarantees $(1-\rho)F_k^\top q \ge 0$ for all $\rho \le 1$, so no lower shortfall slack is needed.)*
3. **Energy limits ($[0.95 T, 1.05 T]$):** $F_{\text{kcal}}^\top q \le 1.05 T$ and $-F_{\text{kcal}}^\top q \le -0.95 T$, $S_r = \max(T,\ 10^{-6})$.
4. **Cleared-denominator AMDR ($\tilde{E}(q) > 0$ guaranteed for active plans):** $\alpha^{\min}_m F_{\text{kcal}}^\top q - c_m F_m^\top q \le 0$ and $c_m F_m^\top q - \alpha^{\max}_m F_{\text{kcal}}^\top q \le 0$ for `(PROT, 4, 0.10, 0.35)`, `(CARB, 4, 0.45, 0.65)`, `(TFAT, 9, 0.20, 0.35)`, $S_r = \max(T,\ 10^{-6})$.
5. **Cleared-denominator Na/K limit ($\tilde{K}(q) + 1 > 0$ always):** $F_{\text{Na}}^\top q - r_{\text{base}} F_{\text{K}}^\top q \le r_{\text{base}}$, $r_{\text{base}} = \frac{\text{Na}_{\text{base}}}{\text{K}_{\text{base}} + 1}$, $S_r = \max(\text{Na}_{\text{base}},\ r_{\text{base}} \text{K}_{\text{base}},\ 10^{-6})$.
6. **Cleared-denominator Fiber Density ($\tilde{E}(q) > 0$ always):** $0.014 F_{\text{kcal}}^\top q - F_{\text{fibe}}^\top q \le 0$, $S_r = \max(0.014 T,\ 10^{-6})$.

### 3.3 Exact Sensitivity Comparison: `U2` Weakly Upper-Bounds `U1`
For multiplicative perturbation $\tilde{F}_{k,i} = F_{k,i}(1+\delta_{k,i})$ with $|\delta_{k,i}| \le \rho$:
- **U1 (`food_scale_box`, shared per-food $\delta_{k,i} \equiv \delta_i \in [-\rho, \rho]$):**
  $D^{\text{U1}}_r(q) = \sum_{i=1}^m |a_{r,i}| q_i = \sum_{i=1}^m \left| \sum_k c_{r,k} F_{k,i} \right| q_i$.
- **U2 (`independent_cell_box`, independent $|\delta_{k,i}| \le \rho$):**
  $D^{\text{U2}}_r(q) = \sum_k |c_{r,k}| F_k^\top q = \sum_{i=1}^m \left(\sum_k |c_{r,k}| F_{k,i}\right) q_i$.
- **Exact Inequality (`Weakly` Upper-Bounds):** By the triangle inequality, $\left|\sum_k c_{r,k} F_{k,i}\right| \le \sum_k |c_{r,k}| F_{k,i}$ for every food $i$, hence **$D^{\text{U1}}_r(q) \le D^{\text{U2}}_r(q)$ (U2 weakly upper-bounds U1)**.
  - **Equality occurs** identically on all single-nutrient rules ($|c_{r,k}|$ has one non-zero entry) and on coupled rules whenever active foods have uniform contribution sign or zero cancellation.
  - **Strict inequality occurs** on coupled rules (`AMDR`, `Na/K`, `fiber_density`) whenever a dish contributes positively to one term and negatively to the opposing term (`Na` and `K` both positive while subtracted in `Na - r_base*K`). Both equality and strict-inequality cases are tested explicitly on synthetic extreme points.

### 3.4 Complete `Arm C` MILP Objective & Constraints (Purely Linear, Identical Projection on $(q, z)$)
Let active tiers be $\mathcal{T}_{\text{energy}} = \{0.025, 0.045\}$ (tiers `1, 2` inside `[0.95T, 1.05T]`'s `5%` geometric boundary) and $\mathcal{T}_{\text{other}} = \{0.025, 0.050, 0.080\}$ (tiers `1, 2, 3`), with normalized non-negative shortfall variables $\sigma_{r,\ell} \ge 0$ and bottleneck epigraph variables $w_\ell \ge 0$ ($\ell \in \{1, 2, 3\}$):
$$a_r^\top q + \rho_\ell D^{\text{U2}}_r(q) - S_r \sigma_{r,\ell} \le b_r, \quad 0 \le \sigma_{r,\ell} \le w_\ell \quad \forall (r,\ell)$$
With base energy deviation variables $o^+, o^- \ge 0$ ($F_{\text{kcal}}^\top q - o^+ + o^- = T$), fixed $\gamma = 0.10$, fixed tier proportions $(\tau_1, \tau_2, \tau_3) = (0.50, 0.35, 0.15)$, and calibration-selected $(\lambda_{\text{base}}, \eta)$, the complete `Arm C` objective is:
$$J_C(q, z, o^+, o^-, w, \sigma) = \gamma \sum_{i=1}^m c_i z_i + \frac{150.0}{\max(T, 1.0)}(o^+ + o^-) + \sum_{\ell=1}^3 (\lambda_{\text{base}} \tau_\ell) \left( w_\ell + \eta \sum_{r \in \mathcal{R}_\ell} \sigma_{r,\ell} \right)$$
*(No `target_dev` or ad-hoc reference scales appear in `Arm C`; `w_ell >= sigma_{r,ell}` directly penalizes the worst-case constraint bottleneck at each tier, while `eta * sum sigma_{r,ell}` breaks flat-bottleneck ties toward broader margin headroom across secondary nutrients.)*

---

## 4. Comparator Arms, Labeling & Empirical Execution Controls

| Condition | Exact Role & Label | Hard Constraints Beyond $X_{\text{MILP}}$ | Solver Options & Ordering |
|---|---|---|---|
| `arm_a_nominal_current` | Production Stage 3 bounds objective | None (`X_MILP` only) | `options={"time_limit": 5.0, "mip_rel_gap": 0.01, "presolve": True, "disp": False}`; sequential 1-process execution |
| `arm_b_nominal_target_aware` | Target-aware L1 baseline (`target_weight=1.0`) | None (`X_MILP` only) | Identical |
| `arm_c_margin_aware_robust` | Proposed linear multi-tier soft-buffered robust MILP | Soft $\sigma_{r,\ell} \ge 0$ only (identical `(q, z)` polytope $X_{\text{MILP}}$) | Identical |
| `arm_d_hard_box_4p5kcal_5pctnutr` | Hard Soyster U1-box ablation (`4.5%` kcal, `5.0%` non-energy) | Hard $a_r^\top q + 0.045 D^{\text{U1}}_r \le b_r$ on energy (`[0.9948T, 1.0048T]` implied window!) & $+ 0.05 D^{\text{U1}}_r \le b_r$ on non-energy rules; nominal `[0.95T, 1.05T]` unchanged | Identical |

- **Empirical HiGHS Threading & Diagnostic Audit:** Empirical check (`scipy 1.18.1`) established `cpu/wall = 1.70` even with `OMP_NUM_THREADS=1`, because `scipy.optimize.milp` uses HiGHS's internal C++ thread scheduler without exposing a `threads` option. Therefore, we run strictly 1 sequential solver process (`threads` NOT falsely claimed locked at 1), record BOTH **wall-clock ms**, **CPU process ms**, **`result.mip_gap`**, `solver_status_code`, `status_message`, and `origin` (`"solver"` vs `"heuristic"`) per solve, and permute arm execution order deterministically across participants to equalize thermal/CPU load.

---

## 5. Frozen Out-of-Sample Uncertainty Sensitivity Suites (`K = 200` Vectorized Draws Each)

- **Separate Frozen Seeds:**
  - *Calibration / Dev Perturbations:* `calib_pert_seed = 202611303` (`K = 200` per model × severity).
  - *Locked Test Perturbations:* `eval_pert_seed = 202611302` (`K = 200` per model × severity; frozen by SHA-256 and shared identically across `Arm A, B, C, D`).
- **Three Engineering Sensitivity Models ($\rho \in \{0.05, 0.10\}$):**
  1. `U1_food_scale_mc`: $\delta_{d,i} \sim \text{Uniform}[-\rho, +\rho]$ shared across all nutrients of food $i$.
  2. `U2_independent_cell_mc`: $\delta_{d,k,i} \sim \text{Uniform}[-\rho, +\rho]$ independent per food × nutrient cell.
  3. `U3_atwater_coherent_mc`: Independent $\delta_{d,k,i} \sim \text{Uniform}[-\rho, +\rho]$ on non-energy nutrients, with energy coherently shifted via $\tilde{E}_{d,i} = \max(0.0,\ E_i + 4(\tilde{P}_{d,i}-P_i) + 4(\tilde{C}_{d,i}-C_i) + 9(\tilde{F}_{d,i}-F_i))$.
- **Mandatory `U3` Verification & Sensitivity Framing:** Assert all perturbed nutrient coefficients $\ge 0.0$, preserve all `unknown_nutrients` as missing (`NaN`/masked, never `0.0`), log achieved `[min, p5, median, p95, max]` relative energy shifts across all 200 draws, cross-check vectorized replay against an independent scalar per-food loop on exact samples, and report U1–U3 strictly as **engineering sensitivity scenarios, not empirical food-composition distributions**.

---

## 6. Deterministic Calibration Weight Selection & Fallback Rule (`N_calib = 25`)

All 6 grid points ($\lambda_{\text{base}} \in \{20.0, 50.0, 100.0\} \times \eta \in \{0.10, 0.25\}$) plus `Arm A` & `Arm B` run on `N_calib = 25` (`75` instances × `K=200` calibration draws). All calibration outputs are preserved verbatim in `calibration_summary.json` and `calibration_records_LOCAL.json`.
- **Pre-Specified Automated Selection Rule:**
  1. Primary admissibility filter: retain candidates with `nominal_valid_count >= ArmA_nominal_valid - 1` (`<= 1/75` nominal degradation).
  2. **Deterministic Fallback (if empty):** If zero candidates pass `ArmA - 1`, retain the candidate(s) achieving the **maximum nominal_valid_count** among all 6 grid points.
  3. Among retained candidates, rank deterministically by:
     (1) highest participant-averaged **`U2 ±10%` mean survival**,
     (2) highest **`U2 ±5%` mean survival**,
     (3) highest mean bottleneck radius $\rho^{\min}_{\text{U2}}(q)$ (over valid calibration plans),
     (4) lowest `lambda_base`, then lowest `eta`.
- Freeze selected `(lambda_base, eta)` in `frozen_weights.json` (SHA-256 bound) **strictly before accessing `N_eval = 100`**.

---

## 7. Primary Inferential Procedure & Statistical Plan (`N_eval = 100`)

- **Primary Estimand & Single Primary Inferential Procedure ($\alpha = 0.05$, two-sided):**
  - Missing/failed nominal plans score `0.0` survival across all draws.
  - **Primary Contrast:** `Arm C - Arm A` participant-averaged mean survival difference on frozen `U2 ±10%` (`K=200` draws averaged across 3 modes per participant, $N=100$ equal participant weights).
  - **Primary Inference:** `10,000`-draw **participant-cluster percentile bootstrap 95% confidence interval (`seed = 20261130`)** paired with a **two-sided paired mean-difference sign-flip permutation test (`10,000` resamples)** directly matching the arithmetic mean estimand.
  - **CI Interpretation Boundary:** Reported explicitly as **conditional on the fixed frozen 200-draw test perturbation catalogs** (finite-sample participant uncertainty only, not variation over new synthetic draws).
  - **Supplementary Sensitivity Analyses:** Two-sided paired Wilcoxon signed-rank and exact sign tests are reported explicitly as *supplementary non-parametric sensitivity checks* (because their location/pseudo-median estimands differ from the arithmetic mean).
- **Holm-Bonferroni Adjusted Secondary Families:**
  - `S1 (m=6, robustness survival mean diffs)`: `C-B (U2 10%)`, `C-A (U2 5%)`, `C-A (U1 10%)`, `C-B (U1 10%)`, `C-A (U3 10%)`, `C-B (U3 10%)`.
  - `S2 (m=3, nominal validity diffs)`: `C-A`, `C-B`, `C-D` (`N=100`, all `300` paired cells).
  - `S3 (m=3, conditional jointly valid comparisons — explicit N/pairs disclosed)`: $\rho^{\min}_{\text{U2}}(q)$ (`C-A`, `C-B`) and L1 target error (`C-B`).
