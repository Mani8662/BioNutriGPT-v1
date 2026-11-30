# Stage 3 & Robust Margin-Aware MILP Mathematical Audit

- **Audit Date:** `2026-11-30`
- **Modules Audited:**
  - `Less Data/Stage 3/stage3_milp_solver.py` (Nominal `Arm A`)
  - `Less Data/research/Stage 3/scripts/stage3_target_aware_solver.py` (Target-aware `Arm B`)
  - `Less Data/research/Stage 3/experiments/exp2_robust_margin_milp_v1/exp2_solvers.py` (`Arm C` & `Arm D`)
  - `Less Data/research/Stage 3/experiments/exp2_robust_margin_milp_v1/calibrate_exp2_weights.py` & `frozen_weights.json`

---

## 1. Unified Nominal Feasible Polytope ($\mathcal{X}_{\text{MILP}}$)

For an eligible catalog slice $E = \{1, \dots, m\}$ (excluding disallowed dietary types, missing active nutrients, or explicit allergens/exclusions):
- **Decision Variables:** Integer serving counts $q_i \in \{0, 1, 2, 3\}$ and binary dish indicators $z_i \in \{0, 1\}$ per food $i \in E$.
- **Linking & Cardinality Constraints:**
  $$z_i \le q_i \le 3 z_i \quad \forall i \in E, \qquad D_{\min} \le \sum_{i \in E} z_i \le D_{\max}$$
  with standard bounds $D_{\min}=4, D_{\max}=8$ (or tighter supported user lock/dish-cap bounds in Stage 4), plus mandatory dietary-mode food category constraints (`cereals`, `dairy` unless `allow_zero_dairy=True`, `dal_legumes`, `vegetables`, `fruits`, `non_veg_protein`).
- **Active Nutrient Bounds ($30$ active fields):**
  $$L_k \le \sum_{i \in E} a_{k,i} q_i \le U_k \quad \forall k \in \mathcal{K}_{\text{active}},$$
  with active continuous boundary slack variables explicitly locked to zero (`e_plus <= 0, e_minus <= 0`) in Exp 2 & Exp 3. Seven nutrients remain `report_only` and two (`DR1TCAFF`, `DR1TALCO`) remain exposure-tracked only.
- **Coupled Linear Ratio & Density Constraints (Exact Linearization):**
  - AMDR bounds on protein ($4$), carbohydrate ($4$), and total fat ($9$) kcal fractions against listed energy $a_{E,i}$:
    $$\alpha_{\text{lo}} \sum_i a_{E,i} q_i \le c_k \sum_i a_{k,i} q_i \le \alpha_{\text{hi}} \sum_i a_{E,i} q_i$$
  - Fiber density ($\ge 14\text{ g}/1000\text{ kcal}$): $0.014 \sum_i a_{E,i} q_i - \sum_i a_{\text{fibe},i} q_i \le 0$.
  - Sodium-to-potassium cap: $\sum_i a_{\text{sodi},i} q_i - r_0 \sum_i a_{\text{pota},i} q_i \le r_0$, where $r_0 = \text{Na}_{\text{base}} / (\text{K}_{\text{base}} + 1)$ (`exp2_solvers.py:157–160`).
- **Total Canonical Continuous Linear Constraints:** Every active nutrient lower/upper bound, coupled AMDR inequality, fiber density, and Na/K limit rearranges cleanly into linear upper-bound rows $a_r^\top q \le b_r$ for $r \in \mathcal{R}$ (`extract_canonical_rules`, verifying all continuous nutrient dependencies).

---

## 2. Exact Four-Arm Formulation & Mathematical Soundness (`exp2_solvers.py`)

### 2.1 Arm A (`arm_a_nominal_current`) & Arm B (`arm_b_nominal_target_aware`)
- **Arm A Objective:** $J_A(q,z) = \gamma \sum_i c_i z_i + \frac{150}{T_E}\left|\sum_i a_{E,i} q_i - T_E\right|$ ($\gamma = 0.10$, linearized via `e_kcal+`, `e_kcal-`).
- **Arm B Objective:** Adds Stage 2 point-target $L_1$ tracking:
  $$J_B(q,z) = J_A(q,z) + w_{\text{target}} \sum_{k \in \mathcal{K}_{\text{elig}}} \frac{|\sum_i a_{k,i} q_i - T_k|}{s_k}$$
  where $w_{\text{target}}=1.0$ and $s_k = \texttt{DAILY\_REFERENCE\_SCALES}[k]$.
- **Key Structural Result (`Stage2_Stage3_Translation_Audit_v2` & `Stage3_Target_Aware_Audit_v2`):** Because $e^+=e^-=0$ on all active bounds, Stage 2 point targets $T_k$ do **not** alter $\mathcal{X}_{\text{MILP}}$; instead `Arm B` drives $a_k^\top q$ toward $T_k$, which systematically lies close to active boundary walls (e.g., PUFA upper bound `39` vs `19` violations, Folate lower bound `16` vs `1` under fixed 10% draw), explaining why `Arm B` cuts `L1` error (`0.455` vs `0.976`) at the cost of fragility (`40.01%` vs `45.53%` `U2 ±10%` survival).

### 2.2 Arm C (`arm_c_margin_aware_robust`) — Soft Multi-Tier Scale-Free Margin MILP
For each canonical rule $r \in \mathcal{R}$:
- Define absolute coefficient sensitivity vector $d_r^{\text{U2}} = |a_r|$ (exact dual norm $\| \Delta a_r \|_\infty \le \rho \implies \sup \Delta a_r^\top q = \rho |a_r|^\top q = \rho (d_r^{\text{U2}})^\top q$ for $q \ge 0$).
- Tiers (`exp2_solvers.py:36–38`):
  - **Energy rules ($r \in \mathcal{R}_E$):** $\rho \in \{0.025, 0.045\}$ (tiers $\ell=0,1$; capped below $\pm 5\%$ nominal energy band so energy slack stays bounded cleanly!).
  - **Non-energy rules ($r \notin \mathcal{R}_E$):** $\rho \in \{0.025, 0.050, 0.080\}$ (tiers $\ell=0,1,2$), tier relative weights $w^{\text{tier}} = (0.50, 0.35, 0.15)$.
- Scale-free normalization factor $S_r > 0$ (`scale_r`) prevents tiny micronutrient tolerances (mg/µg) from being swamped by kcal residuals.
- **Exact MILP Constraints (`exp2_solvers.py:220–256`):** Introduce bounded slack $\sigma_{r,\ell} \ge 0$ and tier bottleneck epigraph variables $\omega_\ell \ge 0$ ($\ell \in \{0,1,2\}$):
  $$a_r^\top q + \rho_\ell (d_r^{\text{U2}})^\top q - S_r \sigma_{r,\ell} \le b_r, \qquad \sigma_{r,\ell} \le \omega_\ell \quad \forall (r,\ell)$$
- **Verified Objective:**
  $$J_C(q,z,\sigma,\omega) = J_A(q,z) + \lambda_{\text{base}} \sum_{\ell=0}^2 w_\ell^{\text{tier}} \left( \omega_\ell + \eta \sum_{r:\ell \in \mathcal{L}(r)} \sigma_{r,\ell} \right)$$
  Calibrated **strictly on $N_{\text{calib}} = 25$ (`75` instances, seed `202611303`)** from a $3\times 2$ grid (`lb in {20,50,100}`, `eta in {0.10, 0.25}`): all 6 achieved `75/75` nominal valid (`used_fallback_rule=False`), and deterministic selection froze `arm_c_lb100_eta0p25` (**$\lambda_{\text{base}} = 100.0, \eta = 0.25$**, stored in `frozen_weights.json`).
- **Variable & Constraint Count Growth (Important for Exp 3):** On `C0` (`43` ready foods), `Arm C` expands continuous variables from `80` (`Arm A`) to `270` (`+3` $\omega_\ell$, `+187` $\sigma_{r,\ell}$) and constraints similarly (`136 -> ~510`), keeping binary (`43`) and integer (`43`) counts identical.

### 2.3 Arm D (`arm_d_hard_box_4p5kcal_5pctnutr`) — Accurate Labeling Verified
- Enforces hard box constraints $a_r^\top q + \rho_r (d_r^{\text{U1}})^\top q \le b_r$ where $d_r^{\text{U1}} = |\mathbf{1}^\top \tilde{a}_r|$ (actually `d_u1` uses per-food scaling derivative $|a_r^\top|$ restricted to uniform food scale!) with $\rho_r = 0.045$ on energy rules and $\rho_r = 0.050$ on non-energy rules (`ARM_D_ENERGY_RHO = 0.045`, `ARM_D_OTHER_RHO = 0.050`).
- Labeling is completely honest (`4p5kcal_5pctnutr`, never misleadingly claiming uniform 5% energy box).
- **Hard-Box Infeasibility Proof:** Hard box constraints rendered `17/300` solves `status=2` infeasible (`283/300 = 94.33%` nominal valid vs `299/300 = 99.67%` for `Arm C`, Holm $p_{\text{adj}} = 0.0453$), validating why soft bottleneck+sum slack (`Arm C`) is strictly necessary to preserve nominal plan availability.

---

## 3. Weak Dominance, Atwater Coherency & Exactness Audits

1. **Exact Weak Dominance ($D^{\text{U2}} \ge D^{\text{U1}}$, NOT strict):**
   - For coupled linear constraints (e.g. AMDR $a_r = \alpha_{\text{lo}} a_E - c_k a_k$, where entries can take mixed signs across macro vs kcal!), under $U_1$ (one scalar shock $\delta_i$ per food $i$), each food's combined contribution scales by $\delta_i$, giving $|a_{r,i}| q_i$ as well when $i$-th food shock is free! Wait: inside $U_1$, all nutrients in food $i$ share $\delta_i$, so the $i$-th perturbation is $\delta_i a_{r,i} q_i$ (worst-case summed over $i$ is $\sum_i \rho |a_{r,i}| q_i$), **EXCEPT** under $U_2$ (cell-independent $\delta_{k,i}$ per food-nutrient cell), e.g., in coupled rule $\alpha_{\text{lo}} a_{E,i} - c_k a_{k,i}$, protein and energy shock independently: worst-case sensitivity is $\alpha_{\text{lo}} a_{E,i} + c_k a_{k,i} \ge |\alpha_{\text{lo}} a_{E,i} - c_k a_{k,i}|$!
   - Across non-coupled single-nutrient rows ($a_r = \pm F_k$), $d^{\text{U2}}_{r,i} = |a_{r,i}| = d^{\text{U1}}_{r,i}$ (equality holds). Across coupled rows, triangle inequality guarantees $d^{\text{U2}}_r \ge d^{\text{U1}}_r$ componentwise, implying $\rho_{\min}^{\text{U2}}(q) \le \rho_{\min}^{\text{U1}}(q)$. Verified empirically: in Exp 2, `Arm C` $\rho_{\min}^{\text{U2}} = 0.047196 \le \rho_{\min}^{\text{U1}} = 0.047263$; in Exp 3 adversarial test `test_8`, $\rho_{\min}^{\text{U2}} \le \rho_{\min}^{\text{U1}}$ passes deterministically.
2. **Uncertainty Suite Validity ($U_1, U_2, U_3$):**
   - `U1`: uniform per-food scalar $\delta_i \in [-\rho, +\rho]$, $K=200$ draws.
   - `U2`: uniform per-food-nutrient cell $\delta_{k,i} \in [-\rho, +\rho]$, $K=200$ draws.
   - `U3` (Atwater-coherent): perturbs protein, carb, fat, alcohol independently with nonnegative preservation and recomputes dish energy $a_{E,i} = 4P + 4C + 9F + 7A + E_{\text{residual}}$ (where residual captures non-standard baseline catalog differences cleanly). Achieved relative dish energy shifts spanned `[-0.0546, +0.0576]` (`p05/p95: [-0.0360, +0.0358]`) at `±5%` and `[-0.1149, +0.1081]` (`p05/p95: [-0.0723, +0.0714]`) at `±10%`.
3. **Worst-Case Certified Radius vs Simulated Survival Distinction:**
   - Exact worst-case radius $\rho_{\min}^{\text{U2}}(q) = \min_{r} \frac{b_r - a_r^\top q}{(d_r^{\text{U2}})^\top q}$ measures exact $L_\infty$ hypercube safety (`0` violations anywhere in box $[-\rho, +\rho]^{d}$). Since nominal energy tolerance is $\pm 5\%$, $\rho_{\min}^{\text{U2}}$ is **mathematically upper-bounded near $\le 0.05$** unless kcal sits exactly on target ($4.72\%$ observed). Thus, `90.07%` `U2 ±10%` Monte Carlo compliance reflects **simulated interior robustness**, NOT a certified `±10%` worst-case minimax guarantee.
4. **Honest Optimization Positioning:**
   - Structurally, `Arm C` combines Bertsimas & Sim / Soyster $L_1$-dual / box sensitivity linearizations with Fischetti & Monaci (2009) *Light Robustness* (soft slack budgets $\sigma_{r,\ell}$ preserving nominal feasibility) and multi-tier bottleneck epigraph regularization ($\omega_\ell$). Originality lies in the **scale-free, domain-calibrated multi-tier nutrition formulation and empirical characterization**, NOT claiming invention of robust linear optimization or soft slack variables.
