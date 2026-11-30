# Stage 2 Mathematical & Methodological Audit — Counterfactual Nutrient Optimization

- **Audit Date:** `2026-11-30`
- **Primary Source Audited:** `Less Data/Stage 2/stage2_counterfactual_engine.py`, `Less Data/Stage 2/nutrient_rule_policy.py`
- **Verification Reports Audited:** `Stage2_Joint_Constraint_Repair_v1.md`, `Stage2_Ablation_v2_Results.md`, `Stage2_Comparison_Study_v2.md`, `Stage2_Cross_Model_v1_Results.md`, `Stage2_Stability_Repaired_v1_Results.md`, `Stage2_Stage3_Translation_Audit_v2.md`

---

## 1. Mathematical Formulation Verified (`stage2_counterfactual_engine.py:772–1077`)

### 1.1 Stage 2a — Differentiable Risk-Guided Search (`_run_counterfactual_optimization`)
Given frozen patient vector $x \in \mathbb{R}^{87}$ (`BIO_COLS` + `DIET_RAW_COLS` + derived + lifestyle + demographics), hold anthropometry, age, lifestyle, and serum lipids fixed while optimizing additive nutrient delta $\delta N \in \mathbb{R}^{39}$ over $50$ Adam iterations ($\text{lr} = 0.05$):
$$n_{\text{cand}} = n_0 + \delta N, \qquad \tilde{x}(\delta N) = \texttt{normalize\_torch}(\texttt{recompute\_ratios}(x, n_{\text{cand}}))$$
Notice `_normalize_torch` preserves gradients cleanly via exact `log1p`, quantile clipping, scaler standardization, and straight-through `1e-6` rounding (`L424–426`). The exact Step-0..49 loss is:
$$\mathcal{L}(\delta N) = 2 p_{\text{CVD}} + 2 p_{\text{diabetes}} + p_{\text{obesity}} + 50 \sum_{j} \max(0, p_j - p_{j,0}) + 0.001 \|\delta N\|_2^2 + B(n_{\text{cand}}; l, u)$$
followed by box clipping `n_target = clamp(n_0 + delta_N, l, u)`.

### 1.2 Stage 2b — Coupled Convex Quadratic Projection (`_project_to_joint_feasible_polytope`)
Box clamping alone satisfies per-nutrient bounds $[l_k, u_k]$ while violating coupled linear rules (`4P + 4C + 9F + 7A ≈ KCAL` and AMDR/Na-K/fiber ratios). The repaired engine solves:
$$\min_{x \in \mathbb{R}^{39}} \frac{1}{2} \sum_{k=1}^{39} \left(\frac{x_k - n_{\text{target}, k}}{S_k}\right)^2 \quad \text{s.t.} \quad l_{\text{tight}} \le x \le u_{\text{tight}}, \quad A_{\text{ub}} x \le b_{\text{ub}}$$
using `DAILY_REFERENCE_SCALES` ($S_k$) and a **two-stage solver architecture**:
1. **HiGHS Linear-Feasibility Witness (`scipy.optimize.linprog`):** Certifies non-emptiness of the joint linear polytope and supplies a strictly feasible initial point $x_0$ ($\text{max residual} \le 10^{-6}$). If `lp.status == 2`, raises `Stage2InfeasibleConstraintsError` without fabricating a target.
2. **SLSQP Quadratic Refinement (`ftol = 1e-12`, `maxiter = 500`):** Refines $x^*$ from $x_0$. If SLSQP fails or violates $\le 10^{-6}$ tolerance after clipping, returns the checked HiGHS witness $x_0$ explicitly tagged `feasible_lp_fallback` (`minimum_distance_not_established`).
- **Minor Theoretical Caveat:** Because weights $w_k = S_k^{-2} > 0$, the QP is **strictly convex** over a compact polytope (`guaranteed unique global minimum`). SLSQP is an active-set SQP method (`numerical solver`, not an algebraic KKT optimality certificate), though with `ftol=1e-12` and feasible start $x_0$, it practically finds the unique Euclidean weighted projection cleanly.

---

## 2. Component Ablations & Engineering Trade-Offs Verified

### 2.1 Joint Constraint Repair Regression (`N=32`) & Full Ablation (`N=100`, `600` tasks)
- Repair eliminated **28/32 calorie-envelope violations** (`3/32 -> 25/32` full acceptance; remaining `7` blocked purely by the Stage 1 score gate $\Delta p_j \le 0.0015$).
- **Component Ablation Verdict (`Stage2_Ablation_v2_Results.md`):**
  - **Joint Projection Removal (`variant_4`):** Catastrophic collapse of numerical feasibility from **`100/100 (100.0%)` to `8/100 (8.0%)`** (`-55.00 pp [-65.00, -45.00]` overall acceptance, Holm $p_{\text{adj}} = 2.78 \times 10^{-16}$), with unprojected energy errors exceeding `400+` kcal. **Strongest Stage 2 algorithmic contribution.**
  - **Model Objective Removal (`variant_1`):** Drops overall acceptance from `62/100` to `49/100` (`-13.00 pp [-20.00, -7.00]`, Holm $p_{\text{adj}} = 9.77 \times 10^{-4}$) while staying closer to baseline intake (`L1 -1.1412`).
  - **Change Penalty Removal (`variant_2`):** Acceptance unaffected (`64/100`, Holm $p_{\text{adj}} = 1.00$), but increases normalized dietary drift by `+0.9164 [+0.6847, +1.1650]`.
  - **Barrier Penalty Removal (`variant_3`):** No significant acceptance benefit (`65/100` vs `62/100`, Holm $p_{\text{adj}} = 0.75`). Post-Adam clamping + joint projection absorb boundary enforcement.
  - **Sequential Filters 1–3 Removal (`variant_5`):** Bit-for-bit identical output (`62/100`, diff `0.0000`) because joint projection already enforces Filter 1–3 constraints within `1e-6`. Should be retained as defense-in-depth validation rather than marketed as an independent transform.

---

## 3. Critical Scientific Vulnerabilities & Guardrails Against Overclaiming

1. **Self-Referential Model-Score Gate (`Stage2_Comparison_Study_v2` & `Stage2_Cross_Model_v1`):**
   - Model-guided search outperforms minimum-change projection (`77/100` vs `70/100`, exact $p = 0.0391$) and rules-only (`48/100`) on **BioNutriGPT's own** calibrated score gate ($\Delta p \le 0.0015$).
   - **Cross-Model Disagreement (`N=100`, 600 candidate vectors):** When frozen proposals generated by BioNutriGPT (`variant_0`) are rescored blindly by independent families:
     - **BioNutriGPT:** Diabetes $\Delta p = -0.0098 [-0.0143, -0.0054]$, Gate Pass `62/100` (`62%`).
     - **CatBoost:** Diabetes $\Delta p = \mathbf{+0.0132\,[+0.0061, +0.0207]}$ (`38 dec / 62 inc`, Gate Pass `42/100`) — mean diabetes risk prediction **increases** under tree scoring! Even on BioNutriGPT-accepted `n=62`, CatBoost Gate Pass is only `35/62` (`56.5%`, Diabetes $\Delta p = +0.0031 [-0.0044, +0.0113]$).
     - **FT-Transformer:** Diabetes $\Delta p = -0.0024 [-0.0113, +0.0067]$ (CIs cross zero, Gate Pass `53/100`), though obesity (`-0.0345`) and CVD (`-0.0083`) align directionally.
   - **Audit Mandate:** Stage 2 must explicitly state that risk-score drops reflect neural surrogate surface traversal — **not causal health benefit or universal risk reduction**.
2. **Local Instability Under 1% Input Scaling (`Stage2_Stability_Repaired_v1`, `N=100`, 800 tasks):**
   - Exact identical repeats match bit-for-bit (`0.0000` delta), **but** `±1%` dietary perturbations produced large isolated micronutrient jumps (B2 `2.7169 -> 1.2920 mg`; B12 `5.3191 -> 2.8101 µg`) already present right after Adam+clipping before projection. Serum lipid `±5%` perturbations crossed discrete `p = 0.5` clinical routing thresholds in `6/100` (`-5%`) and `5/100` (`+5%`) profiles, raising `L1` displacement `4.1x–5.7x` (`0.89–1.39` vs `0.22–0.24`) and shifting energy budgets up to `500 kcal`.
3. **Downstream Stage 2 -> Stage 3 Translation Limits (`Stage2_Stage3_Translation_Audit_v2`, `900` records):**
   - End-to-end differences (`231/300` model-guided vs `209/300` min-change vs `144/300` rules-only; `+7.33 pp [2.00, 13.33]`) are driven **almost entirely by upstream Stage 2 gate acceptance** (`231/231` vs `209/210`), with virtually identical Stage 3 feasibility (`298/300`, `297/300`, `298/300`). Per-mode Stage 3 tests did not survive 9-test Holm adjustment ($p_{\text{adj}} \ge 0.0645$). And because point targets $T_k$ were ignored in Stage 3 `Arm A` and later penalized in `Arm B` at the cost of perturbation survival (Exp 2), Stage 2's true downstream value lies in generating **jointly coherent bounds**, while `Arm C` adds the missing robust food-space protection.
