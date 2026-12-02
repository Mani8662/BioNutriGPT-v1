# E6 matched initial and revision objective

Let q_i be 0–3 whole servings; z_i = 1(q_i>0), with z_i ≤ q_i ≤ 3z_i. Let F_ki be nutrient k per serving, T the Stage 2 kcal target, c_i the frozen food selection cost and P the preferred-food set. Let p_i be the accepted previous quantity, including foods now excluded from the candidate set. All arms use:

    J_base(q) = Σ_i max(0, 0.10 c_i - 0.08 1{i∈P}) z_i
                + 150/max(T,1) |Σ_i F_kcal,i q_i - T|
                + 0.35 Σ_{i∈union(previous,eligible)} |q_i - p_i|.

For an initial plan the previous-plan term is zero. For a revision it is fixed at 0.35. Excluded foods have q_i=0 and contribute the constant 0.35 p_i to the complete revision objective. The historical Stage 3 reduced matrix omits that constant because it cannot change the argmin; E6's independent reconstruction reports it and compares solver objective after adding the same constant. The selected-food preference discount and zero-slack active nutrient bounds remain identical across optimizers and routers.

Nominal A/C minimize J_base. Robust B/D minimize J_base plus the frozen Arm C epigraph objective, with canonical rows a_r q≤b_r, independent-cell U2 sensitivity d2_r, positive scale S_r, sigma_{r,l} ≥ max(0,(a_r q+rho_{r,l}d2_r q-b_r)/S_r), and w_l ≥ sigma_{r,l}. The added minimum fixed-q cost is:

    100 Σ_l omega_l [max_r sigma_{r,l} + 0.25 Σ_r sigma_{r,l}],

where omega=(.50,.35,.15), energy radii=(.025,.045), other-row radii=(.025,.050,.080). This preserves E2/E3 frozen lambda, eta, relative weights and radii. Do not silently replace the robust term with an empirical draw score. No E5 candidate reduction belongs in the primary factorial.

Hard feasibility is common: complete active nutrient data, zero active slack, Stage 2 bounds, 0.95T–1.05T, 4–8 dishes, each category's dish and serving bounds, dietary restrictions, known-allergen exclusions, exact locks, 4/4/9 AMDR, fiber ≥.014 kcal, Na−rK≤r with r=baseline Na/(baseline K+1), and any requested revision cap or placement. Unknown allergen metadata is reported as uncertainty. A missed meal-placement requirement is a failed proposal even when the daily basket is valid.

Experimental interfaces: OptimizerAdapter.initial(arm, stage2, catalog, restrictions, budget_seconds) and .revision(arm, stage2, catalog, state, restrictions, budget_seconds) delegate to injected solver functions. reconstruct_objective(q, previous, foods, T, preferred, canonical_rows, optimizer) independently computes all parts, including excluded previous foods. verify_plan(...) checks scalar hard rules. Actual E3 matrix parity with revision variables, objective and reported auxiliary values remains a bounded integration gate; pure tests cannot establish it.
