# Frozen Arm C objective reconstruction

`e5_objective.py` implements a pure basket-level reconstruction of the E2/E3 Arm C objective. Freeze `gamma=0.10`, `lambda_base=100.0`, `eta=0.25`, tier weights `(0.50,0.35,0.15)`, energy radii `(0.025,0.045)` and other-row radii `(0.025,0.050,0.080)`. Use the **full eligible catalog**, original Stage 2 envelope and E2 `scale[r]` for every candidate regardless of the pool that produced it. Do not infer a new scale from the selected subset.

For basket `q_i∈{1,2,3}` on selected dishes and `z_i=1(q_i>0)`, energy `K=Σ_i kcal_i q_i`, target `T`, canonical rows `(a_r,b_r,d2_r,S_r)`, define

`sigma[r,l](q)=max(0,(Σ_i (a[r,i]+rho[r,l] d2[r,i])q_i-b_r)/S_r)`.

For each tier `l`, let `W_l=max_r sigma[r,l]` and `H_l=Σ_r sigma[r,l]`; energy rows are present only in tiers 1 and 2. Then

`J_C(q)=0.10 Σ_i cost_i z_i + (150/max(T,1))|K-T| + 100 Σ_l weight_l (W_l+0.25 H_l)`.

This minimizes continuous slack/epigraph variables analytically for a *fixed* basket, because all their objective coefficients are positive. It is valid for comparing verified baskets even when the solver terminates with a gap or time limit. A solver incumbent can report a **higher** objective if its auxiliary variables are feasible but nonminimal. `compare_reported_objective` accepts that basket, records `nonminimal_auxiliary_objective`, and ranks it by reconstructed `J_C`. A nonfinite report or one **below** the analytical minimum beyond tolerance (`1e-5 × max(1,|J_C|)`) is inconsistent and rejected. Never compare a reduced-pool objective computed with altered rows or normalization. `ObjectiveBreakdown` records selection, energy deviation, tier maxima and tier sums separately for audit.

Historical E3 Arm A is `arm_a_nominal_current`, not target-aware Arm B. For active zero-slack plans its objective is `J_A=0.10 Σ_i cost_i z_i+(150/max(T,1))|K−T|`. The parent bank uses this Arm A score only for A, and full `J_C` for C/R/D.

**Input checks:** finite positive `T`, nonempty basket, IDs in full eligible map, integral servings 1–3, complete finite kcal, complete canonical coefficients, positive scales. Full *feasibility* is a separate independent check; a low `J_C` cannot license an infeasible basket.

**Acceptance criteria:** compare synthetic manually calculated cases; basket score invariant to pool of origin and food ordering; later worse score cannot replace an earlier verified incumbent; corrupted claimed objective and missing row coefficient are rejected. Before benchmark, cross-check against a tiny E3 matrix and explicit slack/epigraph values without modifying E3.
