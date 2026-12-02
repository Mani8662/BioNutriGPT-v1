# E5 solver adapter implementation report

## Historical interface mapping

Read-only `exp3_solvers.py` accepts `arm_a_nominal_current`, `arm_b_nominal_target_aware` and `arm_c_exp2_margin_robust`. E5 maps `full_A` to the first, and `full_C`, `reduced_C`, `adaptive_C` to the third. Arm B is not in E5. Shared Stage 3 `_make_sparse_constraints` sets `gamma=.10`, integer servings `q_i∈{0,1,2,3}`, selection indicators and primary calorie-deviation auxiliaries. E3 then fixes active nutrient slack to zero and appends the six AMDR rows, Na:K and fiber density. Arm C appends U2 tier shortfall/epigraph variables with `lambda_base=100`, `eta=.25`, energy radii `.025/.045`, other radii `.025/.05/.08`, weights `.50/.35/.15`. E5 did not edit any source outside its own directory.

## Implemented experimental interfaces

`prepare_full_context(...) -> FullContext` applies E3 policy and active-nutrient completeness once, preserving full eligible IDs/order, raw per-serving cells and Stage 2 envelope. It cross-checks independently reconstructed canonical `(a,d2,b,S)` rows against E3's U2 extractor.

`build_e3_matrix(context,pool_ids,arm_id) -> MatrixBundle` calls the read-only Stage 3 base builder on the pool, fixes all active slack to zero, applies exact positive and zero locks, appends coupled rows, and for C/R/D adds frozen tier variables. It never changes patient scales or constraint bounds as a function of pool size. `assert_zero_extension_equivalence` checks canonical coefficients and RHS after restricting columns. `assert_matrix_zero_extension_equivalence` compares all global base-MILP row values/bounds and base objective for a zero-extended synthetic basket; per-food linking rows differ in count by construction.

`solve_worker(..., deadline, signal_solver_start)` builds the matrix inside the child, recomputes the monotonic remaining time immediately before SciPy `milp`, and returns status, integer basket and reported objective. `watchdog_solve` applies the same worker wrapper to A/C/R/D. `execute_e5_request` starts the parent clock before preprocessing, performs inventory verification, routes pool choice, calls the common controller and charges final serialization. It fails closed unless a measured finalization reserve is explicitly supplied. **No real `milp` call was made in verification.**

## Independent verifier

`e5_verifier.FullVerifier` uses the Stage 2 dossier and full raw per-serving records, not solver slacks. It reconstructs every active nutrient upper/positive-lower canonical row, energy bounds, six AMDR rows, Na:K and fiber density with exact U2 independent-cell sensitivities. `validate_inventory` rejects missing, extra, reordered or altered rows/coefficients/scales. `verify` checks both attempted-pool and full-catalog membership, exclusions, exact locks, integer serving bounds, 4–8 dishes, category variety/servings, active nutrients and coupled rules. It computes `rho_min_u2=min_r (b_r−a_r q)/(d2_r q)` for positive sensitivity denominators after nominal acceptance, and reports the bottleneck row. A zero denominator imposes no finite-radius bound when the nominal row passes. This is a mathematical composition check, not clinical validation.

## Limits before development calibration

Synthetic parity establishes internal E5/E3 row consistency and zero-extension mechanics; it does **not** establish identical solved outcomes or HiGHS timing. Tiny real-solve parity, resource/termination telemetry, catalog hashes, unknown-allergen policy review and E4 cohort reservations are still required. `execute_e5_request` is therefore implemented but not authorized for calibration/evaluation.
