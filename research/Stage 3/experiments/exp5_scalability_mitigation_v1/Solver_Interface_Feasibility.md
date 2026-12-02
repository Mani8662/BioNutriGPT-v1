# E5 solver interface feasibility

## Existing interfaces inspected

`research/Stage 3/experiments/exp3_catalog_scalability_v1/exp3_solvers.py` calls `stage3_milp_solver._make_sparse_constraints(..., gamma=0.10, dietary_mode=..., allow_zero_dairy=False)` and appends the E3 Arm C U2 tier variables/rows. Its frozen Arm C parameters are `lambda_base=100.0`, `eta=0.25`; `mip_rel_gap` and `presolve` are inherited from E3. `validate_basket_scalar` supplies an existing scalar check. `research/Stage 3/experiments/exp2_robust_margin_milp_v1/exp2_solvers.py` supplies the original Arm C design. These may be imported **read-only** by an E5 adapter. Do not edit shared solver or production modules.

The implemented experimental adapter now exposes:

```python
def prepare_full_context(stage2_input, food_rows, dietary_mode, *, policy="standard",
                         allow_zero_dairy=False, excluded_ids=frozenset(),
                         locked_quantities=None, preferred_ids=frozenset()) -> FullContext: ...
def build_e3_matrix(context: FullContext, pool_ids, arm_id) -> MatrixBundle: ...
def solve_worker(context, pool_ids, arm_id, *, deadline, signal_solver_start) -> SolverResult: ...
def execute_e5_request(stage2_input, food_rows, dietary_mode, arm_id, **options) -> RequestResult: ...
FullVerifier(...).validate_inventory(canonical_rows)
FullVerifier(...).verify(basket, attempted_pool=None) -> VerificationResult
```

`FullContext` retains the full eligible `Food` map, all frozen Stage 2 targets/bounds, canonical E2 scale and U2 row arrays, category rules and policy flags. Matrix build may zero/fix omitted food variables or slice columns, but **must not** renormalize nutrient coefficients, bounds, objective weights or plate rules by pool size. Compare hashes for full and reduced matrices after expanding to full dimensions. The independent verifier must reconstruct totals from raw food records, not trust solver slack or rounded output.

`e5_solver_adapter.py` imports E3 and production Stage 3 **read-only**, builds full A/C or reduced C matrices with the same base constraints, active zero slack, coupled rules and frozen U2 tiers, and recalculates the remaining monotonic time immediately before `milp`. `e5_verifier.py` independently reconstructs complete canonical rows, nominal food/category/nutrient/coupled checks and exact U2 sensitivities/radius. `e5_watchdog.py` gives all arms the same experimental process boundary. The synthetic tests build matrices and verify zero extension without invoking `milp`. Real small-solve adapter parity, watchdog reserve measurement and full integration remain **unverified**, so calibration/evaluation are still blocked.

SciPy `milp` does not expose an initial MIP-solution argument in the inspected E3 call. Do not claim a native warm start. If `highspy` is explored later, first pin its installed version and prove the API on a tiny development matrix; run matched cold `highspy` on identical matrices and deadline. This optional path is outside the four frozen E5 arms.

**Acceptance criteria before execution:** exact full A/C row/column and objective parity against historical E3 on controlled tiny cases; fixed policy and solver options; no filtered food reappears; scalar independent verifier rejects corrupted baskets; objective reconstructor agrees with E3 auxiliaries; all arms use the same watchdog. These real-solve integration checks are intentionally deferred by this task.
