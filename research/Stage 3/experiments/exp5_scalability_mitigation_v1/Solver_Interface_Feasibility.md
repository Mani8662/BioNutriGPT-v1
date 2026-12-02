# E5 solver interface feasibility

## Existing interfaces inspected

`research/Stage 3/experiments/exp3_catalog_scalability_v1/exp3_solvers.py` calls `stage3_milp_solver._make_sparse_constraints(..., gamma=0.10, dietary_mode=..., allow_zero_dairy=False)` and appends the E3 Arm C U2 tier variables/rows. Its frozen Arm C parameters are `lambda_base=100.0`, `eta=0.25`; `mip_rel_gap` and `presolve` are inherited from E3. `validate_basket_scalar` supplies an existing scalar check. `research/Stage 3/experiments/exp2_robust_margin_milp_v1/exp2_solvers.py` supplies the original Arm C design. These may be imported **read-only** by an E5 adapter. Do not edit shared solver or production modules.

The adapter must expose:

```python
@dataclass(frozen=True)
class FrozenRequest:
    participant_id: int
    dietary_mode: str
    catalog_hash: str
    stage2_hash: str
    eligible_food_ids: tuple[str, ...]
    canonical_row_hash: str
    arm_id: str

def prepare_full_request(request: FrozenRequest) -> FullContext: ...
def build_arm_matrix(context: FullContext, pool_ids: tuple[str,...], arm_id: str) -> MatrixBundle: ...
def solve_matrix(bundle: MatrixBundle, time_limit_seconds: float) -> SolverResult: ...
def verify_full_basket(context: FullContext, basket: Mapping[str,int]) -> Verification: ...
```

`FullContext` retains the full eligible `Food` map, all frozen Stage 2 targets/bounds, canonical E2 scale and U2 row arrays, category rules and policy flags. Matrix build may zero/fix omitted food variables or slice columns, but **must not** renormalize nutrient coefficients, bounds, objective weights or plate rules by pool size. Compare hashes for full and reduced matrices after expanding to full dimensions. The independent verifier must reconstruct totals from raw food records, not trust solver slack or rounded output.

The current `e5_core`, `e5_objective`, `e5_controller` and `e5_cohort_plan` are pure experimental skeletons. They deliberately do not import SciPy, HiGHS or production Stage 3. No real solver adapter, watchdog or full nominal verifier has been implemented. Integration is therefore **not ready for E5 calibration or evaluation**.

SciPy `milp` does not expose an initial MIP-solution argument in the inspected E3 call. Do not claim a native warm start. If `highspy` is explored later, first pin its installed version and prove the API on a tiny development matrix; run matched cold `highspy` on identical matrices and deadline. This optional path is outside the four frozen E5 arms.

**Acceptance criteria for a future adapter:** exact row/column identity checks versus E3 at full E; fixed policy and solver options; no filtered food reappears; scalar independent verifier rejects corrupted baskets; objective reconstructor agrees with an independently reconstructed E3 objective on tiny synthetic cases; all calls pass through the common deadline wrapper. Solver integration tests are intentionally deferred by this task.
