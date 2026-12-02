# E5 adaptive expansion and incumbent retention

`e5_controller.py` is a pure controller skeleton. It accepts `build_pools() -> Sequence[Sequence[food_id]]`, `structural_check(pool) -> None`, `solve(pool, allowed_seconds) -> SolverResult`, `independent_verify(basket) -> bool`, a full eligible food map, canonical rows, target kcal and an injected monotonic clock. `SolverResult(status_code, basket, claimed_objective, message)` may contain an incumbent even on a solver time limit. `RequestResult` records status, returned basket/objective, solver-call count, elapsed time, attempted pool sizes and rejections. A rejected or late result cannot become the primary accepted output.

## Mathematical carryover

For nested `P1⊆P2⊆E`, a basket `q` on `P1` embeds into `P2` by zero extension. If **the same** full food coefficients, Stage 2 envelope, active rows, category rules, dietary policy and objective weights are used, its nominal constraints remain unchanged. This proves carryover of a *verified feasible basket*; it does not prove that a smaller pool contains one. Reduced-pool infeasibility must therefore trigger expansion or a reduced-pool failure label, never a full-catalog infeasibility claim.

Maintain an external incumbent bank. For each solver basket, independently check integer servings, IDs, dietary/exclusion rules, 4–8 dishes, category serving bounds, all 30 active zero-slack nutrient rules, energy, AMDR, Na:K and fiber against the **full eligible catalog** and original Stage 2 envelope. Reconstruct the frozen Arm C objective using full-catalog coefficients. Accept only if verified and its score improves the retained score. The solver's claimed objective is a consistency check, not the ranking authority. This is external retention, **not** a MIP warm start.

```text
deadline := monotonic_now() + B            # B=5 s for all arms
pools := deterministic nested prefixes ending in E
best := NONE; calls := 0
for pool in pools:
    if now >= deadline: return deadline failure
    if structural_check(pool) fails: log skip; continue
    allowance := min(frozen stage slice, deadline-now-verification_reserve)
    if allowance <= 0: break
    calls += 1
    result := solve(pool, allowance)        # watchdog is an integration requirement
    if now >= deadline: quarantine late result; return deadline failure
    if result has basket and full independent verifier accepts it:
        score := reconstructed full Arm C objective
        if score < best.score: best := copy(basket, score, pool, hashes)
if best exists and final independent check completes before deadline:
    return best, calls, telemetry
return classified failure, calls, telemetry
```

The provisional schedules are `(80,160,E)` and `(160,320,E)` at the 670-food calibration catalog, each at most three solves. The first valid basket may be returned if time runs out before expansion; expansion triggers and time slices must be frozen after development. The skeleton currently attempts every scheduled pool with positive remaining time, retaining the best verified candidate. There is no basis to call this globally optimal.

**Acceptance criteria:** retained score is nonincreasing across accepted candidates; a later worse, corrupted, excluded, fractional or late result never replaces it; structural skips do not count as solver calls; every returned basket passes a final independent check before the deadline; all no-plan paths record a specific failure class. A forceful process watchdog is required before a *strict* five-second claim.
