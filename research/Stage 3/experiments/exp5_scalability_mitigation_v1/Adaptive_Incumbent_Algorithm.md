# E5 adaptive expansion and incumbent retention

`e5_controller.py` is the comparator-neutral parent controller. It accepts `build_pools()`, `structural_check(pool)`, `solve(pool, allowed_seconds)`, an independent full-catalog verifier, complete canonical inventory check, full food map, target kcal, locks and an injected monotonic clock. `e5_watchdog.py` runs each solve in a disposable worker. `RequestResult` records status, returned basket/objective, actual worker-reported solver-call count, elapsed time, attempted pools, rejections, worker events and overruns. A rejected or late result cannot become the primary accepted output.

## Mathematical carryover

For nested `P1⊆P2⊆E`, a basket `q` on `P1` embeds into `P2` by zero extension. If **the same** full food coefficients, Stage 2 envelope, active rows, category rules, dietary policy and objective weights are used, its nominal constraints remain unchanged. This proves carryover of a *verified feasible basket*; it does not prove that a smaller pool contains one. Reduced-pool infeasibility must therefore trigger expansion or a reduced-pool failure label, never a full-catalog infeasibility claim.

Maintain an external parent-owned incumbent bank. For each solver basket, check membership in both the attempted pool and full eligible catalog, exact locks including zero, integer servings, dietary/exclusion rules, 4–8 dishes, category variety and serving bounds, all active zero-slack nutrient rules, energy, AMDR, Na:K and fiber against the original Stage 2 envelope. Require the complete independent canonical row inventory. Reconstruct the frozen Arm C objective using full-catalog coefficients (or the historical Arm A objective for A). Accept only if verified and its score improves the retained score. A solver objective above the basket minimum can reflect nonminimal auxiliaries; one below it is inconsistent. This is external retention, **not** a MIP warm start.

```text
response_deadline := request_start + B     # B=5 s for all arms
worker_cutoff := response_deadline - frozen_finalization_reserve
pools := deterministic nested prefixes ending in E
best := NONE; calls := 0
for pool in pools:
    if now >= response_deadline: return deadline failure
    if structural_check(pool) fails: log skip; continue
    allowance := min(frozen stage slice, worker_cutoff-now)
    if allowance <= 0: break
    result := watchdog_solve(pool, allowance)  # process includes matrix build/IPC
    calls += result.solver_start_events
    if now >= response_deadline: return deadline failure
    if now >= worker_cutoff: quarantine late candidate; break
    if result has basket and full independent verifier accepts it:
        score := reconstructed full Arm C objective
        if score < best.score: best := copy(basket, score, pool, hashes)
if best exists and final independent check/serialization completes before response_deadline:
    return best, calls, telemetry
return classified failure, calls, telemetry
```

The provisional schedules are `(80,160,E)` and `(160,320,E)` at the 670-food calibration catalog, each at most three solves. The first valid basket may be returned if time runs out before expansion; expansion triggers and time slices must be frozen after development. The skeleton currently attempts every scheduled pool with positive remaining time, retaining the best verified candidate. There is no basis to call this globally optimal.

**Acceptance criteria:** retained score is nonincreasing across accepted candidates; later worse, corrupted, excluded, fractional, interrupted or worker-late results never replace it; structural skips do not count as solver calls; every returned basket passes a final independent check before the response deadline; all no-plan paths record a specific failure class. The process watchdog exists, but OS timing prevents a hard real-time guarantee without measured reserve/overrun evidence.
