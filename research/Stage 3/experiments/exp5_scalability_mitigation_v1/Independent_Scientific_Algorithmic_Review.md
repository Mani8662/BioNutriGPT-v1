# Independent scientific and algorithmic review of E5

Date: 2026-12-02. Scope: read-only review of the E5 protocol, E3 report, catalog builder, solver, experiment matrix and the production Stage 3 solver. No E5 implementation or benchmark was run. E4 work, frozen outputs and production were left untouched.

## Decision

E5 is a plausible response to the E3 scalability failure, but **its present protocol is not yet executable as a fair five-second comparison**. Candidate reduction can make a MILP smaller; it can also remove the only useful food combination. Adaptive expansion can rescue a failed small pool; repeated model construction can consume the deadline. The benefit, if any, is an empirical question. The primary E5 claim should remain the failure-inclusive, paired difference between adaptive Arm C and full-catalog Arm C at the 670-record catalog under the *same total request deadline*. Do not promise an improvement.

### Verified from existing artifacts

- E3's 670-record catalog contains **664 solver-ready** foods. Under a five-second **HiGHS call** limit, Arm C produced nominally valid plans in **114/300 (38.00%)** participant-mode cases and **24.37%** unconditional U2 ±10% simulated compliance; full Arm A achieved **238/300 (79.33%)** and **30.92%**. These are E3 findings, not E5 measurements (`exp3.../Report.md`, `tables_publication.md`).
- E3 verified **2,863** nested feasibility carryover checks without a mathematical failure. This shows that a valid plan on an earlier nested catalog can remain feasible in the larger catalog under the same rules; it does not establish that every 670-food case is feasible or that any proposed reduced set will contain a feasible plan.
- E3's `exp3_solvers.py` starts its total timer before structural checks and matrix construction but passes `time_limit=5.0` to `scipy.optimize.milp` only after construction. Its 670-food Arm C **solver wall-time median/p95** were **5,716/6,736 ms**, and **mean time to verified result** was **6,224 ms** (`tables_publication.md`; metric mapping confirmed in `generate_exp3_report.py`). E3's actual sequential wall time was **28,230.8 s** for a summed solver budget of **27,700 s**. E5's strict five-second request endpoint is therefore a *new timing protocol*, not directly comparable numerically with E3's success rates.
- E3's solver filters foods with missing active nutrients and applies dietary policy before forming the MILP; it records solver status, incumbent presence, nominal validity and total verified time. Its catalog builder documents strict USDA/INDB inclusion, food categories and portion weights. These pieces can be reused read-only.

### Proposed hypothesis requiring E5 data

A medium-sized, nutritionally diverse subset may yield an early valid Arm C incumbent; later expansion may improve the objective while preserving that incumbent. At 670 records, this could improve unconditional simulated compliance primarily by reducing no-plan/time-limit failures. A harmful alternative is that ranking removes complementary foods needed for a micronutrient lower bound or for coupled AMDR/Na:K/fiber constraints, producing more failures or less robust accepted plans. Both mechanisms must be measured.

## 1. Candidate selection and nutrient coverage

Define the *full eligible set* E **after** exactly the same documented dietary, missing-active-nutrient, allergen and user-exclusion filters for all arms. Freeze its hash and order. Let the canonical nominal constraints be `a_r q <= b_r`, and Arm C's U2 coefficients `d2_ri = sum_k |c_rk| F_ki`. For each food, calculate the complete normalized profile `(a_ri/S_r, d2_ri/S_r)` across active upper/lower nutrients, energy, three AMDR bands, Na/K and fiber density. Simple per-nutrient maxima are insufficient: high potassium can come with high sodium, and high protein can disrupt energy balance. The robust row coefficient `a_ri + rho*d2_ri` is useful for candidate ranking, but **never** replaces the actual MILP constraints.

Recommended deterministic subset policy: retain every eligible frozen C0 food as a *core* when present; retain any explicitly locked or preferred food according to the same full-catalog request semantics; then allocate configurable category slots for complementary new foods. Within each category, include foods favorable to both directions of every active row (smallest/largest signed normalized coefficients as applicable), foods with low robust penalty relative to useful nutrient contribution, and foods that add diversity not already represented by near-duplicates. Resolve ties by stable food ID and source hash. A fixed quota for rare required categories prevents a globally high score from selecting only cereals or vegetables. The calibration grid should vary pool size and category quota, not learn an opaque ranking from the evaluation cohort.

**Correction:** the phrase “nutrient-coverage-aware candidate selection” needs a measurable definition. Publish per-row coverage: whether the pool retains at least one food among the top `k` helpful foods for each lower and upper canonical row, category counts, source diversity, and the fraction of E3 valid baskets whose foods survive selection (retrospective diagnostic only). These are diagnostics, not proofs of feasibility. A reduced pool P imposes `q_i=z_i=0` for `i in E\P`; therefore `X(P) subseteq X(E)`. It is *not* safe variable elimination. Keep all 30 active nutrients and every plate/coupled rule unchanged.

One reproducible ranking design, to be frozen after development, is:

```text
For each eligible food i and canonical row r:
    g[r,i] = (a[r,i] + rho[r]*d2[r,i]) / S[r]
    rank foods by ascending g[r,i], with stable food-ID tie break
Start P with eligible C0 anchors, user-required foods and minimum category quotas.
For every row r, mark its top-k favorable foods as a coverage target.
While |P| < frozen pool size:
    add the eligible food covering the largest weighted number of uncovered
    (row, category) targets; break ties by source diversity, then food ID.
Record uncovered rows and category/source diversity; expand if needed.
```

For all canonical `<=` rows, a smaller robust coefficient is favorable *for that row*; this is why the same score handles lower bounds after sign reversal. Weights may give rare micronutrient lower bounds more coverage priority, but must be specified before evaluation. This is a **set-cover heuristic**, not a feasibility certificate: simultaneous constraints can require complementary foods that rank poorly in isolation. Therefore keep nested expansion and full independent verification.

## 2. Adaptive expansion and incumbent retention

Use a nested deterministic sequence `P1 subset P2 subset E` at 250/670 records; at the 49-record catalog the reduced/adaptive methods should identify an identity/no-op condition, with its selection and verification overhead still measured. Candidate sizes are calibration parameters, not facts. A minimal candidate grid at the maximum catalog is two fixed first-pool sizes (for example 80 and 160 eligible foods, including the C0 core) and two adaptive schedules using the same ranking. These examples require a development pilot for structural feasibility and timing; freeze final values before evaluation.

An incumbent from P1 maps into P2 or E by setting newly added servings to zero. This preserves nominal feasibility **only if** food coefficients, normalization, category rules, patient envelope, exclusions and active-nutrient definitions are identical. The solver must not silently normalize by the current subset or change allowed dairy/plate policy. Independently verify the full-catalog basket before retaining it; then reconstruct the *same frozen Arm C objective* on the full food list. Retain the valid incumbent with the lowest reconstructed Arm C objective. A later solver timeout, invalid candidate or larger objective cannot erase an earlier verified result. Do not report the retained plan as a solver warm start: it is external selection among solved candidates.

If a user lock or preference names a food missing from the candidate pool, include it before solving or return an explicit policy conflict. A known allergen exclusion cannot be overridden by ranking. Unknown allergen metadata must not be treated as “allergen-free.” If an early pool violates minimum category counts, expand before calling HiGHS and log the structural failure. If all pools yield no verified plan, return a failure, not an unchecked fallback.

### Proposed controller pseudocode

```text
deadline = monotonic_now() + 5.0 seconds
E = apply_frozen_full_catalog_filters(request)
P1, P2 = deterministic_nested_ranked_pools(E, request, frozen_policy)
best = NONE
for P in [P1, P2, E]:
    remaining = deadline - monotonic_now()
    if remaining <= reserved_verification_and_serialization_time: break
    if category_structure_impossible(P): log_and_continue
    build exactly the frozen C MILP on P
    remaining = deadline - monotonic_now()
    if remaining <= reserve: break
    give HiGHS at most the prespecified slice of remaining time
    if a candidate is returned:
        check integer servings, all full-catalog nominal rows, exclusions,
        category rules, food IDs, complete active nutrients, and C objective
        if verified and (best is NONE or objective < best.objective): best = candidate
    if expansion rule says stop or deadline is near: break
if best exists and final independent verification finishes before deadline:
    return best with full telemetry
return explicit no-plan/deadline failure
```

The expansion rule must be frozen (for example expand after structural failure, no verified incumbent, or a verified incumbent above a prespecified objective threshold). Do not use evaluation outcomes to change it. If a valid P1 plan is returned early, the method may skip an expensive full solve; record the pool and objective. The full-catalog pass is optional within the deadline, not a guaranteed third solve.

## 3. Deadline semantics and failure handling

Start one monotonic clock **before** eligibility filtering, candidate ranking and matrix construction. Stop it after independent verification and serialization of the result. Use `remaining = deadline - now` at every transition. Reserve a measured verification margin; if insufficient, stop solving and validate the retained incumbent. Report a request as on time only if verified before the deadline. A plan completed after five seconds is a *deadline failure* for the primary endpoint, even if nutritionally valid. Preserve its late result separately for diagnostics.

**Critical implementation risk:** SciPy's `milp(time_limit=...)` limits HiGHS, not the Python preparation or final checks, and E3 demonstrates total runtime over five seconds. A strict wall deadline cannot be guaranteed by a synchronous in-process call if the solver overruns its limit. Test a worker/process watchdog or explicitly downgrade the claim to “best-effort five-second target.” If using a watchdog, include worker startup/IPC in the clock and ensure forced termination cannot corrupt the retained incumbent. Apply the *same* deadline wrapper and hardware policy to full A, full C, reduced C and adaptive C. Log deadline overshoot, reason, CPU/wall time, number of internal solves and memory.

Do not assume `scipy.optimize.milp` accepts an initial MIP solution. Native `highspy` warm starts are an optional separate exploratory arm only after API/version proof, with a cold-start **highspy** comparator on identical matrices and the same full request deadline. Never compare SciPy cold to highspy warm and attribute all differences to the start.

## 4. Comparator fairness and statistical design

Primary factorial unit is a participant with three repeated dietary modes. Same participant, Stage 2 envelope, catalog file/version, eligible-food filter, objective weights (`lambda_base=100`, `eta=.25`), solver tolerance, candidate-validation oracle and shared U2 perturbation tensor across arms. Randomize arm order by participant with a frozen seed to mitigate thermal/load order. Use separate E5 development and evaluation IDs and explicitly exclude E4 IDs once Hydrogen has frozen them; do not preselect E5 profiles that might collide. This dependency is an identity-coordination requirement, not E4 methodological work.

The proposed evaluation count is correct: `100 adults × 3 modes × 3 catalogs × 4 arms = 3,600 external requests`. It is **not** 3,600 solver invocations: the adaptive arm may use up to three solves/request. If every adaptive call invokes three internal solves, `2,700 non-adaptive + 2,700 adaptive = 5,400` evaluation solver invocations. If the 49-food adaptive condition is an identity/no-op, count the actual implementation and any reused results explicitly. The E5 `Workload_Estimate.json` figure of **4,680 maximum internal evaluation solves is arithmetically unsupported** by its current three-pool wording. At 200 shared U2 draws/request, 3,600 outcomes imply **720,000 plan-draw checks** (failures contribute zero), assuming one evaluated final plan per request.

The present “540 calibration requests” also lacks a specified grid and omits anchor accounting. A smaller defensible design calibrates **at 670 only** on 20 new adults ×3 modes: two fixed-pool policies plus two adaptive schedules and full A/full C anchors = `60 × 6 = 360 external requests` (up to `60 × (2+2+3×2) = 600` internal solves if each adaptive schedule reaches three). Freeze the winning policy, then evaluate all three catalogs. If calibration across all three catalog sizes is scientifically needed, specify the full grid and count every anchor and internal solve; do not retain 540 by assumption. Do not use E3 outcomes to select the winner after seeing its maximum-catalog reversal.

Primary estimand: participant-average over three modes of the difference `adaptive C − full C` in *unconditional* U2 ±10% compliance at 670 under the five-second **total** deadline. A no-plan, invalid, unverifiable or late plan scores zero. Use common draws, participant-cluster bootstrap and paired sign-flip test on participant means; keep catalog-size/nominal-validity/runtime/diversity analyses secondary with Holm correction where inferential. Report both per-participant dispersion and the count of cases rescued/lost by candidate selection. Conditional robustness among only accepted plans cannot replace the primary result. A nonsignificant difference is not equivalence.

## 5. Required adversarial tests before a benchmark

1. **Pool invariants:** deterministic hash/order, `P1 subset P2 subset E`, no duplicate IDs, category minima, locked/preferred food handling, no forbidden/allergen food; inject a rare nutrient-critical item outside top overall rank and verify coverage logic retains or eventually expands to it.
2. **Feasible carryover:** construct a tiny catalog where only a two-food complement satisfies protein and iron (or Na/K); P1 misses one, P2 restores it. Confirm no false infeasibility claim and that a P1 incumbent remains valid in P2/E with zeros for new variables.
3. **Independent full verification:** corrupt one nutrient value, delete an AMDR/Na:K/fiber row, alter the Stage 2 target or catalog hash, add fractional servings, violate a plate bound or include an excluded food. Every injected candidate must be rejected.
4. **Objective invariance:** recompute C's energy, selection, tier shortfalls and bottleneck from raw food cells on the full catalog; assert identical score for the same basket across nested pools. Reject a later incumbent with worse reconstructed objective. Distinguish valid solver incumbent, validated heuristic, timeout without incumbent and structural infeasibility.
5. **Deadline:** fake slow ranking, model construction, solver overrun, late verification and process kill. Assert no late plan enters the primary success count and retained state survives an interrupted expansion. Check wall-time accounting around *all* steps.
6. **Comparator parity:** full A/C through the same wrapper, same eligible ID set and rule hashes, stable perturbation IDs, frozen arm-order seed and run manifests. Inject a shifted food order or different active-nutrient role and require a hard failure.
7. **Reproducibility/cohorts:** calibration/evaluation/historical disjointness, immutable catalog/solver/policy hashes, no overwriting prior run directories, paired records for all 3,600 requests including failures, independent reconstruction of 720,000 outcome checks.

## Acceptance criteria for the corrected E5 protocol

- Before the locked evaluation, freeze exact candidate score and category quotas, pool sizes, expansion triggers, deadline reserve/watchdog policy, solver interface/options, cohort manifest, perturbation tensor and all hashes. Publish a machine-enumerated call matrix that reconciles **external requests, internal solver calls, structural skips and deadline failures**.
- Every accepted plan passes an independent full-catalog nominal check and has a reconstructed Arm C objective; food IDs, diet restrictions, category rules and all 30 active nutrient bounds remain identical across arms. No reduced-pool plan is called globally optimal or guaranteed feasible for other cases.
- Every arm receives the same measured total five-second request budget. If strict enforcement is not technically achieved, label the endpoint as best-effort and revise the confirmatory comparison *before* evaluation; report overrun distributions.
- Report failure-inclusive U2 ±10% compliance, nominal validity, certified worst-case U2 radius (with the energy limit caveat), target alignment, dish/source diversity, total wall time, memory, deadline adherence and failure reasons. Preserve negative findings. A viable mitigation requires an improvement in the prespecified primary endpoint without an unacceptable drop in nominal validity or practical diversity; exact thresholds must be frozen during development, not chosen after evaluation.

## Sources inspected

`research/Stage 3/experiments/exp5_scalability_mitigation_v1/{Protocol.md, Mathematical_Specification.md, Comparator_Fairness_Matrix.md, Cohort_Selection_Plan.md, Statistical_Analysis_Plan.md, Verification_Plan.md, Implementation_Plan.md, protocol.json, Workload_Estimate.json}`; E3 `Report.md`, `tables_publication.md`, `experiment_matrix.json`, `catalog_metadata_summary.json`, `exp3_catalog_builder.py`, `exp3_solvers.py`; `Stage 3/stage3_milp_solver.py`. This review proposes changes but does not enact them in the frozen E5 protocol.
