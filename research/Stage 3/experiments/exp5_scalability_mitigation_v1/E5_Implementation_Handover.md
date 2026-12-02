# E5 isolated engineering handover

**Status:** engineering skeleton and pure tests only. This document does not authorize E5 calibration or evaluation. Worktree `Less Data-E5-Engineering`, branch `codex/e5-engineering`. The original independent scientific review was copied into this isolated worktree; its original untracked copy in Hydrogen's active worktree was not changed. E4 implementation, production Stage 3, trained models, manuscript and frozen E2/E3 results were not modified.

## Deliverable map

| Document/module | Single responsibility |
| --- | --- |
| `Candidate_Selection_Algorithm.md`, `e5_core.py` | Full eligibility boundary, deterministic U2 row-aware ranking, nested pools, per-pool coverage |
| `Adaptive_Incumbent_Algorithm.md`, `e5_controller.py` | Pool sequence, verified external incumbent bank, solver-call accounting, structural failure labels |
| `Deadline_Enforcement_Specification.md` | Shared five-second total request clock and missing hard watchdog |
| `Solver_Interface_Feasibility.md` | Read-only E2/E3 adapter contract and integration gaps |
| `Objective_Reconstruction_Specification.md`, `e5_objective.py` | Frozen Arm C score from full-catalog basket and rows |
| `Comparator_Fairness_Amendment.md`, `e5_fairness.py` | Matched-arm hash checks and deterministic order |
| `Adversarial_Test_Design.md`, `tests/test_e5_pure.py` | Test matrix and currently executable mock/clock subset |
| `Revised_Workload_Estimate.json` | Reconciled request, solver-call, draw and nominal time caps |
| `e5_cohort_plan.py` | E4 reservation readiness gate; no participant drawing |

## Calibration accounting and choice

The original estimate of **540 calibration requests** had no specified complete arm/configuration grid. Replace it with **20 disjoint development adults ×3 dietary modes ×1 maximum (670) catalog ×6 configurations ×1 repetition =360 external calibration requests**. The six configurations are full A and full C anchors; fixed Arm C pools at first 80 and 160 eligible IDs; adaptive Arm C schedules `(80,160,full)` and `(160,320,full)`. Every request has the same five-second total deadline. Pool sizes count **eligible** foods, with mandatory prefix and full-catalog identity handling as specified; if the mandatory prefix exceeds a cap, that configuration is a documented structural failure, not silently enlarged.

Per adult-mode: two anchors×1 solve + two fixed×1 + two adaptive×up to3 = **10 maximum solver invocations**. For 60 adult-mode cells: **600 maximum calibration solver calls**. Use the same development cells and shared perturbation draws for all six. Select the fixed policy and adaptive schedule separately by maximum **failure-inclusive U2 ±10% compliance** on development cells; ties within `1e-12` break by nominal validity, lower p95 total request time (linear quantile), greater food/source diversity, then lexicographically smaller configuration ID. Record all six including anchors. No parameter choice may use evaluation outcomes. If this grid is revised after inexpensive development validation, amend and freeze the count before evaluation; do not quietly reuse 540.

The unchanged evaluation matrix is **100 new adults ×3 modes ×3 frozen E3 catalogs ×4 arms ×1 repetition =3,600 external evaluation requests**. Full A, full C and reduced C account for 2,700 one-solve requests. Adaptive C accounts for 900 requests×up to3 solves =2,700; maximum **5,400 evaluation solver calls**. Combined: **3,960 external requests**, **6,000 maximum solver calls**. The nominal sum of 5-second request budgets is calibration 1,800 s + evaluation 18,000 s = **19,800 s =5.5 h**; this is not a measured completion time and excludes work outside request clocks. At 200 U2 draws per evaluation request, the nominal plan-draw accounting is **720,000 checks**, with failures scored zero. Structural skips and 49-food identity may lower actual solves; record them rather than revising the upper bound post hoc.

## Cohort selection procedure, held pending E4

1. Read-only gather repaired `temporal_clean` adult IDs with required anthropometry and the three dietary-mode input requirements. Normalize participant identity and inspect duplicate keys.
2. Build the union of historical E2/E3 and other optimization IDs from immutable manifests; obtain E4's development/evaluation reservations and any E4 historical exclusions from Hydrogen after they are frozen. Hash source manifest paths and contents.
3. Require `eligible \ (historical ∪ E4_reserved)` to contain at least 120 unique adults. `check_cohort_gate` performs only this count gate and reports that selection remains unfinalized. Abort on missing E4 reservations or overlap.
4. After scientific approval, deterministically order remaining IDs with a frozen seed and a stable hash of `(seed, normalized_ID)`; take 20 calibration and 100 evaluation IDs in nonoverlapping slices, independent of nutrition outcomes or solve success. Freeze IDs, hashes, catalog versions and draw seeds in a new E5 manifest before any calibration/evaluation. Do not describe this inspected temporal cohort as untouched external validation.

**No IDs have been drawn or frozen in this engineering preparation.**

## Implementation sequence after independent audit

1. Build a read-only adapter to E3's `exp3_solvers.py` and production Stage 3 APIs. Demonstrate matrix and scalar-verifier parity on small synthetic fixtures. Keep frozen Arm C constants and E2 scales exact.
2. Implement independent full-catalog feasibility reconstruction, not a call to the same MILP model. Add a matched process watchdog to every arm and settle the empirical verification reserve. Record both requested and actual solver time.
3. Complete adversarial integration tests, including rare nutrient, complementary foods, forbidden ID, corrupted row/target, late worker, matched hashes and E4 cohort intersections. No full benchmark during this handover.
4. Obtain E4 reservation manifests, finalize disjoint cohorts, freeze development grid/selection/acceptance, then seek independent scientific audit **before** calibration or locked evaluation.

## Unresolved audit issues

- The current pure controller rejects late results but cannot interrupt a blocking SciPy solver. Strict five-second enforcement requires the worker watchdog; otherwise the protocol must be amended to best-effort before evaluation.
- Actual Stage 3 allergen, lock/preference and category policy semantics must be mapped into the shared eligibility adapter. The pure `Food` schema is intentionally smaller than the production record.
- Candidate coverage is heuristic; top-two row coverage and category counts do not imply joint feasibility. Fixed 80/160/320 caps and provisional time fractions need development-only calibration, not evaluation tuning.
- This handover was written before the subsequent independent audit resolution. The verifier, adapter and process-control skeletons now exist in `e5_verifier.py`, `e5_solver_adapter.py` and `e5_watchdog.py`; their synthetic checks are documented in `Updated_Test_Results.md`. Real small-solve parity, a measured deadline reserve and E4 reservation data remain absent. Therefore **not ready for calibration, benchmark or publication claim**.
