# E5 Measured Deadline-Reserve Pilot Plan

- **Status:** `PREPARED_NOT_EXECUTED` (Requires separate explicit `--authorize-pilot` authorization after cohort freeze)
- **Objective:** Empirically measure all stage timings on target hardware so `worker_result_reserve_seconds` and `finalization_reserve_seconds` are selected by a prespecified rule over actual measured extraction, IPC/teardown, verification, and serialization overhead (never `worker_overruns_seconds` proxies).

---

## 1. Prespecified Pilot Workload & Three-Catalog Reconciliation
- **Cohort:** `N_pilot = 5` disjoint NHANES adults (`e5_pilot_cases_LOCAL.json`, strictly disjoint from `685` historical, `125` E4 reserved, `20` E5 calibration, and `100` E5 evaluation adults).
- **Catalog Reconciliation:** Uses `Cmax_670` (`3` modes × `4` arms × `5` adults = **`60` requests**, max `90` MILP calls). Although locked evaluation spans three catalogs (`C0_49`, `C250_250`, `Cmax_670`), `Cmax_670` strictly upper-bounds food count, candidate ranking, matrix dimensions, solution extraction, and IPC payload size relative to `C0_49` and `C250_250`, preserving the `60`-request pilot workload cleanly.
- **9 Instrumented Stages (all charged to the shared `5.0 s` monotonic wall clock):**
  1. `preprocessing_s` (`prepare_full_context` + `FullVerifier` setup)
  2. `ranking_s` (`rank_candidates` + `pools_for_arm`)
  3. `worker_startup_s` (process spawn through `solver_start`)
  4. `matrix_build_s` (`build_e3_matrix` inside worker)
  5. `milp_s` (`scipy.optimize.milp` call)
  6. `extraction_s` (basket rounding + objective extraction inside worker)
  7. `ipc_and_teardown_s` (`Pipe` transfer + child join/teardown)
  8. `verification_s` (`FullVerifier.verify` in parent)
  9. `serialization_s` (JSON response serialization in parent, **including failure responses**)

## 2. Prespecified Reserve Selection Rule & Margins (Locked Before Observation)
- **Worker Result Overhead:** $O_{\text{worker}} = \text{extraction\_s} + \text{ipc\_and\_teardown\_s}$ (per solver call).
- **Parent Finalization Overhead:** $O_{\text{final}} = \text{verification\_s} + \text{serialization\_s}$ (per request, including failures).
- **Selection Formula (with prespecified scheduling margins):**
  - `recommended_worker_result_reserve_seconds = max(p99(O_worker) + 0.150, max(O_worker) + 0.050)`
  - `recommended_finalization_reserve_seconds = max(p99(O_final) + 0.100, max(O_final) + 0.050)`
- **Honest Real-Time Boundary:** `os_termination_overhead_s` is measured and reported separately; Python OS process termination is best-effort and never claimed as a hard real-time guarantee.
