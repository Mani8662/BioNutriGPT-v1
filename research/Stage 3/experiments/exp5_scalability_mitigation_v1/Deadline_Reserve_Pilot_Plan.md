# E5 Measured Deadline-Reserve Pilot Plan

- **Status:** `PREPARED_NOT_EXECUTED` (Requires separate explicit `--authorize-pilot` authorization)
- **Objective:** Empirically measure parent preprocessing, candidate ranking, worker spawn/matrix/extraction/IPC overhead (`worker_result_reserve_seconds`), and independent `FullVerifier` + JSON serialization (`finalization_reserve_seconds`) on target hardware so frozen reserves are data-driven rather than guessed.

---

## 1. Prespecified Pilot Workload
- **Cohort:** `N_pilot = 5` disjoint NHANES adults (`e5_pilot_cases_LOCAL.json`, strictly disjoint from `685` historical, `125` E4 reserved, `20` E5 calibration, and `100` E5 evaluation adults).
- **Catalog:** Maximum expanded catalog (`Cmax_670`).
- **Modes & Arms:** `3` dietary modes (`pure_vegetarian`, `veg_nonveg_combo`, `pure_non_vegetarian`) × `4` arms (`full_A`, `full_C`, `reduced_C`, `adaptive_C`).
- **Total Pilot Requests:** `5 × 3 × 1 × 4 = 60` requests (maximum `5 × 3 × 6 = 90` MILP calls).
- **Request Budget:** `5.0 s` total monotonic wall clock per request covering all 8 stages:
  1. Preprocessing (`prepare_full_context`)
  2. Candidate ranking (`rank_candidates` & `pools_for_arm`)
  3. Matrix construction (`build_e3_matrix` inside worker)
  4. MILP solving (`scipy.optimize.milp`)
  5. Solution extraction (`res.x` rounding & objective)
  6. IPC (`Pipe` send/recv & child teardown)
  7. Independent full-catalog verification (`FullVerifier.verify`)
  8. Response serialization (`json.dumps`)

## 2. Pilot Outputs & Reserve Freezing Rule
- Produces `Pilot_Reserve_Measurement_Report.json` with `p50`, `p95`, `p99`, and `max` timings for:
  - Worker IPC/extraction/teardown reserve (`worker_result_reserve_seconds`)
  - Parent verification + serialization reserve (`finalization_reserve_seconds`)
  - Overrun frequency (`deadline_exceeded` count / `60`)
- Evaluation and calibration profiles are **never** touched during the pilot.
