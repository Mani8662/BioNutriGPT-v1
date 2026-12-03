# E5 Prospective Protocol Amendment (Execution Infrastructure)

- **Document Status:** `PROSPECTIVELY_AMENDED_PRE_EXECUTION` (`2026-12-03`, prior to any amended pilot execution)
- **Baseline Pilot Reference (Preserved):** `pilot_20261203T114029Z` ([Pilot_Reserve_Measurement_Report.json](Pilot_Reserve_Measurement_Report.json))

---

## 1. Nature & Scientific Justification of Amendment
This is a **prospective execution-infrastructure amendment**, NOT a mathematical modification, hyperparameter adjustment, cohort change, or selective rerun of an unfavorable optimization result:

- **What Failed & Remains Preserved:** Baseline pilot `pilot_20261203T114029Z` demonstrated (`0 / 60` accepted, `0` MILP calls, `60 / 60` `deadline_exceeded`). In that failed baseline, the previously reported `5.18–6.92 s` `worker_startup_s` values measured the total pre-`solver_start` interval—including parent waiting until deadline expiration and worker termination (`end - start` when no `solver_start` signal arrived)—rather than independently isolated pure process launch durations. That combined launch, import, wait, and termination overhead exceeded the `5.0 s` request budget before any solver execution could begin. Its records and report remain permanently preserved and unedited.
- **Architectural Change Under Test:** Replace spawn-per-solve launch inside each request with a pre-initialized stateless-per-request persistent worker process (`PersistentWorker` with readiness handshake, explicit generation/request/stage IDs, stale-response rejection, and confirmed termination on timeout/error). Each worker initialization performs `1` trivial `[0, 1]` binary HiGHS verification call (`init_e5_worker()`), which is counted and bounded separately (at most `1` initial + `60` recovery = `61` initialization MILP calls max) and explicitly reconciled against the `<= 90` participant optimization MILP calls (`total_computational_milp_calls = participant_solver_calls + initialization_solver_calls <= 151`).

---

## 2. Immutable Elements Preserved Unchanged
The amended protocol alters **zero** scientific, statistical, or clinical parameters:
1. **Common Request Budget:** `5.0 s` per request (`budget_seconds = 5.0`), encompassing request dispatch, preprocessing, candidate ranking, matrix construction, all solver calls, extraction, IPC transfer/teardown, independent verification, and response serialization.
2. **Frozen Arm C Mathematics:** Exact frozen Arm C formulation (`gamma = 0.10`, nominal/U1/U2 constraints, soft-preference/category/allergen/lock rules) inherited read-only from E3/E4. No warm-starting or cross-request solution reuse.
3. **Frozen Cohorts (`seed = 202612030`):** Exact same immutable [E5_Cohort_Freeze_Manifest.json](E5_Cohort_Freeze_Manifest.json) (`5` pilot adults, `20` calibration adults, `100` locked-evaluation adults; `0` overlap with `685` historical or `125` E4 reserved adults; evaluation outcomes unaccessed).
4. **Amended Pilot Schedule & Ceilings:** Exact same `5` pilot adults × `3` dietary modes × `4` arms = **`60` requests** (`C_max` practical stress test, SHA-256 `a80d8a1ca273d74230f2ff648d196b2036346f910d314c77f3045fcc5870e218`), hard ceiling **`90` MILP calls**.
5. **Reserve Selection Rules & Scheduling Margins:**
   - `recommended_worker_result_reserve_seconds = max(p99(O_worker) + 0.150, max(O_worker) + 0.050)` over individual non-censored worker observations.
   - `recommended_finalization_reserve_seconds = max(p99(O_final) + 0.100, max(O_final) + 0.050)` over all request finalizations (including failures).
6. **Separated Artifact Lineage:** Amended pilot outputs write strictly to `EXP5_LOCAL/amended_pilot_runs/<run_id>/`, `runs/<run_id>/`, and `Amended_Pilot_Reserve_Measurement_Report.json` (`--authorize-amended-pilot`).
