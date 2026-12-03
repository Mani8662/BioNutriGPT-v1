# E5 Calibration Readiness & Development-Only Timing Validation Plan

- **Target Worktree / Experiment:** `codex/e5-engineering` / `exp5_scalability_mitigation_v1`
- **Status:** `CALIBRATION_READY_PENDING_AUTHORIZATION` (No new pilot, `360`-request calibration, or `3,600`-request evaluation executed)

---

## 1. Preserved Evidence & Reserve Terminology Clarification
Both prior pilot artifacts remain permanently preserved untouched:
- Baseline spawn-per-solve pilot `pilot_20261203T114029Z` ([Pilot_Reserve_Measurement_Report.json](Pilot_Reserve_Measurement_Report.json)): `0 / 60` accepted due to `5.18–6.92 s` pre-`solver_start` interval (including wait & termination).
- Amended persistent-worker pilot `amended_pilot_20261203T121757Z` ([Amended_Pilot_Reserve_Measurement_Report.json](Amended_Pilot_Reserve_Measurement_Report.json)): `60` requests completed, `50` participant MILP calls, `15` confirmed initialization MILP calls (`1` initial + `14` recovery generations), `14` uncertain deadline-truncated intra-request recovery attempts, **`0 / 60` deadline overruns**, `worker_result_reserve = 0.153 s`, `finalization_reserve = 0.546 s`.
- **Terminology Clarification (`4.301 s`):** Under the `5.0 s` warm-service request budget (`budget_seconds = 5.0`), the quantity `5.000 - 0.153 - 0.546 = 4.301 s` is the **budget remaining after reserve allocation** (`remaining_budget_after_reserves_seconds`), **NOT** actual pure MILP solving time. Inside a request, `4.301 s` still encompasses parent preprocessing (`~0.59 s` p99), candidate ranking, request dispatch, matrix construction, and MILP solving.

---

## 2. Semantics-Preserving Ranking & Recovery Corrections
1. **`rank_candidates()` Algorithmic Optimization ([e5_core.py](e5_core.py)):**
   - Replaced repeated `O(N)` `fid not in selected` list scans inside the `N`-step greedy loop (`O(N^3)` worst-case set/list work) and `O(N^2)` per-step `targets[fid] - covered` allocations with:
     - `set` membership (`remaining_set`) and pre-bucketed category fills (`O(N log N)`),
     - incremental per-food uncovered target row sets `food_uncovered` updated only on newly covered rows (`O(R * top_k)` total across the loop),
     - lazily advanced per-unseen-source heads (`by_unseen_source` built in linear pass from pre-sorted `static_order`), and
     - an `O(1)`-per-item linear tail append once `food_uncovered` and `by_unseen_source` empty.
   - Reduces total complexity from **$O(N^3 + R N^2 + R N \log N)$** to **$O(R N \log N)$** (dominated by per-row sorting across $R$ canonical rows, with $O(N \log N + R N)$ greedy selection) while preserving 100% identical food eligibility, mandatory/category fills, nutrient scores, source diversity, preference ties, deterministic tie-breaking, full `ordered_ids`, and terminal full-catalog order (verified bit-for-bit across seeds and all 15 `C_max` development contexts: mean **`0.0869 s`**, max **`0.1354 s`** vs reference mean `2.5987 s`, max `3.9640 s` — **`29.9x` speedup**; synthetic `N=670, R=40`: `3.5855 s` → `0.0489 s`, **`73.3x` speedup**).
2. **Avoidable Intra-Request Recovery Fix ([e5_watchdog.py](e5_watchdog.py), [e5_controller.py](e5_controller.py)):**
   - Fixed `PersistentWorker.run_task(..., recover_before_run=True)` so it never attempts a doomed cold-start replacement respawn mid-request when remaining budget (`deadline - clock()`) is already `<= min(cold_start_total_s)` observed on successful worker launches (`~12.8–16.2 s > 5.0 s`), and stops duplicate stage loops cleanly on `worker_unavailable*` / `termination_unconfirmed`.
   - Zero changes to stage `allocation_weights`, `5.0 s` budget, reserve formulas, or frozen Arm C parameters.

---

## 3. Complete Calibration Readiness Infrastructure
Implemented in [e5_orchestration.py](e5_orchestration.py) and [e5_pilot_and_runner.py](e5_pilot_and_runner.py):
- **Explicit Authorization Gate (`--authorize-calibration`, `run_authorized_calibration()`):** Closed by default (`PermissionError` / exit `2`).
- **Provenance & Reserve Binding (`verify_calibration_prerequisites()`):** Binds calibration strictly to sealed [E5_Cohort_Freeze_Manifest.json](E5_Cohort_Freeze_Manifest.json), E4/historical disjointness (`810` excluded IDs), `E3` `C_max.json` SHA-256 (`a80d8a1ca273d74230f2ff648d196b2036346f910d314c77f3045fcc5870e218`), and verified sealed [Amended_Pilot_Reserve_Measurement_Report.json](Amended_Pilot_Reserve_Measurement_Report.json) (`0.153 s`, `0.546 s`).
- **Frozen Perturbation Tensor & Matched Contexts:** `200`-draw `SharedU2Tensor` (`E5_CALIB_U2_SEED = 202612032`) checked via cryptographic digest; canonical `MatchedContext` verified per `(participant_id, dietary_mode, catalog)` block before execution.
- **Prospective Ordering & Call Ceilings:** `make_request_matrix()` orders `CALIBRATION_CONFIGS` deterministically per `(pid, mode)` block via `sha256` (`E5_CALIB_ORDER_SEED = 202612035`), enforces per-request ceilings (`1` for `full_A`/`full_C`/`fixed_80`/`fixed_160`, `3` for `adaptive_*`), total participant ceiling (`600`), bounded initialization calls, and full initialization/uncertain call reconciliation.
- **Resume Verification:** `run_manifest_LOCAL.json` persists & re-verifies `hardware_and_software`, `catalog_digests`, `tensor_digests`, `cases_digest`, `matrix_order_digest`, `cohort_manifest_digest`, `amended_pilot_provenance_digest`, and reserve settings on `--resume-calibration`.

---

## 4. Bounded Development-Only Timing Validation Plan (Pre-Calibration Check, Deferred)
Before authorizing the `360`-request calibration run, an optional **development-only micro-validation** (at most `1` adult × `3` modes × `4` arms = `12` warm requests on `C_max` using ONLY the `5` frozen pilot adults — **zero** calibration or evaluation adults, **max `<= 20` participant MILP calls**, **max `<= 3` initialization MILP calls**) may be authorized separately to verify:
1. Observed `ranking_s` on `C_max` drops from `~4.12 s` p99 to **`~0.09–0.14 s`** inside the `5.0 s` persistent-worker wrapper.
2. `uncertain_initialization_attempts == 0` (confirming elimination of doomed intra-request recovery launches).
3. Outcome of `reduced_C` and `adaptive_C` under restored solver budget; if robust MILP remains infeasible/timeout within `5.0 s` after eliminating ranking overhead, that negative scientific outcome will be retained directly without extending the `5.0 s` deadline or retuning protocol parameters.
