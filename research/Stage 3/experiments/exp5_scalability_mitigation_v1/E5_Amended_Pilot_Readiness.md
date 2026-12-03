# E5 Amended Pilot Readiness Report

- **Target Worktree:** `codex/e5-engineering` (`Less Data-E5-Engineering`)
- **Readiness State:** `READY_PENDING_AUTHORIZATION`

---

## 1. Preserved Pre-Existing Artifacts (Verified Untouched)
1. **Frozen E5 Cohort Manifest:** [E5_Cohort_Freeze_Manifest.json](E5_Cohort_Freeze_Manifest.json) (`seed = 202612030`, `5` pilot / `20` calibration / `100` evaluation adults, `0` overlap with `685` historical and `125` E4 reserved adults, `e4_outcomes_accessed = false`).
2. **Failed Baseline Spawn-Per-Solve Pilot:** [Pilot_Reserve_Measurement_Report.json](Pilot_Reserve_Measurement_Report.json) (`pilot_20261203T114029Z`, `0 / 60` accepted, `0` MILP calls, `60 / 60` censored; reported `worker_startup_s` of `5.18–6.92 s` included waiting and termination when no `solver_start` signal arrived) and its immutable run directory remain intact.

---

## 2. Prespecified Bounded Workloads & Commands
- **Bounded Real-Solver Readiness Suite (`tests/test_e5_tiny_real_solve.py`, when `E5_ALLOW_TINY_REAL_SOLVES=1`):**
  - Prespecified ceiling: **at most `12` participant MILP calls** (expected: `8` total across `full_A`/`full_C`/locks/allergen/`watchdog_solve`/end-to-end `execute_e5_request`), **at most `4` initialization MILP calls** (expected: `2` across the 2 persistent-worker tests), and `2` bounded interruption tests (`0.5 s`).
- **Amended Pilot Schedule:** `5` frozen pilot adults × `3` dietary modes × `4` comparator arms = **`60` requests** (`C_max` catalog, `C_max` SHA-256 `a80d8a1ca273d74230f2ff648d196b2036346f910d314c77f3045fcc5870e218`), hard ceiling **`90` participant MILP calls**, plus separately counted initialization MILP calls (bounded prospectively at **`<= 61`**: `1` initial + at most `1` recovery per request; combined ceiling `<= 151` total MILP calls), `5.0 s` warm-service budget per request.
- **Output Lineage (Non-Overwriting):** Writes restricted run files to `EXP5_LOCAL/amended_pilot_runs/<run_id>/`, seals to `runs/<run_id>/`, and writes aggregate report to [Amended_Pilot_Reserve_Measurement_Report.json](Amended_Pilot_Reserve_Measurement_Report.json).
- **Authorized Triggers (ALL DEFERRED — NOT EXECUTED):**
  1. Bounded real-solver persistent-worker readiness check (if explicitly authorized):
     ```powershell
     $env:E5_ALLOW_TINY_REAL_SOLVES="1"
     python -B -m pytest "Less Data-E5-Engineering/research/Stage 3/experiments/exp5_scalability_mitigation_v1/tests/test_e5_tiny_real_solve.py" -v
     ```
  2. Amended `60`-request measured deadline-reserve pilot (after reviewing readiness check):
     ```powershell
     python -B "Less Data-E5-Engineering/research/Stage 3/experiments/exp5_scalability_mitigation_v1/e5_pilot_and_runner.py" --authorize-amended-pilot
     ```

---

## 3. Remaining Blocked Authorization Gates
1. **Bounded Real-Solver Readiness Test Gate:** Requires `E5_ALLOW_TINY_REAL_SOLVES=1` authorization.
2. **Amended Reserve Pilot Gate:** Requires explicit `--authorize-amended-pilot` after verifying readiness test passes cleanly on target hardware.
3. **Development Calibration (`360` requests) Gate:** Blocked until amended pilot yields valid finite `recommended_worker_result_reserve_seconds` and `recommended_finalization_reserve_seconds` leaving positive solver time, plus separate explicit calibration authorization.
4. **Locked Evaluation (`3,600` requests) Gate:** Blocked until calibration completes and seals `E5_Calibration_Selection_Artifact.json`, plus separate explicit final evaluation authorization.
