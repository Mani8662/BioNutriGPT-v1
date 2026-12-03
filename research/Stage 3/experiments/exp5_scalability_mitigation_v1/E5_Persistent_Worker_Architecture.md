# E5 Persistent Worker Architecture

- **Worktree / Experiment:** `codex/e5-engineering` / `exp5_scalability_mitigation_v1`
- **Status:** `IMPLEMENTED_READY_FOR_BOUNDED_TESTING` (Not yet executed on real MILP pilot)

---

## 1. Empirical Motivation (Baseline Negative Finding Preserved)
In baseline pilot `pilot_20261203T114029Z` (commit `c9e32716e1a25e1005a6dde658cd4844c176f93d`), under the Windows `multiprocessing` (`spawn`) per-solve worker architecture, **`60 / 60`** requests failed with `deadline_exceeded`, **`0`** MILP calls were executed, and **`60 / 60`** worker-result observations were censored. The reported `worker_startup_s` values (`min = 5.180 s`, `p50 = 5.507 s`, `p99 = 6.509 s`, `max = 6.922 s`) included parent waiting and worker termination because no `solver_start` signal arrived before the `5.0 s` budget expired (so they are not isolated pure process startup durations). Regardless of the launch/wait breakdown, spawn-per-solve exceeded the `5.0 s` request budget on `100%` of requests.

Those failed pilot artifacts ([Pilot_Reserve_Measurement_Report.json](Pilot_Reserve_Measurement_Report.json), `runs/pilot_20261203T114029Z/`, and `EXP5_LOCAL/pilot_runs/pilot_20261203T114029Z/`) are preserved unmodified.

---

## 2. Architecture Components
Implemented in [e5_watchdog.py](e5_watchdog.py), [e5_solver_adapter.py](e5_solver_adapter.py), [e5_controller.py](e5_controller.py), and [e5_pilot_and_runner.py](e5_pilot_and_runner.py):

1. **Pre-Initialized Persistent Worker (`PersistentWorker` + `_persistent_worker_main`):**
   - Spawned via `multiprocessing.get_context("spawn")` **outside** the `5.0 s` warm-request clock.
   - Executes `init_e5_worker()`, which loads SciPy/NumPy/E3/Stage-3 modules and performs a trivial 1-variable `[0, 1]` binary check solely to confirm `HiGHS` shared library readiness.
   - Strictly **prohibited** from loading participant data, NHANES/Stage-2 dossiers, food catalogs, `MatrixBundle` objects, or optimization warm starts during initialization.
   - Emits an explicit `("ready", {"worker_generation": gen, "pid": pid, "init_completed_monotonic": ..., "init_meta": ...})` handshake before any request is dispatched.

2. **Comparator Neutrality & Stateless Per-Request Isolation:**
   - All four arms (`full_A`, `full_C`, `reduced_C`, `adaptive_C`) share the exact same `PersistentWorker` instance and IPC protocol.
   - Within `solve_worker()`, every call reconstructs a fresh `MatrixBundle` from scratch and calls `scipy.optimize.milp(...)` with zero warm starts (`lp_warm_start` never used).
   - Inside `_persistent_worker_main`, all task references (`task_fn`, `args`, `value`) are cleared immediately in `finally:` after each stage returns.

3. **Request Correlation, Stale-Response Rejection, & Confirmed Termination Recovery:**
   - Every dispatch carries `(request_id, stage_id, worker_generation)` over a duplex `Pipe`.
   - Before dispatch, any leftover unread frames are drained and counted as `stale_messages_rejected`.
   - During execution, any frame whose `(m_req, m_stage, m_gen)` tuple does not match the active `(request_id, stage_id, worker_generation)` is rejected and counted in `stale_messages_rejected`; if no valid response arrives within `deadline`, the outcome fails closed as `stale_response_rejected` / `worker_deadline` with `value=None`.
   - On any non-`completed` outcome (`worker_deadline`, `late_result`, `worker_error`, `stale_response_rejected`), `invalidate_and_terminate()` closes the pipe, calls `terminate()` and `kill()` as needed with `join()`, confirms `not process.is_alive()`, and records `os_termination_overhead_s` **before** capacity can be reused.
   - **No deadline reset:** Intra-request recovery (`recover_before_run=True`) runs strictly inside the active request's fixed `deadline`; inter-request recovery (`ensure_ready()`) runs cleanly between independent requests and logs every replacement generation.
   - Parent-owned `VerifiedIncumbents` and `FullVerifier` remain the sole arbiter of accepted baskets.
