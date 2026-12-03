# E5 Cold-Start vs. Warm-Request Timing & Accounting Specification

---

## 1. Strict Separation of Cold-Start vs. Warm-Service Claims
1. **Cold-Start Latency (Measured Separately):**
   - `process_launch_s`: parent elapsed time for `ctx.Process(...).start()`.
   - `ready_handshake_s`: elapsed time from `process.start()` to receiving `("ready", ...)` after `init_e5_worker()` initializes SciPy/NumPy/E3/HiGHS shared libraries.
   - `cold_start_total_s = process_launch_s + ready_handshake_s`.
   - Recorded per worker spawn/recovery in `cold_start_history`, `pilot_cold_start_and_recovery_LOCAL.jsonl`, and `Amended_Pilot_Reserve_Measurement_Report.json["cold_start_measurement"]`.
   - **Claim Boundary:** Warm-service `5.0 s` request timings measure requests served by an initialized persistent worker and **never claim to measure cold-start latency**.
2. **Inter-Request vs. Intra-Request Recovery:**
   - If a request fails/times out and invalidates the worker, inter-request recovery (`worker.ensure_ready()`) occurs between independent requests and is logged as a `recovery_event` without favoring any arm.
   - If multi-stage execution (`adaptive_C`) encounters a worker timeout/error with time remaining in the **current** request, intra-request recovery runs strictly inside the original non-reset `deadline`, charging `worker_recovery_s` to that request's remaining budget.

---

## 2. Per-Stage Warm-Request Accounting (All Inside the `5.0 s` Request Clock)
Every accepted or rejected request is timed on one monotonic request clock starting at `t0` in `execute_e5_request`:

| Stage Key | Owner | Meaning | Censored Value Rule |
|---|---|---|---|
| `preprocessing_s` | Parent | `prepare_full_context` + `FullVerifier` construction | `0.0` if error before prep finishes |
| `ranking_s` | Parent | `rank_candidates` + `pools_for_arm` (`0.0` for full arms) | Measured float |
| `process_launch_s` | Parent | `0.0` for warm reuse; recovery spawn time if respawned mid-request | `None` if recovery/launch failed |
| `ready_handshake_s` | Parent | `0.0` for warm reuse; recovery handshake if respawned mid-request | `None` if handshake timed out/failed |
| `worker_recovery_s` | Parent | `0.0` for warm reuse; total intra-request recovery time otherwise | Measured float when recovery ran |
| `request_dispatch_s` | IPC | `worker_recv_monotonic - dispatch_sent_monotonic` | `None` if worker did not receive/reply |
| `worker_startup_s` | IPC | `solver_start_monotonic - dispatch_sent_monotonic` (`None` if no `solver_start` arrived) | `None` (fixes legacy waiting+kill conflation) |
| `matrix_build_s` | Worker | `build_e3_matrix` (zero-extension check + sparse MILP assembly) | `None` if unobserved/killed |
| `milp_s` | Worker | `scipy.optimize.milp` execution (fresh HiGHS instance, no warm start) | `None` on `deadline_before_milp` or timeout |
| `extraction_s` | Worker | Integer rounding & objective extraction | `None` on `deadline_before_milp` or timeout |
| `ipc_transfer_s` | IPC | `ipc_recv_monotonic - worker_sent_monotonic` (never substitutes `0.0` for missing timestamps) | `None` if timestamps missing or timeout |
| `ipc_and_teardown_s` | IPC/Parent | `ipc_transfer_s + parent_teardown_s` | `None` if result not received or timestamp missing |
| `os_termination_overhead_s` | Parent | Best-effort `terminate`/`kill` + `join` duration (`0.0` on clean reuse) | Measured float (`0.0` on clean completion) |
| `worker_result_overhead_s` | Derived | `extraction_s + ipc_and_teardown_s` (individual per-worker-call observations) | `None` if `extraction_s` or `ipc_transfer_s` is `None` |
| `verification_s` | Parent | `FullVerifier.verify` on returned candidate (`0.0` if no candidate) | Measured float |
| `serialization_s` | Parent | JSON serialization (`finalize_response`), including failure responses | Measured float |
| `parent_finalization_overhead_s` | Derived | `verification_s + serialization_s` | Measured float |

---

## 3. Fairness & Zero State Reuse Guarantees
- **No Solution / Context / Matrix Reuse:** Each `execute_e5_request` builds `FullContext` anew; each `solve_worker` builds `MatrixBundle` anew. No LP basis or MIP incumbent warm-starts are permitted.
- **Individual Observation Preservation:** Worker overheads across multi-call requests (`adaptive_C`) are recorded individually in `pilot_worker_timings_LOCAL.jsonl` rather than collapsing via request-level maxima.
