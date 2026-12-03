"""Experimental comparator-neutral process watchdog & persistent worker; no solver import.

Supports both legacy spawn-per-call `run_with_watchdog` (kept for compatibility and
micro-tests) and `PersistentWorker` for warm-service execution with an explicit
readiness handshake, generation/request/stage IDs, stale-response rejection, and
confirmed process termination on timeout or error.

Process startup, dispatch, solver execution, and IPC are bounded by the supplied
monotonic deadline. Termination is best-effort OS process control, not a hard
real-time guarantee. Unobserved timing stages remain `None` (censored).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from multiprocessing import get_context
from time import monotonic
from typing import Any, Callable, Mapping
import os
import sys
import uuid


@dataclass(frozen=True)
class WorkerOutcome:
    status: str
    value: Any
    solver_calls: int
    elapsed_seconds: float
    deadline_overrun_seconds: float
    error: str | None = None
    termination_confirmed: bool = True
    stage_timings: Mapping[str, float | None] = field(default_factory=dict)
    request_id: str | None = None
    stage_id: int | None = None
    worker_generation: int | None = None
    stale_messages_rejected: int = 0
    worker_recovered: bool = False


def _entry(conn: Any, task: Callable[..., Any], args: tuple[Any, ...], deadline: float) -> None:
    def signal_solver_start() -> None:
        conn.send(("solver_start", None))

    try:
        value = task(*args, deadline=deadline, signal_solver_start=signal_solver_start)
        conn.send(("result", value))
    except BaseException as exc:
        try:
            conn.send(("error", f"{type(exc).__name__}: {exc}"))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        conn.close()


def run_with_watchdog(
    task: Callable[..., Any],
    args: tuple[Any, ...],
    *,
    deadline: float,
    clock: Callable[[], float] = monotonic,
    start_method: str = "spawn",
) -> WorkerOutcome:
    """One-shot spawn watchdog (legacy baseline); task must be picklable."""
    start = clock()
    if start >= deadline:
        return WorkerOutcome(
            "deadline_before_launch",
            None,
            0,
            0.0,
            start - deadline,
            stage_timings={
                "process_launch_s": 0.0,
                "ready_handshake_s": None,
                "request_dispatch_s": None,
                "worker_startup_s": None,
                "ipc_and_teardown_s": None,
                "os_termination_overhead_s": 0.0,
                "ipc_recv_monotonic": None,
            },
        )
    ctx = get_context(start_method)
    parent, child = ctx.Pipe(duplex=False)
    process = ctx.Process(target=_entry, args=(child, task, args, deadline), daemon=True)
    calls = 0
    value = None
    status = "worker_deadline"
    error = None
    terminated = True
    t_launched = None
    first_msg_t = None
    ipc_recv_t = None
    os_term_s = 0.0
    try:
        process.start()
        t_launched = clock()
        child.close()
        while True:
            remaining = deadline - clock()
            if remaining <= 0:
                break
            if not parent.poll(remaining):
                break
            try:
                kind, payload = parent.recv()
            except EOFError:
                status = "worker_exited_without_result"
                break
            if kind == "solver_start":
                if first_msg_t is None:
                    first_msg_t = clock()
                calls += 1
                if calls > 1:
                    status = "multiple_solver_calls_in_worker"
                    break
                continue
            if kind == "result":
                ipc_recv_t = clock()
                value = payload
                status = "completed" if ipc_recv_t < deadline else "late_result"
                break
            if kind == "error":
                ipc_recv_t = clock()
                status = "worker_error"
                error = payload
                break
    except (OSError, ValueError) as exc:
        status = "worker_error"
        error = f"{type(exc).__name__}: {exc}"
    finally:
        if process.pid is not None and status == "completed":
            join_budget = min(0.5, max(0.05, deadline - clock()))
            process.join(timeout=join_budget)
        if process.pid is not None and process.is_alive():
            t_term0 = clock()
            process.terminate()
            process.join(timeout=0.25)
            if process.is_alive():
                process.kill()
                process.join(timeout=0.25)
            os_term_s = max(0.0, clock() - t_term0)
            terminated = not process.is_alive()
        parent.close()
        child.close()
    end = clock()
    if status == "completed" and end >= deadline:
        status = "late_result"
        value = None
    if status != "completed":
        value = None
    if not terminated:
        status = "termination_unconfirmed"
        value = None
    # Never conflate waiting + termination with worker startup when no solver_start arrived.
    startup_s = round(max(0.0, first_msg_t - start), 6) if first_msg_t is not None else None
    launch_s = round(max(0.0, t_launched - start), 6) if t_launched is not None else None
    ipc_teardown_s = round(max(0.0, end - ipc_recv_t), 6) if ipc_recv_t is not None else None
    timings: dict[str, float | None] = {
        "process_launch_s": launch_s,
        "ready_handshake_s": None,
        "request_dispatch_s": None,
        "worker_startup_s": startup_s,
        "ipc_and_teardown_s": ipc_teardown_s,
        "os_termination_overhead_s": round(os_term_s, 6),
        "ipc_recv_monotonic": ipc_recv_t,
    }
    return WorkerOutcome(status, value, calls, end - start, max(0.0, end - deadline), error, terminated, timings)


def _persistent_worker_main(conn: Any, initializer: Callable[[], Any] | None, worker_generation: int) -> None:
    """Long-lived stateless-per-request worker loop with explicit handshake and zero context reuse."""
    prev_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        init_meta: Any = None
        if initializer is not None:
            init_meta = initializer()
        conn.send(
            (
                "ready",
                {
                    "worker_generation": worker_generation,
                    "pid": os.getpid(),
                    "init_completed_monotonic": monotonic(),
                    "init_meta": init_meta,
                },
            )
        )
        while True:
            try:
                msg = conn.recv()
            except EOFError:
                break
            if not isinstance(msg, tuple) or not msg:
                continue
            cmd = msg[0]
            if cmd == "shutdown":
                try:
                    conn.send(("bye", {"worker_generation": worker_generation}))
                except (BrokenPipeError, EOFError, OSError):
                    pass
                break
            if cmd != "run" or len(msg) != 7:
                continue
            _, req_id, stage_id, expected_gen, task_fn, args, deadline = msg
            recv_t = monotonic()
            if expected_gen != worker_generation:
                try:
                    conn.send(
                        (
                            "error",
                            req_id,
                            stage_id,
                            worker_generation,
                            {
                                "error": f"generation_mismatch:{expected_gen}!={worker_generation}",
                                "worker_recv_monotonic": recv_t,
                                "worker_sent_monotonic": monotonic(),
                            },
                        )
                    )
                except (BrokenPipeError, EOFError, OSError):
                    break
                continue

            def signal_solver_start() -> None:
                conn.send(
                    (
                        "solver_start",
                        req_id,
                        stage_id,
                        worker_generation,
                        {"solver_start_monotonic": monotonic()},
                    )
                )

            value = None
            try:
                value = task_fn(*args, deadline=deadline, signal_solver_start=signal_solver_start)
                sent_t = monotonic()
                conn.send(
                    (
                        "result",
                        req_id,
                        stage_id,
                        worker_generation,
                        {
                            "value": value,
                            "worker_recv_monotonic": recv_t,
                            "worker_sent_monotonic": sent_t,
                        },
                    )
                )
            except BaseException as exc:
                try:
                    conn.send(
                        (
                            "error",
                            req_id,
                            stage_id,
                            worker_generation,
                            {
                                "error": f"{type(exc).__name__}: {exc}",
                                "worker_recv_monotonic": recv_t,
                                "worker_sent_monotonic": monotonic(),
                            },
                        )
                    )
                except (BrokenPipeError, EOFError, OSError):
                    break
            finally:
                # Guarantee zero per-request state retention in worker scope.
                value = None
                args = None
                task_fn = None
    except BaseException as exc:
        try:
            conn.send(("init_error", {"worker_generation": worker_generation, "error": f"{type(exc).__name__}: {exc}"}))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        sys.dont_write_bytecode = prev_bytecode
        try:
            conn.close()
        except OSError:
            pass


class PersistentWorker:
    """Reusable pre-initialized worker process shared equally across comparator arms."""

    def __init__(
        self,
        initializer: Callable[[], Any] | None = None,
        *,
        clock: Callable[[], float] = monotonic,
        start_method: str = "spawn",
        ready_timeout_seconds: float = 30.0,
    ) -> None:
        self._initializer = initializer
        self._clock = clock
        self._start_method = start_method
        self._ready_timeout_seconds = float(ready_timeout_seconds)
        self.generation: int = 0
        self._process: Any = None
        self._conn: Any = None
        self._ready: bool = False
        self._permanently_invalidated: bool = False
        self._seq: int = 0
        self.cold_start_history: list[dict[str, Any]] = []
        self.recovery_events: list[dict[str, Any]] = []

    @property
    def permanently_invalidated(self) -> bool:
        return bool(self._permanently_invalidated)

    @property
    def unconfirmed_process(self) -> Any:
        return self._process if (self._permanently_invalidated and self._process is not None) else None

    @property
    def total_initialization_solver_calls(self) -> int:
        return sum(int(ev.get("initialization_solver_calls", 0) or 0) for ev in self.cold_start_history)

    @property
    def uncertain_initialization_attempts(self) -> int:
        return sum(1 for ev in self.cold_start_history if ev.get("initialization_calls_uncertain"))

    @property
    def is_ready(self) -> bool:
        return bool(
            not self._permanently_invalidated
            and self._ready
            and self._process is not None
            and self._process.is_alive()
            and self._conn is not None
        )

    def invalidate_and_terminate(self) -> tuple[bool, float]:
        """Invalidate worker state and confirm OS termination before capacity can be reused.

        Retains the process reference and permanently invalidates this worker manager if
        process termination cannot be confirmed.
        """
        self._ready = False
        os_term_s = 0.0
        terminated = True
        proc = self._process
        conn = self._conn
        self._conn = None
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass
        if proc is not None and proc.pid is not None and proc.is_alive():
            t0 = self._clock()
            proc.terminate()
            proc.join(timeout=0.25)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=0.25)
            os_term_s = max(0.0, self._clock() - t0)
            terminated = not proc.is_alive()
        elif proc is not None and proc.pid is not None:
            try:
                proc.join(timeout=0.05)
            except Exception:
                pass
            terminated = not proc.is_alive()
        if terminated:
            self._process = None
        else:
            # Retain proc reference and block any replacement worker creation on this manager.
            self._process = proc
            self._permanently_invalidated = True
        return terminated, round(os_term_s, 6)

    def start(
        self,
        *,
        reason: str = "initial_launch",
        timeout_seconds: float | None = None,
        deadline: float | None = None,
    ) -> dict[str, Any]:
        """Launch a fresh worker generation and block until its readiness handshake completes."""
        if self._permanently_invalidated:
            raise RuntimeError("persistent_worker_permanently_invalidated_unconfirmed_termination")
        term_ok, prev_term_s = self.invalidate_and_terminate()
        if not term_ok or self._permanently_invalidated:
            self._permanently_invalidated = True
            raise RuntimeError("termination_unconfirmed_before_worker_launch")
        if deadline is not None and self._clock() >= deadline:
            raise RuntimeError("persistent_worker_deadline_before_launch")

        self.generation += 1
        gen = self.generation
        ctx = get_context(self._start_method)
        parent, child = ctx.Pipe(duplex=True)
        proc = ctx.Process(
            target=_persistent_worker_main,
            args=(child, self._initializer, gen),
            daemon=True,
        )
        t0 = self._clock()
        proc.start()
        child.close()
        t_launched = self._clock()
        process_launch_s = max(0.0, t_launched - t0)
        self._process = proc
        self._conn = parent

        # Subtract prior termination and process launch elapsed time from original deadline.
        if deadline is not None:
            rem_after_launch = deadline - self._clock()
            if rem_after_launch <= 0:
                t_ok, term_s = self.invalidate_and_terminate()
                rec = {
                    "worker_generation": gen,
                    "reason": reason,
                    "ready": False,
                    "error": "ready_handshake_deadline_after_launch",
                    "process_launch_s": round(process_launch_s, 6),
                    "ready_handshake_s": None,
                    "cold_start_total_s": None,
                    "termination_confirmed": t_ok,
                    "os_termination_overhead_s": round(prev_term_s + term_s, 6),
                    "initialization_solver_calls": 0,
                    "initialization_calls_uncertain": True,
                }
                self.cold_start_history.append(rec)
                raise RuntimeError(f"persistent_worker_deadline_before_handshake:gen={gen}")
            wait_budget = max(0.0, rem_after_launch) if timeout_seconds is None else max(0.0, min(float(timeout_seconds), rem_after_launch))
        else:
            wait_budget = self._ready_timeout_seconds if timeout_seconds is None else max(0.0, float(timeout_seconds))

        if not parent.poll(wait_budget):
            t_ok, term_s = self.invalidate_and_terminate()
            rec = {
                "worker_generation": gen,
                "reason": reason,
                "ready": False,
                "error": "ready_handshake_timeout",
                "process_launch_s": round(process_launch_s, 6),
                "ready_handshake_s": None,
                "cold_start_total_s": None,
                "termination_confirmed": t_ok,
                "os_termination_overhead_s": round(prev_term_s + term_s, 6),
                "initialization_solver_calls": 0,
                "initialization_calls_uncertain": True,
            }
            self.cold_start_history.append(rec)
            raise RuntimeError(f"persistent_worker_handshake_timeout:gen={gen}")

        try:
            kind, payload = parent.recv()
        except EOFError as exc:
            t_ok, term_s = self.invalidate_and_terminate()
            self.cold_start_history.append(
                {
                    "worker_generation": gen,
                    "reason": reason,
                    "ready": False,
                    "error": "ready_handshake_eof",
                    "process_launch_s": round(process_launch_s, 6),
                    "ready_handshake_s": None,
                    "cold_start_total_s": None,
                    "termination_confirmed": t_ok,
                    "os_termination_overhead_s": round(prev_term_s + term_s, 6),
                    "initialization_solver_calls": 0,
                    "initialization_calls_uncertain": True,
                }
            )
            raise RuntimeError(f"persistent_worker_handshake_eof:gen={gen}") from exc

        t_ready = self._clock()
        ready_handshake_s = max(0.0, t_ready - t_launched)
        cold_total_s = max(0.0, t_ready - t0)
        if kind != "ready" or not isinstance(payload, dict) or payload.get("worker_generation") != gen:
            t_ok, term_s = self.invalidate_and_terminate()
            err = payload.get("error") if isinstance(payload, dict) else f"unexpected_handshake:{kind}"
            self.cold_start_history.append(
                {
                    "worker_generation": gen,
                    "reason": reason,
                    "ready": False,
                    "error": str(err),
                    "process_launch_s": round(process_launch_s, 6),
                    "ready_handshake_s": None,
                    "cold_start_total_s": None,
                    "termination_confirmed": t_ok,
                    "os_termination_overhead_s": round(prev_term_s + term_s, 6),
                    "initialization_solver_calls": 0,
                    "initialization_calls_uncertain": True,
                }
            )
            raise RuntimeError(f"persistent_worker_handshake_failed:{err}")

        if deadline is not None and t_ready >= deadline:
            t_ok, term_s = self.invalidate_and_terminate()
            init_meta = payload.get("init_meta")
            init_calls = int(init_meta.get("initialization_solver_calls", 0) or 0) if isinstance(init_meta, dict) else 0
            rec = {
                "worker_generation": gen,
                "reason": reason,
                "ready": False,
                "error": "ready_handshake_past_deadline",
                "process_launch_s": round(process_launch_s, 6),
                "ready_handshake_s": round(ready_handshake_s, 6),
                "cold_start_total_s": round(cold_total_s, 6),
                "termination_confirmed": t_ok,
                "os_termination_overhead_s": round(prev_term_s + term_s, 6),
                "initialization_solver_calls": init_calls,
                "initialization_calls_uncertain": False,
                "init_meta": init_meta,
            }
            self.cold_start_history.append(rec)
            raise RuntimeError(f"persistent_worker_handshake_past_deadline:gen={gen}")

        init_meta = payload.get("init_meta")
        init_calls = int(init_meta.get("initialization_solver_calls", 0) or 0) if isinstance(init_meta, dict) else 0
        self._ready = True
        rec = {
            "worker_generation": gen,
            "reason": reason,
            "ready": True,
            "pid": payload.get("pid"),
            "process_launch_s": round(process_launch_s, 6),
            "ready_handshake_s": round(ready_handshake_s, 6),
            "cold_start_total_s": round(cold_total_s, 6),
            "prior_termination_overhead_s": prev_term_s,
            "initialization_solver_calls": init_calls,
            "initialization_calls_uncertain": False,
            "init_meta": init_meta,
        }
        self.cold_start_history.append(rec)
        if reason != "initial_launch":
            self.recovery_events.append(rec)
        return rec

    def ensure_ready(self, *, reason: str = "recovery", timeout_seconds: float | None = None) -> dict[str, Any] | None:
        """Ensure an initialized worker is ready; returns cold-start record if launched, else None."""
        if self.is_ready:
            return None
        return self.start(reason=reason, timeout_seconds=timeout_seconds)

    def shutdown(self) -> None:
        """Gracefully shut down the persistent worker and confirm process exit."""
        conn = self._conn
        proc = self._process
        if conn is not None and proc is not None and proc.is_alive():
            try:
                conn.send(("shutdown",))
                if conn.poll(0.5):
                    conn.recv()
                proc.join(timeout=0.5)
            except (BrokenPipeError, EOFError, OSError):
                pass
        self.invalidate_and_terminate()

    def run_task(
        self,
        task: Callable[..., Any],
        args: tuple[Any, ...],
        *,
        deadline: float,
        request_id: str | None = None,
        stage_id: int = 0,
        recover_before_run: bool = False,
    ) -> WorkerOutcome:
        """Dispatch one stage to the persistent worker without ever resetting `deadline`."""
        start = self._clock()
        self._seq += 1
        req_id = request_id or f"req_{self._seq}_{uuid.uuid4().hex[:8]}"
        recovered = False
        recovery_launch_s = 0.0
        recovery_handshake_s = 0.0
        recovery_total_s = 0.0

        def _censored_timings(*, launch_s: float | None, hs_s: float | None, rec_s: float, dispatch_s: float | None, os_term_s: float) -> dict[str, float | None]:
            return {
                "process_launch_s": launch_s,
                "ready_handshake_s": hs_s,
                "worker_recovery_s": round(rec_s, 6),
                "request_dispatch_s": dispatch_s,
                "worker_startup_s": None if rec_s == 0.0 and dispatch_s is None else round(rec_s, 6),
                "ipc_and_teardown_s": None,
                "os_termination_overhead_s": round(os_term_s, 6),
                "ipc_recv_monotonic": None,
            }

        if start >= deadline:
            return WorkerOutcome(
                "deadline_before_launch",
                None,
                0,
                0.0,
                start - deadline,
                termination_confirmed=True,
                stage_timings=_censored_timings(launch_s=0.0, hs_s=0.0, rec_s=0.0, dispatch_s=None, os_term_s=0.0),
                request_id=req_id,
                stage_id=stage_id,
                worker_generation=self.generation,
            )

        if self._permanently_invalidated:
            return WorkerOutcome(
                "termination_unconfirmed",
                None,
                0,
                max(0.0, self._clock() - start),
                max(0.0, self._clock() - deadline),
                error="persistent_worker_permanently_invalidated_unconfirmed_termination",
                termination_confirmed=False,
                stage_timings=_censored_timings(launch_s=None, hs_s=None, rec_s=0.0, dispatch_s=None, os_term_s=0.0),
                request_id=req_id,
                stage_id=stage_id,
                worker_generation=self.generation,
            )

        if not self.is_ready:
            if not recover_before_run:
                return WorkerOutcome(
                    "worker_unavailable",
                    None,
                    0,
                    max(0.0, self._clock() - start),
                    max(0.0, self._clock() - deadline),
                    error="persistent_worker_not_ready",
                    termination_confirmed=True,
                    stage_timings=_censored_timings(launch_s=None, hs_s=None, rec_s=0.0, dispatch_s=None, os_term_s=0.0),
                    request_id=req_id,
                    stage_id=stage_id,
                    worker_generation=self.generation,
                )
            rem_now = deadline - self._clock()
            ready_cold_starts = [
                float(ev["cold_start_total_s"])
                for ev in self.cold_start_history
                if ev.get("ready") and ev.get("cold_start_total_s") is not None
            ]
            if ready_cold_starts and rem_now <= min(ready_cold_starts):
                return WorkerOutcome(
                    "worker_unavailable_insufficient_recovery_time",
                    None,
                    0,
                    max(0.0, self._clock() - start),
                    max(0.0, self._clock() - deadline),
                    error=f"remaining_budget_below_min_cold_start:{rem_now:.3f}<={min(ready_cold_starts):.3f}",
                    termination_confirmed=True,
                    stage_timings=_censored_timings(launch_s=None, hs_s=None, rec_s=0.0, dispatch_s=None, os_term_s=0.0),
                    request_id=req_id,
                    stage_id=stage_id,
                    worker_generation=self.generation,
                )
            try:
                rec_info = self.start(reason="intra_request_recovery", deadline=deadline)
                recovered = True
                recovery_launch_s = float(rec_info["process_launch_s"])
                recovery_handshake_s = float(rec_info["ready_handshake_s"])
                recovery_total_s = float(rec_info["cold_start_total_s"])
            except RuntimeError as exc:
                end = self._clock()
                term_ok, term_s = self.invalidate_and_terminate()
                fail_status = "termination_unconfirmed" if (not term_ok or self._permanently_invalidated) else (
                    "worker_recovery_failed" if end < deadline else "deadline_during_recovery"
                )
                return WorkerOutcome(
                    fail_status,
                    None,
                    0,
                    max(0.0, end - start),
                    max(0.0, end - deadline),
                    error=str(exc),
                    termination_confirmed=term_ok,
                    stage_timings=_censored_timings(launch_s=None, hs_s=None, rec_s=round(end - start, 6), dispatch_s=None, os_term_s=term_s),
                    request_id=req_id,
                    stage_id=stage_id,
                    worker_generation=self.generation,
                    worker_recovered=True,
                )
            if self._clock() >= deadline:
                end = self._clock()
                return WorkerOutcome(
                    "deadline_after_recovery",
                    None,
                    0,
                    max(0.0, end - start),
                    max(0.0, end - deadline),
                    termination_confirmed=True,
                    stage_timings=_censored_timings(launch_s=recovery_launch_s, hs_s=recovery_handshake_s, rec_s=recovery_total_s, dispatch_s=None, os_term_s=0.0),
                    request_id=req_id,
                    stage_id=stage_id,
                    worker_generation=self.generation,
                    worker_recovered=recovered,
                )

        active_gen = self.generation
        conn = self._conn
        calls = 0
        value = None
        status = "worker_deadline"
        error: str | None = None
        terminated = True
        os_term_s = 0.0
        stale_rejected = 0
        first_msg_t: float | None = None
        ipc_recv_t: float | None = None
        worker_recv_t: float | None = None
        worker_sent_t: float | None = None

        try:
            # Drain any unexpected stale pipe frames before dispatching.
            while conn.poll(0.0):
                try:
                    _ = conn.recv()
                    stale_rejected += 1
                except EOFError:
                    break

            dispatch_sent_t = self._clock()
            conn.send(("run", req_id, stage_id, active_gen, task, args, deadline))

            while True:
                remaining = deadline - self._clock()
                if remaining <= 0:
                    break
                if not conn.poll(remaining):
                    break
                try:
                    msg = conn.recv()
                except EOFError:
                    status = "worker_exited_without_result"
                    break

                if not isinstance(msg, tuple) or len(msg) != 5:
                    stale_rejected += 1
                    continue
                kind, m_req, m_stage, m_gen, payload = msg
                if (m_req, m_stage, m_gen) != (req_id, stage_id, active_gen):
                    stale_rejected += 1
                    continue

                if kind == "solver_start":
                    if first_msg_t is None:
                        first_msg_t = self._clock()
                    calls += 1
                    if calls > 1:
                        status = "multiple_solver_calls_in_worker"
                        break
                    continue

                if kind == "result":
                    ipc_recv_t = self._clock()
                    pdict = payload if isinstance(payload, dict) else {}
                    value = pdict.get("value")
                    worker_recv_t = pdict.get("worker_recv_monotonic")
                    worker_sent_t = pdict.get("worker_sent_monotonic")
                    status = "completed" if ipc_recv_t < deadline else "late_result"
                    break

                if kind == "error":
                    ipc_recv_t = self._clock()
                    pdict = payload if isinstance(payload, dict) else {}
                    worker_recv_t = pdict.get("worker_recv_monotonic")
                    status = "worker_error"
                    error = str(pdict.get("error", "unknown_worker_error"))
                    break

                stale_rejected += 1
        except (BrokenPipeError, EOFError, OSError, ValueError) as exc:
            status = "worker_error"
            error = f"{type(exc).__name__}: {exc}"
        finally:
            if status != "completed":
                # Invalidate and confirm process termination before returning capacity.
                terminated, os_term_s = self.invalidate_and_terminate()

        end = self._clock()
        if status == "completed" and end >= deadline:
            status = "late_result"
            value = None
            terminated, extra_term_s = self.invalidate_and_terminate()
            os_term_s = round(os_term_s + extra_term_s, 6)
        if status != "completed":
            value = None
            if status == "worker_deadline" and stale_rejected > 0 and calls == 0:
                status = "stale_response_rejected"
        if not terminated:
            status = "termination_unconfirmed"
            value = None

        request_dispatch_s = (
            round(max(0.0, float(worker_recv_t) - dispatch_sent_t), 6)
            if worker_recv_t is not None
            else None
        )
        # Do not include waiting + termination in worker_startup_s when solver_start was unobserved.
        startup_s = round(max(0.0, first_msg_t - dispatch_sent_t), 6) if first_msg_t is not None else None
        ipc_teardown_s = round(max(0.0, end - ipc_recv_t), 6) if ipc_recv_t is not None else None
        timings: dict[str, float | None] = {
            "process_launch_s": round(recovery_launch_s, 6),
            "ready_handshake_s": round(recovery_handshake_s, 6),
            "worker_recovery_s": round(recovery_total_s, 6),
            "request_dispatch_s": request_dispatch_s,
            "worker_startup_s": startup_s,
            "ipc_and_teardown_s": ipc_teardown_s,
            "os_termination_overhead_s": round(os_term_s, 6),
            "ipc_recv_monotonic": ipc_recv_t,
            "worker_sent_monotonic": worker_sent_t,
        }
        return WorkerOutcome(
            status=status,
            value=value,
            solver_calls=calls,
            elapsed_seconds=max(0.0, end - start),
            deadline_overrun_seconds=max(0.0, end - deadline),
            error=error,
            termination_confirmed=terminated,
            stage_timings=timings,
            request_id=req_id,
            stage_id=stage_id,
            worker_generation=active_gen,
            stale_messages_rejected=stale_rejected,
            worker_recovered=recovered,
        )
