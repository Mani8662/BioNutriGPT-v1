"""Experimental comparator-neutral process watchdog; no solver import.

Process startup and IPC are inside the supplied monotonic deadline. Termination is
best-effort OS process control, not a hard real-time guarantee.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from multiprocessing import get_context
from time import monotonic
from typing import Any, Callable, Mapping


@dataclass(frozen=True)
class WorkerOutcome:
    status: str
    value: Any
    solver_calls: int
    elapsed_seconds: float
    deadline_overrun_seconds: float
    error: str | None = None
    termination_confirmed: bool = True
    stage_timings: Mapping[str, float] = field(default_factory=dict)


def _entry(conn: Any, task: Callable[...,Any], args: tuple[Any,...], deadline: float) -> None:
    def signal_solver_start() -> None:
        conn.send(("solver_start",None))
    try:
        value=task(*args,deadline=deadline,signal_solver_start=signal_solver_start)
        conn.send(("result",value))
    except BaseException as exc:
        try:
            conn.send(("error",f"{type(exc).__name__}: {exc}"))
        except (BrokenPipeError,EOFError,OSError):
            pass
    finally:
        conn.close()


def run_with_watchdog(task: Callable[...,Any], args: tuple[Any,...], *,
                      deadline: float, clock: Callable[[],float] = monotonic,
                      start_method: str = "spawn") -> WorkerOutcome:
    """Task must be top-level/picklable and signal just before actual milp call."""
    start=clock()
    if start>=deadline:
        return WorkerOutcome("deadline_before_launch",None,0,0.,start-deadline)
    ctx=get_context(start_method)
    parent,child=ctx.Pipe(duplex=False)
    process=ctx.Process(target=_entry,args=(child,task,args,deadline),daemon=True)
    calls=0;value=None;status="worker_deadline";error=None;terminated=True
    first_msg_t=None;ipc_recv_t=None;os_term_s=0.0
    try:
        process.start()
        child.close()
        while True:
            remaining=deadline-clock()
            if remaining<=0:
                break
            if not parent.poll(remaining):
                break
            try:
                kind,payload=parent.recv()
            except EOFError:
                status="worker_exited_without_result"
                break
            if kind=="solver_start":
                if first_msg_t is None:
                    first_msg_t=clock()
                calls+=1
                if calls>1:
                    status="multiple_solver_calls_in_worker"
                    break
                continue
            if kind=="result":
                ipc_recv_t=clock()
                value=payload;status="completed" if ipc_recv_t<deadline else "late_result"
                break
            if kind=="error":
                ipc_recv_t=clock()
                status="worker_error";error=payload
                break
    except (OSError,ValueError) as exc:
        status="worker_error";error=f"{type(exc).__name__}: {exc}"
    finally:
        if process.pid is not None and status=="completed":
            join_budget=min(0.5,max(0.05,deadline-clock()))
            process.join(timeout=join_budget)
        if process.pid is not None and process.is_alive():
            t_term0=clock()
            process.terminate()
            process.join(timeout=0.25)
            if process.is_alive():
                process.kill()
                process.join(timeout=0.25)
            os_term_s=max(0.0,clock()-t_term0)
            terminated=not process.is_alive()
        parent.close()
        child.close()
    end=clock()
    if status=="completed" and end>=deadline:
        status="late_result";value=None
    if status!="completed":
        value=None
    if not terminated:
        status="termination_unconfirmed";value=None
    startup_s=max(0.0,(first_msg_t-start) if first_msg_t is not None else (end-start))
    ipc_teardown_s=max(0.0,(end-ipc_recv_t) if ipc_recv_t is not None else 0.0)
    timings={
        "worker_startup_s": round(startup_s,6),
        "ipc_and_teardown_s": round(ipc_teardown_s,6),
        "os_termination_overhead_s": round(os_term_s,6),
        "ipc_recv_monotonic": ipc_recv_t if ipc_recv_t is not None else end,
    }
    return WorkerOutcome(status,value,calls,end-start,max(0.,end-deadline),error,terminated,timings)
