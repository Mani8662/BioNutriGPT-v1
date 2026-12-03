"""Minimal importable process fixtures; no scientific or solver imports."""
import os
from time import monotonic, sleep


def init_lightweight():
    return {"ready_ok": True, "pid": os.getpid()}


def quick_task(*, deadline, signal_solver_start):
    signal_solver_start()
    return "ok"


def slow_task(*, deadline, signal_solver_start):
    signal_solver_start()
    sleep(2.0)
    return "late"


def silent_hang_task(*, deadline, signal_solver_start):
    sleep(2.0)
    return "silent"


def isolated_state_task(token, *, deadline, signal_solver_start):
    local_buf = [token]
    signal_solver_start()
    return {"pid": os.getpid(), "token": token, "local_len": len(local_buf), "ts": monotonic()}
