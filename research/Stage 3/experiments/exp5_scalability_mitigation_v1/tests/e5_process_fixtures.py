"""Minimal importable process fixtures; no scientific or solver imports."""
from time import sleep


def quick_task(*,deadline,signal_solver_start):
    signal_solver_start()
    return "ok"


def slow_task(*,deadline,signal_solver_start):
    signal_solver_start()
    sleep(2.)
    return "late"
