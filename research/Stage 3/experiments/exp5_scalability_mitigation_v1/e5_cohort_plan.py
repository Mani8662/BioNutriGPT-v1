"""Cohort reservation gate only; intentionally does not select participant IDs."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class CohortGate:
    ready: bool
    eligible_unused_count: int
    reason: str


def check_cohort_gate(eligible_ids: Iterable[int], historical_ids: Iterable[int],
                      e4_reserved_ids: Iterable[int] | None,
                      calibration_n: int = 20, evaluation_n: int = 100) -> CohortGate:
    """Read-only count check. No IDs are drawn, persisted or published here."""
    if e4_reserved_ids is None:
        return CohortGate(False,0,"E4 reservations unavailable; E5 selection prohibited")
    eligible=set(eligible_ids); historical=set(historical_ids); e4=set(e4_reserved_ids)
    remaining=eligible-historical-e4
    if len(remaining)<calibration_n+evaluation_n:
        return CohortGate(False,len(remaining),"insufficient disjoint eligible participants")
    return CohortGate(True,len(remaining),"reservation prerequisites met; selection still not finalized")
