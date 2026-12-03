"""E5-only request matrices and gated runners. Importing never executes a solve."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from random import Random
from typing import Callable, Iterable, Mapping, Sequence

MODES=("pure_vegetarian","veg_nonveg_combo","pure_non_vegetarian")
CATALOGS=("C0_49","C250_250","Cmax_670")
CALIBRATION_CONFIGS=("full_A","full_C","fixed_80","fixed_160",
                     "adaptive_80_160_full","adaptive_160_320_full")
EVALUATION_ARMS=("full_A","full_C","reduced_C","adaptive_C")
CALIBRATION_MAX_CALLS_BY_CONFIG: Mapping[str, int] = {
    "full_A": 1,
    "full_C": 1,
    "fixed_80": 1,
    "fixed_160": 1,
    "adaptive_80_160_full": 3,
    "adaptive_160_320_full": 3,
}
EVALUATION_MAX_CALLS_BY_ARM: Mapping[str, int] = {
    "full_A": 1,
    "full_C": 1,
    "reduced_C": 1,
    "adaptive_C": 3,
}
E5_CALIB_ORDER_SEED = 202612035
E5_EVAL_ORDER_SEED = 202612036


@dataclass(frozen=True)
class RequestKey:
    phase: str
    participant_id: int
    dietary_mode: str
    catalog: str
    configuration: str


@dataclass(frozen=True)
class RequestMatrix:
    calibration: tuple[RequestKey,...]
    evaluation: tuple[RequestKey,...]
    maximum_calibration_solver_calls: int = 600
    maximum_evaluation_solver_calls: int = 5400
    calibration_order_seed: int = E5_CALIB_ORDER_SEED
    evaluation_order_seed: int = E5_EVAL_ORDER_SEED


@dataclass(frozen=True)
class ExecutionGate:
    e4_reservations_verified: bool
    historical_exclusions_verified: bool
    cohorts_frozen: bool
    development_reserves_measured: bool
    protocol_frozen: bool
    phase_authorized: str | None = None

    def require(self, phase: str) -> None:
        if not (self.e4_reservations_verified and self.historical_exclusions_verified
                and self.cohorts_frozen and self.development_reserves_measured
                and self.protocol_frozen and self.phase_authorized==phase):
            raise PermissionError(f"E5 {phase} execution gate is closed")


def _seeded_order(items: Sequence[str], tag: str, seed: int) -> tuple[str, ...]:
    rng = Random(int.from_bytes(sha256(f"{seed}|{tag}".encode()).digest()[:8], "big"))
    ordered = list(items)
    rng.shuffle(ordered)
    return tuple(ordered)


def make_request_matrix(calibration_ids: Sequence[int], evaluation_ids: Sequence[int], *,
                        e4_reserved_ids: Iterable[int] | None,
                        historical_excluded_ids: Iterable[int] | None,
                        reservations_verified: bool = False,
                        calibration_order_seed: int = E5_CALIB_ORDER_SEED,
                        evaluation_order_seed: int = E5_EVAL_ORDER_SEED) -> RequestMatrix:
    """Enumerate only externally supplied, disjoint IDs in prospective seeded comparator order."""
    if not reservations_verified or e4_reserved_ids is None or historical_excluded_ids is None:
        raise ValueError("E4 reservations and historical exclusions must be independently verified")
    cal=tuple(calibration_ids);ev=tuple(evaluation_ids)
    if len(cal)!=20 or len(ev)!=100 or len(set(cal))!=20 or len(set(ev))!=100:
        raise ValueError("expected 20 unique calibration and 100 unique evaluation adults")
    if set(cal)&set(ev) or (set(cal)|set(ev))&(set(e4_reserved_ids)|set(historical_excluded_ids)):
        raise ValueError("cohort overlap")
    calibration=tuple(
        RequestKey("calibration",pid,mode,"Cmax_670",cfg)
        for pid in cal
        for mode in MODES
        for cfg in _seeded_order(CALIBRATION_CONFIGS, f"{pid}|{mode}", calibration_order_seed)
    )
    evaluation=tuple(
        RequestKey("evaluation",pid,mode,cat,arm)
        for pid in ev
        for mode in MODES
        for cat in CATALOGS
        for arm in _seeded_order(EVALUATION_ARMS, f"{pid}|{mode}|{cat}", evaluation_order_seed)
    )
    assert len(calibration)==360 and len(evaluation)==3600
    return RequestMatrix(
        calibration,
        evaluation,
        calibration_order_seed=calibration_order_seed,
        evaluation_order_seed=evaluation_order_seed,
    )


def run_calibration(matrix: RequestMatrix, gate: ExecutionGate,
                    executor: Callable[[RequestKey],object],
                    checkpoint: Callable[[RequestKey,object],None], *,
                    completed: frozenset[RequestKey] = frozenset()) -> None:
    """Future-only gated, checkpointed one-pass calibration runner."""
    gate.require("calibration")
    for key in matrix.calibration:
        if key in completed:continue
        checkpoint(key,executor(key))


def run_evaluation(matrix: RequestMatrix, gate: ExecutionGate,
                   executor: Callable[[RequestKey],object],
                   checkpoint: Callable[[RequestKey,object],None], *,
                   completed: frozenset[RequestKey] = frozenset()) -> None:
    """Future-only gated, checkpointed locked evaluation runner."""
    gate.require("evaluation")
    for key in matrix.evaluation:
        if key in completed:continue
        checkpoint(key,executor(key))
