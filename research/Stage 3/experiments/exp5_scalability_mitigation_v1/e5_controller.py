"""Pure E5 request controller; solver and clock are injected for inexpensive tests."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isclose
from time import monotonic
from typing import Callable, Mapping, Sequence

from e5_core import CanonicalRow, Food, StructuralFailure
from e5_objective import ObjectiveBreakdown, reconstruct_arm_c


@dataclass(frozen=True)
class SolverResult:
    status_code: int | None
    basket: Mapping[str, int] | None
    claimed_objective: float | None = None
    message: str = ""


@dataclass(frozen=True)
class RequestResult:
    status: str
    basket: Mapping[str, int] | None
    objective: float | None
    solver_calls: int
    elapsed_seconds: float
    pool_sizes_attempted: tuple[int, ...]
    rejected_candidates: tuple[str, ...]


@dataclass
class VerifiedIncumbents:
    full_foods: Mapping[str, Food]
    rows: Sequence[CanonicalRow]
    target_kcal: float
    independent_verify: Callable[[Mapping[str,int]], bool]
    best_basket: Mapping[str,int] | None = None
    best_objective: float | None = None
    rejections: list[str] = field(default_factory=list)

    def consider(self, candidate: SolverResult) -> bool:
        if candidate.basket is None:
            self.rejections.append("no_incumbent")
            return False
        try:
            if not self.independent_verify(candidate.basket):
                raise ValueError("full_catalog_verification_failed")
            value = reconstruct_arm_c(candidate.basket,self.full_foods,self.rows,self.target_kcal)
            if candidate.claimed_objective is not None and not isclose(
                    value.total,candidate.claimed_objective,rel_tol=1e-5,abs_tol=1e-5):
                raise ValueError("objective_mismatch")
        except (ValueError, KeyError, TypeError) as exc:
            self.rejections.append(str(exc))
            return False
        if self.best_objective is None or value.total < self.best_objective-1e-9:
            self.best_basket=dict(candidate.basket)
            self.best_objective=value.total
            return True
        self.rejections.append("not_better_than_verified_incumbent")
        return False


def classify_failure(*, structural: str | None = None, solver_status: int | None = None,
                     full_catalog_attempted: bool = False) -> str:
    if structural:
        return "structural:"+structural
    if solver_status == 2:
        return "mathematical_infeasible" if full_catalog_attempted else "reduced_pool_infeasible"
    if solver_status == 1:
        return "solver_timeout_no_verified_plan"
    return "no_verified_plan"


def run_request(*, build_pools: Callable[[], Sequence[Sequence[str]]],
                solve: Callable[[tuple[str,...],float],SolverResult],
                structural_check: Callable[[tuple[str,...]],None] | None = None,
                full_foods: Mapping[str,Food], rows: Sequence[CanonicalRow],
                target_kcal: float, independent_verify: Callable[[Mapping[str,int]],bool],
                budget_seconds: float = 5.0, reserve_seconds: float = 0.10,
                fractions: Sequence[float] = (0.2,0.3,0.5),
                require_full_terminal: bool = False,
                clock: Callable[[],float] = monotonic) -> RequestResult:
    """Clock begins before selection. No result completed after deadline is accepted.

    A blocking in-process solver cannot be forcibly interrupted here; the eventual
    production experimental harness must add a matched watchdog or report best-effort.
    """
    if budget_seconds <= 0 or reserve_seconds < 0 or not fractions or any(x <= 0 for x in fractions):
        raise ValueError("invalid budget/schedule")
    start=clock(); deadline=start+budget_seconds
    bank=VerifiedIncumbents(full_foods,rows,target_kcal,independent_verify)
    calls=0; attempted=[]; last_status=None; full_solver_invoked=False
    def result(status:str) -> RequestResult:
        return RequestResult(status,bank.best_basket if status=="accepted" else None,
            bank.best_objective if status=="accepted" else None,calls,clock()-start,
            tuple(attempted),tuple(bank.rejections))
    try:
        pools=tuple(tuple(p) for p in build_pools())
    except StructuralFailure as exc:
        return result(classify_failure(structural=exc.code))
    if not pools or any(not p for p in pools):
        return result("structural:empty_candidate_pool")
    if (any(len(p)!=len(set(p)) or not set(p)<=set(full_foods) for p in pools)
            or any(not set(a).issubset(b) for a,b in zip(pools,pools[1:]))
            or (require_full_terminal and set(pools[-1])!=set(full_foods))):
        return result("structural:non_nested_or_missing_full_catalog")
    if len(fractions)<len(pools):
        raise ValueError("one time allocation per pool required")
    for index,pool in enumerate(pools):
        if clock()>=deadline:
            return result("deadline_exceeded")
        attempted.append(len(pool))
        if structural_check is not None:
            try:
                structural_check(pool)
            except StructuralFailure as exc:
                bank.rejections.append(classify_failure(structural=exc.code))
                continue
        if clock()>=deadline:
            return result("deadline_exceeded")
        remaining=deadline-clock()-reserve_seconds
        if remaining<=0:
            break
        allowance=min(remaining,budget_seconds*fractions[index])
        calls+=1
        try:
            candidate=solve(pool,allowance)
        except StructuralFailure as exc:
            bank.rejections.append(classify_failure(structural=exc.code))
            continue
        full_solver_invoked = full_solver_invoked or set(pool)==set(full_foods)
        # HiGHS may overrun its requested time: late output never counts as success.
        if clock()>=deadline:
            return result("deadline_exceeded")
        last_status=candidate.status_code
        bank.consider(candidate)
        if clock()>=deadline:
            return result("deadline_exceeded")
        if bank.best_basket is not None and index==len(pools)-1:
            break
    if clock()>=deadline:
        return result("deadline_exceeded")
    if bank.best_basket is not None:
        # Final independent check is charged to the same clock.
        if not independent_verify(bank.best_basket) or clock()>=deadline:
            return result("deadline_exceeded" if clock()>=deadline else "final_verification_failed")
        return result("accepted")
    return result(classify_failure(solver_status=last_status,full_catalog_attempted=full_solver_invoked))
