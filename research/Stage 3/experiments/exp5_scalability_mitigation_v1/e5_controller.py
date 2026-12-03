"""Pure E5 request controller; solver and clock are injected for inexpensive tests."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from time import monotonic
from typing import Callable, Mapping, Sequence

from e5_core import CanonicalRow, Food, StructuralFailure
from e5_objective import compare_reported_objective, reconstruct_arm_a, reconstruct_arm_c


@dataclass(frozen=True)
class SolverResult:
    status_code: int | None
    basket: Mapping[str, int] | None
    claimed_objective: float | None = None
    message: str = ""
    solver_calls: int = 1
    deadline_overrun_seconds: float = 0.0
    stage_timings: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class RequestResult:
    status: str
    basket: Mapping[str, int] | None
    objective: float | None
    solver_calls: int
    elapsed_seconds: float
    pool_sizes_attempted: tuple[int, ...]
    rejected_candidates: tuple[str, ...]
    warnings: tuple[str, ...] = ()
    worker_events: tuple[str, ...] = ()
    worker_overruns_seconds: tuple[float, ...] = ()
    deadline_overrun_seconds: float = 0.0
    serialization_seconds: float = 0.0
    serialized_response: str | None = None
    stage_timings: Mapping[str, float] = field(default_factory=dict)
    worker_stage_observations: tuple[Mapping[str, float | None], ...] = ()


def allocation_weights(pool_count: int) -> tuple[float,...]:
    """Prespecified stage weights after deduplication; final stage inherits unused time."""
    if pool_count==1:return (1.,)
    if pool_count==2:return (.4,.6)
    if pool_count==3:return (.2,.3,.5)
    raise ValueError("E5 permits one to three distinct pools")


@dataclass
class VerifiedIncumbents:
    full_foods: Mapping[str, Food]
    rows: Sequence[CanonicalRow]
    target_kcal: float
    independent_verify: Callable[[Mapping[str,int]], bool]
    arm_id: str = "full_C"
    locked_quantities: Mapping[str,int] = field(default_factory=dict)
    best_basket: Mapping[str,int] | None = None
    best_objective: float | None = None
    rejections: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def consider(self, candidate: SolverResult, attempted_pool: Sequence[str] | None = None) -> bool:
        if candidate.basket is None:
            self.rejections.append("no_incumbent")
            return False
        try:
            if attempted_pool is not None and not set(candidate.basket) <= set(attempted_pool):
                raise ValueError("candidate_outside_attempted_pool")
            if not set(candidate.basket) <= set(self.full_foods):
                raise ValueError("candidate_outside_full_catalog")
            if any(candidate.basket.get(fid,0) != qty for fid,qty in self.locked_quantities.items()):
                raise ValueError("locked_quantity_mismatch")
            if not self.independent_verify(candidate.basket):
                raise ValueError("full_catalog_verification_failed")
            value = (reconstruct_arm_a(candidate.basket,self.full_foods,self.target_kcal)
                     if self.arm_id == "full_A" else
                     reconstruct_arm_c(candidate.basket,self.full_foods,self.rows,self.target_kcal).total)
            comparison = compare_reported_objective(value,candidate.claimed_objective)
            if comparison == "nonminimal_auxiliary_objective":
                self.warnings.append(comparison)
        except (ValueError, KeyError, TypeError) as exc:
            self.rejections.append(str(exc))
            return False
        if self.best_objective is None or value < self.best_objective-1e-9:
            self.best_basket=dict(candidate.basket)
            self.best_objective=value
            return True
        self.rejections.append("not_better_than_verified_incumbent")
        return False


def classify_failure(*, structural: str | None = None, solver_status: int | None = None,
                     full_catalog_attempted: bool = False,
                     full_catalog_infeasible: bool | None = None) -> str:
    if structural:
        return "structural:"+structural
    if solver_status == 2:
        is_full_inf = full_catalog_attempted if full_catalog_infeasible is None else full_catalog_infeasible
        return "mathematical_infeasible" if is_full_inf else "reduced_pool_infeasible"
    if solver_status == 1:
        return "solver_timeout_no_verified_plan"
    return "no_verified_plan"


def run_request(*, build_pools: Callable[[], Sequence[Sequence[str]]],
                solve: Callable[[tuple[str,...],float],SolverResult],
                structural_check: Callable[[tuple[str,...]],None] | None = None,
                full_foods: Mapping[str,Food], rows: Sequence[CanonicalRow],
                target_kcal: float, independent_verify: Callable[[Mapping[str,int]],bool],
                arm_id: str = "full_C", locked_quantities: Mapping[str,int] | None = None,
                inventory_check: Callable[[],None] | None = None,
                require_inventory: bool = True,
                finalize_response: Callable[[RequestResult],str] | None = None,
                budget_seconds: float = 5.0, reserve_seconds: float = 0.10,
                fractions: Sequence[float] | None = None,
                require_full_terminal: bool = False,
                request_start_time: float | None = None,
                initial_stage_timings: Mapping[str, float] | None = None,
                clock: Callable[[],float] = monotonic) -> RequestResult:
    """Clock begins before selection. No result completed after deadline is accepted.

    A blocking in-process solver cannot be forcibly interrupted here; the eventual
    production experimental harness must add a matched watchdog or report best-effort.
    """
    if budget_seconds <= 0 or reserve_seconds < 0 or reserve_seconds>=budget_seconds:
        raise ValueError("invalid budget/schedule")
    start=clock() if request_start_time is None else request_start_time
    deadline=start+budget_seconds
    bank=VerifiedIncumbents(full_foods,rows,target_kcal,independent_verify,
                           arm_id,locked_quantities or {})
    effective_full_ids=set(full_foods)-{fid for fid,q in (locked_quantities or {}).items() if q==0}
    calls=0; attempted=[]; last_status=None; full_solver_invoked=False; full_catalog_infeasible=False
    worker_events=[];worker_overruns=[]; worker_observations: list[dict[str, float | int | str | None]] = []
    timings: dict[str, float | None] = {k: (None if v is None else float(v)) for k, v in (initial_stage_timings or {}).items()}
    for k in (
        "process_launch_s",
        "ready_handshake_s",
        "worker_recovery_s",
        "request_dispatch_s",
        "worker_startup_s",
        "matrix_build_s",
        "milp_s",
        "extraction_s",
        "ipc_transfer_s",
        "ipc_and_teardown_s",
        "os_termination_overhead_s",
        "worker_result_overhead_s",
    ):
        timings.setdefault(k, None)
    timings.setdefault("verification_s", 0.0)
    timings.setdefault("serialization_s", 0.0)
    timings.setdefault("parent_finalization_overhead_s", 0.0)
    def result(status:str) -> RequestResult:
        now=clock()
        return RequestResult(status,bank.best_basket if status=="accepted" else None,
            bank.best_objective if status=="accepted" else None,calls,now-start,
            tuple(attempted),tuple(bank.rejections),tuple(bank.warnings),
            tuple(worker_events),tuple(worker_overruns),max(0.,now-deadline),
            stage_timings=dict(timings),
            worker_stage_observations=tuple(worker_observations))
    def finish(status:str) -> RequestResult:
        """Serialize successes and failures within the charged request clock."""
        serialize_start=clock()
        payload=finalize_response(result(status)) if finalize_response is not None else None
        if clock()>=deadline and status!="deadline_exceeded":
            status="deadline_exceeded"
            payload=finalize_response(result(status)) if finalize_response is not None else None
        ser_s=clock()-serialize_start
        timings["serialization_s"]=round(timings.get("serialization_s",0.0)+ser_s,6)
        timings["parent_finalization_overhead_s"]=round(timings["verification_s"]+timings["serialization_s"],6)
        return replace(result(status),serialization_seconds=ser_s,
                       serialized_response=payload,stage_timings=dict(timings))
    if arm_id not in {"full_A","full_C","reduced_C","adaptive_C"}:
        raise ValueError("unknown comparator arm")
    if require_inventory:
        if inventory_check is None:
            return finish("structural:canonical_inventory_unverified")
        try:
            inventory_check()
        except (StructuralFailure,ValueError) as exc:
            return finish("structural:canonical_inventory_invalid:"+str(exc))
    try:
        pools=tuple(tuple(p) for p in build_pools())
    except StructuralFailure as exc:
        return finish(classify_failure(structural=exc.code))
    if not pools or any(not p for p in pools):
        return finish("structural:empty_candidate_pool")
    if (any(len(p)!=len(set(p)) or not set(p)<=set(full_foods) for p in pools)
            or any(not set(a).issubset(b) for a,b in zip(pools,pools[1:]))
            or (require_full_terminal and set(pools[-1]) not in (effective_full_ids,set(full_foods)))):
        return finish("structural:non_nested_or_missing_full_catalog")
    weights=tuple(fractions) if fractions is not None else allocation_weights(len(pools))
    if len(weights)!=len(pools) or any(x<=0 for x in weights):
        raise ValueError("one positive weight per pool required")
    worker_cutoff=deadline-reserve_seconds
    for index,pool in enumerate(pools):
        if clock()>=deadline:
            return finish("deadline_exceeded")
        attempted.append(len(pool))
        if structural_check is not None:
            try:
                structural_check(pool)
            except StructuralFailure as exc:
                bank.rejections.append(classify_failure(structural=exc.code))
                continue
        if clock()>=deadline:
            return finish("deadline_exceeded")
        remaining=worker_cutoff-clock()
        if remaining<=0:
            break
        allowance=remaining*weights[index]/sum(weights[index:])
        try:
            candidate=solve(pool,allowance)
        except StructuralFailure as exc:
            bank.rejections.append(classify_failure(structural=exc.code))
            continue
        if candidate.solver_calls not in (0,1):
            raise ValueError("one worker stage may call solver at most once")
        calls+=candidate.solver_calls
        worker_events.append(candidate.message)
        worker_overruns.append(candidate.deadline_overrun_seconds)
        worker_observations.append({
            "pool_size": len(pool),
            "solver_calls": int(candidate.solver_calls),
            "message": candidate.message,
            "deadline_overrun_seconds": float(candidate.deadline_overrun_seconds),
            **{
                tk: candidate.stage_timings.get(tk)
                for tk in (
                    "process_launch_s",
                    "ready_handshake_s",
                    "worker_recovery_s",
                    "request_dispatch_s",
                    "worker_startup_s",
                    "matrix_build_s",
                    "milp_s",
                    "extraction_s",
                    "ipc_transfer_s",
                    "ipc_and_teardown_s",
                    "os_termination_overhead_s",
                    "worker_result_overhead_s",
                )
            },
        })
        for tk in (
            "process_launch_s",
            "ready_handshake_s",
            "worker_recovery_s",
            "request_dispatch_s",
            "worker_startup_s",
            "matrix_build_s",
            "milp_s",
            "extraction_s",
            "ipc_transfer_s",
            "ipc_and_teardown_s",
            "os_termination_overhead_s",
        ):
            val=candidate.stage_timings.get(tk)
            if val is not None:
                prev=timings.get(tk)
                timings[tk]=round((0.0 if prev is None else float(prev))+float(val),6)
        w_oh=candidate.stage_timings.get("worker_result_overhead_s")
        if w_oh is not None:
            prev_w=timings.get("worker_result_overhead_s")
            timings["worker_result_overhead_s"]=round(max((0.0 if prev_w is None else float(prev_w)),float(w_oh)),6)
        is_full_pool = set(pool) in (effective_full_ids, set(full_foods))
        full_solver_invoked = full_solver_invoked or (candidate.solver_calls == 1 and is_full_pool)
        last_status = candidate.status_code
        # A candidate arriving after the worker cutoff is late for this solve.
        # Preserve an earlier parent-owned verified incumbent for final response.
        if clock()>=deadline:
            return finish("deadline_exceeded")
        if clock()>=worker_cutoff:
            bank.rejections.append("late_candidate_after_worker_cutoff")
            break
        if (
            is_full_pool
            and candidate.solver_calls == 1
            and candidate.status_code == 2
            and not candidate.message.startswith(("worker_deadline", "late_result", "worker_error", "stale_response_rejected", "termination_unconfirmed", "worker_unavailable"))
        ):
            full_catalog_infeasible = True
        if candidate.message.startswith("termination_unconfirmed"):
            bank.rejections.append("termination_unconfirmed")
            break
        if candidate.message.startswith("worker_unavailable"):
            bank.rejections.append(candidate.message.split(":", 1)[0])
            break
        t_ver0=clock()
        bank.consider(candidate,pool)
        timings["verification_s"]=round(timings["verification_s"]+(clock()-t_ver0),6)
        if clock()>=deadline:
            return finish("deadline_exceeded")
        if bank.best_basket is not None and index==len(pools)-1:
            break
    if clock()>=deadline:
        return finish("deadline_exceeded")
    if bank.best_basket is not None:
        # Final independent check is charged to the same clock.
        t_fver0=clock()
        final_ok=independent_verify(bank.best_basket)
        timings["verification_s"]=round(timings["verification_s"]+(clock()-t_fver0),6)
        if not final_ok or clock()>=deadline:
            return finish("deadline_exceeded" if clock()>=deadline else "final_verification_failed")
        return finish("accepted")
    return finish(classify_failure(solver_status=last_status,
                                   full_catalog_attempted=full_solver_invoked,
                                   full_catalog_infeasible=full_catalog_infeasible))
