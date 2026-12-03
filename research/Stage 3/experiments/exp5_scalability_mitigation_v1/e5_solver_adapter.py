"""Experimental E5 adapter to read-only E3/Stage3 construction; no import-time solve."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from math import isfinite
from pathlib import Path
from time import monotonic
from typing import Any, Mapping, Sequence
import json
import sys
import uuid

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, hstack, lil_matrix, vstack

HERE=Path(__file__).resolve().parent
E3=HERE.parent/"exp3_catalog_scalability_v1"
if str(E3) not in sys.path:sys.path.insert(0,str(E3))
_previous_bytecode_policy=sys.dont_write_bytecode
try:
    # This repository tracks historical .pyc files; read-only imports must not
    # rewrite them as a side effect of E5 verification.
    sys.dont_write_bytecode=True
    import exp3_solvers as e3  # read-only source of frozen matrix formulas
    import exp3_independent_verifier as e3v  # source parity check only
    import stage3_milp_solver as s3  # read-only base MILP builder
finally:
    sys.dont_write_bytecode=_previous_bytecode_policy

from e5_controller import RequestResult, SolverResult, allocation_weights, run_request
from e5_core import CanonicalRow, Food, SelectionRequest, StructuralFailure, nested_pools, rank_candidates
from e5_verifier import FullVerifier,category_rules
from e5_watchdog import PersistentWorker, run_with_watchdog


@dataclass(frozen=True)
class FullContext:
    stage2_input: Mapping[str,Any]
    raw_food_rows: tuple[Mapping[str,Any],...]
    dietary_mode: str
    policy: str
    allow_zero_dairy: bool
    excluded_ids: frozenset[str]
    locked_quantities: Mapping[str,int]
    preferred_ids: frozenset[str]
    foods: Mapping[str,Food]
    food_items: tuple[Any,...]
    rows: tuple[CanonicalRow,...]


@dataclass(frozen=True)
class MatrixBundle:
    c: np.ndarray
    integrality: np.ndarray
    bounds: Bounds
    constraints: LinearConstraint
    food_ids: tuple[str,...]
    arm_id: str


def prepare_full_context(stage2_input: Mapping[str,Any], food_rows: Sequence[Mapping[str,Any]],
                         dietary_mode: str, *, policy: str = "standard",
                         allow_zero_dairy: bool = False,
                         excluded_ids: frozenset[str] = frozenset(),
                         locked_quantities: Mapping[str,int] | None = None,
                         preferred_ids: frozenset[str] = frozenset()) -> FullContext:
    """Apply the E3 eligibility policy once, before any pool reduction."""
    stage=s3._parse_stage2_input(stage2_input)
    required={code for code in s3.NUTRIENT_CODES if
              stage.rule_metadata.get(code,{}).get("planning_role") not in {"report_only","exposure_reporting"}}
    if len({str(r["food_id"]) for r in food_rows})!=len(food_rows):
        raise StructuralFailure("duplicate_food_id")
    policy_excl=e3v.excluded_ids_for_policy(food_rows,dietary_mode,policy)
    forbidden=policy_excl|set(excluded_ids)
    items=e3.food_rows_to_food_items(food_rows)
    rows_by_id={str(r["food_id"]):r for r in food_rows}
    eligible=tuple(item for item in items if item.food_id not in forbidden and
                   not required.intersection(item.unknown_nutrients))
    locks=dict(locked_quantities or {})
    if any(type(q) is not int or not 0<=q<=3 for q in locks.values()):
        raise StructuralFailure("invalid_locked_quantity")
    if any(fid not in {f.food_id for f in eligible} for fid,q in locks.items() if q>0):
        raise StructuralFailure("locked_food_unavailable")
    if len(eligible)<s3.MIN_ACTIVE_DISHES:
        raise StructuralFailure("insufficient_nutrient_data")
    s3._validate_catalog_categories(eligible,dietary_mode=dietary_mode,
                                     allow_zero_dairy=allow_zero_dairy)
    foods={item.food_id:Food(item.food_id,item.category,item.dietary_type,
             item.data_source,{code:rows_by_id[item.food_id]["nutrients_per_serving"].get(code)
                              for code in s3.NUTRIENT_CODES},item.selection_cost)
           for item in eligible}
    verifier=FullVerifier(foods,stage2_input,dietary_mode,frozenset(forbidden),locks,
                          allow_zero_dairy)
    rows=verifier.canonical_rows()
    # Cross-check the independent coefficients against E3's frozen U2 extractor.
    F=np.asarray([[float(item.nutrients_per_serving[code]) for code in s3.NUTRIENT_CODES]
                  for item in eligible],dtype=float)
    reference=e3v.extract_canonical_rules_exact_u2(s3._unwrap_stage2_input(stage2_input),F)
    if len(reference)!=len(rows) or any(
        ref["desc"]!=row.name or not np.allclose(ref["a"],[row.a[i.food_id] for i in eligible])
        or not np.allclose(ref["d_u2"],[row.d2[i.food_id] for i in eligible])
        or not np.isclose(ref["b"],row.rhs) or not np.isclose(ref["scale"],row.scale)
        for ref,row in zip(reference,rows)):
        raise ValueError("independent_E5_E3_canonical_parity_failed")
    verifier.validate_inventory(rows)
    return FullContext(stage2_input,tuple(food_rows),dietary_mode,policy,allow_zero_dairy,
                       frozenset(forbidden),locks,preferred_ids,foods,eligible,rows)


def assert_zero_extension_equivalence(context: FullContext, pool_ids: Sequence[str]) -> None:
    """Check every canonical nominal and U2 coefficient after restricting columns."""
    ids=tuple(pool_ids)
    if not ids or len(ids)!=len(set(ids)) or not set(ids)<=set(context.foods):
        raise ValueError("invalid_pool")
    by={item.food_id:item for item in context.food_items}
    F=np.asarray([[float(by[fid].nutrients_per_serving[code]) for code in s3.NUTRIENT_CODES]
                  for fid in ids],dtype=float)
    restricted=e3v.extract_canonical_rules_exact_u2(s3._unwrap_stage2_input(context.stage2_input),F)
    if len(restricted)!=len(context.rows):raise ValueError("row_count_changed")
    for got,full in zip(restricted,context.rows):
        if (got["desc"]!=full.name or not np.allclose(got["a"],[full.a[fid] for fid in ids])
            or not np.allclose(got["d_u2"],[full.d2[fid] for fid in ids])
            or not np.isclose(got["b"],full.rhs) or not np.isclose(got["scale"],full.scale)):
            raise ValueError("zero_extension_not_equivalent")


def build_e3_matrix(context: FullContext, pool_ids: Sequence[str], arm_id: str) -> MatrixBundle:
    """Replicate frozen E3 A/C matrix construction on a restricted food list."""
    if arm_id not in {"full_A","full_C","reduced_C","adaptive_C"}:
        raise ValueError("unsupported arm")
    ids=tuple(pool_ids)
    assert_zero_extension_equivalence(context,ids)
    lookup={item.food_id:item for item in context.food_items}
    foods=[lookup[fid] for fid in ids]
    s3._validate_catalog_categories(foods,dietary_mode=context.dietary_mode,
                                     allow_zero_dairy=context.allow_zero_dairy)
    stage=s3._parse_stage2_input(context.stage2_input)
    c,integrality,bounds,constraints,info=s3._make_sparse_constraints(
        foods,stage,gamma=.10,dietary_mode=context.dietary_mode,
        allow_zero_dairy=context.allow_zero_dairy)
    lower=bounds.lb.copy(); upper=bounds.ub.copy();m=len(foods)
    for k,code in enumerate(s3.NUTRIENT_CODES):
        if stage.rule_metadata.get(code,{}).get("planning_role") not in {"report_only","exposure_reporting"}:
            upper[info["indices"]["e_plus"]+k]=0.
            upper[info["indices"]["e_minus"]+k]=0.
    for i,f in enumerate(foods):
        if f.food_id in context.locked_quantities:
            q=context.locked_quantities[f.food_id]
            lower[i]=upper[i]=float(q)
            lower[m+i]=upper[m+i]=1. if q else 0.
    if any(q>0 and fid not in ids for fid,q in context.locked_quantities.items()):
        raise StructuralFailure("locked_food_outside_pool")
    F=info["food_matrix"];kcal=F[s3.NUTRIENT_INDEX["DR1TKCAL"]]
    extra=[]
    for code,fac,lo,hi in (("DR1TPROT",4.,.10,.35),("DR1TCARB",4.,.45,.65),
                           ("DR1TTFAT",9.,.20,.35)):
        macro=F[s3.NUTRIENT_INDEX[code]]*fac
        extra.extend((lo*kcal-macro,macro-hi*kcal))
    ratio=stage.baselines["DR1TSODI"]/(stage.baselines["DR1TPOTA"]+1.)
    extra.append(F[s3.NUTRIENT_INDEX["DR1TSODI"]]-ratio*F[s3.NUTRIENT_INDEX["DR1TPOTA"]])
    extra.append(.014*kcal-F[s3.NUTRIENT_INDEX["DR1TFIBE"]])
    block=np.zeros((len(extra),len(c)),dtype=float)
    block[:,:m]=np.asarray(extra)
    A=vstack((constraints.A,coo_matrix(block)),format="csr")
    lb=np.r_[constraints.lb,np.full(len(extra),-np.inf)]
    ub=np.r_[constraints.ub,np.zeros(6),ratio,np.zeros(1)]
    # Na:K row has rhs=ratio; the six AMDR rows and fiber row have rhs=0.
    if arm_id!="full_A":
        restricted=e3v.extract_canonical_rules_exact_u2(
            s3._unwrap_stage2_input(context.stage2_input),np.asarray([[float(lookup[fid].nutrients_per_serving[code])
            for code in s3.NUTRIENT_CODES] for fid in ids],dtype=float))
        pairs=[(tier,rho,r) for r in restricted for tier,rho in enumerate(
            e3.ENERGY_TIERS if r["is_energy"] else e3.NON_ENERGY_TIERS)]
        nbase=len(c);n_sig=len(pairs);w0=nbase;sig0=nbase+3
        c=np.r_[c,[100.*v for v in e3.TIER_REL_WEIGHTS],
                 [100.*e3.TIER_REL_WEIGHTS[tier]*.25 for tier,_,_ in pairs]]
        integrality=np.r_[integrality,np.zeros(3+n_sig,dtype=np.int32)]
        lower=np.r_[lower,np.zeros(3+n_sig)]
        upper=np.r_[upper,np.full(3+n_sig,np.inf)]
        A=hstack((A,coo_matrix((A.shape[0],3+n_sig))),format="csr")
        added=lil_matrix((2*n_sig,len(c)),dtype=float)
        for j,(tier,rho,row) in enumerate(pairs):
            added[j,:m]=row["a"]+rho*row["d_u2"]
            added[j,sig0+j]=-float(row["scale"])
            added[n_sig+j,sig0+j]=1.
            added[n_sig+j,w0+tier]=-1.
        A=vstack((A,added.tocsr()),format="csr")
        lb=np.r_[lb,np.full(2*n_sig,-np.inf)]
        ub=np.r_[ub,[float(r["b"]) for _,_,r in pairs],np.zeros(n_sig)]
    if A.shape[1]!=len(c) or A.shape[0]!=len(lb) or len(lb)!=len(ub):
        raise ValueError("matrix_dimension_mismatch")
    return MatrixBundle(c,integrality,Bounds(lower,upper),LinearConstraint(A,lb,ub),ids,arm_id)


def assert_matrix_zero_extension_equivalence(context: FullContext, pool_ids: Sequence[str],
                                             quantities: Mapping[str,int]) -> None:
    """Compare global base-MILP rows and costs for a zero-extended synthetic basket.

    Per-food linking rows change count, so compare global rows after those blocks.
    This constructs matrices only; it never calls a solver.
    """
    full=build_e3_matrix(context,tuple(context.foods),"full_A")
    reduced=build_e3_matrix(context,pool_ids,"full_A")
    active=sum(s3._parse_stage2_input(context.stage2_input).rule_metadata.get(code,{}).get(
        "planning_role") not in {"report_only","exposure_reporting"} for code in s3.NUTRIENT_CODES)
    def vector(bundle: MatrixBundle) -> np.ndarray:
        m=len(bundle.food_ids);x=np.zeros(len(bundle.c))
        for i,fid in enumerate(bundle.food_ids):
            q=quantities.get(fid,0);x[i]=q;x[m+i]=int(q>0)
        return x
    xf=vector(full);xr=vector(reduced)
    sf=active+2*len(full.food_ids);sr=active+2*len(reduced.food_ids)
    vf=np.asarray(full.constraints.A[sf:]@xf).ravel()
    vr=np.asarray(reduced.constraints.A[sr:]@xr).ravel()
    if (not set(quantities)<=set(pool_ids) or len(vf)!=len(vr)
        or not np.allclose(vf,vr)
        or not np.allclose(full.constraints.lb[sf:],reduced.constraints.lb[sr:])
        or not np.allclose(full.constraints.ub[sf:],reduced.constraints.ub[sr:])
        or not np.isclose(full.c@xf,reduced.c@xr)):
        raise ValueError("base_matrix_zero_extension_mismatch")


def solve_worker(context: FullContext, pool_ids: tuple[str,...], arm_id: str,
                 worker_result_reserve_seconds: float, *,
                 deadline: float, signal_solver_start: Any) -> SolverResult:
    """Leave measured time for extraction and IPC before worker cutoff."""
    if worker_result_reserve_seconds<=0:
        raise ValueError("positive measured worker result reserve required")
    t_mat0=monotonic()
    bundle=build_e3_matrix(context,pool_ids,arm_id)
    matrix_build_s=max(0.0,monotonic()-t_mat0)
    remaining=deadline-monotonic()-worker_result_reserve_seconds
    if remaining<=0:
        return SolverResult(1,None,message="deadline_before_milp",solver_calls=0,
                            stage_timings={"matrix_build_s":round(matrix_build_s,6),
                                           "milp_s":None,"extraction_s":None,
                                           "worker_sent_monotonic":monotonic()})
    signal_solver_start()
    remaining=deadline-monotonic()-worker_result_reserve_seconds
    if remaining<=0:
        return SolverResult(1,None,message="deadline_before_milp",solver_calls=0,
                            stage_timings={"matrix_build_s":round(matrix_build_s,6),
                                           "milp_s":None,"extraction_s":None,
                                           "worker_sent_monotonic":monotonic()})
    t_milp0=monotonic()
    res=milp(c=bundle.c,integrality=bundle.integrality,bounds=bundle.bounds,
             constraints=bundle.constraints,options={"time_limit":remaining,
                "mip_rel_gap":e3.MIP_REL_GAP,"presolve":True,"disp":False})
    t_milp1=monotonic()
    milp_s=max(0.0,t_milp1-t_milp0)
    basket=None;m=len(pool_ids)
    if res.x is not None and len(res.x)>=m and np.isfinite(res.x[:m]).all():
        raw=res.x[:m]
        if np.all(np.abs(raw-np.rint(raw))<=1e-5):
            basket={fid:int(round(float(q))) for fid,q in zip(pool_ids,raw) if q>=.5}
    objective=float(res.fun) if getattr(res,"fun",None) is not None and isfinite(float(res.fun)) else None
    t_ext1=monotonic()
    extraction_s=max(0.0,t_ext1-t_milp1)
    return SolverResult(int(res.status) if res.status is not None else None,basket,objective,
                        str(getattr(res,"message","")),1,
                        stage_timings={
                            "matrix_build_s":round(matrix_build_s,6),
                            "milp_s":round(milp_s,6),
                            "extraction_s":round(extraction_s,6),
                            "worker_sent_monotonic":t_ext1,
                        })


def init_e5_worker() -> dict[str, Any]:
    """Initialize solver runtime in a persistent worker without any participant or catalog state."""
    t0 = monotonic()
    # Trivial 1-variable binary check only loads HiGHS C++ library; never sets MILP warm starts.
    res = milp(
        c=np.asarray([1.0], dtype=float),
        integrality=np.asarray([1], dtype=int),
        bounds=Bounds(lb=np.asarray([0.0]), ub=np.asarray([1.0])),
        options={"presolve": False, "disp": False},
    )
    return {
        "worker_init_s": round(max(0.0, monotonic() - t0), 6),
        "highs_ready": bool(getattr(res, "status", None) == 0),
        "initialization_solver_calls": 1,
        "zero_participant_state": True,
    }


def watchdog_solve(context: FullContext, pool: tuple[str,...], arm_id: str,
                   allowance: float, worker_result_reserve_seconds: float, *,
                   persistent_worker: PersistentWorker | None = None,
                   request_id: str | None = None,
                   stage_id: int = 0,
                   recover_before_run: bool = False) -> SolverResult:
    if persistent_worker is not None:
        outcome = persistent_worker.run_task(
            solve_worker,
            (context, pool, arm_id, worker_result_reserve_seconds),
            deadline=monotonic() + allowance,
            request_id=request_id,
            stage_id=stage_id,
            recover_before_run=recover_before_run,
        )
    else:
        outcome = run_with_watchdog(
            solve_worker,
            (context, pool, arm_id, worker_result_reserve_seconds),
            deadline=monotonic() + allowance,
        )
    w_timings=dict(outcome.stage_timings or {})
    if outcome.status=="completed" and isinstance(outcome.value,SolverResult):
        value=outcome.value
        v_timings=dict(value.stage_timings or {})
        mat_raw=v_timings.get("matrix_build_s")
        milp_raw=v_timings.get("milp_s")
        ext_raw=v_timings.get("extraction_s")
        sent_ts=v_timings.get("worker_sent_monotonic")
        if sent_ts is None:
            sent_ts=w_timings.get("worker_sent_monotonic")
        recv_ts=w_timings.get("ipc_recv_monotonic")
        teardown_raw=w_timings.get("ipc_and_teardown_s")
        teardown_s=0.0 if teardown_raw is None else float(teardown_raw)
        if sent_ts is not None and recv_ts is not None and isfinite(float(sent_ts)) and isfinite(float(recv_ts)):
            ipc_transfer_s=round(max(0.0,float(recv_ts)-float(sent_ts)),6)
            ipc_and_teardown_s=round(ipc_transfer_s+teardown_s,6)
        else:
            ipc_transfer_s=None
            ipc_and_teardown_s=None if teardown_raw is None else round(teardown_s,6)
        ext_s=None if ext_raw is None else float(ext_raw)
        w_oh=None if (ext_s is None or ipc_transfer_s is None) else round(ext_s+ipc_and_teardown_s,6)
        merged={
            "process_launch_s":w_timings.get("process_launch_s"),
            "ready_handshake_s":w_timings.get("ready_handshake_s"),
            "worker_recovery_s":w_timings.get("worker_recovery_s"),
            "request_dispatch_s":w_timings.get("request_dispatch_s"),
            "worker_startup_s":w_timings.get("worker_startup_s"),
            "matrix_build_s":None if mat_raw is None else float(mat_raw),
            "milp_s":None if milp_raw is None else float(milp_raw),
            "extraction_s":ext_s,
            "ipc_transfer_s":ipc_transfer_s,
            "ipc_and_teardown_s":ipc_and_teardown_s,
            "os_termination_overhead_s":float(w_timings.get("os_termination_overhead_s",0.0)),
            "worker_result_overhead_s":w_oh,
        }
        return SolverResult(value.status_code,value.basket,value.claimed_objective,
                            "completed:"+value.message,value.solver_calls,
                            outcome.deadline_overrun_seconds,merged)
    # Censored/interrupted worker: unobserved worker-side stages remain None (distinct from 0.0)
    return SolverResult(1,None,message=outcome.status+":"+str(outcome.error or ""),
                        solver_calls=outcome.solver_calls,
                        deadline_overrun_seconds=outcome.deadline_overrun_seconds,
                        stage_timings={
                            "process_launch_s":w_timings.get("process_launch_s"),
                            "ready_handshake_s":w_timings.get("ready_handshake_s"),
                            "worker_recovery_s":w_timings.get("worker_recovery_s"),
                            "request_dispatch_s":w_timings.get("request_dispatch_s"),
                            "worker_startup_s":w_timings.get("worker_startup_s"),
                            "matrix_build_s":None,
                            "milp_s":None,
                            "extraction_s":None,
                            "ipc_transfer_s":None,
                            "ipc_and_teardown_s":w_timings.get("ipc_and_teardown_s"),
                            "os_termination_overhead_s":float(w_timings.get("os_termination_overhead_s",0.0)),
                            "worker_result_overhead_s":None,
                        })


def pools_for_arm(full_ids: Sequence[str], arm_id: str,
                  ranking: Any | None = None,
                  pool_sizes: Sequence[int] = (80,160)) -> tuple[tuple[str,...],...]:
    """Preserve full E3 variable order whenever a pool is the identity catalog."""
    full=tuple(full_ids)
    if arm_id in {"full_A","full_C"}:
        return (full,)
    if ranking is None:
        raise ValueError("candidate ranking required for reduced/adaptive C")
    pools=list(nested_pools(ranking,pool_sizes))
    # The terminal full solve has E3's original variable order, including any
    # zero-locked food absent from the ranked positive candidate set.
    pools[-1]=full
    if arm_id=="reduced_C":
        return (full if set(pools[0])==set(full) else pools[0],)
    if arm_id!="adaptive_C":
        raise ValueError("unsupported arm")
    return tuple(pools)


def _serialize_preflight_failure(result: RequestResult, start: float,
                                 budget_seconds: float) -> RequestResult:
    serialization_start=monotonic()
    payload=json.dumps(asdict(result),sort_keys=True)
    now=monotonic();status=result.status
    if now>=start+budget_seconds and status!="deadline_exceeded":
        status="deadline_exceeded"
        payload=json.dumps(asdict(replace(result,status=status)),sort_keys=True)
        now=monotonic()
    return replace(result,status=status,elapsed_seconds=now-start,
        deadline_overrun_seconds=max(0.,now-start-budget_seconds),
        serialization_seconds=now-serialization_start,serialized_response=payload)


def execute_e5_request(stage2_input: Mapping[str,Any], food_rows: Sequence[Mapping[str,Any]],
                       dietary_mode: str, arm_id: str, *, pool_sizes: Sequence[int] = (80,160),
                       budget_seconds: float = 5., policy: str = "standard",
                       finalization_reserve_seconds: float | None = None,
                       worker_result_reserve_seconds: float | None = None,
                       allow_zero_dairy: bool = False,
                       excluded_ids: frozenset[str] = frozenset(),
                       locked_quantities: Mapping[str,int] | None = None,
                       preferred_ids: frozenset[str] = frozenset(),
                       core_ids: frozenset[str] = frozenset(),
                       persistent_worker: PersistentWorker | None = None,
                       request_id: str | None = None,
                       allow_intra_request_recovery: bool = True) -> RequestResult:
    """One common clock/wrapper for all comparators; not invoked by pure tests."""
    if (finalization_reserve_seconds is None or worker_result_reserve_seconds is None
            or not 0 < worker_result_reserve_seconds < budget_seconds-finalization_reserve_seconds
            or not 0 < finalization_reserve_seconds < budget_seconds):
        raise RuntimeError("measured worker and finalization reserves must be explicitly supplied before execution")
    req_id = request_id or f"e5_{arm_id}_{uuid.uuid4().hex[:12]}"
    start=monotonic()
    preprocessing_s=0.0
    ranking_s=0.0
    try:
        t_prep0=monotonic()
        context=prepare_full_context(stage2_input,food_rows,dietary_mode,policy=policy,
            allow_zero_dairy=allow_zero_dairy,excluded_ids=excluded_ids,
            locked_quantities=locked_quantities,preferred_ids=preferred_ids)
        verifier=FullVerifier(context.foods,stage2_input,dietary_mode,context.excluded_ids,
                              context.locked_quantities,allow_zero_dairy)
        preprocessing_s=max(0.0,monotonic()-t_prep0)
        t_rank0=monotonic()
        if arm_id in {"full_A","full_C"}:
            pools=pools_for_arm(tuple(context.foods),arm_id)
        else:
            cats,_=category_rules(dietary_mode,allow_zero_dairy)
            req=SelectionRequest(dietary_mode,frozenset(
                code for code,r in verifier._specs().items() if
                (r.get("rule_provenance") or {}).get("planning_role") not in {"report_only","exposure_reporting"}),
                locked_quantities=context.locked_quantities,preferred_ids=preferred_ids,
                core_ids=core_ids,category_minimum={c:int(lo) for c,(lo,_) in cats.items() if lo>0})
            rank=rank_candidates(tuple(context.foods.values()),context.rows,req)
            pools=pools_for_arm(tuple(context.foods),arm_id,rank,pool_sizes)
        ranking_s=max(0.0,monotonic()-t_rank0)
    except (StructuralFailure,ValueError,KeyError,TypeError) as exc:
        elapsed=monotonic()-start
        status="deadline_exceeded" if elapsed>=budget_seconds else "structural:preflight_failure"
        return _serialize_preflight_failure(
            RequestResult(status,None,None,0,elapsed,(),(str(exc),),
                          stage_timings={"preprocessing_s":round(preprocessing_s,6),"ranking_s":round(ranking_s,6)}),
            start,budget_seconds)
    stage_counter={"n":0}
    def _solve_stage(pool: tuple[str,...], allow: float) -> SolverResult:
        stage_counter["n"]+=1
        return watchdog_solve(
            context,
            pool,
            arm_id,
            allow,
            worker_result_reserve_seconds,
            persistent_worker=persistent_worker,
            request_id=req_id,
            stage_id=stage_counter["n"],
            recover_before_run=allow_intra_request_recovery,
        )
    return run_request(build_pools=lambda:pools,
        solve=_solve_stage,
        full_foods=context.foods,rows=context.rows,
        target_kcal=verifier._target(),
        independent_verify=lambda basket:verifier.verify(basket).accepted,
        arm_id=arm_id,locked_quantities=context.locked_quantities,
        inventory_check=lambda:verifier.validate_inventory(context.rows),
        finalize_response=lambda result:json.dumps(asdict(result),sort_keys=True),
        fractions=allocation_weights(len(pools)),require_full_terminal=arm_id=="adaptive_C",
        request_start_time=start,budget_seconds=budget_seconds,
        reserve_seconds=finalization_reserve_seconds,
        initial_stage_timings={"preprocessing_s":round(preprocessing_s,6),"ranking_s":round(ranking_s,6)})
