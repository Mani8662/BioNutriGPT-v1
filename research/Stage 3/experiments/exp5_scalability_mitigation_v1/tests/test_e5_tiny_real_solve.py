"""Future bounded real-HiGHS checks. Skipped unless explicitly enabled after E4."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_e5_audit import _fixture_stage_and_foods
from e5_solver_adapter import init_e5_worker, prepare_full_context, watchdog_solve
from e5_verifier import FullVerifier
from e5_objective import reconstruct_arm_a,reconstruct_arm_c,compare_reported_objective
from e5_watchdog import PersistentWorker, run_with_watchdog
from e5_process_fixtures import slow_task
from time import monotonic

pytestmark=pytest.mark.skipif(os.environ.get("E5_ALLOW_TINY_REAL_SOLVES")!="1",
    reason="Real MILP integration is deferred while E4 is active")

WORKER_SECONDS=20.
WORKER_RESULT_RESERVE_SECONDS=1.


@pytest.mark.parametrize("arm",["full_A","full_C"])
def test_actual_tiny_highs_incumbent_objective_and_u2(arm):
    stage,raw,_=_fixture_stage_and_foods()
    context=prepare_full_context(stage,raw,"pure_vegetarian")
    result=watchdog_solve(context,tuple(context.foods),arm,
        WORKER_SECONDS,WORKER_RESULT_RESERVE_SECONDS)
    assert result.status_code in (0,1) and result.basket and result.solver_calls==1
    verifier=FullVerifier(context.foods,stage,"pure_vegetarian")
    checked=verifier.verify(result.basket,tuple(context.foods))
    assert checked.accepted and checked.rho_min_u2 is not None
    objective=(reconstruct_arm_a(result.basket,context.foods,2000.) if arm=="full_A"
               else reconstruct_arm_c(result.basket,context.foods,context.rows,2000.).total)
    assert compare_reported_objective(objective,result.claimed_objective) in {
        "consistent","nonminimal_auxiliary_objective"}


def test_actual_positive_and_zero_locks():
    stage,raw,_=_fixture_stage_and_foods()
    locks={"f0":3,"f5":0}
    context=prepare_full_context(stage,raw,"pure_vegetarian",locked_quantities=locks)
    result=watchdog_solve(context,tuple(context.foods),"full_C",
        WORKER_SECONDS,WORKER_RESULT_RESERVE_SECONDS)
    assert result.basket and result.basket.get("f0")==3 and result.basket.get("f5",0)==0
    assert FullVerifier(context.foods,stage,"pure_vegetarian",
        locked_quantities=locks).verify(result.basket).accepted


def test_actual_known_allergen_policy_exclusion():
    stage,raw,_=_fixture_stage_and_foods()
    extra=dict(raw[0]);extra.update(food_id="f6",name="extra cereal")
    raw.append(extra)
    raw[4]["allergen_info"]={"known_allergens":["milk"]}
    context=prepare_full_context(stage,raw,"pure_vegetarian",
        policy="dairy_excl_zero_dairy_ok",allow_zero_dairy=True)
    assert "f4" not in context.foods
    result=watchdog_solve(context,tuple(context.foods),"full_C",
        WORKER_SECONDS,WORKER_RESULT_RESERVE_SECONDS)
    assert result.basket and "f4" not in result.basket
    assert FullVerifier(context.foods,stage,"pure_vegetarian",
        allow_zero_dairy=True).verify(result.basket).accepted


def test_bounded_real_process_interruption_confirms_termination():
    outcome=run_with_watchdog(slow_task,(),deadline=monotonic()+.5)
    assert outcome.status in {"worker_deadline","late_result"}
    assert outcome.termination_confirmed and outcome.value is None


def test_bounded_persistent_worker_real_solve_readiness():
    """Prepared readiness check (deferred): handshake + repeated tiny real solves across arms."""
    stage, raw, _ = _fixture_stage_and_foods()
    pw = PersistentWorker(initializer=init_e5_worker, ready_timeout_seconds=30.0)
    try:
        hs = pw.start(reason="readiness_test")
        assert hs["ready"] is True
        assert hs["init_meta"]["highs_ready"] is True
        ctx_a = prepare_full_context(stage, raw, "pure_vegetarian")
        res_a = watchdog_solve(ctx_a, tuple(ctx_a.foods), "full_A", 5.0, 0.25, persistent_worker=pw, request_id="r1", stage_id=1)
        ctx_c = prepare_full_context(stage, raw, "pure_vegetarian")
        res_c = watchdog_solve(ctx_c, tuple(ctx_c.foods), "full_C", 5.0, 0.25, persistent_worker=pw, request_id="r2", stage_id=1)
        assert res_a.basket and res_c.basket
        assert res_a.solver_calls == 1 and res_c.solver_calls == 1
        assert pw.generation == 1
    finally:
        pw.shutdown()
