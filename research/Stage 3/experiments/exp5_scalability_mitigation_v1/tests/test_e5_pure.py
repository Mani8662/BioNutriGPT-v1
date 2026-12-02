from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from e5_core import Food,CanonicalRow,SelectionRequest,StructuralFailure,eligible_foods,rank_candidates,nested_pools
from e5_objective import reconstruct_arm_c,LAMBDA_BASE,ETA
from e5_controller import SolverResult,VerifiedIncumbents,run_request,classify_failure
from e5_cohort_plan import check_cohort_gate
from e5_fairness import ARMS,MatchedContext,assert_matched,arm_order,make_context
from dataclasses import replace


class Clock:
    def __init__(self):self.t=0.0
    def __call__(self):return self.t
    def advance(self,seconds):self.t+=seconds


def fixtures():
    foods=[Food("a","cereal_grain","pure_vegetarian","core",{"DR1TKCAL":300.,"IRON":1.}),
           Food("b","vegetable_sabzi","pure_vegetarian","new",{"DR1TKCAL":400.,"IRON":5.}),
           Food("c","non_veg_protein","non_vegetarian","new",{"DR1TKCAL":300.,"IRON":10.})]
    row=CanonicalRow("iron_lower",{"a":-1.,"b":-5.,"c":-10.},
                     {"a":1.,"b":5.,"c":10.},-1.,10.)
    return foods,row


def test_deterministic_ranking_eligibility_and_locks():
    foods,row=fixtures()
    req=SelectionRequest("pure_vegetarian",frozenset({"DR1TKCAL","IRON"}),
                         locked_ids=frozenset({"b"}),core_ids=frozenset({"a"}),
                         category_minimum={"cereal_grain":1,"vegetable_sabzi":1})
    eligible=eligible_foods(foods,req)
    assert [f.food_id for f in eligible]==["a","b"]
    first=rank_candidates(foods,[row],req)
    assert first==rank_candidates(list(reversed(foods)),[row],req)
    assert first.ordered_ids[:2]==("a","b") and first.mandatory_prefix_len==2
    with pytest.raises(StructuralFailure):nested_pools(first,[1,2])
    assert nested_pools(first,[2])==(("a","b"),)
    bad=SelectionRequest("pure_vegetarian",req.active_nutrients,locked_ids=frozenset({"c"}))
    with pytest.raises(StructuralFailure) as e:eligible_foods(foods,bad)
    assert e.value.code=="locked_food_unavailable"


def test_nested_expansion_and_rare_nutrient():
    foods,row=fixtures()
    req=SelectionRequest("veg_nonveg_combo",frozenset({"DR1TKCAL","IRON"}),core_ids=frozenset({"a"}))
    ranking=rank_candidates(foods,[row],req,top_k=1)
    pools=nested_pools(ranking,[2])
    assert set(pools[0]).issubset(pools[-1])
    assert "c" in pools[-1]  # no mathematical guarantee for the first reduced pool
    assert ranking.covered_rows(pools[-1])==frozenset({row.name})
    assert ranking.uncovered_rows(pools[-1])==frozenset()


def test_objective_and_corrupt_incumbent():
    foods,row=fixtures(); by={f.food_id:f for f in foods}
    upper=CanonicalRow("energy_upper",{"a":300.,"b":400.,"c":300.},
                       {"a":300.,"b":400.,"c":300.},1000.,300.,True)
    obj_a=reconstruct_arm_c({"a":1},by,[row,upper],300.)
    obj_b=reconstruct_arm_c({"b":1},by,[row,upper],300.)
    assert LAMBDA_BASE==100. and ETA==.25
    assert obj_a.total<obj_b.total
    bank=VerifiedIncumbents(by,[row,upper],300.,lambda b:True)
    assert not bank.consider(SolverResult(0,{"a":1},claimed_objective=-1.))
    assert bank.consider(SolverResult(0,{"a":1},claimed_objective=obj_a.total))
    assert not bank.consider(SolverResult(0,{"b":1},claimed_objective=obj_b.total))
    assert bank.best_basket=={"a":1}
    bank.independent_verify=lambda b:False
    assert not bank.consider(SolverResult(0,{"a":1}))


def test_deadline_expired_before_solve_and_late_valid():
    foods,row=fixtures();by={f.food_id:f for f in foods}
    clock=Clock();calls=[]
    def late(pool,remaining):
        calls.append(remaining);clock.advance(5.1)
        return SolverResult(0,{"a":1})
    res=run_request(build_pools=lambda:[("a","b","c")],solve=late,full_foods=by,
                    rows=[row],target_kcal=300.,independent_verify=lambda b:True,
                    clock=clock,fractions=(1.,),require_inventory=False)
    assert res.status=="deadline_exceeded" and res.basket is None and res.solver_calls==1
    clock=Clock()
    def slow_build():clock.advance(5.1);return [("a","b","c")]
    res=run_request(build_pools=slow_build,solve=lambda p,t:pytest.fail("late solve"),
                    full_foods=by,rows=[row],target_kcal=300.,independent_verify=lambda b:True,
                    clock=clock,fractions=(1.,),require_inventory=False)
    assert res.status=="deadline_exceeded" and res.solver_calls==0


def test_incumbent_retention_call_accounting_and_failure_types():
    foods,row=fixtures();by={f.food_id:f for f in foods};clock=Clock(); calls=[]
    def solve(pool,limit):
        calls.append(pool);clock.advance(.2)
        return SolverResult(0,{"a":1} if len(pool)==1 else {"b":1})
    res=run_request(build_pools=lambda:[("a",),("a","b","c")],solve=solve,
                    full_foods=by,rows=[row],target_kcal=300.,
                    independent_verify=lambda b:True,clock=clock,fractions=(.2,.5),require_inventory=False)
    assert res.status=="accepted" and res.basket=={"a":1} and res.solver_calls==2
    assert classify_failure(structural="required_category_absent").startswith("structural:")
    assert classify_failure(solver_status=2,full_catalog_attempted=False)=="reduced_pool_infeasible"
    assert classify_failure(solver_status=2,full_catalog_attempted=True)=="mathematical_infeasible"


def test_cohort_gate_waits_for_e4():
    assert not check_cohort_gate(range(200),range(10),None).ready
    assert check_cohort_gate(range(200),range(10),range(10,20)).ready


def test_structural_skip_does_not_count_as_solver_call():
    foods,row=fixtures();by={f.food_id:f for f in foods};calls=[]
    def check(pool):
        if len(pool)==1: raise StructuralFailure("required_category_absent")
    def solve(pool,limit):
        calls.append(pool)
        return SolverResult(0,{"a":1})
    res=run_request(build_pools=lambda:[("a",),("a","b","c")],solve=solve,
        structural_check=check,full_foods=by,rows=[row],target_kcal=300.,
        independent_verify=lambda b:True,fractions=(.2,.5),require_inventory=False)
    assert res.solver_calls==1 and len(calls)==1 and res.status=="accepted"
    assert "structural:required_category_absent" in res.rejected_candidates


def test_matched_comparator_context_and_reproducible_order():
    ctx=MatchedContext(11,"pure_vegetarian","cat","stage","eligible","rows","draws","solver")
    arms={a:ctx for a in ARMS}
    assert_matched(arms)
    assert arm_order(ctx,2026)==arm_order(ctx,2026)
    assert set(arm_order(ctx,2026))==set(ARMS)
    arms["reduced_C"]=replace(ctx,draws_hash="wrong")
    with pytest.raises(ValueError,match="unmatched_arm_context"):
        assert_matched(arms)
    a=make_context(11,"pure_vegetarian",catalog_digest="cat",stage2={"T":2000},
        ordered_eligible_ids=["x","y"],ordered_canonical_rows=[{"name":"energy"}],
        draws_digest="draws",solver_options={"gap":.01})
    b=make_context(11,"pure_vegetarian",catalog_digest="cat",stage2={"T":2000},
        ordered_eligible_ids=["y","x"],ordered_canonical_rows=[{"name":"energy"}],
        draws_digest="draws",solver_options={"gap":.01})
    assert a.eligible_hash!=b.eligible_hash


def test_objective_manual_energy_and_selection_components():
    food=Food("f","cereal_grain","pure_vegetarian","core",{"DR1TKCAL":300.},2.)
    row=CanonicalRow("idle",{"f":0.},{"f":0.},1.,1.)
    obj=reconstruct_arm_c({"f":1},{"f":food},[row],300.)
    assert obj.total==pytest.approx(.2)
    assert obj.selection==pytest.approx(.2)
    assert obj.energy_deviation==0
    obj2=reconstruct_arm_c({"f":1},{"f":food},[row],400.)
    assert obj2.energy_deviation==pytest.approx(37.5)
    assert obj2.total==pytest.approx(37.7)


def test_late_final_verification_is_deadline_failure():
    foods,row=fixtures();by={f.food_id:f for f in foods};clock=Clock();checks=[]
    def verify(basket):
        checks.append(1)
        if len(checks)==2:clock.advance(5.)
        return True
    res=run_request(build_pools=lambda:[("a","b","c")],solve=lambda p,t:SolverResult(0,{"a":1}),
        full_foods=by,rows=[row],target_kcal=300.,independent_verify=verify,
        clock=clock,fractions=(1.,),require_inventory=False)
    assert res.status=="deadline_exceeded" and res.basket is None and len(checks)==2


def test_full_pool_structural_skip_cannot_be_called_math_infeasible():
    foods,row=fixtures();by={f.food_id:f for f in foods}
    def check(pool):
        if len(pool)==3:raise StructuralFailure("required_category_absent")
    res=run_request(build_pools=lambda:[("a",),("a","b","c")],
        solve=lambda p,t:SolverResult(2,None),structural_check=check,
        full_foods=by,rows=[row],target_kcal=300.,independent_verify=lambda b:True,
        fractions=(.2,.5),require_inventory=False)
    assert res.status=="reduced_pool_infeasible" and res.solver_calls==1
