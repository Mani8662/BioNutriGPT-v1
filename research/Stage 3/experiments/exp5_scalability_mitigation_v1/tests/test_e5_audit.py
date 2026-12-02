"""Synthetic E5 audit tests: no scipy.optimize.milp call is permitted here."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from time import monotonic

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from e5_process_fixtures import quick_task,slow_task
from e5_controller import SolverResult,VerifiedIncumbents,run_request
from e5_core import CanonicalRow,Food,SelectionRequest,rank_candidates,nested_pools
from e5_objective import compare_reported_objective,reconstruct_arm_a,reconstruct_arm_c
from e5_solver_adapter import (prepare_full_context,build_e3_matrix,
    assert_zero_extension_equivalence,assert_matrix_zero_extension_equivalence,
    execute_e5_request,s3)
from e5_verifier import FullVerifier
from e5_watchdog import run_with_watchdog


class Clock:
    def __init__(self):self.t=0.
    def __call__(self):return self.t
    def advance(self,seconds):self.t+=seconds


def _fixture_stage_and_foods():
    codes=s3.NUTRIENT_CODES
    stage={"energy_prescription":{"BMR":1500.,"TDEE":2200.,"target_calories":2000.},
           "nutrient_constraint_envelope":[]}
    for code in codes:
        target=2000. if code=="DR1TKCAL" else 100.
        stage["nutrient_constraint_envelope"].append({"nutrient":code,"target":target,
            "min_bound":1900. if code=="DR1TKCAL" else 0.,
            "max_bound":2100. if code=="DR1TKCAL" else 10000.,
            "baseline":1000.,"rule_provenance":{"planning_role":"active"}})
    nutrient={code:1. for code in codes}
    nutrient.update(DR1TKCAL=250.,DR1TPROT=15.,DR1TCARB=40.,DR1TTFAT=7.,
                    DR1TFIBE=5.,DR1TSODI=100.,DR1TPOTA=200.)
    categories=("cereal_grain","dal_pulse","vegetable_sabzi",
                "vegetable_sabzi","dairy","vegetable_sabzi")
    foods=[{"food_id":f"f{i}","name":f"food {i}","category":cat,
            "serving_weight_g":100.,"nutrients_per_serving":dict(nutrient),
            "unknown_nutrients":[],"dietary_type":"pure_vegetarian",
            "selection_cost":1.,"data_source":"synthetic"}
           for i,cat in enumerate(categories)]
    basket={"f0":3,"f1":2,"f2":1,"f3":1,"f4":1}
    return stage,foods,basket


def _tiny_controller_fixture():
    foods={fid:Food(fid,"x","pure_vegetarian","s",{"DR1TKCAL":300.}) for fid in ("a","b","c")}
    row=CanonicalRow("synthetic",{fid:0. for fid in foods},{fid:0. for fid in foods},1.,1.)
    return foods,row


def test_full_verifier_row_inventory_pool_and_zero_lock():
    stage,raw,basket=_fixture_stage_and_foods()
    context=prepare_full_context(stage,raw,"pure_vegetarian",locked_quantities={"f5":0})
    verifier=FullVerifier(context.foods,stage,"pure_vegetarian",locked_quantities={"f5":0})
    verifier.validate_inventory(context.rows)
    good=verifier.verify(basket,attempted_pool=tuple(context.foods))
    assert good.accepted and good.rho_min_u2 is not None and good.bottleneck_u2_rule
    assert not verifier.verify(basket,attempted_pool=("f0","f1","f2","f4","f5")).accepted
    assert not verifier.verify({**basket,"f5":1}).accepted
    assert not verifier.verify({**basket,"f0":2}).accepted
    with pytest.raises(ValueError,match="inventory_mismatch"):
        verifier.validate_inventory(context.rows[:-1])
    broken=list(context.rows)
    broken[0]=replace(broken[0],rhs=broken[0].rhs+1.)
    with pytest.raises(ValueError,match="coefficient_mismatch"):
        verifier.validate_inventory(broken)
    narrowed={**stage,"nutrient_constraint_envelope":[dict(r) for r in stage["nutrient_constraint_envelope"]]}
    next(r for r in narrowed["nutrient_constraint_envelope"] if r["nutrient"]=="DR1TKCAL")["max_bound"]=1999.
    assert "nutrient_bound:DR1TKCAL" in FullVerifier(context.foods,narrowed,"pure_vegetarian").verify(basket).errors


@pytest.mark.parametrize("change,expected",[
    ("category","category_variety:vegetable_sabzi"),
    ("protein","amdr:protein_pct"),
    ("sodium","sodium_potassium"),
    ("fiber","fiber_density"),
    ("diet","dietary_violation"),
])
def test_full_verifier_rejects_each_major_rule_family(change,expected):
    stage,raw,basket=_fixture_stage_and_foods()
    context=prepare_full_context(stage,raw,"pure_vegetarian")
    foods=dict(context.foods)
    if change=="category":
        foods["f3"]=replace(foods["f3"],category="other")
    elif change=="diet":
        foods["f0"]=replace(foods["f0"],dietary_type="non_vegetarian")
    else:
        code={"protein":"DR1TPROT","sodium":"DR1TSODI","fiber":"DR1TFIBE"}[change]
        value={"protein":1.,"sodium":1000.,"fiber":0.}[change]
        foods={fid:replace(food,nutrients={**food.nutrients,code:value}) for fid,food in foods.items()}
    verifier=FullVerifier(foods,stage,"pure_vegetarian")
    assert expected in verifier.verify(basket).errors


def test_synthetic_e3_matrix_restriction_and_zero_extension_without_solving():
    stage,raw,basket=_fixture_stage_and_foods()
    context=prepare_full_context(stage,raw,"pure_vegetarian")
    pool=("f0","f1","f2","f3","f4")
    assert_zero_extension_equivalence(context,pool)
    assert_matrix_zero_extension_equivalence(context,pool,basket)
    arm_a=build_e3_matrix(context,pool,"full_A")
    arm_c=build_e3_matrix(context,pool,"reduced_C")
    assert len(arm_c.c)>len(arm_a.c)
    assert len(arm_c.food_ids)==5 and arm_c.constraints.A.shape[1]==len(arm_c.c)
    assert reconstruct_arm_c(basket,context.foods,context.rows,2000.).total>=reconstruct_arm_a(basket,context.foods,2000.)


def test_soft_preference_not_mandatory_and_nutritional_tie_break():
    foods=[Food("a","x","pure_vegetarian","s",{"N":1.}),
           Food("z","x","pure_vegetarian","s",{"N":10.}),
           Food("m","x","pure_vegetarian","s",{"N":5.})]
    row=CanonicalRow("lower",{"a":-1.,"m":-5.,"z":-10.},
                     {"a":1.,"m":5.,"z":10.},-1.,10.)
    req=SelectionRequest("pure_vegetarian",frozenset({"N"}),preferred_ids=frozenset({"absent"}))
    rank=rank_candidates(foods,[row],req,top_k=1)
    assert rank.mandatory_prefix_len==0
    assert rank.ordered_ids==("z","m","a")
    assert nested_pools(rank,[1])[0]==("z",)


def test_zero_lock_is_not_positive_mandatory_pool_member():
    stage,raw,basket=_fixture_stage_and_foods()
    context=prepare_full_context(stage,raw,"pure_vegetarian",locked_quantities={"f5":0})
    req=SelectionRequest("pure_vegetarian",frozenset(r["nutrient"] for r in stage["nutrient_constraint_envelope"]),
        locked_quantities={"f5":0})
    rank=rank_candidates(tuple(context.foods.values()),context.rows,req)
    assert "f5" not in rank.ordered_ids
    assert set(nested_pools(rank,[5])[-1])==set(context.foods)-{"f5"}


def test_complementary_foods_expand_without_feasibility_claim():
    foods=[Food("a","x","pure_vegetarian","s",{"P":10.,"I":0.}),
           Food("b","x","pure_vegetarian","s",{"P":0.,"I":10.}),
           Food("c","x","pure_vegetarian","s",{"P":1.,"I":1.})]
    rows=[CanonicalRow("P_lower",{"a":-10.,"b":0.,"c":-1.},
                       {"a":10.,"b":0.,"c":1.},-5.,10.),
          CanonicalRow("I_lower",{"a":0.,"b":-10.,"c":-1.},
                       {"a":0.,"b":10.,"c":1.},-5.,10.)]
    rank=rank_candidates(foods,rows,SelectionRequest("pure_vegetarian",frozenset({"P","I"})),top_k=1)
    pools=nested_pools(rank,[1,2])
    assert "a" in pools[-1] and "b" in pools[-1]
    assert set(pools[0])<set(pools[1])


@pytest.mark.parametrize("late_index",[1,2])
def test_parent_incumbent_survives_later_worker_overrun(late_index):
    foods,row=_tiny_controller_fixture();clock=Clock();calls=[]
    def solve(pool,allowance):
        index=len(calls);calls.append(index)
        clock.advance(3.6 if index==late_index else .5)
        return SolverResult(0,{"a":1} if index==0 else {"b":1})
    pools=[("a",),("a","b"),("a","b","c")][:late_index+1]
    result=run_request(build_pools=lambda:pools,solve=solve,full_foods=foods,rows=[row],
        target_kcal=300.,independent_verify=lambda b:True,clock=clock,
        fractions=(.2,.3,.5),reserve_seconds=1.,require_inventory=False)
    assert result.status=="accepted" and result.basket=={"a":1}
    assert "late_candidate_after_worker_cutoff" in result.rejected_candidates
    assert result.elapsed_seconds<5.


def test_objective_discrepancy_minimum_vs_auxiliary_and_arm_a():
    foods,row=_tiny_controller_fixture()
    minimum=reconstruct_arm_c({"a":1},foods,[row],300.).total
    assert compare_reported_objective(minimum,minimum+2.)=="nonminimal_auxiliary_objective"
    with pytest.raises(ValueError,match="below_analytical"):
        compare_reported_objective(minimum,minimum-2.)
    bank=VerifiedIncumbents(foods,[row],300.,lambda b:True)
    assert bank.consider(SolverResult(1,{"a":1},minimum+2.),("a",))
    assert not bank.consider(SolverResult(1,{"b":1},minimum-2.),("a","b"))
    assert bank.best_basket=={"a":1} and bank.warnings
    bank_a=VerifiedIncumbents(foods,[row],300.,lambda b:True,arm_id="full_A")
    assert bank_a.consider(SolverResult(0,{"a":1},reconstruct_arm_a({"a":1},foods,300.)),("a",))


def test_watchdog_process_fixture_and_preexpired_deadline():
    expired=run_with_watchdog(quick_task,(),deadline=monotonic()-1.)
    assert expired.status=="deadline_before_launch" and expired.solver_calls==0
    quick=run_with_watchdog(quick_task,(),deadline=monotonic()+3.)
    assert quick.status=="completed" and quick.value=="ok" and quick.solver_calls==1
    slow=run_with_watchdog(slow_task,(),deadline=monotonic()+.7)
    assert slow.status in {"worker_deadline","late_result"} and slow.value is None


def test_experimental_runner_fails_closed_without_measured_reserve():
    with pytest.raises(RuntimeError,match="measured finalization reserve"):
        execute_e5_request({},[],"pure_vegetarian","full_A")
    failure=execute_e5_request({},[],"pure_vegetarian","full_A",
        finalization_reserve_seconds=1.)
    assert failure.status=="structural:preflight_failure" and failure.solver_calls==0
