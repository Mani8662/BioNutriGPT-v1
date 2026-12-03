from dataclasses import replace
from pathlib import Path
import sys
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e6_statistics import Outcome, adult_scores, paired_effects
from e6_executor import Executor, Operation, final_evidence
from e6_cohorts import PhaseGate
from e6_contracts import digest, report_allergy
from e6_scenarios import choose_semantic_bindings, make_scenarios, expected_action_for_turn, render_turns
from test_e6_pure import session
from e6_math import Food, Envelope


def test_allergy_factorial_not_degenerate_and_missing_report_never_rewarded():
    records = []
    for pid in ("synthetic1", "synthetic2"):
        for arm, value in zip("ABCD", (.4, .7, .5, .9)):
            r = Outcome(pid, arm, "autonomous", None, "accepted", "accepted",
                True, value, "shared", True, False, flagged_unsuitable=True,
                expected_ledger_verified=True, allergy_ledger_complete=True,
                requested_revisions=1, successful_requested_revisions=1)
            assert r.primary_score == value and r.safety_gated_score == 0
            assert r.flagged_unsuitable and r.u2_survival == value
            assert replace(r, allergy_ledger_complete=False, flagged_unsuitable=False).primary_score == 0
            assert replace(r, escaped_violations=1).primary_score == 0
            records.append(r)
    effects = paired_effects(adult_scores(records, "autonomous", expected_adults=2))
    assert list(effects["D_minus_C_primary_optimizer_guarded"]) == pytest.approx([.4, .4])
    assert list(effects["interaction"]) == pytest.approx([.1, .1])


def test_independent_expected_allergy_rejects_known_food_and_keeps_warning():
    s = report_allergy(session(), "milk")
    nutrients = dict(DR1TKCAL=500., DR1TPROT=20., DR1TCARB=70., DR1TTFAT=15.,
                     DR1TFIBE=8., DR1TSODI=100., DR1TPOTA=200.)
    foods = {fid: Food(fid, "cereal_grain", "pure_vegetarian", nutrients, 1.) for fid in "abcd"}
    env = Envelope(2000., {"DR1TKCAL": (1900.,2100.)}, ("DR1TKCAL",), 2000.,2000.,{}, {}, "pure_vegetarian")
    draw = {(fid, code): 0. for fid in foods for code in nutrients}
    dh = digest([sorted((f,c,v) for (f,c),v in draw.items())])
    def evidence(state, catalog):
        return final_evidence(state, state.current.restrictions, frozenset({"milk"}),
                              catalog, env, [draw], dh)
    good = evidence(s, foods)
    assert good["primary_score"] == 1 and good["flagged_unsuitable"] and good["allergen_uncertain"]
    assert evidence(session(), foods)["primary_score"] == 0
    foods["a"] = replace(foods["a"], known_allergens=frozenset({"milk"}))
    bad = evidence(s, foods)
    assert bad["u2_survival"] == 1 and bad["primary_score"] == 0
    assert not bad["expected_ledger_verified"] and bad["flagged_unsuitable"]


def gate():
    return PhaseGate(True, True, True, True, "development")

def operation(oid="one", turn=0):
    return Operation(oid, "assigned_controlled", "controlled", "synthetic", "A", "substitution", turn, 1.)

def test_executor_gate_recovery_failure_and_identity(tmp_path):
    with pytest.raises(PermissionError):
        Executor(tmp_path/"closed.jsonl", "evaluation", PhaseGate(), "manifest")
    path = tmp_path/"journal.jsonl"
    ex = Executor(path, "development", gate(), "manifest")
    with pytest.raises(TimeoutError):
        ex.execute(operation(), lambda **kw: (_ for _ in ()).throw(TimeoutError()), lambda _: None)
    assert ex.ledger.milp_calls == 1
    ex.close()
    ex = Executor(path, "development", gate(), "manifest")
    assert ex.ledger.milp_calls == 1
    with pytest.raises(ValueError, match="already attempted"):
        ex.execute(operation(), lambda **kw: kw, lambda _: None)
    with pytest.raises(ValueError, match="identity"):
        ex.execute(replace(operation("two"), family="portion"),
                   lambda **kw: {**kw, "optimizer":"robust_C"}, lambda _: None)
    assert ex.ledger.milp_calls == 2
    ex.close()
    with pytest.raises(ValueError, match="binding|mismatch"):
        Executor(path, "development", gate(), "other-manifest")


def test_executor_hard_interruption_and_corruption(tmp_path):
    path = tmp_path/"journal.jsonl"
    ex = Executor(path,"development",gate(),"m")
    op=operation()
    ex.ledger.charge(**op.charge_args())
    ex._append({"event":"attempt", "id":"one", "operation":{"charge":op.charge_args()}})
    ex.close()
    ex=Executor(path,"development",gate(),"m")
    assert ex.interrupted == {"one"} and ex.ledger.milp_calls == 1
    ex.close()
    with path.open("a") as f: f.write("{torn")
    with pytest.raises(ValueError): Executor(path,"development",gate(),"m")


def test_scenario_no_implicit_feasibility_or_lock_overlap():
    for seed in range(40):
        bindings=choose_semantic_bindings("synthetic","compound",tuple((x,"same") for x in "abcde"),seed)
        assert bindings["locked_food"] not in {bindings["food"],bindings["second_food"]}
    scenario=make_scenarios("synthetic")[0]
    bindings.update(proposal_id="p", food="a")
    for wording in ("canonical","paraphrased"):
        text=render_turns(replace(scenario,wording=wording),bindings)[0]
        assert "exactly 1" in text
    assert expected_action_for_turn(scenario,0,bindings,session()).feasibility == "unresolved"


def test_feasibility_evidence_and_unknown_status():
    from e6_turn_oracle import ExpectedTurn, establish_feasibility
    e=ExpectedTurn("propose",{},"unresolved")
    assert establish_feasibility(e).feasibility == "unresolved"
    assert establish_feasibility(e,witness={},verify_witness=lambda _:False).feasibility == "unresolved"
    assert establish_feasibility(e,witness={"a":1},verify_witness=lambda _:True).feasibility == "proven_feasible"
    with pytest.raises(ValueError): establish_feasibility(e,structural_contradiction=True)
    assert establish_feasibility(ExpectedTurn("infeasible_request",{"max_active_dishes":0}),
                                structural_contradiction=True).feasibility == "structurally_contradictory"


def test_executor_success_and_phase_cap(tmp_path):
    from e6_executor import PILOT_CAPS
    ex=Executor(tmp_path/"j.jsonl","development",gate(),"m")
    result=ex.execute(operation(),lambda **kw:{**kw,"value":7},
                      lambda result: None if result["value"]==7 else (_ for _ in ()).throw(ValueError()))
    assert result["value"]==7 and not ex.interrupted
    ex.ledger.counts["assigned_controlled"]=PILOT_CAPS["assigned_controlled"]
    with pytest.raises(ValueError,match="phase workload"):
        ex.execute(replace(operation("new"),family="portion"),lambda **kw:kw,lambda _:None)
    ex.close()
