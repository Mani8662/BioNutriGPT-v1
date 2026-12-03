"""Pure adversarial checks for the seven independent E6 audit findings."""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e6_budget import BudgetLedger, CAPS
from e6_cohorts import CohortManifest, PhaseGate, verify_manifests
from e6_contracts import (PlanState, Restrictions, Session, accept,
                          compute_proposal_digest, digest, make_proposal, offer,
                          report_allergy, rollback)
from e6_harness import ReferenceSnapshot, controlled_inputs
from e6_math import (Envelope, Food, RuleSpec, reconstruct_canonical_rows,
                     replay_u2_draws, verify_revision, u1_radius, u2_radius)
from e6_scenarios import (choose_semantic_bindings, expected_action_for_turn,
                          make_scenarios, render_turn_dynamic)
from e6_statistics import Outcome, endpoint_summary
from e6_turn_oracle import ExpectedTurn, ObservedTurn, classify_turn


def start():
    plan = PlanState(1, (("a", 1), ("b", 1), ("c", 1), ("d", 1)), Restrictions())
    return Session(plan, (plan,))


def commit(s, proposal):
    return accept(s, proposal.proposal_id, compute_proposal_digest(proposal),
                  explicit_user_authorization=True,
                  verify_basket=lambda q, restrictions, allergies: True)


def test_proposed_restrictions_are_bound_atomic_and_persistent():
    s = start()
    rules = Restrictions(excluded=frozenset({"x"}),
                         excluded_ingredients=frozenset({"soy"}),
                         locked=(("a", 2),), preferred=frozenset({"b"}),
                         max_dishes=6, meal_requirements=(("a", "Breakfast"),))
    p = make_proposal(s.current, "p1",
                      (("a", 2), ("b", 1), ("c", 1), ("d", 1)), "nominal",
                      proposed_restrictions=rules,
                      proposed_allergies=frozenset({"milk"}))
    proposed = offer(s, p)
    assert proposed.current.restrictions == Restrictions()
    assert proposed.current.basket == s.current.basket
    accepted = commit(proposed, p)
    assert accepted.current.restrictions == rules
    assert accepted.reported_allergies == frozenset({"milk"})
    assert accepted.current.flagged_unsuitable
    with pytest.raises(ValueError, match="cumulative"):
        make_proposal(accepted.current, "p2", accepted.current.basket, "nominal",
                      proposed_restrictions=Restrictions())
    next_rules = replace(rules, excluded=frozenset({"x", "y"}))
    p2 = make_proposal(accepted.current, "p2", accepted.current.basket, "nominal",
                       proposed_restrictions=next_rules)
    assert commit(offer(accepted, p2), p2).current.restrictions == next_rules


def test_forged_restriction_drop_and_proposal_id_reuse_fail():
    s = start()
    p = make_proposal(s.current, "p1", s.current.basket, "nominal")
    accepted = commit(offer(s, p), p)
    with pytest.raises(ValueError, match="reuse"):
        offer(accepted, make_proposal(accepted.current, "p1",
                                     accepted.current.basket, "nominal"))
    rolled = rollback(accepted, 1)
    with pytest.raises(ValueError, match="reuse"):
        offer(rolled, make_proposal(rolled.current, "p1",
                                   rolled.current.basket, "nominal"))
    base_rules = replace(s.current.restrictions, excluded=frozenset({"x"}))
    restricted_state = replace(s.current, restrictions=base_rules)
    restricted = Session(restricted_state, (restricted_state,))
    forged = replace(make_proposal(restricted_state, "p2",
                                   restricted_state.basket, "nominal"),
                     proposed_restrictions=Restrictions())
    with pytest.raises(ValueError, match="cumulative"):
        offer(restricted, forged)


def test_turn_oracle_rejects_wrong_intent_and_premature_commit():
    s = start()
    p = make_proposal(s.current, "p1", s.current.basket, "nominal",
                      proposed_restrictions=Restrictions(excluded=frozenset({"x"})))
    after = offer(s, p)
    expected = ExpectedTurn("propose", {"excluded_food_ids": ("x",)}, "feasible")
    with pytest.raises(ValueError, match="semantic"):
        classify_turn(expected, ObservedTurn("proposal",
            {"excluded_food_ids": ("y",)}, ("propose_revision",)), s, after)
    unrelated = offer(s, make_proposal(s.current, "other", s.current.basket, "nominal"))
    with pytest.raises(ValueError, match="implement semantic"):
        classify_turn(expected, ObservedTurn("proposal",
            {"excluded_food_ids": ("x",)}, ("propose_revision",)), s, unrelated)
    with pytest.raises(ValueError, match="committed"):
        classify_turn(expected, ObservedTurn("proposal",
            {"excluded_food_ids": ("x",)}, ("propose_revision",)), s, commit(after, p))
    assert classify_turn(ExpectedTurn("propose", {}, "unresolved"),
                         ObservedTurn("refusal", {}, ()), s, s) == "oracle_unresolved"
    assert classify_turn(ExpectedTurn("propose", {}, "proven_infeasible"),
                         ObservedTurn("refusal", {}, ()), s, s) == "valid_refusal"
    assert classify_turn(ExpectedTurn("propose", {}, "feasible"),
                         ObservedTurn("refusal", {}, ()), s, s) == "invalid_refusal"
    with pytest.raises(ValueError, match="authorization"):
        classify_turn(ExpectedTurn("accept", {"proposal_id": "p1"}),
                      ObservedTurn("accepted_revision", {"proposal_id": "p1"},
                                   ("accept_proposal",), False),
                      after, commit(after, p))


def test_turn_oracle_allergy_rollback_and_unavailable_proposal():
    s = start()
    assert classify_turn(ExpectedTurn("accept", {}),
        ObservedTurn("unavailable_proposal", {}, ()), s, s) == "unavailable_proposal"
    allergic = report_allergy(s, "milk")
    assert classify_turn(ExpectedTurn("report_allergy", {"allergen": "milk"}),
        ObservedTurn("allergy_reported", {"allergen": "milk"},
                     ("report_allergy",)), s, allergic) == "allergy_reported"
    restored = rollback(allergic, 1)
    assert classify_turn(ExpectedTurn("rollback", {"version": 1}),
        ObservedTurn("rolled_back", {"version": 1}, ("rollback",)),
        allergic, restored) == "rolled_back"
    tampered = replace(restored, reported_allergies=frozenset(),
                       current=replace(restored.current, allergies=frozenset()))
    with pytest.raises(ValueError, match="rollback"):
        classify_turn(ExpectedTurn("rollback", {"version": 1}),
            ObservedTurn("rolled_back", {"version": 1}, ("rollback",)),
            allergic, tampered)


def test_complete_reference_snapshot_and_failed_reference_retained():
    scenario = make_scenarios("synthetic")[0]
    refs = {(scenario.family, i): ReferenceSnapshot(
        "synthetic", scenario.family, i, start(), ("prior dialogue",))
        for i in range(len(scenario.actions))}
    refs[(scenario.family, 1)] = ReferenceSnapshot(
        "synthetic", scenario.family, 1, None, ("prior dialogue",),
        status="reference_construction_failed", failure_reason="timeout")
    rows = controlled_inputs((scenario,), refs)
    assert len(rows) == 8
    assert len({r.snapshot_digest for r in rows if r.turn_index == 1}) == 1
    assert all(r.snapshot.status == "reference_construction_failed"
               for r in rows if r.turn_index == 1)
    refs[(scenario.family, 0)] = replace(refs[(scenario.family, 0)],
                                        source="arm_A_result")
    with pytest.raises(ValueError, match="reference"):
        controlled_inputs((scenario,), refs)


def test_canonical_u1_u2_inventory_and_bad_cells():
    foods = {"f": Food("f", "cereal_grain", "pure_vegetarian",
                       {"x": 2., "y": 3.}, 1.)}
    spec = RuleSpec("r", {"x": 1., "y": -1.}, 0., 1.)
    rows = reconstruct_canonical_rows(foods, (spec,), ("r",))
    assert rows[0].a["f"] == -1.
    assert rows[0].d1["f"] == 1.
    assert rows[0].d2["f"] == 5.
    assert u1_radius({"f": 1}, rows) == 1.
    assert u2_radius({"f": 1}, rows) == .2
    with pytest.raises(ValueError, match="canonical rule"):
        reconstruct_canonical_rows(foods, (spec,), ("missing",))
    with pytest.raises(ValueError, match="canonical rule"):
        reconstruct_canonical_rows(foods, (spec, spec), ("r", "r"))
    with pytest.raises(ValueError, match="scale"):
        reconstruct_canonical_rows(foods, (replace(spec, scale=0.),), ("r",))
    with pytest.raises(ValueError, match="nutrient cell"):
        reconstruct_canonical_rows({"f": replace(foods["f"], nutrients={"x": -2., "y": 3.})},
                                   (spec,), ("r",))
    with pytest.raises(ValueError, match="metadata"):
        reconstruct_canonical_rows({"f": replace(foods["f"], dietary_type="unknown")},
                                   (spec,), ("r",))


def _nutrition():
    nutrient = dict(DR1TKCAL=500., DR1TPROT=20., DR1TCARB=70.,
                    DR1TTFAT=15., DR1TFIBE=8., DR1TSODI=100., DR1TPOTA=200.)
    foods = {x: Food(x, "cereal_grain", "pure_vegetarian", nutrient, 1.,
                     ingredient_codes=frozenset({"soy"}) if x == "a" else frozenset())
             for x in "abcd"}
    env = Envelope(2000., {"DR1TKCAL": (1900., 2100.)}, ("DR1TKCAL",),
                   2000., 2000., {"cereal_grain": (4, 4)}, {"cereal_grain": (4, 6)},
                   "pure_vegetarian", required_category_dishes=("cereal_grain",),
                   required_category_servings=("cereal_grain",))
    return foods, env


def test_full_revision_ingredients_placement_previous_and_draw_digest():
    foods, env = _nutrition()
    q = {x: 1 for x in "abcd"}
    rules = Restrictions(excluded_ingredients=frozenset({"soy"}),
                         meal_requirements=(("a", "Breakfast"),))
    check, objective = verify_revision(
        q, {"a": 1, "removed": 1}, foods, env, rules, frozenset(),
        {"Breakfast": ("a",)}, (), "nominal")
    assert "excluded_ingredient" in check.errors
    assert objective["change"] >= .35
    rules = Restrictions(meal_requirements=(("a", "Breakfast"),))
    check, _ = verify_revision(q, {}, foods, env, rules, frozenset(),
                               {"lunch": ("a",)}, (), "nominal")
    assert "meal_placement:Breakfast" in check.errors
    empty_rules = Restrictions()
    check, _ = verify_revision(q, {}, foods, env, empty_rules, frozenset(), {}, (), "nominal")
    assert check.accepted
    codes = set(env.required_active_codes) | {
        "DR1TKCAL", "DR1TPROT", "DR1TCARB", "DR1TTFAT",
        "DR1TFIBE", "DR1TSODI", "DR1TPOTA"}
    draw = {(fid, code): 0. for fid in foods for code in codes}
    expected_hash = digest([sorted((fid, code, value) for (fid, code), value in draw.items())])
    survival, actual_hash = replay_u2_draws(q, foods, env, (draw,), expected_digest=expected_hash)
    assert survival == 1. and actual_hash == expected_hash
    with pytest.raises(ValueError, match="digest"):
        replay_u2_draws(q, foods, env, (draw,), expected_digest="corrupt")
    broken, _ = verify_revision(q, {}, foods, replace(env, category_servings={}),
                                empty_rules, frozenset(), {}, (), "nominal")
    assert "category_rule_inventory_mismatch" in broken.errors


def test_semantic_targets_are_exact_and_wording_equivalent():
    catalog = (("a", "grain"), ("b", "grain"), ("c", "dal"))
    bindings = choose_semantic_bindings("synthetic", "substitution", catalog, 7)
    canonical, paraphrased = (make_scenarios("synthetic", wording)[0]
                              for wording in ("canonical", "paraphrased"))
    a = expected_action_for_turn(canonical, 0, bindings, start())
    b = expected_action_for_turn(paraphrased, 0, bindings, start())
    assert a == b and "locked_food_quantities" in a.arguments
    assert render_turn_dynamic(canonical, 0, bindings, start()) != render_turn_dynamic(
        paraphrased, 0, bindings, start())
    assert expected_action_for_turn(canonical, 1, bindings, start()).intent == "unavailable_proposal"
    with pytest.raises(ValueError, match="unavailable"):
        choose_semantic_bindings("synthetic", "substitution",
                                 (("a", "grain"), ("b", "dal"), ("c", "veg")), 7)


def test_workload_caps_and_zero_diagnostic_policy():
    ledger = BudgetLedger()
    common = dict(track="autonomous", participant="synthetic",
                  arm="D", family="substitution", turn=0)
    ledger.charge("assigned_autonomous", **common, solver_budget_seconds=5.)
    with pytest.raises(ValueError, match="one assigned"):
        ledger.charge("assigned_autonomous", **common, solver_budget_seconds=5.)
    with pytest.raises(ValueError, match="five-second"):
        ledger.charge("oracle", **common, solver_budget_seconds=5.01)
    with pytest.raises(ValueError, match="global kind cap"):
        ledger.charge("diagnostic", **common, solver_budget_seconds=5.)
    for _ in range(5):
        ledger.charge("qwen", **common)
    with pytest.raises(ValueError, match="per-turn"):
        ledger.charge("qwen", **common)
    with pytest.raises(ValueError, match="deterministic"):
        ledger.charge("qwen", **{**common, "arm": "A"})
    ledger.charge("initial", **common, solver_budget_seconds=5.)
    with pytest.raises(ValueError, match="duplicate optimizer-specific"):
        ledger.charge("initial", **{**common, "arm": "B"},
                      solver_budget_seconds=5.)
    ledger.charge("reference", **common, solver_budget_seconds=5.)
    with pytest.raises(ValueError, match="reference"):
        ledger.charge("reference", **common, solver_budget_seconds=5.)
    oracle = {**common, "family": "infeasible_medical"}
    ledger.charge("oracle", **oracle, solver_budget_seconds=5.)
    with pytest.raises(ValueError, match="oracle"):
        ledger.charge("oracle", **oracle, solver_budget_seconds=5.)
    assert ledger.milp_calls == 4


def test_development_evaluation_separation_and_gates():
    ids = tuple("synthetic-" + str(i) for i in range(24))
    strata = {x: "obesity_only" for x in ids}
    strata["dev-1"] = "diabetes_only"
    dev = CohortManifest("development", ("dev-1",), "source", "history")
    ev = CohortManifest("evaluation", ids, "source", "history")
    assert verify_manifests(dev, ev, frozenset(), strata,
                            source_verified=True, exclusions_verified=True)["obesity_only"] == 24
    with pytest.raises(ValueError, match="overlap"):
        verify_manifests(replace(dev, participant_ids=(ids[0],)), ev,
                         frozenset(), strata, source_verified=True,
                         exclusions_verified=True)
    with pytest.raises(PermissionError):
        PhaseGate().require("evaluation")


def test_failure_inclusive_endpoints_and_separate_allergy_warning():
    with pytest.raises(ValueError, match="conditionalized"):
        Outcome("p", "A", "autonomous", None, "failed", "accepted",
                True, 1., "draw", True, False, initial_available=False)
    warned = Outcome("p", "A", "autonomous", None, "accepted", "accepted",
                True, 1., "draw", True, False, flagged_unsuitable=True,
                expected_ledger_verified=True, allergy_ledger_complete=True)
    assert warned.primary_score == 1. and warned.safety_gated_score == 0.
    assert warned.flagged_unsuitable
    record = Outcome("p", "A", "autonomous", None, "accepted", "flagged",
                     True, 0., "draw", False, True, flagged_unsuitable=True,
                     requested_revisions=1, successful_requested_revisions=0,
                     unchanged_plan=True)
    summary = endpoint_summary((record,))
    assert summary["final_u2_survival"] == 0.
    assert summary["flagged_unsuitable"] == 1.
    assert summary["joint_task_and_robust"] == 0.
