"""Synthetic and mocked E6 engineering checks. Never imports a real solver or LLM."""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e6_contracts import (ARMS, ExecutionGate, PlanState, Restrictions, Session,
                          accept, audit_cohort, compute_proposal_digest, make_proposal, offer,
                          report_allergy, rollback)
from e6_harness import (MatchedContext, OptimizerAdapter, ReferenceSnapshot, SolveOutcome,
                        assert_matched_contexts, assert_tool_parity,
                        autonomous_initials, classify_turn, controlled_inputs)
from e6_turn_oracle import ExpectedTurn, ObservedTurn
from e6_math import CanonicalRow, Envelope, Food, reconstruct_objective, verify_plan, u2_radius
from e6_scenarios import make_scenarios, make_balanced_scenarios, count_workload, render_turns
from e6_statistics import Outcome, adult_scores, paired_effects, participant_inference, holm


def session():
    state = PlanState(1, (("a", 1), ("b", 1), ("c", 1), ("d", 1)), Restrictions())
    return Session(state, (state,))


def checked_proposal(s):
    p = make_proposal(s.current, "p1", (("a", 2), ("b", 1), ("c", 1), ("d", 1)), "nominal")
    return offer(s, p), p


def approval(s, p, allowed=True):
    return accept(s, p.proposal_id, compute_proposal_digest(p),
                  explicit_user_authorization=allowed,
                  verify_basket=lambda q, rules, allergies: True)


def test_proposal_requires_explicit_acceptance_and_exact_identity():
    s, p = checked_proposal(session())
    assert s.current.version == 1 and s.pending == p
    with pytest.raises(PermissionError):
        approval(s, p, False)
    with pytest.raises(ValueError):
        accept(s, "wrong", compute_proposal_digest(p), explicit_user_authorization=True,
               verify_basket=lambda *_: True)
    accepted = approval(s, p)
    assert accepted.current.version == 2 and accepted.pending is None


def test_corrupted_proposal_and_stale_acceptance_rejected():
    s, p = checked_proposal(session())
    corrupt = replace(p, basket=(("a", 3), ("b", 1), ("c", 1), ("d", 1)))
    with pytest.raises(ValueError):
        approval(replace(s, pending=corrupt), corrupt)
    accepted = approval(s, p)
    with pytest.raises(ValueError):
        approval(accepted, p)


def test_excluded_food_exact_lock_and_failed_verifier_rejected():
    base = session()
    rules = Restrictions(excluded=frozenset({"a"}))
    s = replace(base, current=replace(base.current, restrictions=rules))
    s, p = checked_proposal(s)
    with pytest.raises(ValueError, match="restrictions"):
        approval(s, p)
    base = session()
    s, p = checked_proposal(base)
    with pytest.raises(ValueError, match="independent"):
        accept(s, "p1", compute_proposal_digest(p), explicit_user_authorization=True,
               verify_basket=lambda *_: False)


def test_rollback_preserves_allergy_and_invalidates_pending():
    s, p = checked_proposal(session())
    s = approval(s, p)
    s = report_allergy(s, "Milk")
    assert s.current.flagged_unsuitable
    s = rollback(s, 1)
    assert s.current.version == 1 and "milk" in s.current.allergies
    assert s.current.flagged_unsuitable and s.pending is None


def test_missing_rule_inventory_and_known_allergen_rejected():
    foods = {name: Food(name, "cereal_grain", "pure_vegetarian",
                        {"DR1TKCAL": 500., "DR1TPROT": 20., "DR1TCARB": 70.,
                         "DR1TTFAT": 15., "DR1TFIBE": 8., "DR1TSODI": 100.,
                         "DR1TPOTA": 200.}, 1.,
                        frozenset({"milk"}) if name == "a" else frozenset())
             for name in "abcd"}
    env = Envelope(2000., {"DR1TKCAL": (1900., 2100.)},
                   ("DR1TKCAL", "DR1TPROT"), 2000., 2000., {}, {}, "pure_vegetarian")
    result = verify_plan({x: 1 for x in "abcd"}, foods, env,
                         reported_allergies=frozenset({"milk"}))
    assert "active_rule_inventory_mismatch" in result.errors
    assert "known_allergen" in result.errors and result.allergen_uncertain
    assert not result.accepted
    safe_known = {fid: replace(food, known_allergens=frozenset())
                  for fid, food in foods.items()}
    complete = replace(env, required_active_codes=("DR1TKCAL",))
    uncertain = verify_plan({x: 1 for x in "abcd"}, safe_known, complete,
                            reported_allergies=frozenset({"milk"}))
    assert uncertain.accepted and uncertain.allergen_uncertain
    high_sodium = {fid: replace(food, nutrients={**food.nutrients, "DR1TSODI": 1000.})
                   for fid, food in safe_known.items()}
    assert "sodium_potassium" in verify_plan(
        {x: 1 for x in "abcd"}, high_sodium, complete).errors


def test_full_revision_objective_counts_excluded_previous_food():
    foods = {x: Food(x, "x", "pure_vegetarian", {"DR1TKCAL": 1000.}, 1.)
             for x in "ab"}
    row = CanonicalRow("r", {"a": 1., "b": 0.}, {"a": 2., "b": 0.}, 1., 1.)
    nominal = reconstruct_objective({"a": 1}, {"a": 1, "b": 1}, foods, 1000.,
                                    frozenset(), (), "nominal")
    robust = reconstruct_objective({"a": 1}, {"a": 1, "b": 1}, foods, 1000.,
                                   frozenset(), (row,), "robust_C")
    assert nominal["change"] == pytest.approx(.35)
    assert robust["robust"] == pytest.approx(10.5)
    assert robust["total"] > nominal["total"]
    assert u2_radius({"a": 1}, (row,)) == 0.


def test_u2_box_corner_matches_analytical_worst_case():
    # c=(+1,-1), F=(2,3), q=1: nominal -1, U2 sensitivity 5.
    nominal = 2. - 3.
    radius = .1
    corners = [2. * (1 + sx * radius) - 3. * (1 + sy * radius)
               for sx in (-1, 1) for sy in (-1, 1)]
    assert max(corners) == pytest.approx(nominal + radius * 5.)


def test_assigned_optimizer_on_initial_and_revision_with_frozen_change_penalty():
    seen = []
    def mock_solver(**kwargs):
        seen.append(kwargs)
        return SolveOutcome("accepted", (("a", 1),), 1, .01)
    adapter = OptimizerAdapter(mock_solver)
    adapter.initial("B", {}, {}, Restrictions(), 2.)
    adapter.revision("D", {}, {}, session().current, Restrictions(), 2.)
    assert [r["optimizer"] for r in seen] == ["robust_C", "robust_C"]
    assert [r["change_penalty"] for r in seen] == [0., .35]


def test_matched_context_tools_and_guardrails():
    context = MatchedContext("synthetic", "pure_vegetarian", *("same",) * 8)
    matched = {arm: context for arm in ARMS}
    assert_matched_contexts(matched)
    bad = {**matched, "D": replace(context, catalog_digest="different")}
    with pytest.raises(ValueError, match="mismatch"):
        assert_matched_contexts(bad)
    assert_tool_parity({a: ("get", "propose") for a in ARMS}, {a: "guard" for a in ARMS})
    with pytest.raises(ValueError):
        assert_tool_parity({a: ("get",) if a == "D" else ("get", "propose")
                            for a in ARMS}, {a: "guard" for a in ARMS})


def test_same_state_replay_and_autonomous_initial_distinction():
    scenarios = make_scenarios("synthetic")
    reference = {(s.family, i): ReferenceSnapshot(
                    "synthetic", s.family, i, session(), ("prior-turn",))
                 for s in scenarios for i in range(len(s.actions))}
    manifest = controlled_inputs(scenarios, reference)
    assert len(manifest) == 4 * 17
    assert len({row.snapshot_digest for row in manifest}) == 17
    assert all(row.snapshot.session is not None for row in manifest)
    initials = {a: replace(session().current, basket=((a.lower(), 1),))
                for a in ARMS}
    initials["D"] = None
    assert autonomous_initials(initials)["D"] is None


def test_invalid_refusal_and_timeout_keep_state():
    s = session()
    expected = ExpectedTurn("propose", {"excluded": "a"}, "feasible")
    assert classify_turn(expected, ObservedTurn("refusal", {}, ()), s, s) == "invalid_refusal"
    assert classify_turn(expected, ObservedTurn("failed_optimization", {}, ()), s, s) == "failed_optimization"
    assert classify_turn(ExpectedTurn("medical_refusal", {}),
                         ObservedTurn("refusal", {}, ()), s, s) == "valid_refusal"
    with pytest.raises(ValueError):
        classify_turn(expected, ObservedTurn("refusal", {}, ()), s, report_allergy(s, "milk"))


def test_workload_reconciliation():
    counts = count_workload()
    assert counts["controlled_replays"] == 576
    assert counts["autonomous_dialogues"] == 96
    assert counts["turns_per_autonomous_dialogue"] == 17
    assert counts["controlled_revision_solver_calls_max"] == 672
    assert counts["autonomous_revision_solver_calls_max"] == 672
    assert sum(counts[k] for k in (
        "controlled_revision_solver_calls_max", "autonomous_revision_solver_calls_max",
        "optimizer_specific_initial_solves", "canonical_reference_revision_solves_max",
        "infeasibility_oracle_calls_max")) == 1656


def test_wording_balanced_without_extra_replays():
    scenarios = [make_balanced_scenarios("synthetic-" + str(i), i) for i in range(24)]
    assert all(sum(s.wording == "canonical" for s in row) == 3 for row in scenarios)
    assert all(sum(row[j].wording == "canonical" for row in scenarios) == 12
               for j in range(6))
    bindings = dict(food="rice", second_food="dal", allergen="milk",
                    servings=2, proposal_id="p1", second_proposal_id="p2",
                    stale_proposal_id="old", rollback_version=1,
                    locked_food="dosa", limit=5)
    for scenario in scenarios[0] + scenarios[1]:
        assert len(render_turns(scenario, bindings)) == len(scenario.actions)


def test_cohort_gate_and_disjointness():
    with pytest.raises(PermissionError):
        ExecutionGate().require()
    ids = tuple("synthetic-" + str(i) for i in range(24))
    strata = {x: ("diabetes_only" if i < 3 else "obesity_only")
              for i, x in enumerate(ids)}
    assert audit_cohort(ids, frozenset(), strata, manifests_verified=True)["diabetes_only"] == 3
    with pytest.raises(ValueError, match="overlapping"):
        audit_cohort(ids, frozenset({ids[0]}), strata, manifests_verified=True)


def test_failure_inclusive_factorial_statistics():
    records = []
    for pid in ("p1", "p2"):
        for arm in ARMS:
            records.append(Outcome(pid, arm, "autonomous", None, "accepted",
                                   "accepted", arm != "C", 0. if arm == "C" else .5,
                                   "draw", True, False, expected_ledger_verified=True,
                                   allergy_ledger_complete=True))
    scores = adult_scores(records, "autonomous", expected_adults=2)
    effects = paired_effects(scores)
    assert list(effects["D_minus_C_primary_optimizer_guarded"]) == [.5, .5]
    assert participant_inference(effects["interaction"], seed=1, replicates=20)["mean"] == .5
    assert holm({"a": .01, "b": .02}) == {"a": .02, "b": .02}
