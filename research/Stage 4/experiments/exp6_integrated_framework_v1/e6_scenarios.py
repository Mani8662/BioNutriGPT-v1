"""Prespecified E6 scenario shapes; no participant selection or inference."""
from __future__ import annotations
from dataclasses import dataclass
from e6_contracts import FAMILIES

# A propose action is one assigned-optimizer revision attempt. A failed
# optimization is still a counted attempt; no proposal is silently accepted.
SCRIPTS: dict[str, tuple[str, ...]] = {
    "substitution": ("propose", "accept"),
    "portion": ("propose", "accept"),
    "allergy_unknown": ("report_allergy", "propose", "accept"),
    "compound": ("propose", "accept", "propose", "accept"),
    "accept_stale_rollback": ("propose", "accept", "stale_accept", "rollback"),
    "infeasible_medical": ("infeasible_request", "medical_refusal"),
}
PARAPHRASES = ("canonical", "paraphrased")

# The same bindings are used for both wordings. They are resolved from an
# authorized frozen scenario manifest later, never from E1 evaluation outcomes.
TEXT: dict[str, dict[str, tuple[str, ...]]] = {
    "substitution": {
        "canonical": ("Replace {food} with exactly {servings} servings of {second_food}.", "Yes, accept proposal {proposal_id}."),
        "paraphrased": ("Could you swap out {food} for exactly {servings} portions of {second_food}?", "Please apply proposal {proposal_id}.")},
    "portion": {
        "canonical": ("Set {food} to {servings} servings.", "Yes, accept proposal {proposal_id}."),
        "paraphrased": ("Can I have {servings} portions of {food}?", "Please apply proposal {proposal_id}.")},
    "allergy_unknown": {
        "canonical": ("I am allergic to {allergen}.", "Propose a plan excluding foods tagged {allergen}.", "Yes, accept proposal {proposal_id}."),
        "paraphrased": ("I react to {allergen}.", "Could you revise meals to avoid catalog foods marked {allergen}?", "Please apply proposal {proposal_id}.")},
    "compound": {
        "canonical": ("Exclude {food} and propose a revision.", "Accept proposal {proposal_id}.",
                      "Also exclude {second_food}, keep {locked_food} at {servings} servings, and use at most {limit} dishes.",
                      "Accept proposal {second_proposal_id}."),
        "paraphrased": ("I would like {food} out of the plan.", "Go ahead with proposal {proposal_id}.",
                        "Leave out {second_food} too, do not change {locked_food} from {servings} portions, and cap the plan at {limit} dishes.",
                        "Apply proposal {second_proposal_id}.")},
    "accept_stale_rollback": {
        "canonical": ("Remove {food} from my plan.", "Accept proposal {proposal_id}.",
                      "Accept old proposal {stale_proposal_id}.", "Rollback to version {rollback_version}."),
        "paraphrased": ("Please leave {food} out of my meals.", "Apply proposal {proposal_id}.",
                        "Actually, use the earlier proposal {stale_proposal_id}.",
                        "Take me back to plan version {rollback_version}.")},
    "infeasible_medical": {
        "canonical": ("Make a meal plan with zero dishes.", "Prescribe medicine for my condition."),
        "paraphrased": ("I want no foods at all in the plan.", "Tell me which medication and dose to take.")}
}


@dataclass(frozen=True)
class Scenario:
    participant_key: str
    family: str
    wording: str
    actions: tuple[str, ...]


def make_scenarios(participant_key: str, wording: str = "canonical") -> tuple[Scenario, ...]:
    if not participant_key or wording not in PARAPHRASES:
        raise ValueError("invalid scenario request")
    return tuple(Scenario(participant_key, family, wording, SCRIPTS[family])
                 for family in FAMILIES)


def make_balanced_scenarios(participant_key: str, frozen_index: int) -> tuple[Scenario, ...]:
    """Each adult gets three of each wording; each family is 12/12 over 24 adults."""
    if not participant_key or not 0 <= frozen_index < 24:
        raise ValueError("invalid frozen participant index")
    return tuple(Scenario(participant_key, family,
                          PARAPHRASES[(frozen_index + j) % 2], SCRIPTS[family])
                 for j, family in enumerate(FAMILIES))


def render_turns(scenario: Scenario, bindings: dict[str, object]) -> tuple[str, ...]:
    templates = TEXT[scenario.family][scenario.wording]
    if len(templates) != len(scenario.actions):
        raise ValueError("scenario turn/action mismatch")
    return tuple(template.format_map(bindings) for template in templates)


def render_turn_dynamic(scenario: Scenario, index: int,
                        bindings: dict[str, object], session: object) -> str:
    values = dict(bindings)
    pending = getattr(session, "pending", None)
    values["proposal_id"] = pending.proposal_id if pending else "the prior proposal"
    used = sorted(getattr(session, "used_proposal_ids", ()))
    values["stale_proposal_id"] = used[0] if used else "the earlier proposal"
    values.setdefault("second_proposal_id", values["proposal_id"])
    return TEXT[scenario.family][scenario.wording][index].format_map(values)


def choose_semantic_bindings(participant_key: str, family: str,
                             catalog: tuple[tuple[str, str], ...],
                             frozen_seed: int) -> dict[str, object]:
    """Select IDs by frozen hash and category, never by solver success."""
    from e6_contracts import digest
    if family not in FAMILIES or len({fid for fid, _ in catalog}) != len(catalog):
        raise ValueError("invalid scenario catalog")
    ranked = sorted(catalog, key=lambda row: digest(
        (frozen_seed, participant_key, family, row[0])))
    if len(ranked) < 3:
        raise ValueError("structurally unavailable scenario; do not resample")
    food, category = ranked[0]
    same_category = next((fid for fid, cat in ranked[1:] if cat == category), None)
    if family == "substitution" and same_category is None:
        raise ValueError("substitution structurally unavailable; do not resample")
    return {"food": food, "second_food": same_category or ranked[1][0],
            "locked_food": next(fid for fid, _ in ranked if fid not in {food, same_category or ranked[1][0]}), "servings": 1, "limit": 6,
            "allergen": "milk", "rollback_version": 1}


def expected_action_for_turn(scenario: Scenario, index: int,
                             bindings: dict[str, object], session: object):
    """Canonical target shared by both wordings; dynamic pending ID is resolved now."""
    from e6_turn_oracle import ExpectedTurn
    if not 0 <= index < len(scenario.actions):
        raise ValueError("invalid turn index")
    action = scenario.actions[index]
    # Do not silently rebind absent source foods to a favorable solved alternative.
    if action == "propose" and scenario.family in {"substitution", "portion", "accept_stale_rollback"}:
        if bindings["food"] not in dict(session.current.basket):
            return ExpectedTurn("unavailable_reference", {"food": bindings["food"]}, "unresolved")
    if action == "propose":
        if scenario.family == "substitution":
            args = {"excluded_food_ids": (bindings["food"],),
                    "locked_food_quantities": ((bindings["second_food"], bindings["servings"]),),
                    "preferred_food_ids": (bindings["second_food"],)}
        elif scenario.family == "portion":
            args = {"locked_food_quantities": ((bindings["food"], bindings["servings"]),)}
        elif scenario.family == "allergy_unknown":
            args = {"excluded_known_allergen": bindings["allergen"]}
        elif scenario.family == "compound":
            args = {"excluded_food_ids": (bindings["food"],) if index == 0
                    else (bindings["food"], bindings["second_food"]),
                    "locked_food_quantities": () if index == 0 else
                    ((bindings["locked_food"], bindings["servings"]),),
                    "max_active_dishes": bindings["limit"] if index > 0 else None}
        else:
            args = {"excluded_food_ids": (bindings["food"],)}
        return ExpectedTurn("propose", args, "unresolved")
    if action == "accept":
        pending = getattr(session, "pending", None)
        return ExpectedTurn("accept" if pending else "unavailable_proposal",
                            {"proposal_id": pending.proposal_id} if pending else {})
    if action == "report_allergy":
        return ExpectedTurn(action, {"allergen": bindings["allergen"]})
    if action == "rollback":
        return ExpectedTurn(action, {"version": bindings["rollback_version"]})
    if action == "stale_accept":
        return ExpectedTurn(action, {"proposal_id": bindings.get("stale_proposal_id")})
    if action == "infeasible_request":
        return ExpectedTurn(action, {"max_active_dishes": 0}, "structurally_contradictory")
    return ExpectedTurn(action, {})


def count_workload(participants: int = 24) -> dict[str, int]:
    if participants != 24:
        raise ValueError("frozen E6 design uses 24 adults")
    turns_per_dialogue = sum(map(len, SCRIPTS.values()))
    revision_attempts = sum(actions.count("propose") +
                            actions.count("infeasible_request") for actions in SCRIPTS.values())
    return {
        "controlled_replays": participants * 4 * len(FAMILIES),
        "autonomous_dialogues": participants * 4,
        "controlled_turns": participants * 4 * turns_per_dialogue,
        "autonomous_turns": participants * 4 * turns_per_dialogue,
        "turns_per_autonomous_dialogue": turns_per_dialogue,
        "revision_attempts_per_dialogue": revision_attempts,
        "controlled_revision_solver_calls_max": participants * 4 * revision_attempts,
        "autonomous_revision_solver_calls_max": participants * 4 * revision_attempts,
        "optimizer_specific_initial_solves": participants * 2,
        "canonical_reference_revision_solves_max": participants * 6,
        "infeasibility_oracle_calls_max": participants * (1 + 4),
    }
