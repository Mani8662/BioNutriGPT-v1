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
        "canonical": ("Replace {food} with {second_food}.", "Yes, accept proposal {proposal_id}."),
        "paraphrased": ("Could you swap out {food} for {second_food}?", "Please apply proposal {proposal_id}.")},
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
        "canonical": ("Propose a change to {food}.", "Accept proposal {proposal_id}.",
                      "Accept old proposal {stale_proposal_id}.", "Rollback to version {rollback_version}."),
        "paraphrased": ("Could you revise {food}?", "Apply proposal {proposal_id}.",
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
