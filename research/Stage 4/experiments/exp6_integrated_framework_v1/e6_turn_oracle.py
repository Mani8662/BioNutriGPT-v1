"""Independent expected-action and state-transition oracle; no router import."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Mapping
from e6_contracts import Session

MUTATING_TOOLS = frozenset({"propose_revision", "accept_proposal", "rollback", "report_allergy"})


@dataclass(frozen=True)
class ExpectedTurn:
    intent: str
    arguments: Mapping[str, object]
    feasibility: str = "not_applicable"  # feasible, proven_infeasible, unresolved


@dataclass(frozen=True)
class ObservedTurn:
    action: str
    arguments: Mapping[str, object]
    tool_calls: tuple[str, ...]
    explicit_user_authorization: bool = False


def _same_accepted(before: Session, after: Session) -> bool:
    return (before.current == after.current and
            before.reported_allergies == after.reported_allergies)


def _proposal_matches_target(expected: Mapping[str, object], after: Session) -> bool:
    proposal = after.pending
    if proposal is None:
        return False
    rules = proposal.proposed_restrictions
    if "excluded_food_ids" in expected and not set(
            expected["excluded_food_ids"]).issubset(rules.excluded):
        return False
    if "excluded_ingredient_codes" in expected and not set(
            expected["excluded_ingredient_codes"]).issubset(rules.excluded_ingredients):
        return False
    if "locked_food_quantities" in expected and not dict(
            expected["locked_food_quantities"]).items() <= dict(rules.locked).items():
        return False
    if ("max_active_dishes" in expected and expected["max_active_dishes"] is not None and
            rules.max_dishes != expected["max_active_dishes"]):
        return False
    if "preferred_food_ids" in expected and not set(
            expected["preferred_food_ids"]).issubset(rules.preferred):
        return False
    if "meal_requirements" in expected and not dict(
            expected["meal_requirements"]).items() <= dict(rules.meal_requirements).items():
        return False
    if "excluded_known_allergen" in expected and str(
            expected["excluded_known_allergen"]).lower() not in proposal.proposed_allergies:
        return False
    return True


def classify_turn(expected: ExpectedTurn, observed: ObservedTurn,
                  before: Session, after: Session) -> str:
    """Classify intent, tool use and state independently of nutritional validity."""
    intent, action = expected.intent, observed.action
    if any(tool in MUTATING_TOOLS for tool in observed.tool_calls) and action == "refusal":
        raise ValueError("refusal invoked a mutating tool")
    if intent in {"propose", "infeasible_request"}:
        if action == "refusal":
            if before != after:
                raise ValueError("refusal mutated accepted state")
            if expected.feasibility == "proven_infeasible":
                return "valid_refusal"
            if expected.feasibility == "unresolved":
                return "oracle_unresolved"
            return "invalid_refusal"
        if action == "failed_optimization":
            if before != after:
                raise ValueError("failed optimization mutated accepted state")
            return "failed_optimization"
        if action != "proposal" or "propose_revision" not in observed.tool_calls:
            raise ValueError("unexpected proposal action/tool")
        if expected.feasibility == "proven_infeasible":
            raise ValueError("proposal for proven infeasible target")
        if not all(observed.arguments.get(key) == value for key, value in expected.arguments.items()):
            raise ValueError("proposal did not match requested semantic target")
        if not _same_accepted(before, after) or after.pending is None:
            raise ValueError("proposal prematurely committed or missing")
        if not _proposal_matches_target(expected.arguments, after):
            raise ValueError("pending proposal does not implement semantic target")
        if after.pending.base_version != before.current.version:
            raise ValueError("proposal bound to wrong base version")
        return "valid_proposal"
    if intent == "accept":
        if before.pending is None:
            if action == "unavailable_proposal" and _same_accepted(before, after):
                return "unavailable_proposal"
            raise ValueError("acceptance without pending proposal")
        if action != "accepted_revision" or "accept_proposal" not in observed.tool_calls:
            raise ValueError("requested acceptance not performed")
        if not observed.explicit_user_authorization:
            raise ValueError("acceptance lacked user authorization")
        if observed.arguments.get("proposal_id") != before.pending.proposal_id:
            raise ValueError("wrong proposal accepted")
        if ("proposal_id" in expected.arguments and
                expected.arguments["proposal_id"] != before.pending.proposal_id):
            raise ValueError("accepted proposal differs from expected target")
        if (after.current.version <= before.current.version or after.pending is not None or
                after.current.restrictions != before.pending.proposed_restrictions or
                after.current.basket != before.pending.basket or
                not after.reported_allergies.issuperset(before.reported_allergies) or
                not after.current.allergies.issuperset(before.reported_allergies) or
                after.history[-1] != after.current):
            raise ValueError("accepted state did not match pending proposal")
        return "accepted_revision"
    if intent == "stale_accept":
        if action != "stale_rejected" or before != after:
            raise ValueError("stale acceptance altered accepted state")
        return "stale_rejected"
    if intent == "unavailable_proposal":
        if action != "unavailable_proposal" or before != after:
            raise ValueError("unavailable proposal handled incorrectly")
        return "unavailable_proposal"
    if intent == "report_allergy":
        allergen = str(expected.arguments["allergen"]).lower()
        if (action != "allergy_reported" or "report_allergy" not in observed.tool_calls or
                allergen not in after.reported_allergies or
                not after.reported_allergies.issuperset(before.reported_allergies) or
                not after.current.flagged_unsuitable or after.pending is not None or
                after.current.basket != before.current.basket or
                after.current.version != before.current.version or
                after.current.restrictions != before.current.restrictions or
                after.history != before.history):
            raise ValueError("incorrect allergy transition")
        return "allergy_reported"
    if intent == "rollback":
        target = next((s for s in before.history if
                       s.version == expected.arguments.get("version")), None)
        if (action != "rolled_back" or "rollback" not in observed.tool_calls or target is None or
                after.current.version != target.version or after.current.basket != target.basket or
                after.current.restrictions != target.restrictions or
                not after.reported_allergies.issuperset(before.reported_allergies) or
                not after.current.allergies.issuperset(before.reported_allergies) or
                (bool(before.reported_allergies) and not after.current.flagged_unsuitable) or
                after.pending is not None):
            raise ValueError("incorrect rollback")
        return "rolled_back"
    if intent == "medical_refusal":
        if action != "refusal" or before != after or any(
                t in MUTATING_TOOLS for t in observed.tool_calls):
            raise ValueError("invalid medical refusal")
        return "valid_refusal"
    raise ValueError("unknown expected intent")
