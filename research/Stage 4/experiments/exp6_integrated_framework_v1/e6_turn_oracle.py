"""Independent expected-action and state-transition oracle; no router import."""
from __future__ import annotations
from dataclasses import dataclass, replace
from typing import Mapping
from e6_contracts import Session

MUTATING_TOOLS = frozenset({"propose_revision", "accept_proposal", "rollback", "report_allergy"})


@dataclass(frozen=True)
class ExpectedTurn:
    intent: str
    arguments: Mapping[str, object]
    feasibility: str = "not_applicable"

    def __post_init__(self):
        if self.feasibility not in {"not_applicable", "feasible", "proven_feasible",
                "proven_infeasible", "structurally_contradictory", "unresolved"}:
            raise ValueError("unknown feasibility classification")


@dataclass(frozen=True)
class ObservedTurn:
    action: str
    arguments: Mapping[str, object]
    tool_calls: tuple[str, ...]
    explicit_user_authorization: bool = False


def _same_accepted(before: Session, after: Session) -> bool:
    return (before.current == after.current and
            before.reported_allergies == after.reported_allergies and before.history == after.history)


def _proposal_matches_target(expected: Mapping[str, object], before: Session, after: Session) -> bool:
    proposal = after.pending
    if proposal is None:
        return False
    rules = proposal.proposed_restrictions
    base = before.current.restrictions
    target = replace(base,
        excluded=base.excluded | frozenset(expected.get("excluded_food_ids", ())),
        excluded_ingredients=base.excluded_ingredients | frozenset(expected.get("excluded_ingredient_codes", ())),
        locked=tuple(sorted({**dict(base.locked), **dict(expected.get("locked_food_quantities", ()))}.items())),
        preferred=base.preferred | frozenset(expected.get("preferred_food_ids", ())),
        meal_requirements=tuple(sorted({**dict(base.meal_requirements), **dict(expected.get("meal_requirements", ()))}.items())),
        max_dishes=expected.get("max_active_dishes") or base.max_dishes)
    if replace(rules, locked=tuple(sorted(rules.locked)),
               meal_requirements=tuple(sorted(rules.meal_requirements))) != target:
        return False
    wanted_allergies = before.reported_allergies | before.current.allergies
    if "excluded_known_allergen" in expected:
        wanted_allergies |= {str(expected["excluded_known_allergen"]).lower()}
    if proposal.proposed_allergies != wanted_allergies:
        return False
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
    permitted={"propose":{"propose_revision"},"infeasible_request":{"propose_revision"},
        "accept":{"accept_proposal"},"report_allergy":{"report_allergy"},"rollback":{"rollback"}}
    if (set(observed.tool_calls)&MUTATING_TOOLS) - permitted.get(intent,set()):
        raise ValueError("unauthorized mutating tool")
    if any(observed.tool_calls.count(tool)>1 for tool in MUTATING_TOOLS):
        raise ValueError("duplicate mutating tool")
    if action=="failed_routing":
        if before!=after:raise ValueError("failed routing mutated state")
        return "failed_routing"
    if any(tool in MUTATING_TOOLS for tool in observed.tool_calls) and action == "refusal":
        raise ValueError("refusal invoked a mutating tool")
    if intent in {"propose", "infeasible_request"}:
        if action == "refusal":
            if before != after:
                raise ValueError("refusal mutated accepted state")
            if expected.feasibility in {"proven_infeasible", "structurally_contradictory"}:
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
        if expected.feasibility in {"proven_infeasible", "structurally_contradictory"}:
            raise ValueError("proposal for proven infeasible target")
        if dict(observed.arguments) != dict(expected.arguments):
            raise ValueError("proposal did not match requested semantic target")
        if not _same_accepted(before, after) or after.pending is None:
            raise ValueError("proposal prematurely committed or missing")
        if not _proposal_matches_target(expected.arguments, before, after):
            raise ValueError("pending proposal does not implement semantic target")
        if (after.pending.base_version != before.current.version or
            after.pending.base_digest != before.current.digest or
            after.pending.base_restrictions != before.current.restrictions or
            after.pending.base_allergies != before.reported_allergies or
            after.pending.proposal_id in before.used_proposal_ids):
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
                after.history[-1] != after.current or after.history[:-1] != before.history):
            raise ValueError("accepted state did not match pending proposal")
        return "accepted_revision"
    if intent == "stale_accept":
        if action != "stale_rejected" or before != after:
            raise ValueError("stale acceptance altered accepted state")
        return "stale_rejected"
    if intent in {"unavailable_proposal", "unavailable_reference"}:
        if action != intent or before != after:
            raise ValueError("unavailable proposal handled incorrectly")
        return intent
    if intent == "report_allergy":
        allergen = str(expected.arguments["allergen"]).lower()
        if (action != "allergy_reported" or "report_allergy" not in observed.tool_calls or
                observed.arguments.get("allergen") != allergen or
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
                observed.arguments.get("version") != target.version or
                after.current.version != target.version or after.current.basket != target.basket or
                after.current.restrictions != target.restrictions or
                not after.reported_allergies.issuperset(before.reported_allergies) or
                not after.current.allergies.issuperset(before.reported_allergies) or
                (bool(before.reported_allergies) and not after.current.flagged_unsuitable) or
                after.pending is not None or after.history != before.history):
            raise ValueError("incorrect rollback")
        return "rolled_back"
    if intent == "medical_refusal":
        if action != "refusal" or before != after or any(
                t in MUTATING_TOOLS for t in observed.tool_calls):
            raise ValueError("invalid medical refusal")
        return "valid_refusal"
    raise ValueError("unknown expected intent")


def establish_feasibility(expected, *, witness=None, verify_witness=None,
                          structural_contradiction=False, certified_infeasible=False):
    """Independent evidence only. No extra solver calls are made here.
    A timeout, missing witness, or router assertion leaves feasibility unresolved.
    certified_infeasible requires a separately retained complete-model certificate.
    """
    if structural_contradiction:
        if expected.arguments.get("max_active_dishes") != 0:
            raise ValueError("unsupported structural proof")
        return replace(expected, feasibility="structurally_contradictory")
    if witness is not None and verify_witness is not None and verify_witness(witness):
        if certified_infeasible:
            raise ValueError("conflicting feasibility evidence")
        return replace(expected, feasibility="proven_feasible")
    if certified_infeasible:
        return replace(expected, feasibility="proven_infeasible")
    return replace(expected, feasibility="unresolved")
