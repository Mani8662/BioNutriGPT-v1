"""Pure experimental E6 factorial, state and cohort contracts. No production import."""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import json
from typing import Callable, Mapping

ARMS = {
    "A": ("nominal", "deterministic"),
    "B": ("robust_C", "deterministic"),
    "C": ("nominal", "guarded_qwen"),
    "D": ("robust_C", "guarded_qwen"),
}
FAMILIES = (
    "substitution", "portion", "allergy_unknown", "compound",
    "accept_stale_rollback", "infeasible_medical",
)
MEAL_SLOTS = frozenset({
    "Breakfast", "Lunch", "Dinner", "Mid-Morning Snack", "Evening Snack"})


def digest(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def quantities(rows: tuple[tuple[str, int], ...]) -> dict[str, int]:
    out: dict[str, int] = {}
    for food_id, count in rows:
        if not food_id or food_id in out or type(count) is not int or count < 1 or count > 3:
            raise ValueError("invalid or duplicate food serving")
        out[food_id] = count
    return out


@dataclass(frozen=True)
class Restrictions:
    excluded: frozenset[str] = frozenset()
    excluded_ingredients: frozenset[str] = frozenset()
    locked: tuple[tuple[str, int], ...] = ()
    preferred: frozenset[str] = frozenset()
    max_dishes: int | None = None
    meal_requirements: tuple[tuple[str, str], ...] = ()
    dietary_mode: str = "pure_vegetarian"
    allergy_policy: str = "known_exclusions_unknown_flagged"

    def __post_init__(self) -> None:
        locked = dict(self.locked)
        if (len(locked) != len(self.locked) or
                any(type(q) is not int or not 0 <= q <= 3 for q in locked.values()) or
                self.excluded.intersection(locked) or
                len(dict(self.meal_requirements)) != len(self.meal_requirements) or
                any(not fid or slot not in MEAL_SLOTS
                    for fid, slot in self.meal_requirements) or
                (self.max_dishes is not None and not 4 <= self.max_dishes <= 8) or
                self.dietary_mode not in {"pure_vegetarian", "veg_nonveg_combo", "pure_non_vegetarian"}):
            raise ValueError("conflicting or invalid restrictions")


def restriction_digest(restrictions: Restrictions) -> str:
    return digest({"excluded": sorted(restrictions.excluded),
        "excluded_ingredients": sorted(restrictions.excluded_ingredients),
        "locked": restrictions.locked, "max_dishes": restrictions.max_dishes,
        "preferred": sorted(restrictions.preferred),
        "meal_requirements": restrictions.meal_requirements,
        "dietary_mode": restrictions.dietary_mode,
        "allergy_policy": restrictions.allergy_policy})


@dataclass(frozen=True)
class PlanState:
    version: int
    basket: tuple[tuple[str, int], ...]
    restrictions: Restrictions
    allergies: frozenset[str] = frozenset()
    flagged_unsuitable: bool = False

    def __post_init__(self) -> None:
        if self.version < 1:
            raise ValueError("invalid version")
        quantities(self.basket)

    @property
    def digest(self) -> str:
        return digest({"version": self.version, "basket": self.basket,
            "restriction_digest": restriction_digest(self.restrictions),
            "allergies": sorted(self.allergies),
            "flagged_unsuitable": self.flagged_unsuitable})


@dataclass(frozen=True)
class Proposal:
    proposal_id: str
    base_version: int
    base_digest: str
    base_restrictions: Restrictions
    proposed_restrictions: Restrictions
    base_allergies: frozenset[str]
    proposed_allergies: frozenset[str]
    basket: tuple[tuple[str, int], ...]
    basket_digest: str
    optimizer: str


def compute_proposal_digest(proposal: Proposal) -> str:
    return digest({"id": proposal.proposal_id, "base_version": proposal.base_version,
        "base_digest": proposal.base_digest,
        "base_restrictions": restriction_digest(proposal.base_restrictions),
        "proposed_restrictions": restriction_digest(proposal.proposed_restrictions),
        "base_allergies": sorted(proposal.base_allergies),
        "proposed_allergies": sorted(proposal.proposed_allergies),
        "basket": proposal.basket, "basket_digest": proposal.basket_digest,
        "optimizer": proposal.optimizer})


@dataclass(frozen=True)
class Session:
    current: PlanState
    history: tuple[PlanState, ...]
    pending: Proposal | None = None
    reported_allergies: frozenset[str] = frozenset()
    used_proposal_ids: frozenset[str] = frozenset()


def make_proposal(state: PlanState, proposal_id: str, basket: tuple[tuple[str, int], ...],
                  optimizer: str, *,
                  proposed_restrictions: Restrictions | None = None,
                  proposed_allergies: frozenset[str] | None = None) -> Proposal:
    quantities(basket)
    if not proposal_id or optimizer not in {"nominal", "robust_C"}:
        raise ValueError("invalid proposal identity or optimizer")
    proposed = proposed_restrictions or state.restrictions
    allergies = state.allergies if proposed_allergies is None else proposed_allergies
    _require_cumulative(state.restrictions, proposed, state.allergies, allergies)
    return Proposal(proposal_id, state.version, state.digest, state.restrictions,
                    proposed, state.allergies, allergies, basket, digest(basket), optimizer)


def _require_cumulative(base: Restrictions, proposed: Restrictions,
                        old_allergies: frozenset[str],
                        proposed_allergies: frozenset[str]) -> None:
    if (not proposed.excluded.issuperset(base.excluded) or
            not proposed.excluded_ingredients.issuperset(base.excluded_ingredients) or
            not dict(proposed.locked).items() >= dict(base.locked).items() or
            not proposed.preferred.issuperset(base.preferred) or
            not dict(proposed.meal_requirements).items() >= dict(base.meal_requirements).items() or
            (base.max_dishes is not None and
             (proposed.max_dishes is None or proposed.max_dishes > base.max_dishes)) or
            proposed.dietary_mode != base.dietary_mode or
            proposed.allergy_policy != base.allergy_policy or
            not proposed_allergies.issuperset(old_allergies)):
        raise ValueError("cumulative restriction or allergy removed")


def offer(session: Session, proposal: Proposal) -> Session:
    if proposal.base_version != session.current.version or proposal.base_digest != session.current.digest:
        raise ValueError("stale proposal")
    if (proposal.proposal_id in session.used_proposal_ids or
            (session.pending is not None and session.pending.proposal_id == proposal.proposal_id)):
        raise ValueError("proposal ID reuse")
    if proposal.base_allergies != session.reported_allergies:
        raise ValueError("allergy state mismatch")
    if proposal.base_restrictions != session.current.restrictions:
        raise ValueError("base restrictions mismatch")
    _require_cumulative(proposal.base_restrictions, proposal.proposed_restrictions,
                        proposal.base_allergies, proposal.proposed_allergies)
    used = session.used_proposal_ids
    if session.pending is not None:
        used = used | {session.pending.proposal_id}
    return replace(session, pending=proposal, used_proposal_ids=used)


def accept(session: Session, proposal_id: str, proposal_digest: str, *,
           explicit_user_authorization: bool,
           verify_basket: Callable[[Mapping[str, int], Restrictions, frozenset[str]], bool]) -> Session:
    if not explicit_user_authorization:
        raise PermissionError("explicit acceptance required")
    p = session.pending
    state = session.current
    if p is None or p.proposal_id != proposal_id or proposal_digest != compute_proposal_digest(p):
        raise ValueError("missing or altered pending proposal")
    if (p.base_version != state.version or p.base_digest != state.digest or
            p.base_restrictions != state.restrictions or
            p.base_allergies != session.reported_allergies or
            not p.proposed_allergies.issuperset(session.reported_allergies) or
            not p.proposed_restrictions.excluded.issuperset(state.restrictions.excluded) or
            not p.proposed_restrictions.excluded_ingredients.issuperset(
                state.restrictions.excluded_ingredients) or
            p.basket_digest != digest(p.basket)):
        raise ValueError("stale or corrupted proposal binding")
    _require_cumulative(state.restrictions, p.proposed_restrictions,
                        session.reported_allergies, p.proposed_allergies)
    q = quantities(p.basket)
    rules = p.proposed_restrictions
    if (any(fid in rules.excluded for fid in q) or
            any(q.get(fid, 0) != count for fid, count in rules.locked) or
            (rules.max_dishes is not None and len(q) > rules.max_dishes)):
        raise ValueError("proposal violates restrictions")
    if not verify_basket(q, rules, p.proposed_allergies):
        raise ValueError("independent basket verification failed")
    next_version = max(s.version for s in session.history) + 1
    next_state = replace(state, version=next_version, basket=p.basket,
                         restrictions=rules, allergies=p.proposed_allergies,
                         flagged_unsuitable=bool(p.proposed_allergies))
    return Session(next_state, session.history + (next_state,), None,
                   p.proposed_allergies, session.used_proposal_ids | {p.proposal_id})


def report_allergy(session: Session, allergen: str) -> Session:
    clean = allergen.strip().lower()
    if not clean:
        raise ValueError("empty allergen")
    allergies = session.reported_allergies | {clean}
    current = replace(session.current, allergies=session.current.allergies | allergies,
                      flagged_unsuitable=True)
    used = session.used_proposal_ids | (
        {session.pending.proposal_id} if session.pending else set())
    return replace(session, current=current, pending=None, reported_allergies=allergies,
                   used_proposal_ids=used)


def rollback(session: Session, version: int) -> Session:
    target = next((s for s in session.history if s.version == version), None)
    if target is None:
        raise ValueError("unknown rollback version")
    allergies = target.allergies | session.reported_allergies
    restored = replace(target, allergies=allergies,
                       flagged_unsuitable=target.flagged_unsuitable or bool(allergies))
    used = session.used_proposal_ids | (
        {session.pending.proposal_id} if session.pending else set())
    return replace(session, current=restored, pending=None, used_proposal_ids=used)


def verify_unchanged(before: Session, after: Session, action: str) -> None:
    if action in {"refusal", "failed_optimization", "invalid_refusal"} and before != after:
        raise ValueError("unchanged-state action mutated session")


@dataclass(frozen=True)
class ExecutionGate:
    e1_and_prior_manifest_verified: bool = False
    authorized_lasi_source_verified: bool = False
    cohorts_frozen: bool = False
    protocol_frozen: bool = False
    execution_authorized: bool = False

    def require(self) -> None:
        if not all(self.__dict__.values()):
            raise PermissionError("E6 execution gate closed")


def audit_cohort(candidate_ids: tuple[str, ...], historical_ids: frozenset[str],
                 strata: Mapping[str, str], *, manifests_verified: bool) -> dict[str, int]:
    if not manifests_verified:
        raise PermissionError("historical manifests not verified")
    if len(candidate_ids) != 24 or len(set(candidate_ids)) != 24 or set(candidate_ids) & historical_ids:
        raise ValueError("incomplete, duplicate or overlapping cohort")
    counts = {key: 0 for key in ("diabetes_only", "obesity_only", "cvd_only", "multimorbid")}
    for pid in candidate_ids:
        if pid not in strata or strata[pid] not in counts:
            raise ValueError("missing or invalid stratum")
        counts[strata[pid]] += 1
    return counts
