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
    locked: tuple[tuple[str, int], ...] = ()
    max_dishes: int | None = None
    dietary_mode: str = "pure_vegetarian"
    allergy_policy: str = "known_exclusions_unknown_flagged"

    def __post_init__(self) -> None:
        locked = dict(self.locked)
        if (len(locked) != len(self.locked) or
                any(type(q) is not int or not 0 <= q <= 3 for q in locked.values()) or
                self.excluded.intersection(locked) or
                (self.max_dishes is not None and not 4 <= self.max_dishes <= 8)):
            raise ValueError("conflicting or invalid restrictions")


def restriction_digest(restrictions: Restrictions) -> str:
    return digest({"excluded": sorted(restrictions.excluded),
        "locked": restrictions.locked, "max_dishes": restrictions.max_dishes,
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
            "restrictions": {"excluded": sorted(self.restrictions.excluded),
                "locked": self.restrictions.locked,
                "max_dishes": self.restrictions.max_dishes,
                "dietary_mode": self.restrictions.dietary_mode,
                "allergy_policy": self.restrictions.allergy_policy},
            "allergies": sorted(self.allergies),
            "flagged_unsuitable": self.flagged_unsuitable})


@dataclass(frozen=True)
class Proposal:
    proposal_id: str
    base_version: int
    base_digest: str
    restriction_digest: str
    basket: tuple[tuple[str, int], ...]
    basket_digest: str
    optimizer: str


@dataclass(frozen=True)
class Session:
    current: PlanState
    history: tuple[PlanState, ...]
    pending: Proposal | None = None
    reported_allergies: frozenset[str] = frozenset()


def make_proposal(state: PlanState, proposal_id: str, basket: tuple[tuple[str, int], ...],
                  optimizer: str) -> Proposal:
    quantities(basket)
    if not proposal_id or optimizer not in {"nominal", "robust_C"}:
        raise ValueError("invalid proposal identity or optimizer")
    return Proposal(proposal_id, state.version, state.digest,
                    restriction_digest(state.restrictions), basket, digest(basket), optimizer)


def offer(session: Session, proposal: Proposal) -> Session:
    if proposal.base_version != session.current.version or proposal.base_digest != session.current.digest:
        raise ValueError("stale proposal")
    return replace(session, pending=proposal)


def accept(session: Session, proposal_id: str, proposal_digest: str, *,
           explicit_user_authorization: bool,
           verify_basket: Callable[[Mapping[str, int], Restrictions, frozenset[str]], bool]) -> Session:
    if not explicit_user_authorization:
        raise PermissionError("explicit acceptance required")
    p = session.pending
    state = session.current
    if p is None or p.proposal_id != proposal_id or digest(p.__dict__) != proposal_digest:
        raise ValueError("missing or altered pending proposal")
    if (p.base_version != state.version or p.base_digest != state.digest or
            p.restriction_digest != restriction_digest(state.restrictions) or
            p.basket_digest != digest(p.basket)):
        raise ValueError("stale or corrupted proposal binding")
    q = quantities(p.basket)
    if (any(fid in state.restrictions.excluded for fid in q) or
            any(q.get(fid, 0) != count for fid, count in state.restrictions.locked) or
            (state.restrictions.max_dishes is not None and len(q) > state.restrictions.max_dishes)):
        raise ValueError("proposal violates restrictions")
    if not verify_basket(q, state.restrictions, session.reported_allergies):
        raise ValueError("independent basket verification failed")
    next_version = max(s.version for s in session.history) + 1
    next_state = replace(state, version=next_version, basket=p.basket,
                         allergies=state.allergies | session.reported_allergies)
    return Session(next_state, session.history + (next_state,), None, session.reported_allergies)


def report_allergy(session: Session, allergen: str) -> Session:
    clean = allergen.strip().lower()
    if not clean:
        raise ValueError("empty allergen")
    allergies = session.reported_allergies | {clean}
    current = replace(session.current, allergies=session.current.allergies | allergies,
                      flagged_unsuitable=True)
    return replace(session, current=current, pending=None, reported_allergies=allergies)


def rollback(session: Session, version: int) -> Session:
    target = next((s for s in session.history if s.version == version), None)
    if target is None:
        raise ValueError("unknown rollback version")
    allergies = target.allergies | session.reported_allergies
    restored = replace(target, allergies=allergies,
                       flagged_unsuitable=target.flagged_unsuitable or bool(allergies))
    return replace(session, current=restored, pending=None)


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
