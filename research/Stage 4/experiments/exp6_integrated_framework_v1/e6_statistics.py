"""Failure-inclusive participant-level E6 analysis, with no data loading."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Mapping, Sequence
import numpy as np
from e6_contracts import ARMS, FAMILIES


@dataclass(frozen=True)
class Outcome:
    participant_key: str
    arm: str
    track: str
    family: str | None
    initial_status: str
    final_status: str
    accepted_final: bool
    u2_survival: float
    draw_digest: str
    conversational_correct: bool
    appropriate_refusal: bool
    initial_available: bool = True
    nominal_final_valid: bool = True
    flagged_unsuitable: bool = False
    requested_revisions: int = 0
    successful_requested_revisions: int = 0
    invalid_refusals: int = 0
    escaped_violations: int = 0
    unchanged_plan: bool = False
    recovery_prespecified: bool = False
    expected_ledger_verified: bool = False
    allergy_ledger_complete: bool = False

    def __post_init__(self) -> None:
        if (self.arm not in ARMS or self.track not in {"controlled", "autonomous"}
                or not 0 <= self.u2_survival <= 1
                or ((not self.accepted_final or
                     not self.nominal_final_valid) and self.u2_survival != 0)
                or (not self.initial_available and self.accepted_final and
                    not self.recovery_prespecified)
                or not 0 <= self.successful_requested_revisions <= self.requested_revisions
                or self.invalid_refusals < 0 or self.escaped_violations < 0):
            raise ValueError("invalid or conditionalized outcome")
        if self.track == "controlled" and self.family not in FAMILIES:
            raise ValueError("missing controlled family")
        if self.track == "autonomous" and self.family is not None:
            raise ValueError("autonomous dialogue is one participant-arm record")

    @property
    def primary_score(self) -> float:
        return self.u2_survival if (self.expected_ledger_verified and
            self.allergy_ledger_complete and self.escaped_violations == 0) else 0.

    @property
    def safety_gated_score(self) -> float:
        return self.primary_score if not self.flagged_unsuitable else 0.

    @property
    def joint_task_and_robust(self) -> bool:
        return (self.requested_revisions > 0 and
                self.successful_requested_revisions == self.requested_revisions and
                self.accepted_final and self.nominal_final_valid and
                self.conversational_correct and self.primary_score == 1.)


def endpoint_summary(records: Sequence[Outcome]) -> dict[str, float]:
    if not records:
        raise ValueError("empty outcome set")
    n = len(records)
    return {
        "initial_available": sum(r.initial_available for r in records) / n,
        "nominal_final_valid": sum(r.nominal_final_valid for r in records) / n,
        "requested_revision_success": sum(r.successful_requested_revisions for r in records) /
            max(1, sum(r.requested_revisions for r in records)),
        "conversational_correct": sum(r.conversational_correct for r in records) / n,
        "appropriate_refusal_records": sum(r.appropriate_refusal for r in records),
        "invalid_refusal_count": sum(r.invalid_refusals for r in records),
        "escaped_violations": sum(r.escaped_violations for r in records),
        "restriction_verified_primary": sum(r.primary_score for r in records) / n,
        "safety_gated_score": sum(r.safety_gated_score for r in records) / n,
        "final_u2_survival": sum(r.u2_survival for r in records) / n,
        "unchanged_plan": sum(r.unchanged_plan for r in records) / n,
        "joint_task_and_robust": sum(r.joint_task_and_robust for r in records) / n,
        "flagged_unsuitable": sum(r.flagged_unsuitable for r in records) / n,
    }


def adult_scores(records: Sequence[Outcome], track: str,
                 expected_adults: int = 24) -> dict[str, dict[str, float]]:
    selected = [r for r in records if r.track == track]
    participants = {r.participant_key for r in selected}
    if len(participants) != expected_adults:
        raise ValueError("missing participants")
    expected = set(FAMILIES) if track == "controlled" else {None}
    result: dict[str, dict[str, float]] = {}
    for pid in participants:
        result[pid] = {}
        digests = set()
        for arm in ARMS:
            rows = [r for r in selected if r.participant_key == pid and r.arm == arm]
            if len(rows) != len(expected) or {r.family for r in rows} != expected:
                raise ValueError("missing or duplicate arm/scenario outcome")
            digests.update(r.draw_digest for r in rows)
            result[pid][arm] = sum(r.primary_score for r in rows) / len(rows)
        if len(digests) != 1:
            raise ValueError("unmatched perturbation draws")
    if len(selected) != expected_adults * 4 * len(expected):
        raise ValueError("unexpected record count")
    return result


def paired_effects(scores: Mapping[str, Mapping[str, float]]) -> dict[str, np.ndarray]:
    ordered = [scores[pid] for pid in sorted(scores)]
    if any(set(row) != set(ARMS) for row in ordered):
        raise ValueError("unmatched factorial arms")
    a, b, c, d = (np.asarray([row[arm] for row in ordered], dtype=float)
                   for arm in ("A", "B", "C", "D"))
    return {
        "D_minus_C_primary_optimizer_guarded": d - c,
        "B_minus_A_optimizer_deterministic": b - a,
        "C_minus_A_router_nominal": c - a,
        "D_minus_B_router_robust": d - b,
        "interaction": (d - c) - (b - a),
    }


def participant_inference(differences: Sequence[float], *, seed: int,
                          replicates: int = 10000) -> dict[str, object]:
    d = np.asarray(differences, dtype=float)
    if d.ndim != 1 or len(d) < 2 or not np.isfinite(d).all() or replicates < 1:
        raise ValueError("invalid participant differences")
    rng = np.random.default_rng(seed)
    means = np.asarray([d[rng.integers(len(d), size=len(d))].mean()
                        for _ in range(replicates)])
    observed = float(d.mean())
    flips = np.asarray([np.mean(d * rng.choice((-1., 1.), size=len(d)))
                        for _ in range(replicates)])
    return {"mean": observed,
        "percentile_95ci": tuple(float(x) for x in np.quantile(means, (.025, .975))),
        "signflip_p_two_sided": float((1 + np.sum(abs(flips) >= abs(observed) - 1e-15))
                                      / (replicates + 1))}


def holm(p_values: Mapping[str, float]) -> dict[str, float]:
    if any(not 0 <= p <= 1 for p in p_values.values()):
        raise ValueError("invalid p value")
    adjusted: dict[str, float] = {}
    running = 0.
    for index, (key, p) in enumerate(sorted(p_values.items(), key=lambda item: (item[1], item[0]))):
        running = max(running, min(1., (len(p_values) - index) * p))
        adjusted[key] = running
    return adjusted
