"""E6 development/evaluation separation; receives authorized IDs, selects none."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Mapping
from e6_contracts import audit_cohort, digest


@dataclass(frozen=True)
class CohortManifest:
    phase: str
    participant_ids: tuple[str, ...]
    source_receipt: str
    historical_exclusion_receipt: str

    @property
    def local_digest(self) -> str:
        # Restricted manifest digest may be logged locally; never publish IDs.
        return digest((self.phase, self.participant_ids,
                       self.source_receipt, self.historical_exclusion_receipt))


def verify_manifests(development: CohortManifest, evaluation: CohortManifest,
                     historical_ids: frozenset[str], strata: Mapping[str, str], *,
                     source_verified: bool, exclusions_verified: bool) -> dict[str, int]:
    if not source_verified or not exclusions_verified:
        raise PermissionError("LASI source or historical exclusions unverified")
    if (development.phase != "development" or evaluation.phase != "evaluation" or
            not development.source_receipt or
            development.source_receipt != evaluation.source_receipt or
            not development.historical_exclusion_receipt or
            development.historical_exclusion_receipt != evaluation.historical_exclusion_receipt):
        raise ValueError("unmatched cohort receipts")
    dev, ev = development.participant_ids, evaluation.participant_ids
    if (not dev or len(set(dev)) != len(dev) or
            set(dev) & (set(ev) | historical_ids)):
        raise ValueError("development cohort overlap or duplicate")
    allowed = {"diabetes_only", "obesity_only", "cvd_only", "multimorbid"}
    if any(pid not in strata or strata[pid] not in allowed for pid in dev):
        raise ValueError("development source or stratum invalid")
    return audit_cohort(ev, historical_ids, strata, manifests_verified=True)


@dataclass(frozen=True)
class PhaseGate:
    source_and_exclusions_verified: bool = False
    disjoint_manifests_frozen: bool = False
    scenario_and_prompt_frozen: bool = False
    math_and_service_parity_passed: bool = False
    phase_authorized: str | None = None

    def require(self, phase: str) -> None:
        if phase not in {"development", "evaluation"}:
            raise ValueError("unknown phase")
        if not (self.source_and_exclusions_verified and self.disjoint_manifests_frozen and
                self.math_and_service_parity_passed and self.phase_authorized == phase):
            raise PermissionError("E6 phase execution gate closed")
        if phase == "evaluation" and not self.scenario_and_prompt_frozen:
            raise PermissionError("evaluation prompt/scenario freeze missing")
