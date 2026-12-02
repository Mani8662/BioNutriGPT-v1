"""Pure matched-context checks and reproducible arm order; no solver imports."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from random import Random
from typing import Mapping, Sequence


ARMS = ("full_A", "full_C", "reduced_C", "adaptive_C")


@dataclass(frozen=True)
class MatchedContext:
    participant_id: int
    dietary_mode: str
    catalog_hash: str
    stage2_hash: str
    eligible_hash: str
    constraint_hash: str
    draws_hash: str
    solver_options_hash: str


def assert_matched(contexts: Mapping[str, MatchedContext]) -> None:
    if set(contexts) != set(ARMS):
        raise ValueError("missing_or_extra_arm")
    if len(set(contexts.values())) != 1:
        raise ValueError("unmatched_arm_context")


def arm_order(context: MatchedContext, frozen_seed: int) -> tuple[str, ...]:
    """Order depends on identifiers and frozen seed, never on arm outcomes."""
    key = f"{frozen_seed}|{context.participant_id}|{context.dietary_mode}".encode()
    rng = Random(int.from_bytes(sha256(key).digest()[:8], "big"))
    order = list(ARMS)
    rng.shuffle(order)
    return tuple(order)
