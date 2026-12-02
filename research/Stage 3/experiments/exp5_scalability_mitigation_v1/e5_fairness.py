"""Pure matched-context checks and reproducible arm order; no solver imports."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from json import dumps
from random import Random
from typing import Mapping, Sequence


ARMS = ("full_A", "full_C", "reduced_C", "adaptive_C")


def stable_hash(value: object) -> str:
    """Canonical JSON digest; ordered ID and row lists retain their order."""
    return sha256(dumps(value,sort_keys=True,separators=(",",":"),
                        allow_nan=False).encode()).hexdigest()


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


def make_context(participant_id: int, dietary_mode: str, *, catalog_digest: str,
                 stage2: object, ordered_eligible_ids: Sequence[str],
                 ordered_canonical_rows: Sequence[object], draws_digest: str,
                 solver_options: object) -> MatchedContext:
    return MatchedContext(participant_id,dietary_mode,catalog_digest,
        stable_hash(stage2),stable_hash(list(ordered_eligible_ids)),
        stable_hash(list(ordered_canonical_rows)),draws_digest,
        stable_hash(solver_options))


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
