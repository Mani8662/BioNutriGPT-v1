"""Pure E5 candidate selection and structural classification; no solver imports."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Mapping, Sequence


@dataclass(frozen=True)
class Food:
    food_id: str
    category: str
    dietary_type: str
    source: str
    nutrients: Mapping[str, float | None]
    selection_cost: float = 1.0

    def __post_init__(self) -> None:
        if not self.food_id or not isfinite(self.selection_cost) or self.selection_cost < 0:
            raise ValueError("food ID and finite nonnegative selection cost required")


@dataclass(frozen=True)
class CanonicalRow:
    name: str
    a: Mapping[str, float]
    d2: Mapping[str, float]
    rhs: float
    scale: float
    is_energy: bool = False

    def __post_init__(self) -> None:
        if not isfinite(self.scale) or self.scale <= 0 or not isfinite(self.rhs):
            raise ValueError(f"Invalid scale: {self.name}")


@dataclass(frozen=True)
class SelectionRequest:
    dietary_mode: str
    active_nutrients: frozenset[str]
    excluded_ids: frozenset[str] = frozenset()
    locked_ids: frozenset[str] = frozenset()
    locked_quantities: Mapping[str, int] | None = None
    preferred_ids: frozenset[str] = frozenset()
    core_ids: frozenset[str] = frozenset()
    category_minimum: Mapping[str, int] | None = None


class StructuralFailure(ValueError):
    """Eligibility/category/mandatory-set conflict, never MILP infeasibility."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        super().__init__(f"{code}: {detail}")


@dataclass(frozen=True)
class CandidateRanking:
    ordered_ids: tuple[str, ...]
    mandatory_prefix_len: int
    row_top_ids: Mapping[str, frozenset[str]]

    def covered_rows(self, pool: Sequence[str]) -> frozenset[str]:
        chosen = set(pool)
        return frozenset(name for name, top in self.row_top_ids.items() if top & chosen)

    def uncovered_rows(self, pool: Sequence[str]) -> frozenset[str]:
        return frozenset(self.row_top_ids) - self.covered_rows(pool)


def eligible_foods(foods: Sequence[Food], request: SelectionRequest) -> tuple[Food, ...]:
    ids = [f.food_id for f in foods]
    if len(ids) != len(set(ids)):
        raise StructuralFailure("duplicate_food_id")
    locks = request.locked_quantities or {}
    if any(type(q) is not int or not 0 <= q <= 3 for q in locks.values()):
        raise StructuralFailure("invalid_locked_quantity")
    if request.locked_ids & {fid for fid,q in locks.items() if q == 0}:
        raise StructuralFailure("conflicting_lock")
    zero_locked = {fid for fid,q in locks.items() if q == 0}
    result = tuple(sorted((f for f in foods
        if f.food_id not in request.excluded_ids
        and f.food_id not in zero_locked
        and not (request.dietary_mode == "pure_vegetarian" and f.dietary_type == "non_vegetarian")
        and all(f.nutrients.get(n) is not None and isfinite(float(f.nutrients[n]))
                and float(f.nutrients[n]) >= 0 for n in request.active_nutrients)),
        key=lambda f: f.food_id))
    eligible_ids = {f.food_id for f in result}
    mandatory = request.locked_ids | {fid for fid,q in locks.items() if q > 0}
    if not mandatory <= eligible_ids:
        raise StructuralFailure("locked_food_unavailable", ",".join(sorted(mandatory-eligible_ids)))
    for category, minimum in (request.category_minimum or {}).items():
        if sum(f.category == category for f in result) < minimum:
            raise StructuralFailure("required_category_absent", category)
    if not result:
        raise StructuralFailure("empty_eligible_catalog")
    return result


def rank_candidates(foods: Sequence[Food], rows: Sequence[CanonicalRow],
                    request: SelectionRequest, top_k: int = 2) -> CandidateRanking:
    """Stable category-aware coverage heuristic, not safe variable elimination."""
    if top_k <= 0 or not rows:
        raise ValueError("top_k and canonical rows are required")
    elig = eligible_foods(foods, request)
    ids = {f.food_id for f in elig}
    full_ids = {f.food_id for f in foods}
    for row in rows:
        if set(row.a) != full_ids or set(row.d2) != full_ids:
            raise StructuralFailure("row_catalog_mismatch", row.name)
    targets: dict[str, set[str]] = {fid: set() for fid in ids}
    nutrition_score: dict[str, float] = {fid: 0.0 for fid in ids}
    row_top_ids: dict[str, frozenset[str]] = {}
    for row in rows:
        if row.name in row_top_ids:
            raise StructuralFailure("duplicate_canonical_row", row.name)
        if any(not isfinite(row.a[fid]) or not isfinite(row.d2[fid]) or row.d2[fid] < 0 for fid in ids):
            raise StructuralFailure("invalid_canonical_coefficient", row.name)
        rho = .045 if row.is_energy else .05
        ordered = sorted(ids, key=lambda fid: ((row.a[fid]+rho*row.d2[fid])/row.scale, fid))
        denominator = max(len(ordered)-1, 1)
        for position, fid in enumerate(ordered):
            nutrition_score[fid] += (len(ordered)-1-position)/denominator
        row_top_ids[row.name] = frozenset(ordered[:top_k])
        for fid in ordered[:top_k]:
            targets[fid].add(row.name)
    by_id = {f.food_id:f for f in elig}
    mandatory = (request.core_ids | request.locked_ids |
                 {fid for fid,q in (request.locked_quantities or {}).items() if q > 0}) & ids
    selected = list(sorted(mandatory))
    # Fill required category slots before global row-coverage greediness.
    for category, minimum in sorted((request.category_minimum or {}).items()):
        while sum(by_id[fid].category == category for fid in selected) < minimum:
            options = [f for f in elig if f.category == category and f.food_id not in selected]
            if not options:
                raise StructuralFailure("required_category_absent", category)
            selected.append(min(options, key=lambda f: (-len(targets[f.food_id]),
                -nutrition_score[f.food_id], f.food_id)).food_id)
    mandatory_prefix_len = len(selected)
    covered = set().union(*(targets[fid] for fid in selected)) if selected else set()
    sources = {by_id[fid].source for fid in selected}
    while len(selected) < len(elig):
        remaining = [f for f in elig if f.food_id not in selected]
        nxt = min(remaining, key=lambda f: (-len(targets[f.food_id]-covered),
                   -(f.source not in sources), -nutrition_score[f.food_id],
                   -(f.food_id in request.preferred_ids), f.food_id))
        selected.append(nxt.food_id)
        covered.update(targets[nxt.food_id]);sources.add(nxt.source)
    return CandidateRanking(tuple(selected),mandatory_prefix_len,row_top_ids)


def nested_pools(ranking: CandidateRanking, sizes: Sequence[int]) -> tuple[tuple[str, ...], ...]:
    ids = ranking.ordered_ids
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError("ranking must contain unique eligible IDs")
    if any(n <= 0 for n in sizes) or list(sizes) != sorted(set(sizes)):
        raise ValueError("pool sizes must increase strictly")
    if sizes and sizes[0] < ranking.mandatory_prefix_len:
        raise StructuralFailure("candidate_cap_below_mandatory")
    pools = [tuple(ids[:min(n,len(ids))]) for n in sizes]
    if not pools or pools[-1] != ids:
        pools.append(ids)
    # Remove duplicate final pool on small catalogs; preserve order.
    return tuple(dict.fromkeys(pools))
