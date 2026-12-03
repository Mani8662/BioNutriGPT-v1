"""Pure E5 candidate selection and structural classification; no solver imports."""
from __future__ import annotations

from dataclasses import dataclass
from heapq import heapify, heappop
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
        if row.a.keys() != full_ids or row.d2.keys() != full_ids:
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
    by_id = {f.food_id: f for f in elig}
    mandatory = (request.core_ids | request.locked_ids |
                 {fid for fid, q in (request.locked_quantities or {}).items() if q > 0}) & ids
    selected = list(sorted(mandatory))
    selected_set = set(selected)

    # Fill required category slots before global row-coverage greediness.
    cat_reqs = sorted((request.category_minimum or {}).items())
    if cat_reqs:
        cat_counts: dict[str, int] = {}
        for fid in selected:
            c = by_id[fid].category
            cat_counts[c] = cat_counts.get(c, 0) + 1
        cat_buckets: dict[str, list[str]] = {c: [] for c, _ in cat_reqs}
        for f in elig:
            if f.food_id not in selected_set and f.category in cat_buckets:
                cat_buckets[f.category].append(f.food_id)
        for category, minimum in cat_reqs:
            need = minimum - cat_counts.get(category, 0)
            if need <= 0:
                continue
            opts = sorted(
                cat_buckets[category],
                key=lambda fid: (-len(targets[fid]), -nutrition_score[fid], fid),
            )
            if len(opts) < need:
                raise StructuralFailure("required_category_absent", category)
            chosen_cat = opts[:need]
            selected.extend(chosen_cat)
            selected_set.update(chosen_cat)

    mandatory_prefix_len = len(selected)
    covered = set().union(*(targets[fid] for fid in selected)) if selected else set()
    sources = {by_id[fid].source for fid in selected}

    # Greedy coverage loop: O(N log N + R * N) exact equivalence, even when S == N distinct sources.
    remaining_set = ids - selected_set
    preferred = request.preferred_ids
    static_order = sorted(
        remaining_set,
        key=lambda fid: (-nutrition_score[fid], -(fid in preferred), fid),
    )
    food_uncovered: dict[str, set[str]] = {}
    for fid in remaining_set:
        unc = targets[fid] - covered
        if unc:
            food_uncovered[fid] = set(unc)

    # First item per unseen source in static_order wins all (gain=0, source not in sources) ties for that source.
    seen_init_sources = set(sources)
    unseen_heap: list[tuple[float, int, str, str]] = []
    for fid in static_order:
        src = by_id[fid].source
        if src not in seen_init_sources:
            seen_init_sources.add(src)
            unseen_heap.append((-nutrition_score[fid], -(fid in preferred), fid, src))
    heapify(unseen_heap)

    while remaining_set:
        if food_uncovered:
            nxt = min(
                food_uncovered,
                key=lambda fid: (
                    -len(food_uncovered[fid]),
                    -(by_id[fid].source not in sources),
                    -nutrition_score[fid],
                    -(fid in preferred),
                    fid,
                ),
            )
        else:
            while unseen_heap and (unseen_heap[0][2] not in remaining_set or unseen_heap[0][3] in sources):
                heappop(unseen_heap)
            if not unseen_heap:
                selected.extend(fid for fid in static_order if fid in remaining_set)
                break
            _, _, nxt, _ = heappop(unseen_heap)

        selected.append(nxt)
        remaining_set.remove(nxt)
        unc_nxt = food_uncovered.pop(nxt, None)
        if unc_nxt:
            covered.update(unc_nxt)
            for row_name in unc_nxt:
                for other_fid in row_top_ids[row_name]:
                    u = food_uncovered.get(other_fid)
                    if u is not None:
                        u.discard(row_name)
                        if not u:
                            del food_uncovered[other_fid]
        sources.add(by_id[nxt].source)

    return CandidateRanking(tuple(selected), mandatory_prefix_len, row_top_ids)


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
