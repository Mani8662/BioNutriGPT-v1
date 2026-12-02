"""Independent scalar E6 objective and feasibility checks; no solver import."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Mapping, Sequence

FROZEN_LAMBDA = 100.0
FROZEN_ETA = 0.25
FROZEN_WEIGHTS = (0.50, 0.35, 0.15)
ENERGY_RADII = (0.025, 0.045)
OTHER_RADII = (0.025, 0.050, 0.080)
CHANGE_PENALTY = 0.35


@dataclass(frozen=True)
class Food:
    food_id: str
    category: str
    dietary_type: str
    nutrients: Mapping[str, float]
    selection_cost: float
    known_allergens: frozenset[str] = frozenset()
    unknown_allergens: bool = True


@dataclass(frozen=True)
class CanonicalRow:
    name: str
    a: Mapping[str, float]
    d2: Mapping[str, float]
    rhs: float
    scale: float
    energy: bool = False


@dataclass(frozen=True)
class Envelope:
    target_kcal: float
    active_bounds: Mapping[str, tuple[float, float]]
    required_active_codes: tuple[str, ...]
    baseline_sodium: float
    baseline_potassium: float
    category_dishes: Mapping[str, tuple[int, int]]
    category_servings: Mapping[str, tuple[int, int]]
    dietary_mode: str
    max_dishes: int = 8


@dataclass(frozen=True)
class Check:
    accepted: bool
    errors: tuple[str, ...]
    allergen_uncertain: bool
    totals: Mapping[str, float]


def verify_plan(q: Mapping[str, int], foods: Mapping[str, Food], env: Envelope, *,
                excluded: frozenset[str] = frozenset(),
                locks: Mapping[str, int] | None = None,
                reported_allergies: frozenset[str] = frozenset()) -> Check:
    errors: list[str] = []
    if set(env.active_bounds) != set(env.required_active_codes):
        errors.append("active_rule_inventory_mismatch")
    if len(set(env.required_active_codes)) != len(env.required_active_codes):
        errors.append("duplicate_active_rule")
    if any(fid not in foods or type(count) is not int or not 1 <= count <= 3 for fid, count in q.items()):
        errors.append("invalid_serving_or_food")
        return Check(False, tuple(errors), True, {})
    if set(q) & excluded:
        errors.append("excluded_food")
    if any(q.get(fid, 0) != count for fid, count in (locks or {}).items()):
        errors.append("exact_lock")
    if not 4 <= len(q) <= min(8, env.max_dishes):
        errors.append("dish_count")
    if env.dietary_mode == "pure_vegetarian" and any(
            foods[fid].dietary_type == "non_vegetarian" for fid in q):
        errors.append("dietary_mode")
    if any(foods[fid].known_allergens & reported_allergies for fid in q):
        errors.append("known_allergen")
    uncertain = bool(reported_allergies) and any(foods[fid].unknown_allergens for fid in q)
    totals: dict[str, float] = {}
    needed = set(env.required_active_codes) | {
        "DR1TKCAL", "DR1TPROT", "DR1TCARB", "DR1TTFAT", "DR1TFIBE",
        "DR1TSODI", "DR1TPOTA"}
    for code in needed:
        if any(code not in foods[fid].nutrients or
               not isfinite(foods[fid].nutrients[code]) for fid in q):
            errors.append("missing_nutrient:" + code)
        else:
            totals[code] = sum(foods[fid].nutrients[code] * count for fid, count in q.items())
    for code, (low, high) in env.active_bounds.items():
        if code in totals and not low - 1e-7 <= totals[code] <= high + 1e-7:
            errors.append("active_bound:" + code)
    if "DR1TKCAL" in totals:
        kcal = totals["DR1TKCAL"]
        if not .95 * env.target_kcal - 1e-7 <= kcal <= 1.05 * env.target_kcal + 1e-7:
            errors.append("energy_5pct")
        for code, factor, low, high in (
                ("DR1TPROT", 4., .10, .35), ("DR1TCARB", 4., .45, .65),
                ("DR1TTFAT", 9., .20, .35)):
            if code in totals and not low * kcal - 1e-7 <= factor * totals[code] <= high * kcal + 1e-7:
                errors.append("amdr:" + code)
        if "DR1TFIBE" in totals and totals["DR1TFIBE"] + 1e-7 < .014 * kcal:
            errors.append("fiber_density")
    if "DR1TSODI" in totals and "DR1TPOTA" in totals:
        ratio = env.baseline_sodium / (env.baseline_potassium + 1.)
        if totals["DR1TSODI"] - ratio * totals["DR1TPOTA"] > ratio + 1e-7:
            errors.append("sodium_potassium")
    for cat, (low, high) in env.category_dishes.items():
        count = sum(foods[fid].category == cat for fid in q)
        if not low <= count <= high:
            errors.append("category_dishes:" + cat)
    for cat, (low, high) in env.category_servings.items():
        count = sum(number for fid, number in q.items() if foods[fid].category == cat)
        if not low <= count <= high:
            errors.append("category_servings:" + cat)
    return Check(not errors, tuple(errors), uncertain, totals)


def reconstruct_objective(q: Mapping[str, int], previous: Mapping[str, int],
                          foods: Mapping[str, Food], target_kcal: float,
                          preferred: frozenset[str], rows: Sequence[CanonicalRow],
                          optimizer: str) -> dict[str, float]:
    if optimizer not in {"nominal", "robust_C"} or target_kcal <= 0:
        raise ValueError("invalid optimizer or target")
    if not set(q) <= set(foods) or any(type(v) is not int or not 0 <= v <= 3 for v in q.values()):
        raise ValueError("invalid basket")
    selected = sum(max(0., .10 * foods[fid].selection_cost -
                       (.08 if fid in preferred else 0.)) for fid, n in q.items() if n > 0)
    kcal = sum(foods[fid].nutrients["DR1TKCAL"] * n for fid, n in q.items())
    calorie = 150. / max(target_kcal, 1.) * abs(kcal - target_kcal)
    change = CHANGE_PENALTY * sum(abs(q.get(fid, 0) - previous.get(fid, 0))
                                   for fid in set(q) | set(previous))
    robust = 0.
    if optimizer == "robust_C":
        tier_max = [0., 0., 0.]
        sig_sums = [0., 0., 0.]
        if not rows:
            raise ValueError("canonical rows required for robust objective")
        for row in rows:
            if row.scale <= 0 or set(row.a) != set(foods) or set(row.d2) != set(foods):
                raise ValueError("incomplete canonical row")
            nominal = sum(row.a[fid] * n for fid, n in q.items())
            sensitivity = sum(row.d2[fid] * n for fid, n in q.items())
            for tier, rho in enumerate(ENERGY_RADII if row.energy else OTHER_RADII):
                sigma = max(0., (nominal + rho * sensitivity - row.rhs) / row.scale)
                tier_max[tier] = max(tier_max[tier], sigma)
                sig_sums[tier] += sigma
        robust = FROZEN_LAMBDA * sum(
            FROZEN_WEIGHTS[j] * (tier_max[j] + FROZEN_ETA * sig_sums[j])
            for j in range(3))
    return {"selection": selected, "calorie": calorie, "change": change,
            "robust": robust, "total": selected + calorie + change + robust}


def u2_radius(q: Mapping[str, int], rows: Sequence[CanonicalRow]) -> float:
    radii: list[float] = []
    for row in rows:
        a = sum(row.a[fid] * n for fid, n in q.items())
        d = sum(row.d2[fid] * n for fid, n in q.items())
        if a > row.rhs + 1e-7:
            return 0.
        if d > 0:
            radii.append((row.rhs - a) / d)
    return min(radii) if radii else float("inf")
