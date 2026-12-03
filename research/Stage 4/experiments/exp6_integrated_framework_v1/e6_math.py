"""Independent scalar E6 objective and feasibility checks; no solver import."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from typing import Mapping, Sequence
from e6_contracts import Restrictions, digest


def _finite(value: object) -> bool:
    return type(value) in (int, float) and isfinite(value)

FROZEN_LAMBDA = 100.0
FROZEN_ETA = 0.25
FROZEN_WEIGHTS = (0.50, 0.35, 0.15)
ENERGY_RADII = (0.025, 0.045)
OTHER_RADII = (0.025, 0.050, 0.080)
CHANGE_PENALTY = 0.35
VALID_CATEGORIES = frozenset({
    "dal_pulse", "cereal_grain", "vegetable_sabzi", "dairy",
    "fruit", "oil_fat", "non_veg_protein"})


@dataclass(frozen=True)
class Food:
    food_id: str
    category: str
    dietary_type: str
    nutrients: Mapping[str, float]
    selection_cost: float
    known_allergens: frozenset[str] = frozenset()
    unknown_allergens: bool = True
    ingredient_codes: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CanonicalRow:
    name: str
    a: Mapping[str, float]
    d2: Mapping[str, float]
    rhs: float
    scale: float
    energy: bool = False
    d1: Mapping[str, float] | None = None


@dataclass(frozen=True)
class RuleSpec:
    name: str
    coefficients: Mapping[str, float]
    rhs: float
    scale: float
    energy: bool = False


def rule_specs_from_dossier(stage2: Mapping[str, object],
                            expected_active_codes: tuple[str, ...],
                            *, require_30: bool = True) -> tuple[RuleSpec, ...]:
    """Derive all canonical continuous rules from original Stage 2 values."""
    if (len(set(expected_active_codes)) != len(expected_active_codes) or
            (require_30 and len(expected_active_codes) != 30)):
        raise ValueError("invalid frozen active nutrient inventory")
    raw = stage2.get("nutrient_constraint_envelope")
    if not isinstance(raw, list):
        raise ValueError("missing Stage 2 envelope")
    by_code = {}
    for item in raw:
        if not isinstance(item, Mapping) or item.get("nutrient") in by_code:
            raise ValueError("duplicate or malformed Stage 2 nutrient")
        by_code[item["nutrient"]] = item
    active = {code for code, item in by_code.items() if
              item.get("rule_provenance", {}).get("planning_role") not in
              {"report_only", "exposure_reporting"}}
    if active != set(expected_active_codes):
        raise ValueError("Stage 2 active nutrient inventory mismatch")
    energy = stage2.get("energy_prescription")
    if not isinstance(energy, Mapping) or not _finite(energy.get("target_calories")):
        raise ValueError("invalid Stage 2 energy prescription")
    target_kcal = energy["target_calories"]
    if target_kcal <= 0:
        raise ValueError("nonpositive energy target")
    specs = []
    for code in sorted(active - {"DR1TKCAL"}):
        item = by_code[code]
        lo, hi, target = (item.get("min_bound"), item.get("max_bound"), item.get("target"))
        if not all(_finite(x) for x in (lo, hi, target)) or lo < 0 or hi < lo:
            raise ValueError("invalid active nutrient bounds")
        if isfinite(hi):
            specs.append(RuleSpec(f"nutrient_{code}:upper", {code: 1.},
                                  hi, max(hi, target, 1e-6)))
        if lo > 0:
            specs.append(RuleSpec(f"nutrient_{code}:lower", {code: -1.},
                                  -lo, max(lo, target, 1e-6)))
    specs.extend((RuleSpec("energy:upper", {"DR1TKCAL": 1.}, 1.05*target_kcal,
                           target_kcal, True),
                  RuleSpec("energy:lower", {"DR1TKCAL": -1.}, -.95*target_kcal,
                           target_kcal, True)))
    for code, label, lo, hi, factor in (
            ("DR1TPROT", "protein_pct", .10, .35, 4.),
            ("DR1TCARB", "carb_pct", .45, .65, 4.),
            ("DR1TTFAT", "fat_pct", .20, .35, 9.)):
        specs.append(RuleSpec(f"{label}:lower",
                              {"DR1TKCAL": lo, code: -factor}, 0., target_kcal))
        specs.append(RuleSpec(f"{label}:upper",
                              {code: factor, "DR1TKCAL": -hi}, 0., target_kcal))
    for code in ("DR1TSODI", "DR1TPOTA"):
        if code not in by_code or not _finite(by_code[code].get("baseline")):
            raise ValueError("missing Na/K baseline")
    sodium = by_code["DR1TSODI"]["baseline"]
    potassium = by_code["DR1TPOTA"]["baseline"]
    if sodium < 0 or potassium < 0:
        raise ValueError("negative Na/K baseline")
    ratio = sodium / (potassium + 1.)
    specs.append(RuleSpec("sodium_potassium:upper",
                          {"DR1TSODI": 1., "DR1TPOTA": -ratio}, ratio,
                          max(sodium, ratio*potassium, 1e-6)))
    specs.append(RuleSpec("fiber_density:lower",
                          {"DR1TKCAL": .014, "DR1TFIBE": -1.},
                          0., .014*target_kcal))
    if any(not _finite(s.scale) or s.scale <= 0 for s in specs):
        raise ValueError("invalid canonical scale")
    return tuple(specs)


def reconstruct_canonical_rows(foods: Mapping[str, Food], specs: Sequence[RuleSpec],
                               expected_names: tuple[str, ...]) -> tuple[CanonicalRow, ...]:
    """From original dossier rule coefficients and raw full-catalog nutrient cells."""
    if (len(expected_names) != len(set(expected_names)) or
            len(specs) != len(expected_names) or
            {s.name for s in specs} != set(expected_names)):
        raise ValueError("missing or duplicate canonical rule")
    rows = []
    for spec in specs:
        if (not spec.coefficients or not _finite(spec.rhs) or
                not _finite(spec.scale) or spec.scale <= 0 or
                any(not _finite(v) for v in spec.coefficients.values())):
            raise ValueError("invalid canonical rule coefficients or scale")
        a, d1, d2 = {}, {}, {}
        for fid, food in foods.items():
            if (food.category not in VALID_CATEGORIES or food.dietary_type not in {
                    "pure_vegetarian", "non_vegetarian"}):
                raise ValueError("invalid dietary/category metadata")
            cells = []
            for code, coefficient in spec.coefficients.items():
                value = food.nutrients.get(code)
                if not _finite(value) or value < 0:
                    raise ValueError("missing, nonfinite or negative nutrient cell")
                cells.append((coefficient, value))
            a[fid] = sum(c * f for c, f in cells)
            d1[fid] = abs(a[fid])
            d2[fid] = sum(abs(c) * f for c, f in cells)
        rows.append(CanonicalRow(spec.name, a, d2, spec.rhs, spec.scale,
                                 spec.energy, d1))
    return tuple(rows)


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
    required_category_dishes: tuple[str, ...] = ()
    required_category_servings: tuple[str, ...] = ()


@dataclass(frozen=True)
class Check:
    accepted: bool
    errors: tuple[str, ...]
    allergen_uncertain: bool
    totals: Mapping[str, float]


def verify_plan(q: Mapping[str, int], foods: Mapping[str, Food], env: Envelope, *,
                excluded: frozenset[str] = frozenset(),
                excluded_ingredients: frozenset[str] = frozenset(),
                locks: Mapping[str, int] | None = None,
                reported_allergies: frozenset[str] = frozenset(),
                meal_requirements: Mapping[str, str] | None = None,
                schedule: Mapping[str, Sequence[str]] | None = None) -> Check:
    errors: list[str] = []
    if set(env.active_bounds) != set(env.required_active_codes):
        errors.append("active_rule_inventory_mismatch")
    if len(set(env.required_active_codes)) != len(env.required_active_codes):
        errors.append("duplicate_active_rule")
    if (set(env.category_dishes) != set(env.required_category_dishes) or
            set(env.category_servings) != set(env.required_category_servings) or
            len(set(env.required_category_dishes)) != len(env.required_category_dishes) or
            len(set(env.required_category_servings)) != len(env.required_category_servings)):
        errors.append("category_rule_inventory_mismatch")
    if any(fid not in foods or type(count) is not int or not 1 <= count <= 3 for fid, count in q.items()):
        errors.append("invalid_serving_or_food")
        return Check(False, tuple(errors), True, {})
    if any(foods[fid].category not in VALID_CATEGORIES or
           foods[fid].dietary_type not in {"pure_vegetarian", "non_vegetarian"}
           for fid in q):
        errors.append("invalid_food_metadata")
    if set(q) & excluded:
        errors.append("excluded_food")
    if any(foods[fid].ingredient_codes & excluded_ingredients for fid in q):
        errors.append("excluded_ingredient")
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
               not _finite(foods[fid].nutrients[code]) or
               foods[fid].nutrients[code] < 0 for fid in q):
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
    for fid, slot in (meal_requirements or {}).items():
        if fid not in q or schedule is None or fid not in schedule.get(slot, ()):
            errors.append("meal_placement:" + slot)
    return Check(not errors, tuple(errors), uncertain, totals)


def verify_revision(q: Mapping[str, int], previous: Mapping[str, int],
                    foods: Mapping[str, Food], env: Envelope, restrictions: Restrictions,
                    allergies: frozenset[str], schedule: Mapping[str, Sequence[str]] | None,
                    rows: Sequence[CanonicalRow], optimizer: str) -> tuple[Check, dict[str, float]]:
    if any(type(v) is not int or not 0 <= v <= 3 for v in previous.values()):
        raise ValueError("invalid previous quantities")
    env = replace(env, dietary_mode=restrictions.dietary_mode,
                  max_dishes=min(env.max_dishes, restrictions.max_dishes or 8))
    checked = verify_plan(q, foods, env, excluded=restrictions.excluded,
                          excluded_ingredients=restrictions.excluded_ingredients,
                          locks=dict(restrictions.locked), reported_allergies=allergies,
                          meal_requirements=dict(restrictions.meal_requirements),
                          schedule=schedule)
    objective = reconstruct_objective(q, previous, foods, env.target_kcal,
                                      restrictions.preferred, rows, optimizer)
    return checked, objective


def replay_u2_draws(q: Mapping[str, int], foods: Mapping[str, Food], env: Envelope,
                    draws: Sequence[Mapping[tuple[str, str], float]], *,
                    expected_digest: str) -> tuple[float, str]:
    """Exact cellwise shared-draw replay; factor 1+delta, |delta|<=0.10."""
    codes = set(env.required_active_codes) | {
        "DR1TKCAL", "DR1TPROT", "DR1TCARB", "DR1TTFAT",
        "DR1TFIBE", "DR1TSODI", "DR1TPOTA"}
    expected_cells = {(fid, code) for fid in foods for code in codes}
    canonical = []
    for draw in draws:
        if set(draw) != expected_cells or any(
                not isfinite(delta) or abs(delta) > .1000000001 for delta in draw.values()):
            raise ValueError("incomplete or invalid U2 draw")
        canonical.append(sorted((fid, code, draw[(fid, code)]) for fid, code in expected_cells))
    actual_digest = digest(canonical)
    if actual_digest != expected_digest:
        raise ValueError("U2 draw digest mismatch")
    if not draws:
        raise ValueError("empty U2 draws")
    passed = 0
    for draw in draws:
        perturbed = {fid: replace(food, nutrients={
            **food.nutrients, **{code: food.nutrients[code] * (1 + draw[(fid, code)])
                                  for code in codes}})
                     for fid, food in foods.items()}
        passed += int(verify_plan(q, perturbed, env).accepted)
    return passed / len(draws), actual_digest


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
            if (not _finite(row.scale) or row.scale <= 0 or
                    set(row.a) != set(foods) or set(row.d2) != set(foods) or
                    any(not _finite(v) for v in row.a.values()) or
                    any(not _finite(v) or v < 0 for v in row.d2.values())):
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


def u1_radius(q: Mapping[str, int], rows: Sequence[CanonicalRow]) -> float:
    if any(row.d1 is None for row in rows):
        raise ValueError("missing U1 sensitivity")
    transformed = tuple(replace(row, d2=row.d1) for row in rows)
    return u2_radius(q, transformed)
