"""Independent Zero-Solver-Import Constraint Checker, Policy Filter, Analytical Margin
& Vectorized+Scalar Monte Carlo Replay Module for Experiment 3.

Imports ZERO modules from stage3_milp_solver.py, stage3_budget_solver.py,
stage3_target_aware_solver.py, or exp3_solvers.py.
"""
from __future__ import annotations

import collections
import math
from typing import Any, Mapping, Sequence

import numpy as np

ALL_NUTRIENT_CODES = [
    "DR1TKCAL", "DR1TPROT", "DR1TCARB", "DR1TSUGR", "DR1TFIBE",
    "DR1TTFAT", "DR1TSFAT", "DR1TMFAT", "DR1TPFAT", "DR1TCHOL",
    "DR1TATOC", "DR1TRET", "DR1TVARA", "DR1TACAR", "DR1TBCAR",
    "DR1TLYCO", "DR1TLZ", "DR1TVB1", "DR1TVB2", "DR1TNIAC",
    "DR1TVB6", "DR1TFOLA", "DR1TFA", "DR1TFF", "DR1TFDFE",
    "DR1TVB12", "DR1TVC", "DR1TVK", "DR1TCALC", "DR1TPHOS",
    "DR1TMAGN", "DR1TIRON", "DR1TZINC", "DR1TCOPP", "DR1TSODI",
    "DR1TPOTA", "DR1TSELE", "DR1TCAFF", "DR1TALCO",
]
NUT_IDX = {c: i for i, c in enumerate(ALL_NUTRIENT_CODES)}

ACTIVE_30_SET = {
    "DR1TATOC", "DR1TCALC", "DR1TCARB", "DR1TCHOL", "DR1TCOPP",
    "DR1TFA", "DR1TFDFE", "DR1TFIBE", "DR1TIRON", "DR1TKCAL",
    "DR1TMAGN", "DR1TMFAT", "DR1TNIAC", "DR1TPFAT", "DR1TPHOS",
    "DR1TPOTA", "DR1TPROT", "DR1TRET", "DR1TSELE", "DR1TSFAT",
    "DR1TSODI", "DR1TTFAT", "DR1TVARA", "DR1TVB1", "DR1TVB12",
    "DR1TVB2", "DR1TVB6", "DR1TVC", "DR1TVK", "DR1TZINC",
}

HISTORICAL_L1_TARGET_SCALES: dict[str, float] = {
    "DR1TKCAL": 2000.0, "DR1TPROT": 50.0, "DR1TCARB": 275.0, "DR1TSUGR": 50.0, "DR1TFIBE": 28.0,
    "DR1TTFAT": 78.0, "DR1TSFAT": 20.0, "DR1TMFAT": 30.0, "DR1TPFAT": 20.0, "DR1TCHOL": 300.0,
    "DR1TATOC": 15.0, "DR1TRET": 900.0, "DR1TVARA": 900.0, "DR1TACAR": 1000.0, "DR1TBCAR": 3000.0,
    "DR1TLYCO": 5000.0, "DR1TLZ": 6000.0, "DR1TVB1": 1.2, "DR1TVB2": 1.3, "DR1TNIAC": 16.0,
    "DR1TVB6": 1.7, "DR1TFOLA": 400.0, "DR1TFA": 400.0, "DR1TFF": 400.0, "DR1TFDFE": 400.0,
    "DR1TVB12": 2.4, "DR1TVC": 90.0, "DR1TVK": 120.0, "DR1TCALC": 1300.0, "DR1TPHOS": 1250.0,
    "DR1TMAGN": 420.0, "DR1TIRON": 18.0, "DR1TZINC": 11.0, "DR1TCOPP": 0.9, "DR1TSODI": 2300.0,
    "DR1TPOTA": 4700.0, "DR1TSELE": 55.0, "DR1TCAFF": 200.0, "DR1TALCO": 14.0,
}

MIN_ACTIVE_DISHES = 4
MAX_ACTIVE_DISHES = 8
MAX_SERVINGS_PER_DISH = 3


def category_rules_for_mode(
    dietary_mode: str, allow_zero_dairy: bool = False
) -> tuple[dict[str, tuple[int, float]], dict[str, tuple[float, float]]]:
    dairy_lo = 0 if allow_zero_dairy else 1
    if dietary_mode == "pure_vegetarian":
        cats = {
            "dal_pulse": (1, 2),
            "cereal_grain": (1, 3),
            "vegetable_sabzi": (2, math.inf),
            "dairy": (dairy_lo, math.inf),
            "non_veg_protein": (0, 0),
        }
        serv = {
            "cereal_grain": (3.0, 5.0),
            "dal_pulse": (2.0, 3.0),
            "vegetable_sabzi": (2.0, 4.0),
            "dairy": (float(dairy_lo), 2.0),
            "non_veg_protein": (0.0, 0.0),
        }
    elif dietary_mode == "veg_nonveg_combo":
        cats = {
            "non_veg_protein": (1, 2),
            "dal_pulse": (1, 2),
            "cereal_grain": (1, 3),
            "vegetable_sabzi": (2, math.inf),
            "dairy": (dairy_lo, math.inf),
        }
        serv = {
            "non_veg_protein": (1.0, 3.0),
            "dal_pulse": (1.0, 3.0),
            "cereal_grain": (3.0, 5.0),
            "vegetable_sabzi": (2.0, 4.0),
            "dairy": (float(dairy_lo), 2.0),
        }
    elif dietary_mode == "pure_non_vegetarian":
        cats = {
            "non_veg_protein": (1, 3),
            "cereal_grain": (1, 3),
            "vegetable_sabzi": (2, math.inf),
            "dal_pulse": (0, 2),
            "dairy": (0, math.inf),
        }
        serv = {
            "non_veg_protein": (2.0, 4.0),
            "cereal_grain": (3.0, 5.0),
            "vegetable_sabzi": (2.0, 4.0),
            "dal_pulse": (0.0, 3.0),
            "dairy": (0.0, 2.0),
        }
    else:
        raise ValueError(f"Unknown dietary_mode: {dietary_mode!r}")
    return cats, serv


def active_nutrient_specs(stage2_input: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in stage2_input["nutrient_constraint_envelope"]:
        role = (row.get("rule_provenance") or {}).get("planning_role")
        if role not in ("report_only", "exposure_reporting"):
            out[str(row["nutrient"])] = dict(row)
    return out


def excluded_ids_for_policy(
    food_rows: Sequence[Mapping[str, Any]],
    dietary_mode: str,
    policy: str = "standard",
) -> set[str]:
    excl: set[str] = set()
    for row in food_rows:
        fid = str(row["food_id"])
        allergens = set(row.get("allergen_info", {}).get("known_allergens", []))
        if dietary_mode == "pure_vegetarian" and row.get("dietary_type") == "non_vegetarian":
            excl.add(fid)
        if policy in ("dairy_excl_strict", "dairy_excl_zero_dairy_ok"):
            if row.get("category") == "dairy" or "dairy" in allergens or "milk" in allergens:
                excl.add(fid)
        elif policy == "legume_excl_strict":
            if row.get("category") == "dal_pulse" or "soy" in allergens or "peanuts" in allergens:
                excl.add(fid)
        elif policy == "fish_excl_strict":
            if "fish" in allergens:
                excl.add(fid)
        elif policy != "standard":
            raise ValueError(f"Unknown policy: {policy!r}")
    return excl


def check_structural_category_feasibility(
    food_rows: Sequence[Mapping[str, Any]],
    stage2_input: Mapping[str, Any],
    dietary_mode: str,
    policy: str = "standard",
    allow_zero_dairy: bool = False,
) -> tuple[bool, list[str], set[str]]:
    """Distinguish mandatory mode category conflicts from nutrient deficits BEFORE MILP."""
    req = set(active_nutrient_specs(stage2_input).keys())
    excl = excluded_ids_for_policy(food_rows, dietary_mode, policy)
    cats, _ = category_rules_for_mode(dietary_mode, allow_zero_dairy=allow_zero_dairy)

    # First check un-filtered food availability vs active completeness
    avail_policy = [r for r in food_rows if str(r["food_id"]) not in excl]
    req_cats = {c for c, (lo, _) in cats.items() if lo > 0}
    avail_cats_all = {str(r["category"]) for r in avail_policy}
    missing_from_policy = sorted(req_cats - avail_cats_all)
    if missing_from_policy:
        return False, [f"category_rule_infeasible:{','.join(missing_from_policy)}"], excl

    elig = [r for r in avail_policy if not req.intersection(r.get("unknown_nutrients", []))]
    missing_after_nutr = sorted(req_cats - {str(r["category"]) for r in elig})
    if len(elig) < MIN_ACTIVE_DISHES or missing_after_nutr:
        return False, [f"insufficient_nutrient_data:{','.join(missing_after_nutr)}"], excl

    return True, [], excl


def validate_basket_scalar(
    basket: Sequence[Mapping[str, Any]],
    food_rows: Sequence[Mapping[str, Any]],
    stage2_input: Mapping[str, Any],
    dietary_mode: str,
    *,
    allow_zero_dairy: bool = False,
    policy: str = "standard",
    food_matrix_override: Mapping[str, Mapping[str, float | None]] | None = None,
    unknown_override: Mapping[str, set[str]] | None = None,
    check_structural: bool = True,
) -> tuple[bool, list[str], dict[str, float | None]]:
    """Independently check every structural, policy, category, nutrient, and ratio constraint."""
    by_id = {str(r["food_id"]): r for r in food_rows}
    policy_excl = excluded_ids_for_policy(food_rows, dietary_mode, policy)
    errors: list[str] = []

    if not basket:
        return False, ["empty_basket"], {}

    seen_ids: set[str] = set()
    cat_counts: collections.Counter[str] = collections.Counter()
    cat_servings: collections.Counter[str] = collections.Counter()

    for item in basket:
        fid = str(item.get("food_id", ""))
        qty = item.get("quantity")
        if fid not in by_id:
            errors.append(f"unknown_food:{fid}")
            continue
        if fid in policy_excl:
            errors.append(f"policy_excluded_food:{fid}")
        if fid in seen_ids:
            errors.append(f"duplicate_food:{fid}")
        seen_ids.add(fid)
        if isinstance(qty, bool) or not isinstance(qty, int) or qty < 1 or qty > MAX_SERVINGS_PER_DISH:
            errors.append(f"invalid_quantity:{fid}={qty}")
        cat = str(by_id[fid]["category"])
        cat_counts[cat] += 1
        cat_servings[cat] += int(qty or 0)

    if check_structural:
        if not (MIN_ACTIVE_DISHES <= len(seen_ids) <= MAX_ACTIVE_DISHES):
            errors.append(f"dish_count:{len(seen_ids)}")
        cats, servs = category_rules_for_mode(dietary_mode, allow_zero_dairy=allow_zero_dairy)
        for cat, (lo, hi) in cats.items():
            c = cat_counts.get(cat, 0)
            if c < lo or c > hi:
                errors.append(f"cat_count_{cat}:{c} not in [{lo},{hi}]")
        for cat, (lo, hi) in servs.items():
            s = cat_servings.get(cat, 0)
            if s < lo - 1e-6 or s > hi + 1e-6:
                errors.append(f"cat_serv_{cat}:{s} not in [{lo},{hi}]")

    # Nutrient totals (scalar summation)
    req_specs = active_nutrient_specs(stage2_input)
    totals: dict[str, float | None] = {c: 0.0 for c in ALL_NUTRIENT_CODES}
    for code in ALL_NUTRIENT_CODES:
        acc = 0.0
        has_missing = False
        for item in basket:
            fid = str(item.get("food_id", ""))
            qty = int(item.get("quantity", 0))
            row = by_id.get(fid)
            if row is None:
                has_missing = True
                break
            if unknown_override is not None:
                is_unk = code in unknown_override.get(fid, set())
            else:
                is_unk = code in row.get("unknown_nutrients", [])
            if is_unk:
                has_missing = True
                break
            if food_matrix_override is not None:
                v = food_matrix_override[fid].get(code)
            else:
                v = row["nutrients_per_serving"].get(code)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                has_missing = True
                break
            acc += float(v) * qty
        totals[code] = None if has_missing else acc

    # Energy bounds [0.95T, 1.05T]
    T = float(stage2_input["energy_prescription"]["target_calories"])
    kcal = totals.get("DR1TKCAL")
    e_tol = max(1e-4, 1e-6 * T)
    if kcal is None or kcal <= 0.0:
        errors.append("missing_total:DR1TKCAL")
    else:
        if kcal < 0.95 * T - e_tol:
            errors.append(f"kcal_low:{kcal:.4f}<{0.95*T:.4f}")
        if kcal > 1.05 * T + e_tol:
            errors.append(f"kcal_high:{kcal:.4f}>{1.05*T:.4f}")

    for code, spec in req_specs.items():
        if code == "DR1TKCAL":
            continue
        val = totals.get(code)
        if val is None:
            errors.append(f"missing_total:{code}")
            continue
        lb = float(spec["min_bound"])
        ub = float(spec["max_bound"])
        if math.isfinite(lb) and val < lb - 1e-4:
            errors.append(f"lb_{code}:{val:.4f}<{lb:.4f}")
        if math.isfinite(ub) and val > ub + 1e-4:
            errors.append(f"ub_{code}:{val:.4f}>{ub:.4f}")

    # Ratio rules: AMDR + Na/(K+1) + Fiber density
    if kcal is not None and kcal > 0.0:
        for code, fac, lo, hi in (
            ("DR1TPROT", 4.0, 10.0, 35.0),
            ("DR1TCARB", 4.0, 45.0, 65.0),
            ("DR1TTFAT", 9.0, 20.0, 35.0),
        ):
            v = totals.get(code)
            if v is None:
                errors.append(f"missing_amdr:{code}")
            else:
                pct = 100.0 * fac * v / kcal
                if pct < lo - 1e-4:
                    errors.append(f"amdr_low_{code}")
                if pct > hi + 1e-4:
                    errors.append(f"amdr_high_{code}")
        fib = totals.get("DR1TFIBE")
        if fib is None or (fib * 1000.0 / kcal) < 14.0 - 1e-4:
            errors.append("fiber_density")

    sod = totals.get("DR1TSODI")
    pot = totals.get("DR1TPOTA")
    b_sod = float(req_specs["DR1TSODI"]["baseline"])
    b_pot = float(req_specs["DR1TPOTA"]["baseline"])
    ratio = b_sod / (b_pot + 1.0)
    if sod is None or pot is None or (sod / (pot + 1.0)) > ratio + 1e-4:
        errors.append("na_k_ratio")

    return len(errors) == 0, errors, totals


def extract_canonical_rules(stage2_input: Mapping[str, Any], F_elig_mk: np.ndarray) -> list[dict[str, Any]]:
    """Build linear inequalities a_r^T q <= b_r, d_u2_r = sum(|a_{r,i}|), scale S_r > 0."""
    specs = active_nutrient_specs(stage2_input)
    T = float(stage2_input["energy_target_kcal"])
    rules: list[dict[str, Any]] = []

    kcal_vec = F_elig_mk[:, NUT_IDX["DR1TKCAL"]]

    def add_rule(desc: str, a_vec: np.ndarray, b_val: float, scale: float, is_energy: bool = False) -> None:
        d_u2 = np.abs(a_vec)
        s = max(float(scale), 1e-6)
        rules.append({
            "desc": desc,
            "a": a_vec.astype(np.float64),
            "d_u2": d_u2.astype(np.float64),
            "b": float(b_val),
            "scale": s,
            "is_energy": bool(is_energy),
        })

    # Energy window [0.95T, 1.05T]
    add_rule("energy_lb", -kcal_vec, -0.95 * T, 0.95 * T, is_energy=True)
    add_rule("energy_ub", kcal_vec, 1.05 * T, 1.05 * T, is_energy=True)

    # Nutrient active bounds (excluding KCAL handled above)
    for code, spec in specs.items():
        if code == "DR1TKCAL":
            continue
        col = F_elig_mk[:, NUT_IDX[code]]
        lb = spec.get("lower")
        ub = spec.get("upper")
        if lb is not None and float(lb) > 0.0:
            v = float(lb)
            add_rule(f"{code}_lb", -col, -v, max(v, HISTORICAL_L1_TARGET_SCALES.get(code, 1.0)))
        if ub is not None:
            v = float(ub)
            add_rule(f"{code}_ub", col, v, max(v, HISTORICAL_L1_TARGET_SCALES.get(code, 1.0)))

    # AMDR
    for code, fac, lo, hi in (
        ("DR1TPROT", 4.0, 0.10, 0.35),
        ("DR1TCARB", 4.0, 0.45, 0.65),
        ("DR1TTFAT", 9.0, 0.20, 0.35),
    ):
        macro_e = F_elig_mk[:, NUT_IDX[code]] * fac
        add_rule(f"{code}_amdr_lb", lo * kcal_vec - macro_e, 0.0, lo * T)
        add_rule(f"{code}_amdr_ub", macro_e - hi * kcal_vec, 0.0, hi * T)

    # Fiber density
    add_rule("fiber_density_lb", 0.014 * kcal_vec - F_elig_mk[:, NUT_IDX["DR1TFIBE"]], 0.0, 0.014 * T)

    # Na/K ratio
    b_sod = float(stage2_input["baseline_intake"]["DR1TSODI"])
    b_pot = float(stage2_input["baseline_intake"]["DR1TPOTA"])
    ratio = b_sod / (b_pot + 1.0)
    add_rule(
        "na_k_ratio",
        F_elig_mk[:, NUT_IDX["DR1TSODI"]] - ratio * F_elig_mk[:, NUT_IDX["DR1TPOTA"]],
        ratio,
        max(b_sod, HISTORICAL_L1_TARGET_SCALES["DR1TSODI"]),
    )
    return rules


def compute_analytical_radii(
    q_vec: np.ndarray,
    canon_rules: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute exact global L_infinity perturbation radii under U1 (food-level) and U2 (cell-level)."""
    rho_u1 = math.inf
    rho_u2 = math.inf
    bot_u1 = ""
    bot_u2 = ""
    for r in canon_rules:
        slack = float(r["b"] - np.dot(r["a"], q_vec))
        denom_u2 = float(np.dot(r["d_u2"], q_vec))
        denom_u1 = abs(float(np.dot(r["a"], q_vec)))
        # Wait: under U1 food-level uncertainty delta_i in [-rho, +rho], worst case is sum(|a_i| * q_i * ...) wait!
        # Let's distinguish U1 carefully!
        # Under U1: food i gets multiplier (1 + u_i), |u_i| <= rho.
        # In any linear rule a^T q <= b, a_i arises from (food_i's contribution to that rule)!
        # Wait: in a single linear rule (c_k^T q - ratio * c_pot^T q <= b), food i has NET coefficient a_i = coeff_i,
        # so delta(a^T q) = sum_i u_i * (a_i * q_i), whose max over |u_i| <= rho is rho * sum_i |a_i| q_i!!
        # Wait: under U1, food i multiplies ALL nutrients of food i by the SAME u_i!
        # So max_{U1} = sum_i |a_i| q_i (because within food i, e.g. protein_kcal - 0.10*kcal shares SAME u_i!!),
        # WHEREAS under U2, protein and kcal of food i perturb INDEPENDENTLY, so d_u2 = 4*F_prot + 0.10*F_kcal >= |4*F_prot - 0.10*F_kcal| = |a_i|!!
        pass
    # Actually extract_canonical_rules sets r["a"] = row_coeff and r["d_u2"] = |r["a"]| unless separated!
    # Let's check exact U2 definition used in Exp 2: d_u2 for coupled constraints MUST sum |a_pos| + |a_neg| when separate nutrients perturb independently!
    return _compute_exact_u1_u2_radii(q_vec, canon_rules)


def extract_canonical_rules_exact_u2(
    stage2_input: Mapping[str, Any], F_elig_mk: np.ndarray
) -> list[dict[str, Any]]:
    """Canonical inequalities matching Exp 2 exact scales with separate U1 |a_i| and U2 d_u2 >= |a_i|."""
    specs = active_nutrient_specs(stage2_input)
    T = float(stage2_input["energy_prescription"]["target_calories"])
    kcal_vec = F_elig_mk[:, NUT_IDX["DR1TKCAL"]]
    rules: list[dict[str, Any]] = []

    def add_rule(desc: str, a_vec: np.ndarray, d_u2_vec: np.ndarray, b_val: float, scale: float, is_energy: bool = False) -> None:
        rules.append({
            "desc": desc,
            "a": a_vec.astype(np.float64),
            "d_u1": np.abs(a_vec).astype(np.float64),
            "d_u2": d_u2_vec.astype(np.float64),
            "b": float(b_val),
            "scale": max(float(scale), 1e-6),
            "is_energy": bool(is_energy),
        })

    for code in sorted(specs):
        if code == "DR1TKCAL":
            continue
        spec = specs[code]
        col = F_elig_mk[:, NUT_IDX[code]]
        lo = float(spec["min_bound"])
        hi = float(spec["max_bound"])
        tgt = float(spec["target"])
        if math.isfinite(hi):
            add_rule(f"nutrient_{code}:upper", col, np.abs(col), hi, max(hi, tgt))
        if math.isfinite(lo) and lo > 0.0:
            add_rule(f"nutrient_{code}:lower", -col, np.abs(col), -lo, max(lo, tgt))

    add_rule("energy:upper", kcal_vec, np.abs(kcal_vec), 1.05 * T, T, is_energy=True)
    add_rule("energy:lower", -kcal_vec, np.abs(kcal_vec), -0.95 * T, T, is_energy=True)

    # Coupled constraints: U1 cancels within food i (|lo*kcal_i - macro_i|), U2 takes triangle upper bound (lo*kcal_i + macro_i)
    for code, lbl, lo, hi, fac in (
        ("DR1TPROT", "protein_pct", 0.10, 0.35, 4.0),
        ("DR1TCARB", "carb_pct", 0.45, 0.65, 4.0),
        ("DR1TTFAT", "fat_pct", 0.20, 0.35, 9.0),
    ):
        macro_e = F_elig_mk[:, NUT_IDX[code]] * fac
        d_lo = lo * np.abs(kcal_vec) + np.abs(macro_e)
        d_hi = np.abs(macro_e) + hi * np.abs(kcal_vec)
        add_rule(f"{lbl}:lower", lo * kcal_vec - macro_e, d_lo, 0.0, T)
        add_rule(f"{lbl}:upper", macro_e - hi * kcal_vec, d_hi, 0.0, T)

    b_sod = float(specs["DR1TSODI"]["baseline"])
    b_pot = float(specs["DR1TPOTA"]["baseline"])
    ratio = b_sod / (b_pot + 1.0)
    sod = F_elig_mk[:, NUT_IDX["DR1TSODI"]]
    pot = F_elig_mk[:, NUT_IDX["DR1TPOTA"]]
    add_rule("sodium_potassium:upper", sod - ratio * pot, np.abs(sod) + ratio * np.abs(pot), ratio, max(b_sod, ratio * b_pot))

    fib = F_elig_mk[:, NUT_IDX["DR1TFIBE"]]
    add_rule("fiber_density:lower", 0.014 * kcal_vec - fib, 0.014 * np.abs(kcal_vec) + np.abs(fib), 0.0, 0.014 * T)

    return rules


def _compute_exact_u1_u2_radii(
    q_vec: np.ndarray,
    canon_rules: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    rho_u1 = math.inf
    rho_u2 = math.inf
    bot_u1 = ""
    bot_u2 = ""
    for r in canon_rules:
        slack = float(r["b"] - np.dot(r["a"], q_vec))
        du1_vec = r.get("d_u1", np.abs(r["a"]))
        du2_vec = r["d_u2"]
        d1 = float(np.dot(du1_vec, q_vec))
        d2 = float(np.dot(du2_vec, q_vec))
        r1 = math.inf if d1 <= 1e-12 else (slack / d1)
        r2 = math.inf if d2 <= 1e-12 else (slack / d2)
        if r1 < rho_u1:
            rho_u1 = r1
            bot_u1 = str(r["desc"])
        if r2 < rho_u2:
            rho_u2 = r2
            bot_u2 = str(r["desc"])
    return {
        "rho_min_u1": None if math.isinf(rho_u1) else float(max(0.0, rho_u1) if abs(rho_u1) < 1e-7 else rho_u1),
        "rho_min_u2": None if math.isinf(rho_u2) else float(max(0.0, rho_u2) if abs(rho_u2) < 1e-7 else rho_u2),
        "bottleneck_u1_rule": bot_u1,
        "bottleneck_u2_rule": bot_u2,
    }


def evaluate_vectorized_mc_survival(
    q_basket_by_master_idx: Sequence[tuple[int, int]],
    stage2_input: Mapping[str, Any],
    pert_tensors: Mapping[str, np.ndarray],
) -> dict[str, float]:
    """Replay K=200 perturbations on selected items strictly across active nutrients + ratios."""
    if not q_basket_by_master_idx:
        return {k: 0.0 for k in pert_tensors}

    m_idxs = np.asarray([idx for idx, _ in q_basket_by_master_idx], dtype=np.int64)
    q_w = np.asarray([qty for _, qty in q_basket_by_master_idx], dtype=np.float64)

    T = float(stage2_input["energy_prescription"]["target_calories"])
    specs = active_nutrient_specs(stage2_input)
    b_sod = float(specs["DR1TSODI"]["baseline"])
    b_pot = float(specs["DR1TPOTA"]["baseline"])
    ratio = b_sod / (b_pot + 1.0)

    out: dict[str, float] = {}
    for key, arr in pert_tensors.items():
        # arr shape: [K, M_max, 39] -> slice selected foods: [K, sel, 39]
        sub = arr[:, m_idxs, :]
        # Totals: [K, 39]
        totals = np.einsum("ksc,s->kc", sub, q_w, optimize=True)
        K = totals.shape[0]
        valid = np.ones(K, dtype=bool)

        kcal = totals[:, NUT_IDX["DR1TKCAL"]]
        e_tol = max(1e-4, 1e-6 * T)
        valid &= np.isfinite(kcal) & (kcal > 0.0) & (kcal >= 0.95 * T - e_tol) & (kcal <= 1.05 * T + e_tol)

        for code, spec in specs.items():
            if code == "DR1TKCAL":
                continue
            col = totals[:, NUT_IDX[code]]
            valid &= np.isfinite(col)
            lb = float(spec["min_bound"])
            ub = float(spec["max_bound"])
            if math.isfinite(lb):
                valid &= col >= lb - 1e-4
            if math.isfinite(ub):
                valid &= col <= ub + 1e-4

        for code, fac, lo, hi in (
            ("DR1TPROT", 4.0, 10.0, 35.0),
            ("DR1TCARB", 4.0, 45.0, 65.0),
            ("DR1TTFAT", 9.0, 20.0, 35.0),
        ):
            v = totals[:, NUT_IDX[code]]
            pct = 100.0 * fac * v / np.maximum(kcal, 1e-9)
            valid &= np.isfinite(v) & (pct >= lo - 1e-4) & (pct <= hi + 1e-4)

        fib = totals[:, NUT_IDX["DR1TFIBE"]]
        valid &= np.isfinite(fib) & ((fib * 1000.0 / np.maximum(kcal, 1e-9)) >= 14.0 - 1e-4)

        sod = totals[:, NUT_IDX["DR1TSODI"]]
        pot = totals[:, NUT_IDX["DR1TPOTA"]]
        valid &= np.isfinite(sod) & np.isfinite(pot) & ((sod / (pot + 1.0)) <= ratio + 1e-4)

        out[key] = float(np.mean(valid))
    return out


def verify_catalog_integrity(
    catalog_rows: Sequence[Mapping[str, Any]], *, allow_legacy_c0_portions: bool = True
) -> tuple[bool, list[str]]:
    """Independently check duplicate IDs, portions, negative values, and NaN/zero-fill violations."""
    errors: list[str] = []
    seen_fids: set[str] = set()
    seen_fdcs: set[int] = set()
    seen_recipes: set[str] = set()

    for r in catalog_rows:
        fid = str(r.get("food_id", ""))
        if not fid or fid in seen_fids:
            errors.append(f"duplicate_or_empty_food_id:{fid}")
        seen_fids.add(fid)

        rs = r.get("recipe_source", {})
        if "fdc_id" in rs:
            fdc = int(rs["fdc_id"])
            if fdc in seen_fdcs:
                errors.append(f"duplicate_fdc:{fdc}")
            seen_fdcs.add(fdc)
        if "recipe_code" in rs:
            rc = str(rs["recipe_code"])
            if rc in seen_recipes:
                errors.append(f"duplicate_recipe_code:{rc}")
            seen_recipes.add(rc)

        gw = r.get("serving_weight_g")
        if gw is None or not math.isfinite(float(gw)) or float(gw) <= 0:
            errors.append(f"invalid_serving_weight:{fid}={gw}")
        elif not (allow_legacy_c0_portions and str(r.get("catalog_origin_tier", "")) == "C0"):
            if float(gw) < 15.0 or float(gw) > 400.0:
                errors.append(f"portion_out_of_15_400:{fid}={gw}")

        nps = r.get("nutrients_per_serving", {})
        unk = set(r.get("unknown_nutrients", []))
        for code in ALL_NUTRIENT_CODES:
            val = nps.get(code)
            if code in unk:
                if val is not None:
                    errors.append(f"unknown_marked_but_nonnull:{fid}.{code}={val}")
            elif val is None:
                # Non-C0 additions might have null report_only fields not listed? They must be in unknown_nutrients
                errors.append(f"null_not_in_unknown:{fid}.{code}")
            else:
                fv = float(val)
                if not math.isfinite(fv) or fv < 0.0:
                    errors.append(f"negative_or_nan:{fid}.{code}={val}")

    return len(errors) == 0, errors
