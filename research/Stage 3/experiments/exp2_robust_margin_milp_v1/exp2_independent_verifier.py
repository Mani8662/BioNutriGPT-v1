"""Independent Zero-Solver-Import Constraint Checker, Scale-Free Margin Evaluator,
and Vectorized + Scalar Monte Carlo Replay Module for Experiment 2.

Imports ZERO modules from stage3_milp_solver.py, stage3_budget_solver.py, or
stage3_target_aware_solver.py.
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

# Historical reference scales used ONLY when reporting optional L1 Stage 2 target distance (Arm B trade-off)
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


def category_rules_for_mode(dietary_mode: str, allow_zero_dairy: bool = False) -> tuple[dict[str, tuple[int, float]], dict[str, tuple[float, float]]]:
    dairy_lo = 0 if allow_zero_dairy else 1
    if dietary_mode == "pure_vegetarian":
        cats = {"dal_pulse": (1, 2), "cereal_grain": (1, 3), "vegetable_sabzi": (2, math.inf), "dairy": (dairy_lo, math.inf), "non_veg_protein": (0, 0)}
        serv = {"cereal_grain": (3.0, 5.0), "dal_pulse": (2.0, 3.0), "vegetable_sabzi": (2.0, 4.0), "dairy": (float(dairy_lo), 2.0), "non_veg_protein": (0.0, 0.0)}
    elif dietary_mode == "veg_nonveg_combo":
        cats = {"non_veg_protein": (1, 2), "dal_pulse": (1, 2), "cereal_grain": (1, 3), "vegetable_sabzi": (2, math.inf), "dairy": (dairy_lo, math.inf)}
        serv = {"non_veg_protein": (1.0, 3.0), "dal_pulse": (1.0, 3.0), "cereal_grain": (3.0, 5.0), "vegetable_sabzi": (2.0, 4.0), "dairy": (float(dairy_lo), 2.0)}
    elif dietary_mode == "pure_non_vegetarian":
        cats = {"non_veg_protein": (1, 3), "cereal_grain": (1, 3), "vegetable_sabzi": (2, math.inf), "dal_pulse": (0, 2), "dairy": (0, math.inf)}
        serv = {"non_veg_protein": (2.0, 4.0), "cereal_grain": (3.0, 5.0), "vegetable_sabzi": (2.0, 4.0), "dal_pulse": (0.0, 3.0), "dairy": (0.0, 2.0)}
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


def validate_basket_scalar(
    basket: Sequence[Mapping[str, Any]],
    food_rows: Sequence[Mapping[str, Any]],
    stage2_input: Mapping[str, Any],
    dietary_mode: str,
    *,
    food_matrix_override: Mapping[str, Mapping[str, float | None]] | None = None,
    unknown_override: Mapping[str, set[str]] | None = None,
    check_structural: bool = True,
) -> tuple[bool, list[str], dict[str, float | None]]:
    """Independently check every structural, dietary, nutrient, and ratio constraint via scalar loops."""
    by_id = {str(r["food_id"]): r for r in food_rows}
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
        if fid in seen_ids:
            errors.append(f"duplicate_food:{fid}")
        seen_ids.add(fid)
        if isinstance(qty, bool) or not isinstance(qty, int) or qty < 1 or qty > MAX_SERVINGS_PER_DISH:
            errors.append(f"invalid_quantity:{fid}={qty}")
            continue
        f = by_id[fid]
        if dietary_mode == "pure_vegetarian" and f.get("dietary_type") == "non_vegetarian":
            errors.append(f"diet_mode_violation:{fid}")
        cat = str(f["category"])
        cat_counts[cat] += 1
        cat_servings[cat] += qty

    if check_structural:
        if not (MIN_ACTIVE_DISHES <= len(seen_ids) <= MAX_ACTIVE_DISHES):
            errors.append(f"dish_count:{len(seen_ids)}")
        cats, serv = category_rules_for_mode(dietary_mode, allow_zero_dairy=False)
        for c, (lo, hi) in cats.items():
            if not (lo <= cat_counts[c] <= hi):
                errors.append(f"category_{c}:{cat_counts[c]}")
        for c, (lo, hi) in serv.items():
            if not (lo <= cat_servings[c] <= hi):
                errors.append(f"servings_{c}:{cat_servings[c]}")

    # Sum 39 nutrients independently
    totals: dict[str, float | None] = {}
    for code in ALL_NUTRIENT_CODES:
        s = 0.0
        missing = False
        for item in basket:
            fid = str(item.get("food_id", ""))
            if fid not in by_id:
                missing = True
                break
            f = by_id[fid]
            unk_set = unknown_override[fid] if unknown_override is not None else set(f.get("unknown_nutrients", []))
            val_map = food_matrix_override[fid] if food_matrix_override is not None else f["nutrients_per_serving"]
            v = val_map.get(code)
            if code in unk_set or v is None or not math.isfinite(float(v)):
                missing = True
                break
            s += float(v) * int(item["quantity"])
        totals[code] = None if missing else s

    act = active_nutrient_specs(stage2_input)
    for code, row in act.items():
        if code == "DR1TKCAL":
            continue
        val = totals.get(code)
        lo = float(row["min_bound"])
        hi = float(row["max_bound"])
        if val is None:
            errors.append(f"missing_active:{code}")
            continue
        if val < lo - 1e-4:
            errors.append(f"nutrient_{code}:lower")
        if val > hi + 1e-4:
            errors.append(f"nutrient_{code}:upper")

    t_kcal = float(stage2_input["energy_prescription"]["target_calories"])
    energy = totals.get("DR1TKCAL")
    if energy is None or energy <= 0.0:
        errors.append("missing_energy")
    else:
        e_tol = max(1e-4, 1e-6 * t_kcal)
        if energy < 0.95 * t_kcal - e_tol:
            errors.append("energy:lower")
        if energy > 1.05 * t_kcal + e_tol:
            errors.append("energy:upper")
        for code, lbl, lo_pct, hi_pct, mult in (
            ("DR1TPROT", "protein_pct", 10.0, 35.0, 4.0),
            ("DR1TCARB", "carb_pct", 45.0, 65.0, 4.0),
            ("DR1TTFAT", "fat_pct", 20.0, 35.0, 9.0),
        ):
            mv = totals.get(code)
            if mv is None:
                errors.append(f"missing_{code}")
                continue
            pct = 100.0 * mult * mv / energy
            if pct < lo_pct - 1e-4:
                errors.append(f"{lbl}:lower")
            if pct > hi_pct + 1e-4:
                errors.append(f"{lbl}:upper")
        fibe = totals.get("DR1TFIBE")
        if fibe is None:
            errors.append("missing_fiber")
        elif (fibe * 1000.0 / energy) < 14.0 - 1e-4:
            errors.append("fiber_density:lower")

    na, k_val = totals.get("DR1TSODI"), totals.get("DR1TPOTA")
    base_na = float(act["DR1TSODI"]["baseline"])
    base_k = float(act["DR1TPOTA"]["baseline"])
    base_ratio = base_na / (base_k + 1.0)
    if na is None or k_val is None:
        errors.append("missing_na_k")
    elif (na / (k_val + 1.0)) > base_ratio + 1e-4:
        errors.append("sodium_potassium:upper")

    return (len(errors) == 0), errors, totals


def extract_canonical_rules(
    stage2_input: Mapping[str, Any],
    F_foods: np.ndarray,
    active_food_indices: Sequence[int] | None = None,
) -> list[dict[str, Any]]:
    """Build exact canonical continuous rules a_r^T q <= b_r with patient scales and U1/U2 sensitivities.

    F_foods has shape [n_foods, 39] with 0.0 safely used only over eligible/complete columns
    (caller filters incomplete foods before MILP; for audit over a specific valid basket, incomplete
    nutrients among non-zero items already failed validation).
    """
    F_sub = F_foods if active_food_indices is None else F_foods[list(active_food_indices), :]
    # Replace NaN with 0 only for foods not in active set? Caller passes complete F_elig [m, 39]
    F_T = np.nan_to_num(F_sub, nan=0.0).T  # shape [39, m]
    act = active_nutrient_specs(stage2_input)
    t_kcal = float(stage2_input["energy_prescription"]["target_calories"])
    rules: list[dict[str, Any]] = []

    def add_rule(name: str, is_energy: bool, coeffs_by_code: dict[str, float], rhs: float, raw_scale: float) -> None:
        a = np.zeros(F_T.shape[1], dtype=np.float64)
        d_u2 = np.zeros(F_T.shape[1], dtype=np.float64)
        for code, ck in coeffs_by_code.items():
            row = F_T[NUT_IDX[code], :]
            a += ck * row
            d_u2 += abs(ck) * row
        d_u1 = np.abs(a)
        rules.append({
            "name": name,
            "is_energy": is_energy,
            "a": a,
            "b": float(rhs),
            "scale": max(float(raw_scale), 1e-6),
            "d_u1": d_u1,
            "d_u2": d_u2,
        })

    for code in sorted(act):
        if code == "DR1TKCAL":
            continue
        r = act[code]
        lo = float(r["min_bound"])
        hi = float(r["max_bound"])
        tgt = float(r["target"])
        if math.isfinite(hi):
            add_rule(f"nutrient_{code}:upper", False, {code: 1.0}, hi, max(hi, tgt))
        if math.isfinite(lo) and lo > 0.0:
            add_rule(f"nutrient_{code}:lower", False, {code: -1.0}, -lo, max(lo, tgt))

    add_rule("energy:upper", True, {"DR1TKCAL": 1.0}, 1.05 * t_kcal, t_kcal)
    add_rule("energy:lower", True, {"DR1TKCAL": -1.0}, -0.95 * t_kcal, t_kcal)

    for code, lbl, lo_f, hi_f, mult in (
        ("DR1TPROT", "protein_pct", 0.10, 0.35, 4.0),
        ("DR1TCARB", "carb_pct", 0.45, 0.65, 4.0),
        ("DR1TTFAT", "fat_pct", 0.20, 0.35, 9.0),
    ):
        add_rule(f"{lbl}:lower", False, {"DR1TKCAL": lo_f, code: -mult}, 0.0, t_kcal)
        add_rule(f"{lbl}:upper", False, {"DR1TKCAL": -hi_f, code: mult}, 0.0, t_kcal)

    base_na = float(act["DR1TSODI"]["baseline"])
    base_k = float(act["DR1TPOTA"]["baseline"])
    r_base = base_na / (base_k + 1.0)
    add_rule(
        "sodium_potassium:upper",
        False,
        {"DR1TSODI": 1.0, "DR1TPOTA": -r_base},
        r_base,
        max(base_na, r_base * base_k),
    )
    add_rule("fiber_density:lower", False, {"DR1TKCAL": 0.014, "DR1TFIBE": -1.0}, 0.0, 0.014 * t_kcal)
    return rules


def compute_robustness_radii(
    basket: Sequence[Mapping[str, Any]],
    food_ids_sorted: Sequence[str],
    F_nom: np.ndarray,
    unk_mask: np.ndarray,
    stage2_input: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute exact analytical U1 and U2 bottleneck robustness radii rho_min for a valid basket."""
    fid_to_idx = {fid: i for i, fid in enumerate(food_ids_sorted)}
    q = np.zeros(len(food_ids_sorted), dtype=np.float64)
    active_idx = []
    for item in basket:
        idx = fid_to_idx[str(item["food_id"])]
        q[idx] = float(item["quantity"])
        active_idx.append(idx)

    # Active nutrients must all be known across basket foods
    act = active_nutrient_specs(stage2_input)
    for code in act:
        j = NUT_IDX[code]
        if np.any(unk_mask[active_idx, j]):
            return {"rho_min_u1": None, "rho_min_u2": None, "bottleneck_rule_u1": None, "bottleneck_rule_u2": None}

    rules = extract_canonical_rules(stage2_input, F_nom)
    min_u1 = math.inf
    min_u2 = math.inf
    bot_u1 = None
    bot_u2 = None
    for r in rules:
        slack = r["b"] - float(r["a"] @ q)
        du1 = float(r["d_u1"] @ q)
        du2 = float(r["d_u2"] @ q)
        if du1 > 1e-12:
            rho1 = slack / du1
            if rho1 < min_u1:
                min_u1 = rho1
                bot_u1 = r["name"]
        if du2 > 1e-12:
            rho2 = slack / du2
            if rho2 < min_u2:
                min_u2 = rho2
                bot_u2 = r["name"]

    return {
        "rho_min_u1": None if not math.isfinite(min_u1) else float(min_u1),
        "rho_min_u2": None if not math.isfinite(min_u2) else float(min_u2),
        "bottleneck_rule_u1": bot_u1,
        "bottleneck_rule_u2": bot_u2,
    }


def compute_conditional_l1_target_error(
    totals: Mapping[str, float | None],
    stage2_input: Mapping[str, Any],
    food_rows: Sequence[Mapping[str, Any]],
    dietary_mode: str,
) -> float | None:
    """Compute Stage 2 mean normalized L1 error over active non-energy nutrients complete across eligible mode foods."""
    act = active_nutrient_specs(stage2_input)
    required = set(act.keys())
    elig = [
        r for r in food_rows
        if not (dietary_mode == "pure_vegetarian" and r.get("dietary_type") == "non_vegetarian")
        and not required.intersection(r.get("unknown_nutrients", []))
    ]
    tgt_codes = [
        c for c in sorted(act)
        if c != "DR1TKCAL" and not any(c in r.get("unknown_nutrients", []) for r in elig)
    ]
    if not tgt_codes:
        return None
    errs = []
    for c in tgt_codes:
        v = totals.get(c)
        if v is None:
            return None
        errs.append(abs(float(v) - float(act[c]["target"])) / HISTORICAL_L1_TARGET_SCALES[c])
    return float(sum(errs) / len(errs))


def evaluate_baskets_vectorized(
    baskets_q: np.ndarray,
    stage2_inputs: Sequence[Mapping[str, Any]],
    nominal_valid_mask: np.ndarray,
    F_pert: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate N plans simultaneously across D draws of F_pert [D, M, 39].

    baskets_q: shape [N, M] integer serving counts (already checked for structural validity on nominal)
    nominal_valid_mask: shape [N] boolean (invalid nominal plans automatically get False across all D draws)
    F_pert: shape [D, M, 39] float64 with NaN for unknown nutrients
    Returns:
      valid_matrix: shape [N, D] bool
      first_fail_reason: object/None summary only needed per plan? No, return [N, D] bool + survival rates [N]
    """
    n_plans = baskets_q.shape[0]
    n_draws = F_pert.shape[0]
    valid = np.zeros((n_plans, n_draws), dtype=bool)
    active_indices = np.where(nominal_valid_mask)[0]
    if len(active_indices) == 0:
        return valid, np.zeros(n_plans, dtype=np.float64)

    q_act = baskets_q[active_indices].astype(np.float64)  # [Na, M]
    # Note: replace NaN in F_pert with 0 only for foods NOT used (q==0), track missing via any_unk matrix
    unk_cells = np.isnan(F_pert)  # [D, M, 39]
    F_zero = np.nan_to_num(F_pert, nan=0.0)
    # totals[a, d, k] = sum_i q_act[a, i] * F_zero[d, i, k] -> via einsum or matmul
    totals = np.einsum("am,dmk->adk", q_act, F_zero)  # [Na, D, 39]
    has_food = (q_act > 0).astype(np.float64)  # [Na, M]
    unk_used = np.einsum("am,dmk->adk", has_food, unk_cells.astype(np.float64)) > 0  # [Na, D, 39]

    for local_i, plan_i in enumerate(active_indices):
        st = stage2_inputs[plan_i]
        act = active_nutrient_specs(st)
        ok = np.ones(n_draws, dtype=bool)

        for code, row in act.items():
            if code == "DR1TKCAL":
                continue
            j = NUT_IDX[code]
            vals = totals[local_i, :, j]
            ok &= ~unk_used[local_i, :, j]
            lo = float(row["min_bound"])
            hi = float(row["max_bound"])
            if math.isfinite(lo):
                ok &= (vals >= lo - 1e-4)
            if math.isfinite(hi):
                ok &= (vals <= hi + 1e-4)

        j_kcal = NUT_IDX["DR1TKCAL"]
        energy = totals[local_i, :, j_kcal]
        t_kcal = float(st["energy_prescription"]["target_calories"])
        e_tol = max(1e-4, 1e-6 * t_kcal)
        ok &= (~unk_used[local_i, :, j_kcal]) & (energy > 0.0)
        ok &= (energy >= 0.95 * t_kcal - e_tol) & (energy <= 1.05 * t_kcal + e_tol)

        safe_e = np.where(energy > 0.0, energy, 1.0)
        for code, lo_pct, hi_pct, mult in (
            ("DR1TPROT", 10.0, 35.0, 4.0),
            ("DR1TCARB", 45.0, 65.0, 4.0),
            ("DR1TTFAT", 20.0, 35.0, 9.0),
        ):
            j = NUT_IDX[code]
            ok &= ~unk_used[local_i, :, j]
            pct = 100.0 * mult * totals[local_i, :, j] / safe_e
            ok &= (pct >= lo_pct - 1e-4) & (pct <= hi_pct + 1e-4)

        j_fib = NUT_IDX["DR1TFIBE"]
        ok &= ~unk_used[local_i, :, j_fib]
        ok &= (totals[local_i, :, j_fib] * 1000.0 / safe_e) >= 14.0 - 1e-4

        j_na, j_k = NUT_IDX["DR1TSODI"], NUT_IDX["DR1TPOTA"]
        ok &= (~unk_used[local_i, :, j_na]) & (~unk_used[local_i, :, j_k])
        base_ratio = float(act["DR1TSODI"]["baseline"]) / (float(act["DR1TPOTA"]["baseline"]) + 1.0)
        ratio = totals[local_i, :, j_na] / (totals[local_i, :, j_k] + 1.0)
        ok &= ratio <= base_ratio + 1e-4

        valid[plan_i, :] = ok

    survival = valid.mean(axis=1)
    return valid, survival
