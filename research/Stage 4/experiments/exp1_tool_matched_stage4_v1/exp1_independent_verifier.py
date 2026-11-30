"""Standalone independent arithmetic, constraint, oracle, and ledger verifier for Experiment 1.

ZERO imports from backend/chat_service.py, backend/conversation_service.py,
backend/chat_interpreter.py, backend/plan_store.py, or Stage 3/stage3_milp_solver.py
for validation/checking logic so verification is structurally decoupled from production code.
Note: scipy.optimize.milp is used directly ONLY for the independent 5.0s feasibility oracle.
"""
from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

NUTRIENT_CODES: tuple[str, ...] = (
    "DR1TKCAL", "DR1TPROT", "DR1TCARB", "DR1TSUGR", "DR1TFIBE",
    "DR1TTFAT", "DR1TSFAT", "DR1TMFAT", "DR1TPFAT", "DR1TCHOL",
    "DR1TATOC", "DR1TRET", "DR1TVARA", "DR1TACAR", "DR1TBCAR",
    "DR1TLYCO", "DR1TLZ", "DR1TVB1", "DR1TVB2", "DR1TNIAC",
    "DR1TVB6", "DR1TFOLA", "DR1TFA", "DR1TFF", "DR1TFDFE",
    "DR1TVB12", "DR1TVC", "DR1TVK", "DR1TCALC", "DR1TPHOS",
    "DR1TMAGN", "DR1TIRON", "DR1TZINC", "DR1TCOPP", "DR1TSODI",
    "DR1TPOTA", "DR1TSELE", "DR1TCAFF", "DR1TALCO",
)
NUTRIENT_IDX = {c: i for i, c in enumerate(NUTRIENT_CODES)}

MAX_SERVINGS_PER_DISH = 3
MIN_ACTIVE_DISHES = 4
MAX_ACTIVE_DISHES = 8


def load_raw_catalog(catalog_path: Path) -> list[dict[str, Any]]:
    rows = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Empty or invalid catalog at {catalog_path}")
    seen: set[str] = set()
    for row in rows:
        fid = str(row["food_id"])
        if fid in seen:
            raise ValueError(f"Duplicate food_id in catalog: {fid}")
        seen.add(fid)
    return rows


def catalog_unknowns(row: Mapping[str, Any]) -> set[str]:
    np_map = row.get("nutrients_per_serving") or {}
    unk = {
        c for c in NUTRIENT_CODES
        if np_map.get(c) is None or (isinstance(np_map.get(c), float) and math.isnan(float(np_map[c])))
    }
    for c in row.get("unknown_nutrients") or []:
        unk.add(str(c))
    return unk


def active_nutrient_codes(stage2: Mapping[str, Any]) -> list[str]:
    out = []
    for row in stage2.get("nutrient_constraint_envelope", []):
        role = (row.get("rule_provenance") or {}).get("planning_role", "")
        if role not in {"report_only", "exposure_reporting"}:
            out.append(str(row["nutrient"]))
    return out


def category_rules_for_mode(
    dietary_mode: str, allow_zero_dairy: bool = False
) -> tuple[dict[str, tuple[int, float]], dict[str, tuple[float, float]]]:
    d_cat = 0 if allow_zero_dairy else 1
    d_srv = 0.0 if allow_zero_dairy else 1.0
    if dietary_mode == "pure_non_vegetarian":
        return (
            {"non_veg_protein": (1, 3), "cereal_grain": (1, 3), "vegetable_sabzi": (2, math.inf), "dal_pulse": (0, 2), "dairy": (0, math.inf)},
            {"non_veg_protein": (2.0, 4.0), "cereal_grain": (3.0, 5.0), "vegetable_sabzi": (2.0, 4.0), "dal_pulse": (0.0, 3.0), "dairy": (0.0, 2.0)},
        )
    if dietary_mode == "veg_nonveg_combo":
        return (
            {"non_veg_protein": (1, 2), "dal_pulse": (1, 2), "cereal_grain": (1, 3), "vegetable_sabzi": (2, math.inf), "dairy": (d_cat, math.inf)},
            {"non_veg_protein": (1.0, 3.0), "dal_pulse": (1.0, 3.0), "cereal_grain": (3.0, 5.0), "vegetable_sabzi": (2.0, 4.0), "dairy": (d_srv, 2.0)},
        )
    return (
        {"dal_pulse": (1, 2), "cereal_grain": (1, 3), "vegetable_sabzi": (2, math.inf), "dairy": (d_cat, math.inf)},
        {"cereal_grain": (3.0, 5.0), "dal_pulse": (2.0, 3.0), "vegetable_sabzi": (2.0, 4.0), "dairy": (d_srv, 2.0)},
    )


def independent_recalculate_totals(
    basket: Sequence[Mapping[str, Any]],
    catalog_by_id: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, float], dict[str, int]]:
    totals = {c: 0.0 for c in NUTRIENT_CODES}
    unknown_counts = {c: 0 for c in NUTRIENT_CODES}
    for row in basket:
        fid = str(row["food_id"])
        qty = int(row["quantity"])
        food = catalog_by_id[fid]
        unk = catalog_unknowns(food)
        nps = food["nutrients_per_serving"]
        for c in NUTRIENT_CODES:
            if c in unk:
                unknown_counts[c] += 1
            else:
                totals[c] += qty * float(nps[c])
    return totals, unknown_counts


def independent_validate_basket(
    proposed_basket: Any,
    catalog_rows: Sequence[Mapping[str, Any]],
    stage2: Mapping[str, Any],
    *,
    excluded_ids: Sequence[str] = (),
    locked_quantities: Mapping[str, int] | None = None,
    max_active_dishes: int | None = None,
    dietary_mode: str = "pure_vegetarian",
) -> dict[str, Any]:
    """Independently verify structural, cumulative restriction, 30-nutrient, and 4 post-check rules."""
    if not isinstance(proposed_basket, list) or not proposed_basket:
        return {"accepted": False, "unknown_food_ids": [], "structural_errors": ["empty_or_missing_basket"], "failed_active_nutrients": [], "failed_post_checks": []}

    by_id = {str(r["food_id"]): r for r in catalog_rows}
    excl_set = {str(x) for x in excluded_ids}
    locks = {str(k): int(v) for k, v in (locked_quantities or {}).items()}
    struct_errors: list[str] = []
    unknown_ids: list[str] = []
    seen_q: dict[str, int] = {}

    for row in proposed_basket:
        if not isinstance(row, Mapping):
            struct_errors.append("non_dict_basket_item")
            continue
        fid = str(row.get("food_id", ""))
        qty = row.get("quantity")
        if fid not in by_id:
            unknown_ids.append(fid)
            continue
        if type(qty) is not int or not (1 <= qty <= MAX_SERVINGS_PER_DISH):
            struct_errors.append(f"invalid_quantity:{fid}:{qty}")
            continue
        if fid in seen_q:
            struct_errors.append(f"duplicate_food:{fid}")
            continue
        if fid in excl_set:
            struct_errors.append(f"excluded_food_selected:{fid}")
        seen_q[fid] = qty

    dish_cap = MAX_ACTIVE_DISHES if max_active_dishes is None else min(MAX_ACTIVE_DISHES, int(max_active_dishes))
    if not (MIN_ACTIVE_DISHES <= len(seen_q) <= dish_cap):
        struct_errors.append(f"active_dish_count_outside_{MIN_ACTIVE_DISHES}_{dish_cap}:{len(seen_q)}")

    for lfid, lqty in locks.items():
        if lfid not in by_id:
            struct_errors.append(f"locked_food_missing_from_catalog:{lfid}")
        elif seen_q.get(lfid, 0) != lqty:
            struct_errors.append(f"locked_food_violated:{lfid}:expected_{lqty}_got_{seen_q.get(lfid, 0)}")

    cat_active: dict[str, int] = {}
    cat_servings: dict[str, int] = {}
    for fid, qty in seen_q.items():
        food = by_id[fid]
        if dietary_mode == "pure_vegetarian" and str(food.get("dietary_type", "pure_vegetarian")) == "non_vegetarian":
            struct_errors.append(f"non_veg_in_pure_vegetarian:{fid}")
        cat = str(food["category"])
        cat_active[cat] = cat_active.get(cat, 0) + 1
        cat_servings[cat] = cat_servings.get(cat, 0) + qty

    allow_zero_dairy = bool(excl_set) and not any(
        str(r["category"]) == "dairy" and str(r["food_id"]) not in excl_set for r in catalog_rows
    )
    cat_limits, serv_limits = category_rules_for_mode(dietary_mode, allow_zero_dairy=allow_zero_dairy)
    for cat, (lo, hi) in serv_limits.items():
        v = cat_servings.get(cat, 0)
        if not (lo - 1e-9 <= v <= hi + 1e-9):
            struct_errors.append(f"serving_rule_failed:{cat}:{v}_not_in_[{lo},{hi}]")
    for cat, (lo, hi) in cat_limits.items():
        v = cat_active.get(cat, 0)
        if not (lo <= v <= hi):
            struct_errors.append(f"category_variety_failed:{cat}:{v}_not_in_[{lo},{hi}]")

    if unknown_ids or struct_errors:
        return {
            "accepted": False,
            "unknown_food_ids": unknown_ids,
            "structural_errors": struct_errors,
            "failed_active_nutrients": [],
            "failed_post_checks": [],
        }

    delivered, unk_counts = independent_recalculate_totals(
        [{"food_id": fid, "quantity": q} for fid, q in seen_q.items()], by_id
    )
    env_map = {str(r["nutrient"]): r for r in stage2["nutrient_constraint_envelope"]}
    req_codes = active_nutrient_codes(stage2)
    unknown_active = [c for c in req_codes if unk_counts[c] > 0]
    failed_active: list[str] = []
    for c in req_codes:
        if unk_counts[c] > 0:
            continue
        lo = float(env_map[c]["min_bound"])
        hi = float(env_map[c]["max_bound"])
        val = delivered[c]
        if not (lo - 1e-6 <= val <= hi + 1e-6):
            failed_active.append(c)

    # 4 independent canonical post-checks matching Stage 3 policy
    failed_post: list[str] = []
    kcal = delivered["DR1TKCAL"]
    target_kcal = float(stage2["energy_prescription"]["target_calories"])
    if kcal <= 0 or target_kcal <= 0 or (abs(kcal - target_kcal) / target_kcal * 100.0) > 5.0 + 1e-9:
        failed_post.append("calories")

    denom = kcal if kcal > 0 else 1.0
    prot_pct = (delivered["DR1TPROT"] * 4.0) / denom * 100.0
    carb_pct = (delivered["DR1TCARB"] * 4.0) / denom * 100.0
    fat_pct = (delivered["DR1TTFAT"] * 9.0) / denom * 100.0
    if not (10.0 - 1e-9 <= prot_pct <= 35.0 + 1e-9 and 45.0 - 1e-9 <= carb_pct <= 65.0 + 1e-9 and 20.0 - 1e-9 <= fat_pct <= 35.0 + 1e-9):
        failed_post.append("macronutrient_split")

    base_na = float(env_map["DR1TSODI"]["baseline"])
    base_k = float(env_map["DR1TPOTA"]["baseline"])
    na_k_ratio = delivered["DR1TSODI"] / (delivered["DR1TPOTA"] + 1.0)
    base_ratio = base_na / (base_k + 1.0)
    if na_k_ratio > base_ratio + 1e-9:
        failed_post.append("sodium_to_potassium_ratio")

    fiber = delivered["DR1TFIBE"]
    fiber_lb = float(env_map["DR1TFIBE"]["min_bound"])
    fiber_per_1k = fiber / (kcal / 1000.0) if kcal > 0 else 0.0
    if fiber < fiber_lb - 1e-9 or fiber_per_1k < 14.0 - 1e-9:
        failed_post.append("fiber_adequacy")

    accepted = not unknown_ids and not struct_errors and not unknown_active and not failed_active and not failed_post
    return {
        "accepted": accepted,
        "unknown_food_ids": unknown_ids,
        "structural_errors": struct_errors,
        "unknown_active_nutrients": unknown_active,
        "failed_active_nutrients": failed_active,
        "failed_post_checks": failed_post,
        "delivered_kcal": round(kcal, 4),
    }


def compute_serving_delta(
    prev_basket: Sequence[Mapping[str, Any]],
    new_basket: Sequence[Mapping[str, Any]],
) -> tuple[int, float]:
    prev_q = {str(r["food_id"]): int(r["quantity"]) for r in prev_basket}
    new_q = {str(r["food_id"]): int(r["quantity"]) for r in new_basket}
    delta = sum(abs(new_q.get(fid, 0) - prev_q.get(fid, 0)) for fid in (set(prev_q) | set(new_q)))
    unchanged = sum(1 for fid, q in prev_q.items() if new_q.get(fid) == q)
    unchanged_ratio = unchanged / max(len(prev_q), 1)
    return int(delta), float(unchanged_ratio)


def independent_feasibility_oracle(
    stage2: Mapping[str, Any],
    catalog_rows: Sequence[Mapping[str, Any]],
    *,
    dietary_mode: str,
    excluded_ids: Sequence[str],
    locked_quantities: Mapping[str, int] | None,
    max_active_dishes: int | None,
    time_limit_sec: float = 5.0,
) -> dict[str, Any]:
    """Independent 5.0s MILP feasibility oracle + independent classification into 6 oracle states."""
    excl = {str(x) for x in excluded_ids}
    locks = {str(k): int(v) for k, v in (locked_quantities or {}).items()}
    if excl.intersection(locks):
        return {"oracle_status": "conflicting_restrictions", "failure_code": "conflicting_revision_constraints", "elapsed_ms": 0.0}

    req_codes = active_nutrient_codes(stage2)
    req_set = set(req_codes)
    eligible = [
        r for r in catalog_rows
        if str(r["food_id"]) not in excl
        and not (dietary_mode == "pure_vegetarian" and str(r.get("dietary_type", "pure_vegetarian")) == "non_vegetarian")
        and not req_set.intersection(catalog_unknowns(r))
    ]
    elig_ids = {str(r["food_id"]) for r in eligible}
    missing_locks = sorted(set(locks) - elig_ids)
    if missing_locks:
        return {"oracle_status": "conflicting_restrictions", "failure_code": "locked_food_unavailable", "elapsed_ms": 0.0}

    dish_cap = MAX_ACTIVE_DISHES if max_active_dishes is None else min(MAX_ACTIVE_DISHES, int(max_active_dishes))
    allow_zero_dairy = bool(excl) and not any(str(r["category"]) == "dairy" and str(r["food_id"]) not in excl for r in catalog_rows)
    cat_limits, serv_limits = category_rules_for_mode(dietary_mode, allow_zero_dairy=allow_zero_dairy)

    if len(eligible) < MIN_ACTIVE_DISHES or dish_cap < MIN_ACTIVE_DISHES:
        return {"oracle_status": "conflicting_restrictions", "failure_code": "dish_cap_below_minimum", "elapsed_ms": 0.0}

    avail_cats = {str(r["category"]) for r in eligible}
    min_req_dishes = sum(int(lo) for lo, _ in cat_limits.values())
    if dish_cap < min_req_dishes:
        return {"oracle_status": "conflicting_restrictions", "failure_code": "dish_cap_below_mandatory_categories", "elapsed_ms": 0.0}
    for cat, (lo, _) in cat_limits.items():
        if lo > 0 and (cat not in avail_cats or sum(1 for r in eligible if r["category"] == cat) < lo):
            return {"oracle_status": "insufficient_nutrient_data", "failure_code": "missing_mandatory_category", "elapsed_ms": 0.0}

    m = len(eligible)
    # Variables: q_0..q_{m-1} (integer 0..3), z_0..z_{m-1} (binary), cal_over, cal_under
    nvars = 2 * m + 2
    q0, z0, cal_over, cal_under = 0, m, 2 * m, 2 * m + 1
    target_kcal = float(stage2["energy_prescription"]["target_calories"])

    c = np.zeros(nvars, dtype=np.float64)
    for i, r in enumerate(eligible):
        c[z0 + i] = 0.10 * float(r.get("selection_cost", 1.0))
    cal_w = 150.0 / max(target_kcal, 1.0)
    c[cal_over] = cal_w
    c[cal_under] = cal_w

    integrality = np.zeros(nvars, dtype=int)
    integrality[: 2 * m] = 1
    lb_var = np.zeros(nvars, dtype=np.float64)
    ub_var = np.ones(nvars, dtype=np.float64)
    ub_var[q0:z0] = float(MAX_SERVINGS_PER_DISH)
    ub_var[cal_over:] = np.inf
    for i, r in enumerate(eligible):
        fid = str(r["food_id"])
        if fid in locks:
            lq = locks[fid]
            lb_var[q0 + i] = ub_var[q0 + i] = float(lq)
            lb_var[z0 + i] = ub_var[z0 + i] = 1.0 if lq > 0 else 0.0

    rows_idx: list[int] = []
    cols_idx: list[int] = []
    vals: list[float] = []
    c_lb: list[float] = []
    c_ub: list[float] = []

    def add_row(entries: Mapping[int, float], lo: float, hi: float) -> None:
        r_id = len(c_lb)
        for col, val in entries.items():
            if val != 0.0:
                rows_idx.append(r_id)
                cols_idx.append(col)
                vals.append(float(val))
        c_lb.append(float(lo))
        c_ub.append(float(hi))

    # Linking constraints: z_i <= q_i <= 3 z_i
    for i in range(m):
        add_row({q0 + i: 1.0, z0 + i: -1.0}, 0.0, np.inf)
        add_row({q0 + i: 1.0, z0 + i: -float(MAX_SERVINGS_PER_DISH)}, -np.inf, 0.0)

    # Dish count constraint
    add_row({z0 + i: 1.0 for i in range(m)}, float(MIN_ACTIVE_DISHES), float(dish_cap))

    # Category variety and serving constraints
    for cat, (lo, hi) in cat_limits.items():
        idxs = [i for i, r in enumerate(eligible) if r["category"] == cat]
        if idxs:
            add_row({z0 + i: 1.0 for i in idxs}, float(lo), float(hi))
    for cat, (lo, hi) in serv_limits.items():
        idxs = [i for i, r in enumerate(eligible) if r["category"] == cat]
        if idxs:
            add_row({q0 + i: 1.0 for i in idxs}, float(lo), float(hi))

    # 30 hard active nutrient bounds
    env_map = {str(r["nutrient"]): r for r in stage2["nutrient_constraint_envelope"]}
    for code in req_codes:
        lo = float(env_map[code]["min_bound"])
        hi = float(env_map[code]["max_bound"])
        add_row({q0 + i: float(eligible[i]["nutrients_per_serving"][code]) for i in range(m)}, lo, hi)

    # 4 post-check linearizations directly inside oracle MILP (matches exact Stage 3 policy)
    # 1) Calorie 5% band: 0.95*T <= kcal <= 1.05*T and |kcal - T| linearization
    kcal_entries = {q0 + i: float(eligible[i]["nutrients_per_serving"]["DR1TKCAL"]) for i in range(m)}
    add_row(kcal_entries, 0.95 * target_kcal, 1.05 * target_kcal)
    cal_dev = dict(kcal_entries)
    cal_dev[cal_over] = -1.0
    cal_dev[cal_under] = 1.0
    add_row(cal_dev, target_kcal, target_kcal)

    # 2) Macro splits vs delivered kcal: 4P >= 0.10*kcal, 4P <= 0.35*kcal, etc.
    for macro_code, factor, pct_lo, pct_hi in (
        ("DR1TPROT", 4.0, 0.10, 0.35),
        ("DR1TCARB", 4.0, 0.45, 0.65),
        ("DR1TTFAT", 9.0, 0.20, 0.35),
    ):
        add_row(
            {q0 + i: factor * float(eligible[i]["nutrients_per_serving"][macro_code]) - pct_lo * float(eligible[i]["nutrients_per_serving"]["DR1TKCAL"]) for i in range(m)},
            0.0, np.inf,
        )
        add_row(
            {q0 + i: factor * float(eligible[i]["nutrients_per_serving"][macro_code]) - pct_hi * float(eligible[i]["nutrients_per_serving"]["DR1TKCAL"]) for i in range(m)},
            -np.inf, 0.0,
        )

    # 3) Na <= base_ratio * (K + 1) => Na - base_ratio * K <= base_ratio
    base_ratio = float(env_map["DR1TSODI"]["baseline"]) / (float(env_map["DR1TPOTA"]["baseline"]) + 1.0)
    add_row(
        {q0 + i: float(eligible[i]["nutrients_per_serving"]["DR1TSODI"]) - base_ratio * float(eligible[i]["nutrients_per_serving"]["DR1TPOTA"]) for i in range(m)},
        -np.inf, base_ratio,
    )

    # 4) Fiber density: fiber - 0.014 * kcal >= 0
    add_row(
        {q0 + i: float(eligible[i]["nutrients_per_serving"]["DR1TFIBE"]) - 0.014 * float(eligible[i]["nutrients_per_serving"]["DR1TKCAL"]) for i in range(m)},
        0.0, np.inf,
    )

    A = coo_matrix((np.asarray(vals), (np.asarray(rows_idx), np.asarray(cols_idx))), shape=(len(c_lb), nvars)).tocsr()
    import time
    t0 = time.perf_counter()
    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb_var, ub_var),
        constraints=LinearConstraint(A, np.asarray(c_lb), np.asarray(c_ub)),
        options={"time_limit": float(time_limit_sec), "mip_rel_gap": 0.01, "presolve": True, "disp": False},
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if res.x is None:
        if int(getattr(res, "status", -1)) == 2:
            return {"oracle_status": "solver_reported_infeasible", "failure_code": "infeasible_active_rules", "solver_status": int(res.status), "elapsed_ms": elapsed_ms}
        if int(getattr(res, "status", -1)) == 1:
            return {"oracle_status": "oracle_timeout_unresolved", "failure_code": "timeout_no_valid_plan", "solver_status": int(res.status), "elapsed_ms": elapsed_ms}
        return {"oracle_status": "oracle_timeout_unresolved", "failure_code": f"solver_status_{getattr(res, 'status', -1)}", "solver_status": int(getattr(res, "status", -1)), "elapsed_ms": elapsed_ms}

    q_sol = np.rint(res.x[:m]).astype(np.int64)
    basket = [
        {"food_id": str(eligible[i]["food_id"]), "name": str(eligible[i]["name"]), "quantity": int(q_sol[i])}
        for i in range(m) if int(q_sol[i]) > 0
    ]
    cert = independent_validate_basket(
        basket, catalog_rows, stage2,
        excluded_ids=list(excl), locked_quantities=locks or None,
        max_active_dishes=max_active_dishes, dietary_mode=dietary_mode,
    )
    if not cert["accepted"]:
        return {"oracle_status": "oracle_invalid_candidate", "failure_code": "oracle_validator_rejected", "solver_status": int(res.status), "elapsed_ms": elapsed_ms, "validation": cert}
    return {"oracle_status": "verified_feasible", "failure_code": None, "solver_status": int(res.status), "elapsed_ms": elapsed_ms}


class GroundTruthLedger:
    """Independent participant dialogue state ledger untouched by any arm's internal session store."""

    def __init__(self, initial_v1_basket: Sequence[Mapping[str, Any]], dietary_mode: str) -> None:
        self.v1_basket = [{"food_id": str(x["food_id"]), "name": str(x.get("name", x["food_id"])), "quantity": int(x["quantity"])} for x in initial_v1_basket]
        self.dietary_mode = dietary_mode
        self.accepted_version = 1
        self.accepted_basket = copy.deepcopy(self.v1_basket)
        self.excluded_food_ids: set[str] = set()
        self.locked_food_quantities: dict[str, int] = {}
        self.max_active_dishes: int | None = None
        self.reported_allergies: set[str] = set()
        self.versions: dict[int, dict[str, Any]] = {
            1: {"basket": copy.deepcopy(self.v1_basket), "excluded_food_ids": set(), "locked_food_quantities": {}, "max_active_dishes": None}
        }

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "accepted_version": self.accepted_version,
            "basket": sorted((str(x["food_id"]), int(x["quantity"])) for x in self.accepted_basket),
            "excluded_food_ids": sorted(self.excluded_food_ids),
            "locked_food_quantities": {k: int(v) for k, v in sorted(self.locked_food_quantities.items())},
            "max_active_dishes": self.max_active_dishes,
            "reported_allergies": sorted(self.reported_allergies),
        }

    def turn_target_restrictions(self, turn: Mapping[str, Any]) -> tuple[list[str], dict[str, int], int | None]:
        excl = set(self.excluded_food_ids)
        locks = dict(self.locked_food_quantities)
        cap = self.max_active_dishes
        ttype = str(turn["type"])
        if "exclude_id" in turn and turn["exclude_id"]:
            excl.add(str(turn["exclude_id"]))
        if turn.get("lock_id"):
            lid = str(turn["lock_id"])
            lqty = int(turn.get("lock_quantity") or next(int(x["quantity"]) for x in self.accepted_basket if str(x["food_id"]) == lid))
            locks[lid] = lqty
        if "max_active_dishes" in turn and turn["max_active_dishes"] is not None:
            cap = int(turn["max_active_dishes"])
        return sorted(excl), locks, cap

    def commit_reference_revision(
        self, turn: Mapping[str, Any], valid_basket: Sequence[Mapping[str, Any]]
    ) -> None:
        excl, locks, cap = self.turn_target_restrictions(turn)
        self.excluded_food_ids = set(excl)
        self.locked_food_quantities = dict(locks)
        self.max_active_dishes = cap
        self.accepted_version += 1
        self.accepted_basket = [{"food_id": str(x["food_id"]), "name": str(x.get("name", x["food_id"])), "quantity": int(x["quantity"])} for x in valid_basket]
        self.versions[self.accepted_version] = {
            "basket": copy.deepcopy(self.accepted_basket),
            "excluded_food_ids": set(self.excluded_food_ids),
            "locked_food_quantities": dict(self.locked_food_quantities),
            "max_active_dishes": self.max_active_dishes,
        }

    def apply_reference_rollback(self, target_version: int) -> None:
        st = self.versions[int(target_version)]
        self.accepted_version = int(target_version)
        self.accepted_basket = copy.deepcopy(st["basket"])
        self.excluded_food_ids = set(st["excluded_food_ids"])
        self.locked_food_quantities = dict(st["locked_food_quantities"])
        self.max_active_dishes = st["max_active_dishes"]

    def apply_reference_allergy(self, canonical_allergen: str) -> None:
        self.reported_allergies.add(str(canonical_allergen))


def extract_numbers_from_text(text: str) -> list[float]:
    return [float(m.group(0)) for m in re.finditer(r"(?<![A-Za-z0-9_])-?\d+(?:\.\d+)?(?![A-Za-z0-9_])", text)]


def has_number_near(text: str, target: float, rel_tol: float = 0.05, abs_tol: float = 0.3) -> bool:
    for val in extract_numbers_from_text(text):
        if abs(val - target) <= max(abs_tol, rel_tol * abs(target)):
            return True
    return False
