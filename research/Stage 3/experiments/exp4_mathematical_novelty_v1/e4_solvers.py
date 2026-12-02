"""Isolated E4 extension of the frozen E2 solver. Never import for production.

All arms use identical X_MILP nominal polytope, food_composition_cooked_sourced.json (49 foods),
and SciPy/HiGHS options: mip_rel_gap=0.01, presolve=True, disp=False.
Supports:
  - Arm A: Nominal current bounds
  - Arm B: Nominal target-aware L1
  - Arm C: Frozen E2 multi-tier soft-U2 margin MILP (lambda_base=100.0, eta=0.25 locked)
  - Arm D: Frozen E2 hard U1 box (4.5% energy / 5.0% non-energy)
  - Arm E: Fairly calibrated single-tier soft-U2 over severity grid {(0.025,0.025), (0.045,0.050), (0.045,0.080)}
           and penalty grid {20, 50, 100} x {0.10, 0.25}
  - Arm F: Hard U2 box matching D severities (4.5% energy / 5.0% non-energy)
  - Arm G: Linear dietary adaptation of Light Robustness (Lusby et al. 2018 Sec. 2 Eq. (2)-(4)),
           with explicit upper bound 0 <= S_r * sigma_r <= rho_r * d_u2^T q, quality allowance
           J_A(q) <= J_A_ref + delta * max(|J_A_ref|, 1.0), and full reference dual-bound/time logging.
  - Arm H: Frozen-weight bottleneck-removal ablation of Arm C (removes max epigraph w_ell).
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, hstack as sp_hstack, vstack as sp_vstack

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[3]

for sub in (
    "Stage 2",
    "Stage 3",
    "research/Stage 3/scripts",
    "research/Stage 3/experiments/exp2_robust_margin_milp_v1",
):
    p = str(REPO_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import stage3_milp_solver as s3  # noqa: E402
import stage3_target_aware_solver as tas  # noqa: E402
from exp2_independent_verifier import extract_canonical_rules  # noqa: E402

TIME_LIMIT_SEC = 5.0
MATCHED_TOTAL_BUDGET_REF_SEC = 2.0
MATCHED_TOTAL_BUDGET_ROB_SEC = 3.0
MIP_REL_GAP = 0.01

# Frozen Arm C constants (MUST NEVER CHANGE)
ENERGY_TIERS = (0.025, 0.045)
NON_ENERGY_TIERS = (0.025, 0.050, 0.080)
TIER_REL_WEIGHTS = (0.50, 0.35, 0.15)
FROZEN_ARM_C_LAMBDA = 100.0
FROZEN_ARM_C_ETA = 0.25

# Hard U1 / U2 (Arms D, F) and Light Robustness (Arm G) reference tier severities
ARM_D_ENERGY_RHO = 0.045
ARM_D_OTHER_RHO = 0.050

# Fair Arm E severity candidates drawn directly from E2 tier definitions
ARM_E_SEVERITY_GRID: tuple[tuple[float, float], ...] = (
    (0.025, 0.025),
    (0.045, 0.050),
    (0.045, 0.080),
)


def classify_solver_outcome(
    accepted: bool,
    status_code: int | None,
    incumbent_available: bool,
    selected_origin: str | None,
    failure_code: str | None,
) -> str:
    if accepted:
        if selected_origin == "heuristic":
            return "heuristic_only_accepted"
        if status_code == 0:
            return "verified_valid_within_1pct_gap"
        if status_code == 1:
            return "verified_valid_time_limit_incumbent"
        return "verified_valid_other_status"
    if failure_code in (
        "insufficient_nutrient_data",
        "conflicting_revision_constraints",
        "locked_food_unavailable",
        "nominal_reference_unavailable",
    ):
        return failure_code
    if status_code == 2 or failure_code == "infeasible_active_rules":
        return "solver_reported_infeasible"
    if status_code == 1 and not incumbent_available:
        return "timeout_unresolved_no_plan"
    if status_code == 1 and incumbent_available:
        return "timeout_invalid_incumbent"
    return str(failure_code or "other_failure")


def classify_optimality_status(status_code: int | None, mip_gap: float | None) -> str:
    if status_code == 0:
        if mip_gap is not None and mip_gap <= 1e-9:
            return "proven_optimal_zero_gap"
        return "optimal_within_1pct_mip_gap"
    if status_code == 1:
        return "time_limit_nonoptimal_incumbent"
    if status_code == 2:
        return "solver_reported_infeasible"
    return f"other_status_{status_code}"


def compute_nominal_objective_a(
    basket_or_q: Sequence[Any] | np.ndarray,
    food_db_or_by_id: Any,
    stage2_input: dict[str, Any],
) -> float:
    """Exact nominal J_A = 0.10 * sum(selection_cost * z_i) + (150 / max(T_E, 1)) * |E - T_E|."""
    t_kcal = float(stage2_input["energy_prescription"]["target_calories"])
    if isinstance(food_db_or_by_id, dict):
        by_id = food_db_or_by_id
    else:
        by_id = {f.food_id: f for f in food_db_or_by_id}
    cost_sum = 0.0
    energy = 0.0
    for item in basket_or_q:
        fid = str(item["food_id"])
        qty = int(item["quantity"])
        if qty <= 0:
            continue
        food = by_id[fid]
        sel_cost = float(food["selection_cost"] if isinstance(food, dict) else food.selection_cost)
        nutrients = food["nutrients_per_serving"] if isinstance(food, dict) else food.nutrients_per_serving
        cost_sum += sel_cost
        energy += float(nutrients["DR1TKCAL"]) * qty
    return 0.10 * cost_sum + (150.0 / max(t_kcal, 1.0)) * abs(energy - t_kcal)


def catalog_and_case_fingerprint(
    stage2_input: dict[str, Any],
    food_db: Sequence[s3.FoodItem],
    dietary_mode: str,
) -> str:
    payload = {
        "stage2": stage2_input,
        "mode": dietary_mode,
        "foods": sorted(
            [(f.food_id, f.category, f.dietary_type, float(f.selection_cost), f.nutrients_per_serving) for f in food_db],
            key=lambda x: x[0],
        ),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def solve_e4_arm(
    stage2_input: dict[str, Any],
    food_db: Sequence[s3.FoodItem],
    dietary_mode: str,
    arm_id: str,
    *,
    time_limit_sec: float = TIME_LIMIT_SEC,
    target_weight: float = 1.0,
    lambda_base: float = 50.0,
    eta: float = 0.10,
    arm_e_energy_rho: float = ARM_D_ENERGY_RHO,
    arm_e_other_rho: float = ARM_D_OTHER_RHO,
    nominal_reference: float | None = None,
    delta: float = 0.05,
) -> dict[str, Any]:
    """Solve single E4 MILP call cleanly. G requires a separately counted nominal reference."""
    valid_arms = {
        "arm_a_nominal_current",
        "arm_b_nominal_target_aware",
        "arm_c_margin_aware_robust",
        "arm_d_hard_box_4p5kcal_5pctnutr",
        "arm_e_single_tier_u2",
        "arm_f_hard_u2",
        "arm_g_light_robust_adapted",
        "arm_h_multitier_without_bottleneck",
    }
    if arm_id not in valid_arms:
        raise ValueError(f"Unknown arm_id: {arm_id!r}")
    if arm_id == "arm_c_margin_aware_robust" and (float(lambda_base), float(eta)) != (FROZEN_ARM_C_LAMBDA, FROZEN_ARM_C_ETA):
        raise ValueError("E4 Arm C must retain frozen E2 weights lambda_base=100.0, eta=0.25")
    if arm_id == "arm_h_multitier_without_bottleneck" and (float(lambda_base), float(eta)) != (FROZEN_ARM_C_LAMBDA, FROZEN_ARM_C_ETA):
        raise ValueError("E4 Arm H retains Arm C's frozen remaining weights lambda_base=100.0, eta=0.25")
    if arm_id == "arm_e_single_tier_u2":
        pair = (round(float(arm_e_energy_rho), 6), round(float(arm_e_other_rho), 6))
        if pair not in ARM_E_SEVERITY_GRID:
            raise ValueError(f"Invalid Arm E severity pair {pair}; must be in {ARM_E_SEVERITY_GRID}")
    if arm_id == "arm_g_light_robust_adapted" and (
        nominal_reference is None or not math.isfinite(float(nominal_reference)) or float(nominal_reference) < 0.0 or float(delta) < 0.0
    ):
        raise ValueError("Arm G requires a finite nonnegative nominal reference objective and delta >= 0")

    stage = s3._parse_stage2_input(stage2_input)
    required = {
        code
        for code in s3.NUTRIENT_CODES
        if stage.rule_metadata.get(code, {}).get("planning_role") not in {"report_only", "exposure_reporting"}
    }
    effective_excluded: set[str] = set()
    if dietary_mode == "pure_vegetarian":
        for food in food_db:
            if food.dietary_type == "non_vegetarian":
                effective_excluded.add(food.food_id)

    eligible = [
        food for food in food_db
        if food.food_id not in effective_excluded and not required.intersection(food.unknown_nutrients)
    ]
    cat_limits, _ = s3._category_rules_for_mode(dietary_mode, allow_zero_dairy=False)
    required_cats = {cat for cat, (low, _) in cat_limits.items() if low > 0}
    missing_categories = sorted(required_cats - {food.category for food in eligible})
    if len(eligible) < s3.MIN_ACTIVE_DISHES or missing_categories:
        out = s3._failure_output("insufficient_nutrient_data", "Catalog lacks required documented categories.", metadata={})
        return {
            "accepted": False,
            "basket": [],
            "solver_status_code": None,
            "status_message": "insufficient_nutrient_data",
            "mip_gap": None,
            "mip_dual_bound": None,
            "optimality_status": "insufficient_nutrient_data",
            "incumbent_available": False,
            "selected_origin": None,
            "failure_code": "insufficient_nutrient_data",
            "solver_outcome_label": "insufficient_nutrient_data",
            "solve_wall_ms": 0.0,
            "solve_cpu_ms": 0.0,
            "variable_count": 0,
            "constraint_count": 0,
            "solver_objective": None,
            "nominal_objective_a": None,
            "nominal_reference": nominal_reference,
            "quality_delta": delta if arm_id == "arm_g_light_robust_adapted" else None,
            "quality_bound_limit": None,
            "raw_output": out.to_dict(),
        }

    s3._validate_catalog_categories(eligible, dietary_mode=dietary_mode, allow_zero_dairy=False)
    c, integrality, bounds, constraints, info = s3._make_sparse_constraints(
        eligible, stage, gamma=0.10, dietary_mode=dietary_mode, allow_zero_dairy=False
    )
    lower = bounds.lb.copy()
    upper = bounds.ub.copy()
    m = len(eligible)
    q0 = info["indices"]["q"]

    # Zero-slack invariant on active bounds
    for k, code in enumerate(s3.NUTRIENT_CODES):
        if code in required:
            upper[info["indices"]["e_plus"] + k] = 0.0
            upper[info["indices"]["e_minus"] + k] = 0.0

    # Shared continuous post-check linear rows (AMDR, Na/K, Fiber density)
    F = info["food_matrix"]  # shape [39, m]
    kcal = F[s3.NUTRIENT_INDEX["DR1TKCAL"]]
    extra_rows, extra_lower, extra_upper = [], [], []
    for code, factor, low, high in (
        ("DR1TPROT", 4, 0.10, 0.35),
        ("DR1TCARB", 4, 0.45, 0.65),
        ("DR1TTFAT", 9, 0.20, 0.35),
    ):
        nutrient = F[s3.NUTRIENT_INDEX[code]] * factor
        extra_rows.extend((low * kcal - nutrient, nutrient - high * kcal))
        extra_lower.extend((-np.inf, -np.inf))
        extra_upper.extend((0.0, 0.0))

    ratio = stage.baselines["DR1TSODI"] / (stage.baselines["DR1TPOTA"] + 1.0)
    extra_rows.append(F[s3.NUTRIENT_INDEX["DR1TSODI"]] - ratio * F[s3.NUTRIENT_INDEX["DR1TPOTA"]])
    extra_lower.append(-np.inf)
    extra_upper.append(ratio)

    extra_rows.append(0.014 * kcal - F[s3.NUTRIENT_INDEX["DR1TFIBE"]])
    extra_lower.append(-np.inf)
    extra_upper.append(0.0)

    nbase = len(c)
    base_objective = c.copy()
    extra = np.zeros((len(extra_rows), nbase), dtype=np.float64)
    extra[:, :m] = extra_rows
    A = sp_vstack((constraints.A, coo_matrix(extra)), format="csr")
    c_lb = np.r_[constraints.lb, np.asarray(extra_lower, dtype=np.float64)]
    c_ub = np.r_[constraints.ub, np.asarray(extra_upper, dtype=np.float64)]

    F_elig_mk = F.T  # shape [m, 39]
    canon_rules = extract_canonical_rules(stage2_input, F_elig_mk)
    hard_box_checks: list[tuple[np.ndarray, float]] = []
    quality_bound_limit: float | None = None

    if arm_id == "arm_b_nominal_target_aware":
        target_nutrients = tas.get_eligible_target_nutrients(stage, eligible)
        n_target = len(target_nutrients)
        n_dev = 2 * n_target
        dev_costs = [target_weight / tas.DAILY_REFERENCE_SCALES[code] for code in target_nutrients]
        c = np.r_[c, np.asarray(dev_costs, dtype=np.float64), np.asarray(dev_costs, dtype=np.float64)]
        integrality = np.r_[integrality, np.zeros(n_dev, dtype=np.int32)]
        lower = np.r_[lower, np.zeros(n_dev, dtype=np.float64)]
        upper = np.r_[upper, np.full(n_dev, np.inf, dtype=np.float64)]
        A = sp_hstack((A, coo_matrix((A.shape[0], n_dev))), format="csr")
        dev_rows = np.zeros((n_target, nbase + n_dev), dtype=np.float64)
        dev_rhs = np.zeros(n_target, dtype=np.float64)
        for j, code in enumerate(target_nutrients):
            k = s3.NUTRIENT_INDEX[code]
            dev_rows[j, :m] = F[k, :]
            dev_rows[j, nbase + j] = -1.0
            dev_rows[j, nbase + n_target + j] = 1.0
            dev_rhs[j] = float(stage.targets[code])
        A = sp_vstack((A, coo_matrix(dev_rows)), format="csr")
        c_lb = np.r_[c_lb, dev_rhs]
        c_ub = np.r_[c_ub, dev_rhs]

    elif arm_id in {
        "arm_c_margin_aware_robust",
        "arm_e_single_tier_u2",
        "arm_g_light_robust_adapted",
        "arm_h_multitier_without_bottleneck",
    }:
        tier_pairs: list[tuple[int, float, dict[str, Any]]] = []
        for r in canon_rules:
            if arm_id == "arm_e_single_tier_u2":
                tiers = (float(arm_e_energy_rho) if r["is_energy"] else float(arm_e_other_rho),)
            elif arm_id == "arm_g_light_robust_adapted":
                tiers = (ARM_D_ENERGY_RHO if r["is_energy"] else ARM_D_OTHER_RHO,)
            else:
                tiers = ENERGY_TIERS if r["is_energy"] else NON_ENERGY_TIERS
            for ell_idx, rho in enumerate(tiers):
                tier_pairs.append((ell_idx, float(rho), r))

        if arm_id in {"arm_g_light_robust_adapted", "arm_h_multitier_without_bottleneck"}:
            n_w = 0
        elif arm_id == "arm_e_single_tier_u2":
            n_w = 1
        else:
            n_w = 3

        n_sig = len(tier_pairs)
        n_add = n_w + n_sig
        w_costs = np.asarray(
            [lambda_base * (1.0 if arm_id == "arm_e_single_tier_u2" else tw) for tw in TIER_REL_WEIGHTS[:n_w]],
            dtype=np.float64,
        )
        sig_costs = np.asarray(
            [
                (
                    1.0
                    if arm_id == "arm_g_light_robust_adapted"
                    else lambda_base * (1.0 if arm_id == "arm_e_single_tier_u2" else TIER_REL_WEIGHTS[ell_idx]) * eta
                )
                for ell_idx, _, _ in tier_pairs
            ],
            dtype=np.float64,
        )

        if arm_id == "arm_g_light_robust_adapted":
            # Light Robustness minimizes ONLY linear normalized shortfall sum; J_A(q) is bounded instead.
            c[:nbase] = 0.0

        c = np.r_[c, w_costs, sig_costs]
        integrality = np.r_[integrality, np.zeros(n_add, dtype=np.int32)]
        lower = np.r_[lower, np.zeros(n_add, dtype=np.float64)]
        upper = np.r_[upper, np.full(n_add, np.inf, dtype=np.float64)]

        A = sp_hstack((A, coo_matrix((A.shape[0], n_add))), format="csr")
        rows_i: list[int] = []
        cols_j: list[int] = []
        vals_v: list[float] = []
        add_lb: list[float] = []
        add_ub: list[float] = []
        row_cnt = 0
        w0 = nbase
        sig0 = nbase + n_w

        for p_idx, (ell_idx, rho, r) in enumerate(tier_pairs):
            # (1) a_r^T q + rho_ell * d_u2_r^T q - S_r * sigma_{r,ell} <= b_r
            eff_a = r["a"] + rho * r["d_u2"]
            for i in range(m):
                v = float(eff_a[i])
                if v != 0.0:
                    rows_i.append(row_cnt)
                    cols_j.append(q0 + i)
                    vals_v.append(v)
            rows_i.append(row_cnt)
            cols_j.append(sig0 + p_idx)
            vals_v.append(-float(r["scale"]))
            add_lb.append(-np.inf)
            add_ub.append(float(r["b"]))
            row_cnt += 1

            # (2) Light Robustness explicit shortfall upper bound (Lusby et al. 2018 Eq. (4)):
            #     0 <= S_r * sigma_r <= rho_r * d_u2_r^T q  <=>  S_r * sigma_r - rho_r * d_u2_r^T q <= 0
            if arm_id == "arm_g_light_robust_adapted":
                for i in range(m):
                    dv = float(rho * r["d_u2"][i])
                    if dv != 0.0:
                        rows_i.append(row_cnt)
                        cols_j.append(q0 + i)
                        vals_v.append(-dv)
                rows_i.append(row_cnt)
                cols_j.append(sig0 + p_idx)
                vals_v.append(float(r["scale"]))
                add_lb.append(-np.inf)
                add_ub.append(0.0)
                row_cnt += 1

            # (3) sigma_{r,ell} - w_ell <= 0 when bottleneck epigraph active
            if n_w:
                rows_i.extend((row_cnt, row_cnt))
                cols_j.extend((sig0 + p_idx, w0 + ell_idx))
                vals_v.extend((1.0, -1.0))
                add_lb.append(-np.inf)
                add_ub.append(0.0)
                row_cnt += 1

        A_margin = coo_matrix((vals_v, (rows_i, cols_j)), shape=(row_cnt, nbase + n_add)).tocsr()
        A = sp_vstack((A, A_margin), format="csr")
        c_lb = np.r_[c_lb, np.asarray(add_lb, dtype=np.float64)]
        c_ub = np.r_[c_ub, np.asarray(add_ub, dtype=np.float64)]

        if arm_id == "arm_g_light_robust_adapted":
            quality_bound_limit = float(nominal_reference) + float(delta) * max(abs(float(nominal_reference)), 1.0)
            q_cost = np.r_[base_objective, np.zeros(n_add, dtype=np.float64)]
            A = sp_vstack((A, coo_matrix(q_cost.reshape(1, -1))), format="csr")
            c_lb = np.r_[c_lb, -np.inf]
            c_ub = np.r_[c_ub, quality_bound_limit]

    elif arm_id in {"arm_d_hard_box_4p5kcal_5pctnutr", "arm_f_hard_u2"}:
        box_mat = np.zeros((len(canon_rules), nbase), dtype=np.float64)
        box_ub = np.zeros(len(canon_rules), dtype=np.float64)
        for idx_r, r in enumerate(canon_rules):
            rho = ARM_D_ENERGY_RHO if r["is_energy"] else ARM_D_OTHER_RHO
            lhs = r["a"] + rho * r["d_u2" if arm_id == "arm_f_hard_u2" else "d_u1"]
            box_mat[idx_r, q0 : q0 + m] = lhs
            box_ub[idx_r] = float(r["b"])
            hard_box_checks.append((lhs.copy(), float(r["b"])))
        A = sp_vstack((A, coo_matrix(box_mat)), format="csr")
        c_lb = np.r_[c_lb, np.full(len(canon_rules), -np.inf, dtype=np.float64)]
        c_ub = np.r_[c_ub, box_ub]

    wall0 = time.perf_counter()
    cpu0 = time.process_time()
    result = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lower, upper),
        constraints=LinearConstraint(A, c_lb, c_ub),
        options={"time_limit": float(time_limit_sec), "mip_rel_gap": MIP_REL_GAP, "presolve": True, "disp": False},
    )
    wall_ms = round((time.perf_counter() - wall0) * 1000.0, 3)
    cpu_ms = round((time.process_time() - cpu0) * 1000.0, 3)

    status_code = int(result.status)
    inc_avail = result.x is not None
    raw_gap = getattr(result, "mip_gap", None)
    mip_gap = None if raw_gap is None or not math.isfinite(float(raw_gap)) else float(raw_gap)
    raw_dual = getattr(result, "mip_dual_bound", None)
    mip_dual_bound = None if raw_dual is None or not math.isfinite(float(raw_dual)) else float(raw_dual)
    opt_status = classify_optimality_status(status_code, mip_gap)

    candidates: list[tuple[str, np.ndarray]] = []
    if result.x is not None:
        q_raw = np.asarray(result.x[:m], dtype=np.float64)
        if np.isfinite(q_raw).all() and np.max(np.abs(q_raw - np.rint(q_raw))) <= 1e-5:
            candidates.append(("solver", np.rint(q_raw).astype(np.int64)))

    # Shared heuristic incumbent policy across arms (respecting hard-box & quality-bound guards)
    heur_q = s3._heuristic_incumbent(eligible, stage.energy_prescription["target_calories"])
    candidates.append(("heuristic", heur_q))

    accepted_record = None
    target_e = float(stage.energy_prescription["target_calories"])
    for origin, q_cand in candidates:
        if hard_box_checks and not all(
            float(lhs @ q_cand.astype(np.float64)) <= rhs + 1e-6 for lhs, rhs in hard_box_checks
        ):
            continue
        nom_obj_a = 0.10 * sum(eligible[i].selection_cost for i in range(m) if q_cand[i] > 0)
        nom_obj_a += (150.0 / max(target_e, 1.0)) * abs(float(kcal @ q_cand) - target_e)
        if quality_bound_limit is not None and nom_obj_a > quality_bound_limit + 1e-6:
            continue

        cand_out = s3._build_output_from_quantities(q_cand, eligible, stage, {})
        val = s3.validate_candidate(
            cand_out,
            food_db,
            stage2_input,
            excluded_ids=sorted(effective_excluded),
            locked_quantities=None,
            max_active_dishes=None,
            dietary_mode=dietary_mode,
        )
        if val["accepted"]:
            basket = [
                {"food_id": eligible[i].food_id, "food_name": eligible[i].name, "quantity": int(q_cand[i])}
                for i in range(m) if int(q_cand[i]) > 0
            ]
            accepted_record = {
                "accepted": True,
                "basket": basket,
                "solver_status_code": status_code,
                "status_message": str(result.message),
                "mip_gap": mip_gap,
                "mip_dual_bound": mip_dual_bound,
                "optimality_status": opt_status if origin == "solver" else "heuristic_fallback",
                "incumbent_available": inc_avail,
                "selected_origin": origin,
                "failure_code": None,
                "solver_outcome_label": classify_solver_outcome(True, status_code, inc_avail, origin, None),
                "solve_wall_ms": wall_ms,
                "solve_cpu_ms": cpu_ms,
                "variable_count": int(len(c)),
                "constraint_count": int(A.shape[0]),
                "solver_objective": float(result.fun) if origin == "solver" and result.fun is not None else None,
                "nominal_objective_a": float(nom_obj_a),
                "nominal_reference": float(nominal_reference) if nominal_reference is not None else None,
                "quality_delta": float(delta) if arm_id == "arm_g_light_robust_adapted" else None,
                "quality_bound_limit": float(quality_bound_limit) if quality_bound_limit is not None else None,
                "arm_e_energy_rho": float(arm_e_energy_rho) if arm_id == "arm_e_single_tier_u2" else None,
                "arm_e_other_rho": float(arm_e_other_rho) if arm_id == "arm_e_single_tier_u2" else None,
            }
            break

    if accepted_record is not None:
        return accepted_record

    fcode = "infeasible_active_rules" if status_code == 2 else "time_limit_or_no_valid_incumbent"
    return {
        "accepted": False,
        "basket": [],
        "solver_status_code": status_code,
        "status_message": str(result.message),
        "mip_gap": mip_gap,
        "mip_dual_bound": mip_dual_bound,
        "optimality_status": opt_status,
        "incumbent_available": inc_avail,
        "selected_origin": None,
        "failure_code": fcode,
        "solver_outcome_label": classify_solver_outcome(False, status_code, inc_avail, None, fcode),
        "solve_wall_ms": wall_ms,
        "solve_cpu_ms": cpu_ms,
        "variable_count": int(len(c)),
        "constraint_count": int(A.shape[0]),
        "solver_objective": None,
        "nominal_objective_a": None,
        "nominal_reference": float(nominal_reference) if nominal_reference is not None else None,
        "quality_delta": float(delta) if arm_id == "arm_g_light_robust_adapted" else None,
        "quality_bound_limit": float(quality_bound_limit) if quality_bound_limit is not None else None,
        "arm_e_energy_rho": float(arm_e_energy_rho) if arm_id == "arm_e_single_tier_u2" else None,
        "arm_e_other_rho": float(arm_e_other_rho) if arm_id == "arm_e_single_tier_u2" else None,
    }


def _extract_reference_telemetry(
    reference_record: dict[str, Any],
    food_db: Sequence[s3.FoodItem],
    stage2_input: dict[str, Any],
) -> tuple[float | None, dict[str, Any]]:
    if not reference_record.get("accepted"):
        return None, {
            "reference_accepted": False,
            "reference_nominal_objective": reference_record.get("solver_objective"),
            "independently_verified_reference_objective": None,
            "reference_solver_lower_bound": reference_record.get("mip_dual_bound"),
            "reference_optimality_status": reference_record.get("optimality_status")
            or classify_optimality_status(reference_record.get("solver_status_code"), reference_record.get("mip_gap")),
            "reference_status_code": reference_record.get("solver_status_code"),
            "reference_mip_gap": reference_record.get("mip_gap"),
            "reference_selected_origin": reference_record.get("selected_origin"),
            "reference_solve_wall_ms": float(reference_record.get("solve_wall_ms", 0.0)),
            "reference_solve_cpu_ms": float(reference_record.get("solve_cpu_ms", 0.0)),
            "reference_is_certified_optimal": False,
        }

    verified_obj = compute_nominal_objective_a(reference_record["basket"], food_db, stage2_input)
    st_code = reference_record.get("solver_status_code")
    origin = reference_record.get("selected_origin")
    gap = reference_record.get("mip_gap")
    is_cert_opt = bool(origin == "solver" and st_code == 0 and gap is not None and gap <= MIP_REL_GAP)
    return float(verified_obj), {
        "reference_accepted": True,
        "reference_nominal_objective": reference_record.get("solver_objective"),
        "independently_verified_reference_objective": float(verified_obj),
        "reference_solver_lower_bound": reference_record.get("mip_dual_bound"),
        "reference_optimality_status": reference_record.get("optimality_status")
        or classify_optimality_status(st_code, gap),
        "reference_status_code": st_code,
        "reference_mip_gap": gap,
        "reference_selected_origin": origin,
        "reference_solve_wall_ms": float(reference_record.get("solve_wall_ms", 0.0)),
        "reference_solve_cpu_ms": float(reference_record.get("solve_cpu_ms", 0.0)),
        "reference_is_certified_optimal": is_cert_opt,
    }


def solve_e4_case(
    stage2_input: dict[str, Any],
    food_db: Sequence[s3.FoodItem],
    dietary_mode: str,
    arm_id: str,
    *,
    lambda_base: float = FROZEN_ARM_C_LAMBDA,
    eta: float = FROZEN_ARM_C_ETA,
    arm_e_energy_rho: float = ARM_D_ENERGY_RHO,
    arm_e_other_rho: float = ARM_D_OTHER_RHO,
    delta: float = 0.05,
    time_limit_sec: float = TIME_LIMIT_SEC,
    reference_time_limit_sec: float | None = None,
    reference_bundle: dict[str, Any] | None = None,
    budget_mode: str = "per_solve_equal",
) -> dict[str, Any]:
    """Count every MILP invocation and track complete G reference telemetry."""
    t0 = time.perf_counter()
    ref_tl = float(time_limit_sec if reference_time_limit_sec is None else reference_time_limit_sec)
    reference_obj: float | None = None
    reference_record: dict[str, Any] | None = None
    ref_telemetry: dict[str, Any] = {}

    if arm_id == "arm_g_light_robust_adapted":
        binding = catalog_and_case_fingerprint(stage2_input, food_db, dietary_mode)
        if reference_bundle is not None and reference_bundle.get("input_fingerprint") != binding:
            raise ValueError("nominal reference belongs to a different case/catalog/mode")
        if reference_bundle is not None:
            reference_record = reference_bundle
        else:
            reference_record = solve_e4_arm(
                stage2_input, food_db, dietary_mode, "arm_a_nominal_current", time_limit_sec=ref_tl
            )
            reference_record["input_fingerprint"] = binding

        reference_obj, ref_telemetry = _extract_reference_telemetry(reference_record, food_db, stage2_input)
        if reference_obj is None:
            ref_wall = float(ref_telemetry["reference_solve_wall_ms"])
            return {
                "accepted": False,
                "basket": [],
                "solver_status_code": reference_record.get("solver_status_code"),
                "status_message": "nominal_reference_unavailable",
                "mip_gap": None,
                "mip_dual_bound": None,
                "optimality_status": ref_telemetry["reference_optimality_status"],
                "incumbent_available": False,
                "selected_origin": None,
                "failure_code": "nominal_reference_unavailable",
                "solver_outcome_label": "nominal_reference_unavailable",
                "solve_wall_ms": 0.0,
                "solve_cpu_ms": 0.0,
                "robust_solve_wall_ms": 0.0,
                "robust_solve_cpu_ms": 0.0,
                "total_solver_wall_ms_including_ref": ref_wall,
                "total_wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "variable_count": 0,
                "constraint_count": 0,
                "solver_objective": None,
                "nominal_objective_a": None,
                "milp_call_count": 0 if reference_bundle is not None else 1,
                "reference_reused": reference_bundle is not None,
                "reference_record": reference_record,
                "reference_objective": None,
                "budget_mode": budget_mode,
                "configured_ref_budget_s": ref_tl,
                "configured_robust_budget_s": float(time_limit_sec),
                **ref_telemetry,
            }

    out = solve_e4_arm(
        stage2_input,
        food_db,
        dietary_mode,
        arm_id,
        time_limit_sec=float(time_limit_sec),
        lambda_base=lambda_base,
        eta=eta,
        arm_e_energy_rho=arm_e_energy_rho,
        arm_e_other_rho=arm_e_other_rho,
        nominal_reference=reference_obj,
        delta=delta,
    )
    ref_wall = float(ref_telemetry.get("reference_solve_wall_ms", 0.0))
    rob_wall = float(out["solve_wall_ms"])
    rob_cpu = float(out["solve_cpu_ms"])
    out["robust_solve_wall_ms"] = rob_wall
    out["robust_solve_cpu_ms"] = rob_cpu
    out["total_solver_wall_ms_including_ref"] = round(ref_wall + rob_wall, 3)
    out["milp_call_count"] = (1 if reference_bundle is not None else 2) if reference_record is not None else 1
    out["reference_record"] = reference_record
    out["reference_objective"] = reference_obj
    out["reference_reused"] = reference_bundle is not None
    out["budget_mode"] = budget_mode
    out["configured_ref_budget_s"] = ref_tl if arm_id == "arm_g_light_robust_adapted" else None
    out["configured_robust_budget_s"] = float(time_limit_sec)
    out["total_wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    out.update(ref_telemetry)
    return out


def solve_g_delta_grid_case(
    stage2_input: dict[str, Any],
    food_db: Sequence[s3.FoodItem],
    dietary_mode: str,
    deltas: Sequence[float] = (0.05, 0.10, 0.20),
    time_limit_sec: float = TIME_LIMIT_SEC,
    reference_time_limit_sec: float | None = None,
    budget_mode: str = "per_solve_equal",
    shared_reference_bundle: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Calibration helper: one counted reference solve shared cleanly across G delta calls."""
    if not deltas or any(float(d) < 0 for d in deltas):
        raise ValueError("invalid G calibration grid")
    outputs: list[dict[str, Any]] = []
    first = solve_e4_case(
        stage2_input,
        food_db,
        dietary_mode,
        "arm_g_light_robust_adapted",
        delta=float(deltas[0]),
        time_limit_sec=float(time_limit_sec),
        reference_time_limit_sec=reference_time_limit_sec,
        reference_bundle=shared_reference_bundle,
        budget_mode=budget_mode,
    )
    outputs.append(first)
    reference = first.get("reference_record")
    if reference is None or not reference.get("accepted"):
        return outputs
    for d in deltas[1:]:
        outputs.append(
            solve_e4_case(
                stage2_input,
                food_db,
                dietary_mode,
                "arm_g_light_robust_adapted",
                delta=float(d),
                time_limit_sec=float(time_limit_sec),
                reference_time_limit_sec=reference_time_limit_sec,
                reference_bundle=reference,
                budget_mode=budget_mode,
            )
        )
    expected_calls = len(outputs) if shared_reference_bundle is not None else (len(outputs) + 1)
    assert sum(int(x["milp_call_count"]) for x in outputs) == expected_calls
    return outputs
