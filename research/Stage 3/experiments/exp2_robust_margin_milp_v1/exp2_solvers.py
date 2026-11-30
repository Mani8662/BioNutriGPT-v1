"""Unified Stage 3 MILP Solver Suite for Experiment 2 (Arms A, B, C, D).

All arms use identical X_MILP nominal polytope, food_composition_cooked_sourced.json (49 foods),
and SciPy/HiGHS options: time_limit=5.0, mip_rel_gap=0.01, presolve=True, disp=False.
Logs wall_ms, cpu_ms, mip_gap, solver_status_code, status_message, and origin strictly.
Production Stage 3 files remain untouched.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, hstack as sp_hstack, vstack as sp_vstack

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[3]

for sub in ("Stage 2", "Stage 3", "research/Stage 3/scripts"):
    p = str(REPO_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import stage3_milp_solver as s3  # noqa: E402
import stage3_target_aware_solver as tas  # noqa: E402
from exp2_independent_verifier import extract_canonical_rules  # noqa: E402

TIME_LIMIT_SEC = 5.0
MIP_REL_GAP = 0.01
ENERGY_TIERS = (0.025, 0.045)
NON_ENERGY_TIERS = (0.025, 0.050, 0.080)
TIER_REL_WEIGHTS = (0.50, 0.35, 0.15)
ARM_D_ENERGY_RHO = 0.045
ARM_D_OTHER_RHO = 0.050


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
    if failure_code in ("insufficient_nutrient_data", "conflicting_revision_constraints", "locked_food_unavailable"):
        return failure_code
    if status_code == 2 or failure_code == "infeasible_active_rules":
        return "solver_reported_infeasible"
    if status_code == 1 and not incumbent_available:
        return "timeout_unresolved_no_plan"
    if status_code == 1 and incumbent_available:
        return "timeout_invalid_incumbent"
    return str(failure_code or "other_failure")


def solve_exp2_arm(
    stage2_input: dict[str, Any],
    food_db: Sequence[s3.FoodItem],
    dietary_mode: str,
    arm_id: str,
    *,
    time_limit_sec: float = TIME_LIMIT_SEC,
    target_weight: float = 1.0,
    lambda_base: float = 50.0,
    eta: float = 0.10,
) -> dict[str, Any]:
    """Solve single Stage 3 plan under Arm A, B, C, or D with matched nominal polytope X_MILP."""
    valid_arms = {
        "arm_a_nominal_current",
        "arm_b_nominal_target_aware",
        "arm_c_margin_aware_robust",
        "arm_d_hard_box_4p5kcal_5pctnutr",
    }
    if arm_id not in valid_arms:
        raise ValueError(f"Unknown arm_id: {arm_id!r}")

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
            "incumbent_available": False,
            "selected_origin": None,
            "failure_code": "insufficient_nutrient_data",
            "solver_outcome_label": "insufficient_nutrient_data",
            "solve_wall_ms": 0.0,
            "solve_cpu_ms": 0.0,
            "variable_count": 0,
            "constraint_count": 0,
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
    extra = np.zeros((len(extra_rows), nbase), dtype=np.float64)
    extra[:, :m] = extra_rows
    A = sp_vstack((constraints.A, coo_matrix(extra)), format="csr")
    c_lb = np.r_[constraints.lb, np.asarray(extra_lower, dtype=np.float64)]
    c_ub = np.r_[constraints.ub, np.asarray(extra_upper, dtype=np.float64)]

    # Canonical continuous rules for Arm C and Arm D
    F_elig_mk = F.T  # shape [m, 39]
    canon_rules = extract_canonical_rules(stage2_input, F_elig_mk)
    hard_box_checks: list[tuple[np.ndarray, float]] = []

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

    elif arm_id == "arm_c_margin_aware_robust":
        # Variables added: w_0, w_1, w_2 (3 bottleneck epigraphs) + sigma_{r,ell} >= 0
        tier_pairs: list[tuple[int, float, dict[str, Any]]] = []
        for r in canon_rules:
            tiers = ENERGY_TIERS if r["is_energy"] else NON_ENERGY_TIERS
            for ell_idx, rho in enumerate(tiers):
                tier_pairs.append((ell_idx, float(rho), r))

        n_w = 3
        n_sig = len(tier_pairs)
        n_add = n_w + n_sig
        w_costs = np.asarray([lambda_base * tw for tw in TIER_REL_WEIGHTS], dtype=np.float64)
        sig_costs = np.asarray([lambda_base * TIER_REL_WEIGHTS[ell_idx] * eta for ell_idx, _, _ in tier_pairs], dtype=np.float64)

        c = np.r_[c, w_costs, sig_costs]
        integrality = np.r_[integrality, np.zeros(n_add, dtype=np.int32)]
        lower = np.r_[lower, np.zeros(n_add, dtype=np.float64)]
        upper = np.r_[upper, np.full(n_add, np.inf, dtype=np.float64)]

        A = sp_hstack((A, coo_matrix((A.shape[0], n_add))), format="csr")
        # Build 2 constraints per (r, ell):
        # (1) a_r^T q + rho_ell * d_u2_r^T q - S_r * sigma_{r,ell} <= b_r
        # (2) sigma_{r,ell} - w_ell <= 0
        rows_i: list[int] = []
        cols_j: list[int] = []
        vals_v: list[float] = []
        add_lb: list[float] = []
        add_ub: list[float] = []
        row_cnt = 0
        w0 = nbase
        sig0 = nbase + n_w

        for p_idx, (ell_idx, rho, r) in enumerate(tier_pairs):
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

            # sigma - w_ell <= 0
            rows_i.append(row_cnt)
            cols_j.append(sig0 + p_idx)
            vals_v.append(1.0)
            rows_i.append(row_cnt)
            cols_j.append(w0 + ell_idx)
            vals_v.append(-1.0)
            add_lb.append(-np.inf)
            add_ub.append(0.0)
            row_cnt += 1

        A_margin = coo_matrix((vals_v, (rows_i, cols_j)), shape=(row_cnt, nbase + n_add)).tocsr()
        A = sp_vstack((A, A_margin), format="csr")
        c_lb = np.r_[c_lb, np.asarray(add_lb, dtype=np.float64)]
        c_ub = np.r_[c_ub, np.asarray(add_ub, dtype=np.float64)]

    elif arm_id == "arm_d_hard_box_4p5kcal_5pctnutr":
        box_mat = np.zeros((len(canon_rules), nbase), dtype=np.float64)
        box_ub = np.zeros(len(canon_rules), dtype=np.float64)
        for idx_r, r in enumerate(canon_rules):
            rho = ARM_D_ENERGY_RHO if r["is_energy"] else ARM_D_OTHER_RHO
            lhs = r["a"] + rho * r["d_u1"]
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

    candidates: list[tuple[str, np.ndarray]] = []
    if result.x is not None:
        q_raw = np.asarray(result.x[:m], dtype=np.float64)
        if np.isfinite(q_raw).all() and np.max(np.abs(q_raw - np.rint(q_raw))) <= 1e-5:
            candidates.append(("solver", np.rint(q_raw).astype(np.int64)))

    # Maintain identical _heuristic_incumbent fallback policy across arms (respecting Arm D hard box)
    heur_q = s3._heuristic_incumbent(eligible, stage.energy_prescription["target_calories"])
    if arm_id == "arm_d_hard_box_4p5kcal_5pctnutr":
        if all(float(lhs @ heur_q.astype(np.float64)) <= rhs + 1e-6 for lhs, rhs in hard_box_checks):
            candidates.append(("heuristic", heur_q))
    else:
        candidates.append(("heuristic", heur_q))

    accepted_record = None
    for origin, q_cand in candidates:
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
            # Strictly evaluate MILP objective cleanly if solver candidate won
            accepted_record = {
                "accepted": True,
                "basket": basket,
                "solver_status_code": status_code,
                "status_message": str(result.message),
                "mip_gap": mip_gap,
                "incumbent_available": inc_avail,
                "selected_origin": origin,
                "failure_code": None,
                "solver_outcome_label": classify_solver_outcome(True, status_code, inc_avail, origin, None),
                "solve_wall_ms": wall_ms,
                "solve_cpu_ms": cpu_ms,
                "variable_count": int(len(c)),
                "constraint_count": int(A.shape[0]),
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
        "incumbent_available": inc_avail,
        "selected_origin": None,
        "failure_code": fcode,
        "solver_outcome_label": classify_solver_outcome(False, status_code, inc_avail, None, fcode),
        "solve_wall_ms": wall_ms,
        "solve_cpu_ms": cpu_ms,
        "variable_count": int(len(c)),
        "constraint_count": int(A.shape[0]),
    }
