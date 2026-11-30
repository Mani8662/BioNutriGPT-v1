"""Unified Stage 3 MILP Solver Suite for Experiment 3 (Arms A, B, C).

Reuses frozen Experiment 2 Arm C parameters (lambda_base=100.0, eta=0.25) with zero re-tuning.
Supports variable time budgets (2s, 5s, 10s), policy food exclusions, allow_zero_dairy,
pre-MILP structural category checks, memory telemetry (tracemalloc + Windows WorkingSet),
binary/continuous variable breakdowns, and end-to-end time_to_verified_solution_ms.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes
import math
import sys
import time
import tracemalloc
from typing import Any, Mapping, Sequence
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, csr_matrix, diags as sp_diags, hstack as sp_hstack, vstack as sp_vstack

EXP_DIR = Path(__file__).resolve().parent
LESS_DATA_ROOT = EXP_DIR.parents[3]

for sub in ("Stage 2", "Stage 3", "research/Stage 3/scripts"):
    p = str(LESS_DATA_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import stage3_milp_solver as s3  # noqa: E402
import stage3_target_aware_solver as tas  # noqa: E402
from exp3_independent_verifier import (  # noqa: E402
    HISTORICAL_L1_TARGET_SCALES,
    check_structural_category_feasibility,
    compute_analytical_radii,
    extract_canonical_rules_exact_u2,
    validate_basket_scalar,
)

MIP_REL_GAP = 0.01
ENERGY_TIERS = (0.025, 0.045)
NON_ENERGY_TIERS = (0.025, 0.050, 0.080)
TIER_REL_WEIGHTS = (0.50, 0.35, 0.15)
FROZEN_EXP2_LAMBDA_BASE = 100.0
FROZEN_EXP2_ETA = 0.25


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.wintypes.DWORD),
        ("PageFaultCount", ctypes.wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


_K32 = ctypes.WinDLL("kernel32", use_last_error=True)
_K32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
_PSAPI = ctypes.WinDLL("psapi", use_last_error=True)
_PSAPI.GetProcessMemoryInfo.argtypes = [
    ctypes.wintypes.HANDLE,
    ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
    ctypes.wintypes.DWORD,
]
_PSAPI.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL


def get_process_memory_mb() -> tuple[float | None, float | None]:
    """Return (WorkingSetSize_MB, PeakWorkingSetSize_MB) on Windows."""
    try:
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        if _PSAPI.GetProcessMemoryInfo(_K32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return (
                round(pmc.WorkingSetSize / (1024.0 * 1024.0), 4),
                round(pmc.PeakWorkingSetSize / (1024.0 * 1024.0), 4),
            )
    except Exception:
        pass
    return None, None


def food_rows_to_food_items(food_rows: Sequence[Mapping[str, Any]]) -> list[s3.FoodItem]:
    """Convert raw catalog JSON dicts into stage3_milp_solver.FoodItem objects without coercing metadata."""
    items: list[s3.FoodItem] = []
    for row in food_rows:
        unk = tuple(str(x) for x in row.get("unknown_nutrients", []))
        nps_raw = row.get("nutrients_per_serving", {})
        # Unknown nutrients remain listed cleanly in unknown_nutrients; zero fallback in dict never used at solve time
        nps = {
            c: (0.0 if c in unk or nps_raw.get(c) is None else float(nps_raw[c]))
            for c in s3.NUTRIENT_CODES
        }
        items.append(
            s3.FoodItem(
                food_id=str(row["food_id"]),
                name=str(row["name"]),
                category=str(row["category"]),
                serving_unit=str(row.get("serving_unit", "")),
                serving_weight_g=float(row["serving_weight_g"]),
                nutrients_per_serving=nps,
                selection_cost=float(row.get("selection_cost", 1.0)),
                data_source=str(row.get("data_source", "")),
                dietary_type=str(row.get("dietary_type", "pure_vegetarian")),
                unknown_nutrients=unk,
            )
        )
    return items


def classify_solver_outcome(
    accepted: bool,
    status_code: int | None,
    incumbent_available: bool,
    failure_code: str | None,
) -> str:
    if accepted:
        if status_code == 0:
            return "verified_valid_within_1pct_gap"
        if status_code == 1:
            return "verified_valid_time_limit_incumbent"
        return "verified_valid_other_status"
    if failure_code and (
        failure_code.startswith("category_rule_infeasible")
        or failure_code.startswith("insufficient_nutrient_data")
    ):
        return failure_code.split(":")[0]
    if status_code == 2 or failure_code == "infeasible_active_rules":
        return "solver_reported_infeasible"
    if status_code == 1 and not incumbent_available:
        return "timeout_unresolved_no_plan"
    if status_code == 1 and incumbent_available:
        return "timeout_invalid_incumbent"
    return str(failure_code or "other_failure")


def solve_exp3_arm(
    stage2_input: dict[str, Any],
    food_rows: Sequence[Mapping[str, Any]],
    food_items: Sequence[s3.FoodItem],
    dietary_mode: str,
    arm_id: str,
    *,
    time_limit_sec: float = 5.0,
    policy: str = "standard",
    allow_zero_dairy: bool = False,
    target_weight: float = 1.0,
    lambda_base: float = FROZEN_EXP2_LAMBDA_BASE,
    eta: float = FROZEN_EXP2_ETA,
    measure_tracemalloc: bool = True,
) -> dict[str, Any]:
    """Solve single Stage 3 MILP under Arm A, B, or C with matched nominal polytope X_MILP."""
    t_total_start = time.perf_counter()
    valid_arms = {
        "arm_a_nominal_current",
        "arm_b_nominal_target_aware",
        "arm_c_exp2_margin_robust",
    }
    if arm_id not in valid_arms:
        raise ValueError(f"Unknown arm_id: {arm_id!r}")

    # Pre-MILP structural & policy check (distinct from solver mathematical infeasibility!)
    ok_struct, struct_errs, policy_excl = check_structural_category_feasibility(
        food_rows, stage2_input, dietary_mode, policy=policy, allow_zero_dairy=allow_zero_dairy
    )
    if not ok_struct:
        fcode = struct_errs[0]
        total_ms = (time.perf_counter() - t_total_start) * 1000.0
        ws_mb, peak_ws_mb = get_process_memory_mb()
        return {
            "accepted": False,
            "nominal_valid": False,
            "validation_errors": struct_errs,
            "basket": [],
            "solver_status_code": None,
            "status_message": fcode,
            "mip_gap": None,
            "incumbent_available": False,
            "hit_budget_timeout": False,
            "timeout_without_incumbent": False,
            "failure_code": fcode,
            "solver_outcome_label": classify_solver_outcome(False, None, False, fcode),
            "solve_wall_ms": 0.0,
            "solve_cpu_ms": 0.0,
            "time_to_verified_solution_ms": round(total_ms, 4),
            "variable_count": 0,
            "binary_variable_count": 0,
            "integer_serving_variable_count": 0,
            "continuous_variable_count": 0,
            "constraint_count": 0,
            "eligible_food_count": 0,
            "presolve_enabled": True,
            "presolve_reduced_dims_exposed": False,
            "tracemalloc_peak_mb": 0.0,
            "process_working_set_mb": ws_mb,
            "process_peak_working_set_mb": peak_ws_mb,
            "dish_count": 0,
            "total_servings": 0,
            "l1_target_error": None,
            "rho_min_u1": None,
            "rho_min_u2": None,
            "bottleneck_u1_rule": None,
            "bottleneck_u2_rule": None,
        }

    stage = s3._parse_stage2_input(stage2_input)
    required = {
        code
        for code in s3.NUTRIENT_CODES
        if stage.rule_metadata.get(code, {}).get("planning_role") not in {"report_only", "exposure_reporting"}
    }
    eligible = [
        food
        for food in food_items
        if food.food_id not in policy_excl and not required.intersection(food.unknown_nutrients)
    ]
    eligible_rows = [
        r for r in food_rows if str(r["food_id"]) not in policy_excl and not required.intersection(r.get("unknown_nutrients", []))
    ]
    s3._validate_catalog_categories(eligible, dietary_mode=dietary_mode, allow_zero_dairy=allow_zero_dairy)

    if measure_tracemalloc and not tracemalloc.is_tracing():
        tracemalloc.start()
        started_tm = True
    else:
        started_tm = False
        if measure_tracemalloc:
            tracemalloc.reset_peak()

    c, integrality, bounds, constraints, info = s3._make_sparse_constraints(
        eligible, stage, gamma=0.10, dietary_mode=dietary_mode, allow_zero_dairy=allow_zero_dairy
    )
    lower = bounds.lb.copy()
    upper = bounds.ub.copy()
    m = len(eligible)
    q0 = info["indices"]["q"]

    # Zero-slack invariant on active rules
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

    F_elig_mk = F.T
    canon_rules = extract_canonical_rules_exact_u2(stage2_input, F_elig_mk)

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

    elif arm_id == "arm_c_exp2_margin_robust":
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

        w0 = nbase
        sig0 = nbase + n_w
        Q_dense = np.vstack([r["a"] + rho * r["d_u2"] for _, rho, r in tier_pairs])  # [n_sig, m]
        scales_vec = np.asarray([-float(r["scale"]) for _, _, r in tier_pairs], dtype=np.float64)
        b_vec = np.asarray([float(r["b"]) for _, _, r in tier_pairs], dtype=np.float64)
        ell_vec = np.asarray([ell_idx for ell_idx, _, _ in tier_pairs], dtype=np.int64)

        # Interleave row blocks cleanly (tier block then epigraph block; exact same constraint set)
        blk1_q = csr_matrix(Q_dense)
        blk1_left = coo_matrix((n_sig, q0), dtype=np.float64)
        blk1_mid = coo_matrix((n_sig, w0 - (q0 + m)), dtype=np.float64)
        blk1_w = coo_matrix((n_sig, n_w), dtype=np.float64)
        blk1_sig = sp_diags(scales_vec, format="csr")
        row_blk1 = sp_hstack((blk1_left, blk1_q, blk1_mid, blk1_w, blk1_sig), format="csr")

        sig_indices = np.arange(n_sig, dtype=np.int64)
        blk2_data = np.concatenate((np.ones(n_sig, dtype=np.float64), np.full(n_sig, -1.0, dtype=np.float64)))
        blk2_rows = np.concatenate((sig_indices, sig_indices))
        blk2_cols = np.concatenate((sig0 + sig_indices, w0 + ell_vec))
        row_blk2 = coo_matrix((blk2_data, (blk2_rows, blk2_cols)), shape=(n_sig, nbase + n_add)).tocsr()

        A = sp_vstack((A, row_blk1, row_blk2), format="csr")
        c_lb = np.r_[c_lb, np.full(n_sig, -np.inf, dtype=np.float64), np.full(n_sig, -np.inf, dtype=np.float64)]
        c_ub = np.r_[c_ub, b_vec, np.zeros(n_sig, dtype=np.float64)]

    n_vars = len(c)
    n_cons = int(A.shape[0])
    # Binary indicator z variables are m (from z0=m to 2*m), integer serving q are m (0..m), remainder continuous
    n_binary = m
    n_int_serv = m
    n_cont = n_vars - n_binary - n_int_serv

    t_w0 = time.perf_counter()
    t_c0 = time.process_time()
    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lower, upper),
        constraints=LinearConstraint(A, c_lb, c_ub),
        options={
            "time_limit": float(time_limit_sec),
            "mip_rel_gap": MIP_REL_GAP,
            "presolve": True,
            "disp": False,
        },
    )
    solve_wall_ms = (time.perf_counter() - t_w0) * 1000.0
    solve_cpu_ms = (time.process_time() - t_c0) * 1000.0

    if measure_tracemalloc:
        _, peak_bytes = tracemalloc.get_traced_memory()
        peak_tm_mb = round(peak_bytes / (1024.0 * 1024.0), 4)
        if started_tm:
            tracemalloc.stop()
    else:
        peak_tm_mb = None
    ws_mb, peak_ws_mb = get_process_memory_mb()

    incumbent_available = res.x is not None and len(res.x) >= q0 + m and bool(np.all(np.isfinite(res.x[: q0 + m])))
    mip_gap = float(getattr(res, "mip_gap")) if getattr(res, "mip_gap", None) is not None and math.isfinite(float(getattr(res, "mip_gap"))) else None
    status_code = int(res.status) if res.status is not None else None
    status_msg = str(getattr(res, "message", ""))

    basket: list[dict[str, Any]] = []
    q_elig = np.zeros(m, dtype=np.float64)
    nominal_valid = False
    val_errors: list[str] = ["no_incumbent"] if not incumbent_available else []
    radii: dict[str, Any] = {"rho_min_u1": None, "rho_min_u2": None, "bottleneck_u1_rule": None, "bottleneck_u2_rule": None}
    l1_err: float | None = None

    if incumbent_available:
        q_raw = np.asarray(res.x[q0 : q0 + m], dtype=np.float64)
        q_int = np.rint(q_raw).astype(int)
        for i, qty in enumerate(q_int):
            if qty >= 1:
                basket.append({"food_id": eligible[i].food_id, "quantity": int(qty)})
                q_elig[i] = float(qty)
        nominal_valid, val_errors, totals = validate_basket_scalar(
            basket,
            food_rows,
            stage2_input,
            dietary_mode,
            allow_zero_dairy=allow_zero_dairy,
            policy=policy,
            check_structural=True,
        )
        if nominal_valid:
            radii = compute_analytical_radii(q_elig, canon_rules)
            # Compute conditional mean normalized L1 error vs Stage 2 targets
            t_errs = []
            for code in required:
                tgt = stage.targets.get(code)
                if tgt is not None and totals.get(code) is not None:
                    sc = HISTORICAL_L1_TARGET_SCALES.get(code, 1.0)
                    t_errs.append(abs(float(totals[code]) - float(tgt)) / max(float(sc), 1e-6))
            if t_errs:
                l1_err = round(float(np.mean(t_errs)), 6)

    failure_code = None if nominal_valid else ("infeasible_active_rules" if status_code == 2 else (val_errors[0] if val_errors else "solver_failed"))
    outcome_label = classify_solver_outcome(nominal_valid, status_code, incumbent_available, failure_code)
    total_verified_ms = (time.perf_counter() - t_total_start) * 1000.0

    return {
        "accepted": bool(nominal_valid),
        "nominal_valid": bool(nominal_valid),
        "validation_errors": val_errors,
        "basket": basket,
        "solver_status_code": status_code,
        "status_message": status_msg,
        "mip_gap": mip_gap,
        "incumbent_available": bool(incumbent_available),
        "hit_budget_timeout": bool(status_code == 1),
        "timeout_without_incumbent": bool(status_code == 1 and not incumbent_available),
        "failure_code": failure_code,
        "solver_outcome_label": outcome_label,
        "solve_wall_ms": round(solve_wall_ms, 4),
        "solve_cpu_ms": round(solve_cpu_ms, 4),
        "time_to_verified_solution_ms": round(total_verified_ms, 4),
        "variable_count": n_vars,
        "binary_variable_count": n_binary,
        "integer_serving_variable_count": n_int_serv,
        "continuous_variable_count": n_cont,
        "constraint_count": n_cons,
        "eligible_food_count": m,
        "presolve_enabled": True,
        "presolve_reduced_dims_exposed": False,
        "tracemalloc_peak_mb": peak_tm_mb,
        "process_working_set_mb": ws_mb,
        "process_peak_working_set_mb": peak_ws_mb,
        "dish_count": len(basket),
        "total_servings": int(sum(x["quantity"] for x in basket)),
        "l1_target_error": l1_err,
        **radii,
    }
