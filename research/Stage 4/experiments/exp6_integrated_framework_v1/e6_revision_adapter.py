"""E6-only read-only Stage 3/E3 matrix adapter. Construction never calls milp."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
import sys
import numpy as np
from scipy.optimize import Bounds, LinearConstraint
from scipy.sparse import coo_matrix, hstack, vstack
from e6_contracts import Restrictions

ROOT = Path(__file__).resolve().parents[4]
S3_DIR = ROOT / "Stage 3"
E3_DIR = ROOT / "research/Stage 3/experiments/exp3_catalog_scalability_v1"


def _historical_modules():
    for path in (S3_DIR, E3_DIR):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    previous = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        import stage3_milp_solver as s3
        import exp3_independent_verifier as e3v
    finally:
        sys.dont_write_bytecode = previous
    return s3, e3v


@dataclass(frozen=True)
class RevisionMatrix:
    c: np.ndarray
    integrality: np.ndarray
    bounds: Bounds
    constraints: LinearConstraint
    food_ids: tuple[str, ...]
    excluded_previous_change_constant: float
    optimizer: str


def build_revision_matrix(stage2_input: Mapping[str, Any], catalog: Sequence[Any],
                          restrictions: Restrictions, previous: Mapping[str, int],
                          allergies: frozenset[str], optimizer: str) -> RevisionMatrix:
    """Replicate frozen nominal revision base; add frozen C epigraph when assigned."""
    if optimizer not in {"nominal", "robust_C"}:
        raise ValueError("unknown optimizer")
    s3, e3v = _historical_modules()
    stage = s3._parse_stage2_input(stage2_input)
    active = {code for code in s3.NUTRIENT_CODES if
              stage.rule_metadata.get(code, {}).get("planning_role") not in
              {"report_only", "exposure_reporting"}}
    if any(type(v) is not int or not 0 <= v <= 3 for v in previous.values()):
        raise ValueError("invalid previous quantities")
    eligible = []
    for food in catalog:
        if (food.food_id in restrictions.excluded or
                restrictions.excluded_ingredients.intersection(food.ingredient_codes) or
                (restrictions.dietary_mode == "pure_vegetarian" and
                 food.dietary_type == "non_vegetarian") or
                active.intersection(food.unknown_nutrients) or
                allergies.intersection((food.allergen_info or {}).get("known_allergens", []))):
            continue
        eligible.append(food)
    ids = tuple(food.food_id for food in eligible)
    if len(ids) != len(set(ids)) or any(fid not in ids for fid, q in restrictions.locked if q > 0):
        raise ValueError("duplicate catalog ID or unavailable positive lock")
    if len(eligible) < s3.MIN_ACTIVE_DISHES:
        raise ValueError("insufficient eligible foods")
    excluded_dairy = [food for food in catalog if food.category == "dairy" and
                      food.food_id not in ids and not active.intersection(food.unknown_nutrients)]
    all_dairy = [food for food in catalog if food.category == "dairy" and
                 not active.intersection(food.unknown_nutrients)]
    allow_zero_dairy = bool(all_dairy) and len(excluded_dairy) == len(all_dairy)
    s3._validate_catalog_categories(eligible, dietary_mode=restrictions.dietary_mode,
                                     allow_zero_dairy=allow_zero_dairy)
    c, integrality, bounds, base, info = s3._make_sparse_constraints(
        eligible, stage, gamma=.10, dietary_mode=restrictions.dietary_mode,
        allow_zero_dairy=allow_zero_dairy)
    lower, upper = bounds.lb.copy(), bounds.ub.copy()
    m = len(eligible)
    for k, code in enumerate(s3.NUTRIENT_CODES):
        if code in active:
            upper[info["indices"]["e_plus"] + k] = 0.
            upper[info["indices"]["e_minus"] + k] = 0.
    for i, food in enumerate(eligible):
        lock = dict(restrictions.locked).get(food.food_id)
        if lock is not None:
            lower[i] = upper[i] = lock
            lower[m + i] = upper[m + i] = float(lock > 0)
        if food.food_id in restrictions.preferred:
            c[m + i] = max(0., c[m + i] - .08)
    F = info["food_matrix"]
    kcal = F[s3.NUTRIENT_INDEX["DR1TKCAL"]]
    rows = []
    for code, factor, lo, hi in (
            ("DR1TPROT", 4., .10, .35), ("DR1TCARB", 4., .45, .65),
            ("DR1TTFAT", 9., .20, .35)):
        macro = F[s3.NUTRIENT_INDEX[code]] * factor
        rows.extend((lo * kcal - macro, macro - hi * kcal))
    ratio = stage.baselines["DR1TSODI"] / (stage.baselines["DR1TPOTA"] + 1.)
    rows.append(F[s3.NUTRIENT_INDEX["DR1TSODI"]] -
                ratio * F[s3.NUTRIENT_INDEX["DR1TPOTA"]])
    rows.append(.014 * kcal - F[s3.NUTRIENT_INDEX["DR1TFIBE"]])
    block = np.zeros((len(rows), len(c)))
    block[:, :m] = rows
    A = vstack((base.A, coo_matrix(block)), format="csr")
    lb = np.r_[base.lb, np.full(len(rows), -np.inf)]
    ub = np.r_[base.ub, np.zeros(6), ratio, 0.]
    if restrictions.max_dishes is not None:
        cap = np.zeros((1, len(c)))
        cap[0, m:2*m] = 1.
        A = vstack((A, coo_matrix(cap)), format="csr")
        lb = np.r_[lb, s3.MIN_ACTIVE_DISHES]
        ub = np.r_[ub, restrictions.max_dishes]
    if previous:
        old_len = len(c)
        c = np.r_[c, np.full(2*m, .35)]
        integrality = np.r_[integrality, np.zeros(2*m, dtype=np.int32)]
        lower = np.r_[lower, np.zeros(2*m)]
        upper = np.r_[upper, np.full(2*m, np.inf)]
        A = hstack((A, coo_matrix((A.shape[0], 2*m))), format="csr")
        delta = np.zeros((m, len(c)))
        for i, fid in enumerate(ids):
            delta[i, i] = 1.
            delta[i, old_len+i] = -1.
            delta[i, old_len+m+i] = 1.
        rhs = np.asarray([previous.get(fid, 0) for fid in ids], dtype=float)
        A = vstack((A, coo_matrix(delta)), format="csr")
        lb = np.r_[lb, rhs]
        ub = np.r_[ub, rhs]
    excluded_constant = .35 * sum(v for fid, v in previous.items() if fid not in ids)
    if optimizer == "robust_C":
        full = np.asarray([[food.nutrients_per_serving[code] for code in s3.NUTRIENT_CODES]
                           for food in eligible], dtype=float)
        rules = e3v.extract_canonical_rules_exact_u2(s3._unwrap_stage2_input(stage2_input), full)
        weights = (.5, .35, .15)
        pairs = [(j, rho, row) for row in rules
                 for j, rho in enumerate((.025, .045) if row["is_energy"]
                                         else (.025, .05, .08))]
        old_len = len(c)
        c = np.r_[c, [100.*w for w in weights],
                  [100.*weights[j]*.25 for j, _, _ in pairs]]
        integrality = np.r_[integrality, np.zeros(3+len(pairs), dtype=np.int32)]
        lower = np.r_[lower, np.zeros(3+len(pairs))]
        upper = np.r_[upper, np.full(3+len(pairs), np.inf)]
        A = hstack((A, coo_matrix((A.shape[0], 3+len(pairs)))), format="csr")
        added = np.zeros((2*len(pairs), len(c)))
        for i, (j, rho, row) in enumerate(pairs):
            added[i, :m] = row["a"] + rho*row["d_u2"]
            added[i, old_len+3+i] = -row["scale"]
            added[len(pairs)+i, old_len+3+i] = 1.
            added[len(pairs)+i, old_len+j] = -1.
        A = vstack((A, coo_matrix(added)), format="csr")
        lb = np.r_[lb, np.full(2*len(pairs), -np.inf)]
        ub = np.r_[ub, [row["b"] for _, _, row in pairs], np.zeros(len(pairs))]
    if A.shape != (len(lb), len(c)) or len(c) != len(integrality):
        raise ValueError("revision matrix dimensions invalid")
    return RevisionMatrix(c, integrality, Bounds(lower, upper),
                          LinearConstraint(A, lb, ub), ids,
                          excluded_constant, optimizer)
