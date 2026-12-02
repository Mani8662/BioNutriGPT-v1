"""Independent E4 arithmetic, canonical row, objective, and cohort oracle.

Strictly imports ZERO modules from stage3_milp_solver.py, stage3_target_aware_solver.py,
exp2_solvers.py, or e4_solvers.py.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path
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

TARGET_SCALES: dict[str, float] = {
    "DR1TKCAL": 2000.0, "DR1TPROT": 50.0, "DR1TCARB": 275.0, "DR1TSUGR": 50.0, "DR1TFIBE": 28.0,
    "DR1TTFAT": 78.0, "DR1TSFAT": 20.0, "DR1TMFAT": 30.0, "DR1TPFAT": 20.0, "DR1TCHOL": 300.0,
    "DR1TATOC": 15.0, "DR1TRET": 900.0, "DR1TVARA": 900.0, "DR1TACAR": 1000.0, "DR1TBCAR": 3000.0,
    "DR1TLYCO": 5000.0, "DR1TLZ": 6000.0, "DR1TVB1": 1.2, "DR1TVB2": 1.3, "DR1TNIAC": 16.0,
    "DR1TVB6": 1.7, "DR1TFOLA": 400.0, "DR1TFA": 400.0, "DR1TFF": 400.0, "DR1TFDFE": 400.0,
    "DR1TVB12": 2.4, "DR1TVC": 90.0, "DR1TVK": 120.0, "DR1TCALC": 1300.0, "DR1TPHOS": 1250.0,
    "DR1TMAGN": 420.0, "DR1TIRON": 18.0, "DR1TZINC": 11.0, "DR1TCOPP": 0.9, "DR1TSODI": 2300.0,
    "DR1TPOTA": 4700.0, "DR1TSELE": 55.0, "DR1TCAFF": 200.0, "DR1TALCO": 14.0,
}


def rule(
    coefficients: dict[str, float],
    foods: list[dict],
    rhs: float,
    scale: float,
    is_energy: bool = False,
) -> dict:
    if scale <= 0 or not math.isfinite(scale):
        raise ValueError("invalid normalization")
    a, d1, d2 = [], [], []
    for food in foods:
        vals = food["nutrients_per_serving"]
        terms = []
        for code, c in coefficients.items():
            v = vals.get(code)
            if v is None or not math.isfinite(float(v)) or float(v) < 0.0:
                raise ValueError(f"unknown or invalid active nutrient {code}")
            terms.append(c * float(v))
        a.append(sum(terms))
        d1.append(abs(sum(terms)))
        d2.append(sum(abs(x) for x in terms))
    return {
        "coefficients": coefficients,
        "a": a,
        "d1": d1,
        "d2": d2,
        "b": float(rhs),
        "scale": float(scale),
        "is_energy": is_energy,
    }


def row_value(r: dict, q: list[int], rho: float = 0.0, uncertainty: str = "U2") -> float:
    d = r["d2"] if uncertainty == "U2" else r["d1"]
    return sum((a + rho * v) * n for a, v, n in zip(r["a"], d, q))


def robust_shortfall(
    r: dict,
    q: list[int],
    rho: float,
    uncertainty: str = "U2",
    *,
    enforce_upper_bound: bool = False,
) -> float:
    nom_val = sum(a * n for a, n in zip(r["a"], q))
    d = r["d2"] if uncertainty == "U2" else r["d1"]
    unc_term = rho * sum(v * n for v, n in zip(d, q))
    raw_gap = max(0.0, (nom_val + unc_term - r["b"]) / r["scale"])
    if enforce_upper_bound:
        ub_sigma = unc_term / r["scale"]
        if nom_val <= r["b"] + 1e-6:
            # Nominal feasibility implies raw_gap * scale <= rho * d^T q (Lusby et al. Eq. (4))
            assert raw_gap <= ub_sigma + 1e-6, (
                f"Light Robustness upper bound violated: sigma={raw_gap} > unc/S={ub_sigma}"
            )
    return raw_gap


def reconstruct_objective(
    arm: str,
    base_cost: float,
    rows: list[dict],
    q: list[int],
    lam: float = 100.0,
    eta: float = 0.25,
    *,
    arm_e_energy_rho: float = 0.045,
    arm_e_other_rho: float = 0.050,
    stage2: dict | None = None,
    eligible_foods: list[dict] | None = None,
    selected_foods: list[dict] | None = None,
    target_weight: float = 1.0,
) -> float:
    if arm in {"A", "D", "F"}:
        return float(base_cost)
    if arm == "B":
        if stage2 is None or selected_foods is None or eligible_foods is None:
            raise ValueError("Arm B objective reconstruction requires stage2, eligible_foods, and selected_foods")
        env = {x["nutrient"]: x for x in stage2["nutrient_constraint_envelope"]}
        active_codes = [
            k for k, x in env.items()
            if (x.get("rule_provenance") or {}).get("planning_role") not in {"report_only", "exposure_reporting"}
        ]
        elig_codes = [
            c for c in sorted(active_codes)
            if c != "DR1TKCAL" and not any(c in (f.get("unknown_nutrients") or []) for f in eligible_foods)
        ]
        dev_pen = 0.0
        for code in elig_codes:
            tot = sum(float(f["nutrients_per_serving"][code]) * qty for f, qty in zip(selected_foods, q))
            tgt = float(env[code]["target"])
            dev_pen += (target_weight / TARGET_SCALES[code]) * abs(tot - tgt)
        return float(base_cost + dev_pen)
    if arm == "G":
        return float(
            sum(
                robust_shortfall(r, q, 0.045 if r.get("is_energy") else 0.050, enforce_upper_bound=True)
                for r in rows
            )
        )
    if arm == "E":
        tiers = ((float(arm_e_energy_rho), float(arm_e_other_rho), 1.0),)
    else:
        tiers = ((0.025, 0.025, 0.50), (0.045, 0.050, 0.35), (None, 0.080, 0.15))

    out = float(base_cost)
    for energy_rho, other_rho, weight in tiers:
        vals = [
            robust_shortfall(r, q, energy_rho if r.get("is_energy") else other_rho)
            for r in rows
            if not (r.get("is_energy") and energy_rho is None)
        ]
        out += float(lam) * float(weight) * ((0.0 if arm == "H" else max(vals, default=0.0)) + float(eta) * sum(vals))
    return float(out)


def enumerate_worst_case(r: dict, foods: list[dict], q: list[int], rho: float) -> float:
    """Brute-force extreme cells for tiny examples; cap to avoid explosive tests."""
    cells = [(i, c, coef) for i, n in enumerate(q) if n for c, coef in r["coefficients"].items()]
    if len(cells) > 16:
        raise ValueError("synthetic enumeration only")
    best = -math.inf
    for signs in itertools.product((-1, 1), repeat=len(cells)):
        value = sum(r["a"][i] * n for i, n in enumerate(q))
        value += sum(
            rho * s * coef * float(foods[i]["nutrients_per_serving"][c]) * q[i]
            for s, (i, c, coef) in zip(signs, cells)
        )
        best = max(best, value)
    return best


def canonical_rules(stage2: dict, foods: list[dict]) -> list[dict]:
    """Full E4 row oracle from source envelope; independent of MILP matrix builder."""
    env = {x["nutrient"]: x for x in stage2["nutrient_constraint_envelope"]}
    active = {
        k: x
        for k, x in env.items()
        if (x.get("rule_provenance") or {}).get("planning_role") not in {"report_only", "exposure_reporting"}
    }
    target = float(stage2["energy_prescription"]["target_calories"])
    out: list[dict] = []

    def add(coeff: dict[str, float], b: float, scale: float, name: str, energy: bool = False) -> None:
        r_obj = rule(coeff, foods, b, max(scale, 1e-6), energy)
        r_obj["name"] = name
        out.append(r_obj)

    for code, x in sorted(active.items()):
        if code == "DR1TKCAL":
            continue
        lo, hi, t = (float(x[y]) for y in ("min_bound", "max_bound", "target"))
        if math.isfinite(hi):
            add({code: 1.0}, hi, max(hi, t), f"nutrient_{code}:upper")
        if lo > 0.0 and math.isfinite(lo):
            add({code: -1.0}, -lo, max(lo, t), f"nutrient_{code}:lower")

    add({"DR1TKCAL": 1.0}, 1.05 * target, target, "energy:upper", True)
    add({"DR1TKCAL": -1.0}, -0.95 * target, target, "energy:lower", True)
    for code, label, lo, hi, factor in (
        ("DR1TPROT", "protein_pct", 0.10, 0.35, 4.0),
        ("DR1TCARB", "carb_pct", 0.45, 0.65, 4.0),
        ("DR1TTFAT", "fat_pct", 0.20, 0.35, 9.0),
    ):
        add({"DR1TKCAL": lo, code: -factor}, 0.0, target, f"{label}:lower")
        add({"DR1TKCAL": -hi, code: factor}, 0.0, target, f"{label}:upper")

    na = float(active["DR1TSODI"]["baseline"])
    k = float(active["DR1TPOTA"]["baseline"])
    ratio = na / (k + 1.0)
    add({"DR1TSODI": 1.0, "DR1TPOTA": -ratio}, ratio, max(na, ratio * k), "sodium_potassium:upper")
    add({"DR1TKCAL": 0.014, "DR1TFIBE": -1.0}, 0.0, 0.014 * target, "fiber_density:lower")
    return out


def compute_analytical_radii(rows: Sequence[dict], q: Sequence[int]) -> dict[str, Any]:
    """Compute exact certified worst-case box radii rho_min_U1 and rho_min_U2 over canonical rows."""
    q_list = [int(v) for v in q]

    def _radius(key: str) -> tuple[float, str | None]:
        best = math.inf
        brule: str | None = None
        for r in rows:
            a_q = sum(a * n for a, n in zip(r["a"], q_list))
            slack = r["b"] - a_q
            if slack < -1e-4:
                return 0.0, r.get("name")
            slack = max(0.0, slack)
            denom = sum(d * n for d, n in zip(r[key], q_list))
            if denom <= 1e-12:
                continue
            rho_r = slack / denom
            if rho_r < best:
                best = rho_r
                brule = r.get("name")
        return (0.0 if best == math.inf else float(best)), brule

    r1, b1 = _radius("d1")
    r2, b2 = _radius("d2")
    return {
        "rho_min_u1": float(r1),
        "rho_min_u2": float(r2),
        "bottleneck_rule_u1": b1,
        "bottleneck_rule_u2": b2,
    }


def verify_basket(
    basket: list[dict],
    foods: list[dict],
    stage2: dict,
    mode: str,
    forbidden: set[str] | None = None,
) -> dict:
    by_id = {f["food_id"]: f for f in foods}
    if not 4 <= len(basket) <= 8 or len({x["food_id"] for x in basket}) != len(basket):
        raise ValueError("dish count or duplicate")
    q: dict[str, int] = {}
    for x in basket:
        fid, n = x["food_id"], x["quantity"]
        if fid not in by_id or fid in (forbidden or set()) or type(n) is not int or not 1 <= n <= 3:
            raise ValueError("food/serving/restriction violation")
        if mode == "pure_vegetarian" and by_id[fid].get("dietary_type") == "non_vegetarian":
            raise ValueError("dietary violation")
        q[fid] = n

    categories: dict[str, int] = {}
    servings: dict[str, int] = {}
    for fid, n in q.items():
        cat = by_id[fid]["category"]
        categories[cat] = categories.get(cat, 0) + 1
        servings[cat] = servings.get(cat, 0) + n

    dairy_min = 0 if mode == "pure_non_vegetarian" else 1
    required = {
        "cereal_grain": (1, 3, 3, 5),
        "vegetable_sabzi": (2, 8, 2, 4),
        "dairy": (dairy_min, 8, dairy_min, 2),
    }
    if mode == "pure_vegetarian":
        required.update({"dal_pulse": (1, 2, 2, 3), "non_veg_protein": (0, 0, 0, 0)})
    elif mode == "veg_nonveg_combo":
        required.update({"dal_pulse": (1, 2, 1, 3), "non_veg_protein": (1, 2, 1, 3)})
    elif mode == "pure_non_vegetarian":
        required.update({"dal_pulse": (0, 2, 0, 3), "non_veg_protein": (1, 3, 2, 4)})
    else:
        raise ValueError("unknown dietary mode")
    for cat, (lo, hi, slo, shi) in required.items():
        if not lo <= categories.get(cat, 0) <= hi or not slo <= servings.get(cat, 0) <= shi:
            raise ValueError(f"category/plate violation {cat}")

    totals: dict[str, float] = {}
    for row in stage2["nutrient_constraint_envelope"]:
        code = row["nutrient"]
        if (row.get("rule_provenance") or {}).get("planning_role") in {"report_only", "exposure_reporting"}:
            continue
        val = 0.0
        for fid, n in q.items():
            x_val = by_id[fid]["nutrients_per_serving"].get(code)
            if x_val is None or code in (by_id[fid].get("unknown_nutrients") or []):
                raise ValueError("unknown active nutrient")
            val += float(x_val) * n
        totals[code] = val
        if code != "DR1TKCAL" and not float(row["min_bound"]) - 1e-4 <= val <= float(row["max_bound"]) + 1e-4:
            raise ValueError(f"nutrient bound violation: {code}")

    def total(code: str) -> float:
        return sum(float(by_id[fid]["nutrients_per_serving"][code]) * n for fid, n in q.items())

    energy = total("DR1TKCAL")
    target = float(stage2["energy_prescription"]["target_calories"])
    e_tol = max(1e-4, 1e-6 * target)
    if not 0.95 * target - e_tol <= energy <= 1.05 * target + e_tol:
        raise ValueError("energy violation")
    for code, factor, lo, hi in (("DR1TPROT", 4, 0.10, 0.35), ("DR1TCARB", 4, 0.45, 0.65), ("DR1TTFAT", 9, 0.20, 0.35)):
        frac = factor * total(code) / energy
        if not lo - 1e-6 <= frac <= hi + 1e-6:
            raise ValueError(f"AMDR violation: {code}")
    if total("DR1TFIBE") < 0.014 * energy - 1e-4:
        raise ValueError("fiber violation")
    rows = {x["nutrient"]: x for x in stage2["nutrient_constraint_envelope"]}
    ratio = float(rows["DR1TSODI"]["baseline"]) / (float(rows["DR1TPOTA"]["baseline"]) + 1.0)
    if total("DR1TSODI") > ratio * (total("DR1TPOTA") + 1.0) + 1e-4:
        raise ValueError("Na/K violation")
    objective_a = 0.10 * sum(float(by_id[fid].get("selection_cost", 1.0)) for fid in q) + 150.0 / max(target, 1.0) * abs(
        energy - target
    )
    return {"totals": totals, "objective_a": float(objective_a)}


def verify_arm_record_independently(
    record: Mapping[str, Any],
    arm_short: str,
    foods: list[dict],
    stage2: dict,
    dietary_mode: str,
    *,
    lam: float = 100.0,
    eta: float = 0.25,
    arm_e_energy_rho: float = 0.045,
    arm_e_other_rho: float = 0.050,
) -> dict[str, Any]:
    """End-to-end independent verification of a single solver record across all E4 constraints & objectives."""
    if not record.get("accepted"):
        return {"nominal_valid": False, "objective_a": None, "independent_objective": None}

    basket = record["basket"]
    vb = verify_basket(basket, foods, stage2, dietary_mode)
    by_id = {f["food_id"]: f for f in foods}
    selected = [by_id[b["food_id"]] for b in basket]
    q = [int(b["quantity"]) for b in basket]
    rules = canonical_rules(stage2, selected)

    # Check hard box on D (U1) and F (U2)
    if arm_short in {"D", "F"}:
        unc = "U1" if arm_short == "D" else "U2"
        for r in rules:
            rho = 0.045 if r["is_energy"] else 0.050
            val = row_value(r, q, rho, unc)
            if val > r["b"] + 1e-4:
                raise ValueError(f"Hard {unc} box violated on {r['name']}: {val} > {r['b']}")

    # Check Arm G quality bound and reference objective independently
    if arm_short == "G":
        ref_rec = record.get("reference_record")
        if not ref_rec or not ref_rec.get("accepted"):
            raise ValueError("Arm G accepted record missing accepted nominal reference")
        ref_vb = verify_basket(ref_rec["basket"], foods, stage2, dietary_mode)
        ref_obj = float(ref_vb["objective_a"])
        delta = float(record["quality_delta"])
        q_limit = ref_obj + delta * max(abs(ref_obj), 1.0)
        if vb["objective_a"] > q_limit + 1e-4:
            raise ValueError(f"Arm G nominal quality bound violated: {vb['objective_a']} > {q_limit}")

    # Filter eligible foods as in MILP for Arm B target-L1 denominator match
    env = {x["nutrient"]: x for x in stage2["nutrient_constraint_envelope"]}
    req_codes = {
        k for k, x in env.items()
        if (x.get("rule_provenance") or {}).get("planning_role") not in {"report_only", "exposure_reporting"}
    }
    elig_foods = [
        f for f in foods
        if not (dietary_mode == "pure_vegetarian" and f.get("dietary_type") == "non_vegetarian")
        and not req_codes.intersection(f.get("unknown_nutrients") or [])
    ]

    ind_obj = reconstruct_objective(
        arm_short,
        vb["objective_a"],
        rules,
        q,
        lam=lam,
        eta=eta,
        arm_e_energy_rho=arm_e_energy_rho,
        arm_e_other_rho=arm_e_other_rho,
        stage2=stage2,
        eligible_foods=elig_foods,
        selected_foods=selected,
    )

    if record.get("selected_origin") == "solver" and record.get("solver_objective") is not None:
        if abs(ind_obj - float(record["solver_objective"])) > 1e-3:
            raise ValueError(
                f"Objective mismatch for arm {arm_short}: indep={ind_obj} vs solver={record['solver_objective']}"
            )

    radii = compute_analytical_radii(rules, q)
    # Conditional L1 target error
    tgt_codes = [
        c for c in sorted(req_codes)
        if c != "DR1TKCAL" and not any(c in (f.get("unknown_nutrients") or []) for f in elig_foods)
    ]
    l1_err = None
    if tgt_codes:
        l1_err = float(
            sum(abs(float(vb["totals"][c]) - float(env[c]["target"])) / TARGET_SCALES[c] for c in tgt_codes)
            / len(tgt_codes)
        )

    return {
        "nominal_valid": True,
        "objective_a": float(vb["objective_a"]),
        "independent_objective": float(ind_obj),
        "canonical_rows_checked": len(rules),
        "l1_target_error": l1_err,
        "totals": vb["totals"],
        **radii,
    }


def evaluate_baskets_vectorized(
    baskets_q: np.ndarray,
    stage2_inputs: Sequence[Mapping[str, Any]],
    nominal_valid_mask: np.ndarray,
    F_pert: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent vectorized Monte Carlo perturbation evaluator across F_pert [D, M, 39]."""
    n_plans = baskets_q.shape[0]
    n_draws = F_pert.shape[0]
    valid = np.zeros((n_plans, n_draws), dtype=bool)
    active_indices = np.where(nominal_valid_mask)[0]
    if len(active_indices) == 0:
        return valid, np.zeros(n_plans, dtype=np.float64)

    q_act = baskets_q[active_indices].astype(np.float64)
    unk_cells = np.isnan(F_pert)
    F_zero = np.nan_to_num(F_pert, nan=0.0)
    totals = np.einsum("am,dmk->adk", q_act, F_zero)
    has_food = (q_act > 0).astype(np.float64)
    unk_used = np.einsum("am,dmk->adk", has_food, unk_cells.astype(np.float64)) > 0

    for local_i, plan_i in enumerate(active_indices):
        st = stage2_inputs[plan_i]
        act = {
            str(r["nutrient"]): dict(r)
            for r in st["nutrient_constraint_envelope"]
            if (r.get("rule_provenance") or {}).get("planning_role") not in {"report_only", "exposure_reporting"}
        }
        ok = np.ones(n_draws, dtype=bool)

        for code, row in act.items():
            if code == "DR1TKCAL":
                continue
            j = NUT_IDX[code]
            vals = totals[local_i, :, j]
            ok &= ~unk_used[local_i, :, j]
            lo, hi = float(row["min_bound"]), float(row["max_bound"])
            if math.isfinite(lo):
                ok &= vals >= lo - 1e-4
            if math.isfinite(hi):
                ok &= vals <= hi + 1e-4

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

    return valid, valid.mean(axis=1)


def assert_disjoint(calibration: set[int], evaluation: set[int], historical: set[int]) -> None:
    if not calibration or not evaluation or calibration & evaluation or calibration & historical or evaluation & historical:
        raise ValueError("cohort overlap or empty cohort")


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_hash(path: Path, expected: str) -> None:
    if file_hash(path) != expected:
        raise ValueError("artifact hash changed")
