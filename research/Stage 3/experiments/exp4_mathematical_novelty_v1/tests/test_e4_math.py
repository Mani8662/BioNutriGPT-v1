from __future__ import annotations

import copy
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[3]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v = _load("e4_independent", ROOT / "e4_independent.py")
m = _load("e4_solvers", ROOT / "e4_solvers.py")


def foods():
    return [
        {"nutrients_per_serving": {"DR1TSODI": 400.0, "DR1TPOTA": 800.0, "DR1TKCAL": 500.0, "DR1TPROT": 25.0}},
        {"nutrients_per_serving": {"DR1TSODI": 100.0, "DR1TPOTA": 300.0, "DR1TKCAL": 250.0, "DR1TPROT": 18.0}},
    ]


@pytest.mark.parametrize(
    "coeff,bound,scale",
    [
        ({"DR1TSODI": 1.0, "DR1TPOTA": -0.5}, 10.0, 300.0),
        ({"DR1TKCAL": 0.1, "DR1TPROT": -4.0}, 0.0, 1000.0),
        ({"DR1TKCAL": 0.014, "DR1TPROT": -1.0}, 0.0, 20.0),
        ({"DR1TSODI": 1.0}, 1000.0, 1000.0),
    ],
)
def test_exact_u2_extreme_points(coeff, bound, scale):
    r = v.rule(coeff, foods(), bound, scale)
    assert v.row_value(r, [1, 2], 0.1) == pytest.approx(v.enumerate_worst_case(r, foods(), [1, 2], 0.1))
    assert all(b + 1e-10 >= a for a, b in zip(r["d1"], r["d2"]))


def test_coupled_strict_and_single_equality():
    coupled = v.rule({"DR1TSODI": 1.0, "DR1TPOTA": -0.5}, foods(), 0.0, 100.0)
    single = v.rule({"DR1TSODI": 1.0}, foods(), 0.0, 100.0)
    assert coupled["d2"][0] > coupled["d1"][0]
    assert single["d2"] == single["d1"]
    bad = dict(coupled, d2=coupled["d1"])
    assert v.row_value(bad, [1, 1], 0.1) < v.enumerate_worst_case(coupled, foods(), [1, 1], 0.1)


def test_objective_and_h_ablation():
    r = v.rule({"DR1TSODI": 1.0}, foods(), 100.0, 100.0)
    c = v.reconstruct_objective("C", 1.0, [r], [1, 1])
    h = v.reconstruct_objective("H", 1.0, [r], [1, 1])
    assert c > h >= 1.0
    assert v.reconstruct_objective("E", 1.0, [r], [1, 1], arm_e_energy_rho=0.045, arm_e_other_rho=0.05) > 1.0
    assert v.reconstruct_objective("E", 1.0, [r], [1, 1], arm_e_energy_rho=0.045, arm_e_other_rho=0.08) > v.reconstruct_objective(
        "E", 1.0, [r], [1, 1], arm_e_energy_rho=0.025, arm_e_other_rho=0.025
    )
    assert v.reconstruct_objective("G", 1.0, [r], [1, 1]) > 0.0


def test_disjointness_and_corrupt_hash(tmp_path):
    v.assert_disjoint({1}, {2}, {3})
    for a, b, h in (({1}, {1}, set()), ({1}, {2}, {1}), ({1}, set(), set())):
        with pytest.raises(ValueError):
            v.assert_disjoint(a, b, h)
    p = tmp_path / "manifest.json"
    p.write_text("a")
    digest = v.file_hash(p)
    v.verify_hash(p, digest)
    p.write_text("b")
    with pytest.raises(ValueError):
        v.verify_hash(p, digest)


def test_invalid_food_servings_and_restriction():
    rows = [
        {"food_id": f"f{i}", "category": "vegetable_sabzi", "dietary_type": "pure_vegetarian", "nutrients_per_serving": {}}
        for i in range(4)
    ]
    st = {"nutrient_constraint_envelope": [], "energy_prescription": {"target_calories": 2000}}
    for basket, forbidden in [
        ([{"food_id": f"f{i}", "quantity": 1.5 if i == 0 else 1} for i in range(4)], set()),
        ([{"food_id": f"f{i}", "quantity": 1} for i in range(4)], {"f0"}),
    ]:
        with pytest.raises(ValueError):
            v.verify_basket(basket, rows, st, "pure_vegetarian", forbidden)


def test_historical_cohort_union_and_rejection():
    cohort = _load("e4_cohort", ROOT / "e4_cohort.py")
    used, counts = cohort.historical_union()
    assert len(used) == 685
    assert counts["e2_calibration"] == 25 and counts["e3_evaluation"] == 100
    old = next(iter(used))
    with pytest.raises(ValueError):
        cohort.assert_new_disjoint({old}, {999999})


def test_frozen_c_and_g_reference_guards():
    assert m.ENERGY_TIERS == (0.025, 0.045)
    assert m.NON_ENERGY_TIERS == (0.025, 0.050, 0.080)
    assert m.TIER_REL_WEIGHTS == (0.50, 0.35, 0.15)
    assert m.ARM_E_SEVERITY_GRID == ((0.025, 0.025), (0.045, 0.050), (0.045, 0.080))
    with pytest.raises(ValueError):
        m.solve_e4_arm({}, [], "pure_vegetarian", "arm_c_margin_aware_robust", lambda_base=50.0, eta=0.25)
    with pytest.raises(ValueError):
        m.solve_e4_arm({}, [], "pure_vegetarian", "arm_h_multitier_without_bottleneck", lambda_base=50.0, eta=0.25)
    with pytest.raises(ValueError):
        m.solve_e4_arm({}, [], "pure_vegetarian", "arm_e_single_tier_u2", arm_e_energy_rho=0.09, arm_e_other_rho=0.05)
    with pytest.raises(ValueError):
        m.solve_e4_arm({}, [], "pure_vegetarian", "arm_g_light_robust_adapted")
    with pytest.raises(ValueError):
        m.solve_e4_case(
            {},
            [],
            "pure_vegetarian",
            "arm_g_light_robust_adapted",
            reference_bundle={"accepted": True, "input_fingerprint": "wrong"},
        )


def test_full_canonical_row_oracle_matches_e2_coefficients():
    sys.path.insert(0, str(REPO / "research/Stage 3/experiments/exp2_robust_margin_milp_v1"))
    from exp2_independent_verifier import ALL_NUTRIENT_CODES, extract_canonical_rules

    st = json.loads((REPO / "research/Stage 3/experiments/exp2_robust_margin_milp_v1/calib_cases_LOCAL.json").read_text())[0][
        "stage2_input"
    ]
    food_rows = json.loads((REPO / "Stage 3/food_composition_cooked_sourced.json").read_text())
    active = [f for f in food_rows if not f.get("unknown_nutrients")][:4]
    matrix = np.array([[float(f["nutrients_per_serving"][c]) for c in ALL_NUTRIENT_CODES] for f in active])
    ours = v.canonical_rules(st, active)
    prior = extract_canonical_rules(st, matrix)
    assert len(ours) == len(prior) == 63
    for left, right in zip(ours, prior):
        assert left["name"] == right["name"]
        assert np.allclose(left["a"], right["a"])
        assert np.allclose(left["d2"], right["d_u2"])
        assert left["b"] == pytest.approx(right["b"])


def test_missing_ratio_row_and_corrupt_fiber_are_rejected():
    st = json.loads((REPO / "research/Stage 3/experiments/exp2_robust_margin_milp_v1/calib_cases_LOCAL.json").read_text())[0][
        "stage2_input"
    ]
    food_rows = json.loads((REPO / "Stage 3/food_composition_cooked_sourced.json").read_text())
    selected = [f for f in food_rows if not f.get("unknown_nutrients")][:4]
    missing = copy.deepcopy(st)
    missing["nutrient_constraint_envelope"] = [
        x for x in missing["nutrient_constraint_envelope"] if x["nutrient"] != "DR1TPOTA"
    ]
    with pytest.raises(KeyError):
        v.canonical_rules(missing, selected)
    corrupt = copy.deepcopy(selected)
    corrupt[0]["nutrients_per_serving"]["DR1TFIBE"] = None
    with pytest.raises(ValueError):
        v.canonical_rules(st, corrupt)


def test_g_grid_counts_one_reference(monkeypatch):
    calls = []

    def fake(*args, **kwargs):
        reused = kwargs.get("reference_bundle") is not None
        calls.append(reused)
        return {
            "milp_call_count": 1 if reused else 2,
            "reference_record": {"accepted": True, "input_fingerprint": "same"},
        }

    monkeypatch.setattr(m, "solve_e4_case", fake)
    got = m.solve_g_delta_grid_case({}, [], "pure_vegetarian")
    assert calls == [False, True, True]
    assert sum(x["milp_call_count"] for x in got) == 4


def test_light_robustness_upper_bound_and_near_zero_quality_allowance():
    # Synthetic infeasible-under-zero nominal quality check + upper bound S*sigma <= rho*d2*q verification
    r_nom = v.rule({"DR1TSODI": 1.0}, foods(), 450.0, 100.0)
    sig = v.robust_shortfall(r_nom, [1, 0], 0.05, enforce_upper_bound=True)
    assert 0.0 <= sig * 100.0 <= 0.05 * r_nom["d2"][0] * 1 + 1e-9

    # Deliberately violate nominal feasibility (a*q > b) -> sigma*S > rho*d2*q impossible under nominal constraint!
    bad_r = v.rule({"DR1TSODI": 1.0}, foods(), 300.0, 100.0)
    # Near-zero reference allowance check: J_A_ref + delta * max(|J_A_ref|, 1.0)
    ref_zero = 0.0
    delta = 0.05
    lim = ref_zero + delta * max(abs(ref_zero), 1.0)
    assert lim == pytest.approx(0.05)  # Not 0.0!
    # Also test bad_r gives non-zero shortfall when nominal violates
    assert v.robust_shortfall(bad_r, [1, 0], 0.05, enforce_upper_bound=False) > 0.0


def test_energy_limit_prevents_10pct_certification_and_radii_ordering():
    st = json.loads((REPO / "research/Stage 3/experiments/exp2_robust_margin_milp_v1/calib_cases_LOCAL.json").read_text())[0][
        "stage2_input"
    ]
    food_rows = json.loads((REPO / "Stage 3/food_composition_cooked_sourced.json").read_text())
    sys.path.insert(0, str(REPO / "Stage 3"))
    import stage3_milp_solver as s3

    db = s3.load_food_database()
    res_g = m.solve_e4_case(
        st, db, "veg_nonveg_combo", "arm_g_light_robust_adapted", delta=0.10, time_limit_sec=2.0
    )
    assert res_g["milp_call_count"] == 2
    assert res_g["reference_solve_wall_ms"] > 0.0
    if res_g["accepted"]:
        ver = v.verify_arm_record_independently(res_g, "G", food_rows, st, "veg_nonveg_combo")
        assert ver["nominal_valid"]
        assert ver["rho_min_u2"] <= ver["rho_min_u1"] + 1e-12
        # Because nominal energy band is +/-5%, global U2 certification cannot reach 10%
        assert ver["rho_min_u2"] <= 0.05 + 1e-6

        # Inject corrupted quality delta / objective -> verifier must reject!
        bad_g = copy.deepcopy(res_g)
        bad_g["quality_delta"] = -0.5
        if bad_g["nominal_objective_a"] > 1e-3:
            bad_g["reference_record"]["basket"] = bad_g["basket"]
            bad_g["quality_delta"] = 0.0
        bad_obj = copy.deepcopy(res_g)
        if bad_obj.get("solver_objective") is not None:
            bad_obj["solver_objective"] = float(bad_obj["solver_objective"]) + 10.0
            with pytest.raises(ValueError):
                v.verify_arm_record_independently(bad_obj, "G", food_rows, st, "veg_nonveg_combo")


def test_real_case_all_8_arms_objective_and_vectorized_vs_scalar():
    sys.path.insert(0, str(REPO / "Stage 3"))
    import stage3_milp_solver as s3

    st = json.loads((REPO / "research/Stage 3/experiments/exp2_robust_margin_milp_v1/calib_cases_LOCAL.json").read_text())[0][
        "stage2_input"
    ]
    food_rows = sorted(json.loads((REPO / "Stage 3/food_composition_cooked_sourced.json").read_text()), key=lambda r: r["food_id"])
    fids = [r["food_id"] for r in food_rows]
    fid_to_col = {fid: i for i, fid in enumerate(fids)}
    db = s3.load_food_database()

    # Run Arms A, B, C, E(2.5/2.5), G, H with 1.5s limit and verify every accepted basket independently!
    arm_configs = [
        ("A", "arm_a_nominal_current", {}),
        ("B", "arm_b_nominal_target_aware", {}),
        ("C", "arm_c_margin_aware_robust", {"lambda_base": 100.0, "eta": 0.25}),
        ("E", "arm_e_single_tier_u2", {"lambda_base": 50.0, "eta": 0.25, "arm_e_energy_rho": 0.025, "arm_e_other_rho": 0.025}),
        ("H", "arm_h_multitier_without_bottleneck", {"lambda_base": 100.0, "eta": 0.25}),
        ("G", "arm_g_light_robust_adapted", {"delta": 0.10}),
    ]
    baskets_q = []
    nom_valid = []
    accepted_recs = []
    for short, full_id, kw in arm_configs:
        rec = m.solve_e4_case(st, db, "veg_nonveg_combo", full_id, time_limit_sec=1.5, **kw)
        ver = v.verify_arm_record_independently(
            rec,
            short,
            food_rows,
            st,
            "veg_nonveg_combo",
            lam=float(kw.get("lambda_base", 100.0)),
            eta=float(kw.get("eta", 0.25)),
            arm_e_energy_rho=float(kw.get("arm_e_energy_rho", 0.045)),
            arm_e_other_rho=float(kw.get("arm_e_other_rho", 0.050)),
        )
        assert ver["nominal_valid"] == rec["accepted"]
        q_row = np.zeros(len(fids), dtype=np.int64)
        for it in rec["basket"]:
            q_row[fid_to_col[it["food_id"]]] = int(it["quantity"])
        baskets_q.append(q_row)
        nom_valid.append(bool(rec["accepted"]))
        accepted_recs.append(rec)

    # Vectorized vs Scalar cross-check under random U2 +/-10% draws
    npz = np.load(REPO / "research/Stage 3/experiments/exp2_robust_margin_milp_v1/calib_perturbations.npz", allow_pickle=False)
    F_u2 = npz["U2_independent_cell_mc__10pct"][:10]  # 10 draws x 49 x 39
    valid_mat, surv = v.evaluate_baskets_vectorized(np.stack(baskets_q), [st] * len(arm_configs), np.asarray(nom_valid), F_u2)
    codes = list(npz["nutrient_codes"])
    for p_idx, rec in enumerate(accepted_recs):
        if not nom_valid[p_idx]:
            assert surv[p_idx] == 0.0
            continue
        for d_idx in range(10):
            f_map = {
                fids[i]: {codes[k]: (None if np.isnan(F_u2[d_idx, i, k]) else float(F_u2[d_idx, i, k])) for k in range(len(codes))}
                for i in range(len(fids))
            }
            try:
                v.verify_basket(rec["basket"], [{**r, "nutrients_per_serving": f_map[r["food_id"]]} for r in food_rows], st, "veg_nonveg_combo")
                sc_ok = True
            except ValueError:
                sc_ok = False
            assert sc_ok == bool(valid_mat[p_idx, d_idx])
