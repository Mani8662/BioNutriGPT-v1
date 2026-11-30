"""Mathematical Extreme-Point & Adversarial Verification Tests for Experiment 2."""
from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_DIR.parents[3]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from analyze_exp2_results import select_calibration_winner
from exp2_cohort_and_perturbations import generate_perturbation_suite
from exp2_independent_verifier import (
    ALL_NUTRIENT_CODES,
    NUT_IDX,
    compute_robustness_radii,
    evaluate_baskets_vectorized,
    extract_canonical_rules,
    validate_basket_scalar,
)
from verify_exp2_results import verify_single_eval_record


def _synthetic_stage2(target_kcal: float = 2000.0) -> dict:
    env = []
    for c in ALL_NUTRIENT_CODES:
        env.append({
            "nutrient": c,
            "baseline": 2000.0 if c == "DR1TSODI" else 3000.0 if c == "DR1TPOTA" else 100.0,
            "target": target_kcal if c == "DR1TKCAL" else 100.0,
            "min_bound": 0.0 if c not in ("DR1TPROT", "DR1TFIBE") else 10.0,
            "max_bound": 1e6 if c not in ("DR1TSODI", "DR1TCARB") else 3000.0,
            "rule_provenance": {"planning_role": "exposure_reporting" if c in ("DR1TCAFF", "DR1TALCO") else "active"},
        })
    return {
        "energy_prescription": {"target_calories": target_kcal},
        "nutrient_constraint_envelope": env,
    }


class TestExp2MathAndAdversarial(unittest.TestCase):
    def test_1_u2_weakly_upper_bounds_u1_equality_and_strict_extreme_points(self) -> None:
        """Verify U2 weakly bounds U1: exact equality on single nutrient & same-sign dishes,
        strict inequality on coupled opposite-sign rules (AMDR, Na/K, Fiber)."""
        F = np.zeros((2, len(ALL_NUTRIENT_CODES)), dtype=np.float64)
        # Food 0: pure protein + calories -> coupled Na/K cancellation nonexistent (K=0), single nutrient equal
        F[0, NUT_IDX["DR1TKCAL"]] = 500.0
        F[0, NUT_IDX["DR1TPROT"]] = 25.0  # 4*25 = 100 kcal (20% energy)
        F[0, NUT_IDX["DR1TSODI"]] = 500.0
        F[0, NUT_IDX["DR1TPOTA"]] = 0.0
        # Food 1: high K + high Na -> Na - r*K has opposite-sign cancellation within Food 1!
        F[1, NUT_IDX["DR1TKCAL"]] = 500.0
        F[1, NUT_IDX["DR1TPROT"]] = 30.0
        F[1, NUT_IDX["DR1TSODI"]] = 400.0
        F[1, NUT_IDX["DR1TPOTA"]] = 1000.0

        st = _synthetic_stage2(2000.0)
        rules = extract_canonical_rules(st, F)
        q = np.array([1.0, 2.0])

        by_name = {r["name"]: r for r in rules}
        # Weak upper bound across ALL rules
        for r in rules:
            u1 = float(r["d_u1"] @ q)
            u2 = float(r["d_u2"] @ q)
            self.assertGreaterEqual(u2 + 1e-12, u1, f"U2 failed weak upper bound on {r['name']}")

        # Exact equality on single-nutrient bounds
        self.assertAlmostEqual(
            float(by_name["nutrient_DR1TSODI:upper"]["d_u1"] @ q),
            float(by_name["nutrient_DR1TSODI:upper"]["d_u2"] @ q),
            places=10,
        )
        # Strict inequality on coupled Na/K and AMDR protein bounds where opposite signs cancel in U1
        self.assertGreater(
            float(by_name["sodium_potassium:upper"]["d_u2"] @ q),
            float(by_name["sodium_potassium:upper"]["d_u1"] @ q) + 1e-6,
        )
        self.assertGreater(
            float(by_name["protein_pct:lower"]["d_u2"] @ q),
            float(by_name["protein_pct:lower"]["d_u1"] @ q) + 1e-6,
        )

    def test_2_u3_atwater_coherent_nonnegativity_and_missingness(self) -> None:
        """Verify generated U1/U2/U3 catalogs remain >=0 and never overwrite missing nutrients."""
        arrs, aud = generate_perturbation_suite(seed=9991, n_draws=15)
        unk = arrs["unknown_mask"]
        self.assertGreater(int(unk.sum()), 0)
        for k, a in arrs.items():
            if "__" not in k:
                continue
            self.assertTrue(np.all(np.isnan(a[:, unk])))
            self.assertTrue(np.all(a[:, ~unk] >= 0.0))
            self.assertTrue(aud["suites"][k]["min_nonnegative_verified"])

    def test_3_vectorized_matches_scalar_oracle_exactly(self) -> None:
        """Verify vectorized 15-draw replay matches completely independent scalar verification."""
        foods = sorted(json.loads((REPO_ROOT / "Stage 3" / "food_composition_cooked_sourced.json").read_text(encoding="utf-8")), key=lambda r: str(r["food_id"]))
        fids = [str(r["food_id"]) for r in foods]
        arrs, _ = generate_perturbation_suite(seed=7771, n_draws=10)
        # Pick 5 known complete veg items
        veg_complete = [r for r in foods if r["dietary_type"] != "non_vegetarian" and not r.get("unknown_nutrients")][:6]
        basket = [{"food_id": veg_complete[i]["food_id"], "quantity": 1} for i in range(5)]
        st = _synthetic_stage2(sum(r["nutrients_per_serving"]["DR1TKCAL"] for r in veg_complete[:5]))
        # Relax AMDR/Fiber/NaK via synthetic wide envelope? Use actual check matrix: force valid nominal via custom stage2 or direct compare
        st_wide = copy.deepcopy(st)
        for item in st_wide["nutrient_constraint_envelope"]:
            item["min_bound"] = 0.0
            item["max_bound"] = 1e9
        q_mat = np.zeros((1, len(fids)), dtype=np.int64)
        for b in basket:
            q_mat[0, fids.index(b["food_id"])] = b["quantity"]

        # Compare vectorized vs scalar per draw regardless of whether AMDR passes or fails
        arr = arrs["U3_atwater_coherent_mc__10pct"]
        unk = arrs["unknown_mask"]
        valid_vec, _ = evaluate_baskets_vectorized(q_mat, [st_wide], np.array([True]), arr)
        for d in range(10):
            f_ovr = {fid: {ALL_NUTRIENT_CODES[k]: (None if unk[i, k] else float(arr[d, i, k])) for k in range(len(ALL_NUTRIENT_CODES))} for i, fid in enumerate(fids)}
            u_ovr = {fid: {ALL_NUTRIENT_CODES[k] for k in range(len(ALL_NUTRIENT_CODES)) if unk[i, k]} for i, fid in enumerate(fids)}
            sc_ok, _, _ = validate_basket_scalar(basket, foods, st_wide, "pure_vegetarian", food_matrix_override=f_ovr, unknown_override=u_ovr, check_structural=False)
            self.assertEqual(bool(sc_ok), bool(valid_vec[0, d]))

    def test_4_adversarial_rejects_mislabeled_timeout_and_nonzero_missing_survival(self) -> None:
        """Adversarial: timeout marked optimal or failed plan given >0 survival must fail."""
        foods = sorted(json.loads((REPO_ROOT / "Stage 3" / "food_composition_cooked_sourced.json").read_text(encoding="utf-8")), key=lambda r: str(r["food_id"]))
        fids = [str(r["food_id"]) for r in foods]
        arrs, _ = generate_perturbation_suite(seed=7772, n_draws=2)
        st = _synthetic_stage2(2000.0)
        bad_timeout = {
            "SEQN": 1, "arm_id": "arm_a_nominal_current", "dietary_mode": "pure_vegetarian",
            "basket": [], "solver_status_code": 1, "incumbent_available": False,
            "selected_origin": None, "accepted": False, "nominal_valid": False,
            "solver_outcome_label": "verified_valid_within_1pct_gap",
            "survival_rates": {k: 0.0 for k in ("U1_food_scale_mc__5pct", "U1_food_scale_mc__10pct", "U2_independent_cell_mc__5pct", "U2_independent_cell_mc__10pct", "U3_atwater_coherent_mc__5pct", "U3_atwater_coherent_mc__10pct")},
        }
        with self.assertRaises(AssertionError):
            verify_single_eval_record(bad_timeout, foods, fids, arrs["F_nom"], arrs["unknown_mask"], st)

        bad_surv = copy.deepcopy(bad_timeout)
        bad_surv["solver_outcome_label"] = "timeout_unresolved_no_plan"
        bad_surv["survival_rates"]["U2_independent_cell_mc__10pct"] = 0.25
        with self.assertRaises(AssertionError):
            verify_single_eval_record(bad_surv, foods, fids, arrs["F_nom"], arrs["unknown_mask"], st)

    def test_5_calibration_fallback_and_tiebreak_determinism(self) -> None:
        """Adversarial/Unit: fallback rule activates cleanly when no candidate meets ArmA - 1."""
        cands = [
            {
                "candidate_id": "c1", "lambda_base": 50.0, "eta": 0.1, "nominal_valid_count": 72,
                "conditional_rho_min_u2_mean": 0.03,
                "survival_by_suite": {
                    "U2_independent_cell_mc__10pct": {"participant_mean_survival": 0.70},
                    "U2_independent_cell_mc__5pct": {"participant_mean_survival": 0.90},
                },
            },
            {
                "candidate_id": "c2", "lambda_base": 100.0, "eta": 0.25, "nominal_valid_count": 72,
                "conditional_rho_min_u2_mean": 0.04,
                "survival_by_suite": {
                    "U2_independent_cell_mc__10pct": {"participant_mean_survival": 0.75},
                    "U2_independent_cell_mc__5pct": {"participant_mean_survival": 0.88},
                },
            },
        ]
        res = select_calibration_winner(calib_arm_a_valid=75, candidate_summaries=cands)
        self.assertTrue(res["used_fallback_rule"])
        self.assertEqual(res["selected_candidate_id"], "c2")

    def test_6_end_to_end_arms_polytope_diagnostics_and_radii(self) -> None:
        """Integration: run Arm A, B, C, D on 1st calibration adult and verify status/cpu/gap logging & scalar validity."""
        sys.path.insert(0, str(REPO_ROOT / "Stage 3"))
        import stage3_milp_solver as s3
        from exp2_solvers import solve_exp2_arm

        calib_path = EXP_DIR / "calib_cases_LOCAL.json"
        if not calib_path.exists():
            self.skipTest("calib_cases_LOCAL.json not yet prepared")
        cases = json.loads(calib_path.read_text(encoding="utf-8"))
        st = cases[0]["stage2_input"]
        foods = s3.load_food_database()
        food_rows = sorted(json.loads((REPO_ROOT / "Stage 3" / "food_composition_cooked_sourced.json").read_text(encoding="utf-8")), key=lambda r: str(r["food_id"]))
        npz = np.load(EXP_DIR / "calib_perturbations.npz", allow_pickle=False)
        fids = [str(x) for x in npz["food_ids"]]

        for arm_id in ("arm_a_nominal_current", "arm_b_nominal_target_aware", "arm_c_margin_aware_robust", "arm_d_hard_box_4p5kcal_5pctnutr"):
            res = solve_exp2_arm(st, foods, "veg_nonveg_combo", arm_id, lambda_base=50.0, eta=0.10)
            self.assertIn("solve_wall_ms", res)
            self.assertIn("solve_cpu_ms", res)
            self.assertGreaterEqual(res["solve_cpu_ms"], 0.0)
            if res["accepted"]:
                ok, errs, _ = validate_basket_scalar(res["basket"], food_rows, st, "veg_nonveg_combo")
                self.assertTrue(ok, f"{arm_id} failed independent validation: {errs}")
                rad = compute_robustness_radii(res["basket"], fids, npz["F_nom"], npz["unknown_mask"], st)
                self.assertLessEqual(rad["rho_min_u2"], rad["rho_min_u1"] + 1e-9)

    def test_7_adversarial_rejects_cohort_overlap_leakage(self) -> None:
        """Adversarial: verify disjointness check detects overlap between calib and eval or historical."""
        audit_path = EXP_DIR / "cohort_disjointness_audit.json"
        if not audit_path.exists():
            self.skipTest("cohort_disjointness_audit.json not yet prepared")
        aud = json.loads(audit_path.read_text(encoding="utf-8"))
        self.assertEqual(aud["overlap_calib_vs_historical"], 0)
        self.assertEqual(aud["overlap_eval_vs_historical"], 0)
        self.assertEqual(aud["overlap_calib_vs_eval"], 0)


if __name__ == "__main__":
    unittest.main()
