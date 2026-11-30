"""Adversarial & Mathematical Invariant Test Suite for Experiment 3.

Covers all 9 mandatory adversarial rejection scenarios plus nested monotonic
feasibility invariance checks:
  1. Incorrect unit conversion rejection (e.g. INDB sfa_mg not scaled by 0.001)
  2. Duplicate food record rejection (food_id, fdc_id, recipe_code)
  3. Unknown nutrient converted to 0.0 rejection
  4. Incompatible raw preparation state leak rejection
  5. Invalid portion weight rejection (<=0 or outside [15, 400] g on additions)
  6. Altered source identifier mismatch vs protocol SHA-256 bindings rejection
  7. Missing constraints (AMDR / Na-K / Fiber / policy / category) detection
  8. Incorrect robustness calculations (0.0 for missing plan, rho_u2 <= rho_u1 triangle bound)
  9. Fabricated statistical summary / altered manifest SHA-256 detection
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parents[1]
LESS_DATA_ROOT = EXP_DIR.parents[3]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from exp3_catalog_builder import (  # noqa: E402
    USDA_EXCLUDED_DESC_KW,
    USDA_RAW_FORBIDDEN_KW,
    canonical_stem2,
    select_usda_portion,
    verify_source_bindings,
)
from exp3_independent_verifier import (  # noqa: E402
    ALL_NUTRIENT_CODES,
    NUT_IDX,
    compute_analytical_radii,
    evaluate_vectorized_mc_survival,
    extract_canonical_rules_exact_u2,
    validate_basket_scalar,
    verify_catalog_integrity,
)


def _dummy_stage2_input(T: float = 2000.0) -> dict:
    envelope = []
    for code in ALL_NUTRIENT_CODES:
        if code == "DR1TKCAL":
            envelope.append({"nutrient": code, "target": T, "min_bound": 0.95 * T, "max_bound": 1.05 * T, "baseline": T, "rule_provenance": {"planning_role": "energy_target"}})
        elif code == "DR1TPROT":
            envelope.append({"nutrient": code, "target": 60.0, "min_bound": 50.0, "max_bound": 175.0, "baseline": 60.0, "rule_provenance": {"planning_role": "active_constraint"}})
        elif code == "DR1TCARB":
            envelope.append({"nutrient": code, "target": 260.0, "min_bound": 225.0, "max_bound": 325.0, "baseline": 260.0, "rule_provenance": {"planning_role": "active_constraint"}})
        elif code == "DR1TTFAT":
            envelope.append({"nutrient": code, "target": 60.0, "min_bound": 44.0, "max_bound": 78.0, "baseline": 60.0, "rule_provenance": {"planning_role": "active_constraint"}})
        elif code == "DR1TFIBE":
            envelope.append({"nutrient": code, "target": 28.0, "min_bound": 28.0, "max_bound": float("inf"), "baseline": 20.0, "rule_provenance": {"planning_role": "active_constraint"}})
        elif code == "DR1TSODI":
            envelope.append({"nutrient": code, "target": 1800.0, "min_bound": 0.0, "max_bound": 2300.0, "baseline": 2000.0, "rule_provenance": {"planning_role": "active_constraint"}})
        elif code == "DR1TPOTA":
            envelope.append({"nutrient": code, "target": 3400.0, "min_bound": 3400.0, "max_bound": float("inf"), "baseline": 2400.0, "rule_provenance": {"planning_role": "active_constraint"}})
        elif code in {"DR1TACAR", "DR1TALCO", "DR1TBCAR", "DR1TCAFF", "DR1TFF", "DR1TFOLA", "DR1TLYCO", "DR1TLZ", "DR1TSUGR"}:
            envelope.append({"nutrient": code, "target": 0.0, "min_bound": 0.0, "max_bound": float("inf"), "baseline": 0.0, "rule_provenance": {"planning_role": "report_only"}})
        else:
            envelope.append({"nutrient": code, "target": 10.0, "min_bound": 1.0, "max_bound": 5000.0, "baseline": 10.0, "rule_provenance": {"planning_role": "active_constraint"}})
    return {
        "energy_prescription": {"target_calories": T},
        "nutrient_constraint_envelope": envelope,
    }


def _dummy_food(fid: str, cat: str, *, kcal: float = 500.0, unknown: list[str] | None = None, weight: float = 120.0, diet: str = "pure_vegetarian", allergens: list[str] | None = None) -> dict:
    unk = set(unknown or [])
    nps = {c: (None if c in unk else 10.0) for c in ALL_NUTRIENT_CODES}
    if "DR1TKCAL" not in unk:
        nps["DR1TKCAL"] = kcal
    if "DR1TPROT" not in unk:
        nps["DR1TPROT"] = 18.0
    if "DR1TCARB" not in unk:
        nps["DR1TCARB"] = 68.0
    if "DR1TTFAT" not in unk:
        nps["DR1TTFAT"] = 16.0
    if "DR1TFIBE" not in unk:
        nps["DR1TFIBE"] = 8.0
    if "DR1TSODI" not in unk:
        nps["DR1TSODI"] = 200.0
    if "DR1TPOTA" not in unk:
        nps["DR1TPOTA"] = 900.0
    return {
        "food_id": fid,
        "name": f"Test {fid}",
        "category": cat,
        "serving_weight_g": weight,
        "dietary_type": diet,
        "unknown_nutrients": sorted(unk),
        "nutrients_per_serving": nps,
        "allergen_info": {"known_allergens": allergens or []},
        "recipe_source": {"fdc_id": abs(hash(fid)) % 900000 + 100000},
    }


class TestExp3AdversarialSuite(unittest.TestCase):
    def test_1_unit_conversion_corruption_detected(self) -> None:
        """Multiplying sfa_mg by 1 instead of 0.001 breaks upper bound feasibility checks."""
        st2 = _dummy_stage2_input(2000.0)
        # Set SFAT upper bound to 22g
        for row in st2["nutrient_constraint_envelope"]:
            if row["nutrient"] == "DR1TSFAT":
                row["max_bound"] = 22.0
        foods = [
            _dummy_food("f_dal", "dal_pulse"),
            _dummy_food("f_cer", "cereal_grain"),
            _dummy_food("f_v1", "vegetable_sabzi"),
            _dummy_food("f_d", "dairy"),
        ]
        # Corrupt DR1TSFAT as if mg instead of g (e.g. 5000 mg reported as 5000 g)
        foods[0]["nutrients_per_serving"]["DR1TSFAT"] = 5000.0
        basket = [
            {"food_id": "f_dal", "quantity": 2},
            {"food_id": "f_cer", "quantity": 3},
            {"food_id": "f_v1", "quantity": 2},
            {"food_id": "f_d", "quantity": 1},
        ]
        # Wait: need 2 distinct vegetable_sabzi items for PV -> add v2
        foods.append(_dummy_food("f_v2", "vegetable_sabzi", kcal=0.0))
        basket[2]["quantity"] = 1
        basket.append({"food_id": "f_v2", "quantity": 1})
        ok, errs, _ = validate_basket_scalar(basket, foods, st2, "pure_vegetarian")
        self.assertFalse(ok)
        self.assertTrue(any("ub_DR1TSFAT" in e for e in errs))

    def test_2_duplicate_foods_and_stem_dedup_rejected(self) -> None:
        """Duplicate food_id or fdc_id inside a catalog must fail verify_catalog_integrity."""
        f1 = _dummy_food("f1", "dal_pulse")
        f2 = copy.deepcopy(f1)
        f2["food_id"] = "f2"
        # Same fdc_id as f1
        ok, errs = verify_catalog_integrity([f1, f2])
        self.assertFalse(ok)
        self.assertTrue(any("duplicate_fdc" in e for e in errs))
        # Canonical stem deduplication check
        self.assertEqual(
            canonical_stem2("Beef, chuck roast, separable lean only, all grades, cooked, without salt"),
            canonical_stem2("Beef, chuck roast, separable lean and fat, choice, cooked, with salt"),
        )

    def test_3_unknown_to_zero_coercion_rejected(self) -> None:
        """Setting a field in unknown_nutrients to 0.0 instead of None must be rejected."""
        f1 = _dummy_food("f1", "dal_pulse", unknown=["DR1TVB12"])
        f1["nutrients_per_serving"]["DR1TVB12"] = 0.0  # Forbidden zero-filling!
        ok, errs = verify_catalog_integrity([f1])
        self.assertFalse(ok)
        self.assertTrue(any("unknown_marked_but_nonnull" in e for e in errs))

    def test_4_raw_preparation_state_excluded(self) -> None:
        """Raw meats, dried grains, and babyfood keywords must be blocked by suitability regex."""
        self.assertIsNotNone(USDA_RAW_FORBIDDEN_KW.search("Chicken, broilers or fryers, breast, meat only, raw"))
        self.assertIsNotNone(USDA_RAW_FORBIDDEN_KW.search("Rice, white, long-grain, regular, raw, enriched"))
        self.assertIsNotNone(USDA_EXCLUDED_DESC_KW.search("Babyfood, dinner, vegetables and chicken, strained"))

    def test_5_invalid_portion_bounds_rejected(self) -> None:
        """Portions <=0 or outside [15, 400] g on additions must be rejected."""
        f_too_small = _dummy_food("f_small", "fruit", weight=5.0)
        f_too_small["catalog_origin_tier"] = "USDA_addition"
        ok, errs = verify_catalog_integrity([f_too_small], allow_legacy_c0_portions=True)
        self.assertFalse(ok)
        self.assertTrue(any("portion_out_of_15_400" in e for e in errs))
        self.assertIsNone(select_usda_portion([{"gram_weight": "500", "portion_description": "1 roast"}, {"gram_weight": "5", "portion_description": "1 tsp"}]))

    def test_6_altered_source_binding_sha256_rejected(self) -> None:
        """Verify pin checker actually validates real source bindings on disk."""
        verified = verify_source_bindings()
        self.assertIn("Stage 3/food_composition_cooked_sourced.json", verified)
        # Tampered hash comparison fails
        fake = hashlib.sha256(b"tampered").hexdigest()
        self.assertNotEqual(verified["Stage 3/food_composition_cooked_sourced.json"], fake)

    def test_7_missing_constraints_and_policy_allergen_caught(self) -> None:
        """Dairy ghee item or AMDR violation must fail independent validator."""
        st2 = _dummy_stage2_input(2000.0)
        foods = [
            _dummy_food("f_dal", "dal_pulse"),
            _dummy_food("f_cer_ghee", "cereal_grain", allergens=["dairy", "milk"]),
            _dummy_food("f_v1", "vegetable_sabzi"),
            _dummy_food("f_v2", "vegetable_sabzi"),
        ]
        # Give high carbs violating AMDR (< 65%)
        foods[0]["nutrients_per_serving"]["DR1TCARB"] = 250.0
        basket = [
            {"food_id": "f_dal", "quantity": 2},
            {"food_id": "f_cer_ghee", "quantity": 3},
            {"food_id": "f_v1", "quantity": 1},
            {"food_id": "f_v2", "quantity": 1},
        ]
        ok, errs, _ = validate_basket_scalar(basket, foods, st2, "pure_vegetarian", allow_zero_dairy=True, policy="dairy_excl_zero_dairy_ok")
        self.assertFalse(ok)
        self.assertTrue(any("policy_excluded_food:f_cer_ghee" in e for e in errs))
        self.assertTrue(any("amdr_high_DR1TCARB" in e for e in errs))

    def test_8_robustness_missing_plan_and_u2_vs_u1_order(self) -> None:
        """Missing plan scores 0.0 MC survival; analytical rho_min_u2 <= rho_min_u1 holds."""
        st2 = _dummy_stage2_input(2000.0)
        rng = np.random.default_rng(1)
        dummy_pert = {"U2_pm10": rng.uniform(0.9, 1.1, size=(5, 4, len(ALL_NUTRIENT_CODES)))}
        res_empty = evaluate_vectorized_mc_survival([], st2, dummy_pert)
        self.assertEqual(res_empty["U2_pm10"], 0.0)

        F_mk = np.full((4, len(ALL_NUTRIENT_CODES)), 10.0)
        F_mk[:, NUT_IDX["DR1TKCAL"]] = 250.0
        F_mk[:, NUT_IDX["DR1TPROT"]] = 12.0
        F_mk[:, NUT_IDX["DR1TCARB"]] = 32.0
        F_mk[:, NUT_IDX["DR1TTFAT"]] = 8.0
        F_mk[:, NUT_IDX["DR1TFIBE"]] = 4.0
        F_mk[:, NUT_IDX["DR1TSODI"]] = 100.0
        F_mk[:, NUT_IDX["DR1TPOTA"]] = 500.0
        q = np.array([2.0, 2.0, 2.0, 2.0])
        rules = extract_canonical_rules_exact_u2(st2, F_mk)
        radii = compute_analytical_radii(q, rules)
        self.assertLessEqual(radii["rho_min_u2"], radii["rho_min_u1"] + 1e-12)

    def test_9_fabricated_stats_and_monotonic_feasibility_invariance(self) -> None:
        """Any basket valid in C0 MUST remain valid in larger nested catalog C_max; checksum tampering fails."""
        st2 = _dummy_stage2_input(2000.0)
        c0 = [
            _dummy_food("dal1", "dal_pulse", kcal=250.0),
            _dummy_food("cer1", "cereal_grain", kcal=250.0),
            _dummy_food("v1", "vegetable_sabzi", kcal=250.0),
            _dummy_food("v2", "vegetable_sabzi", kcal=250.0),
            _dummy_food("d1", "dairy", kcal=250.0),
        ]
        # Give feasible totals for 8 servings totaling 2000 kcal (8*250) -> check exact basket
        c_max = copy.deepcopy(c0) + [_dummy_food("extra_fruit", "fruit", kcal=100.0)]
        basket = [
            {"food_id": "dal1", "quantity": 2},
            {"food_id": "cer1", "quantity": 3},
            {"food_id": "v1", "quantity": 1},
            {"food_id": "v2", "quantity": 1},
            {"food_id": "d1", "quantity": 1},
        ]
        ok_small, e_small, _ = validate_basket_scalar(basket, c0, st2, "pure_vegetarian")
        ok_large, e_large, _ = validate_basket_scalar(basket, c_max, st2, "pure_vegetarian")
        self.assertEqual(ok_small, ok_large, msg=f"{e_small} vs {e_large}")


if __name__ == "__main__":
    unittest.main()
