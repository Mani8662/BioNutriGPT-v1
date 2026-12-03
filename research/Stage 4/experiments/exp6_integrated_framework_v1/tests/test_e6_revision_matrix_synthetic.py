"""Tiny matrix construction only; no HiGHS optimization or participant data."""
from __future__ import annotations
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e6_contracts import Restrictions
from e6_revision_adapter import _historical_modules, build_revision_matrix
from e6_math import Food, reconstruct_canonical_rows, rule_specs_from_dossier
import numpy as np


def _fixture():
    s3, _ = _historical_modules()
    envelope = []
    for code in s3.NUTRIENT_CODES:
        target = 2000. if code == "DR1TKCAL" else 100.
        envelope.append({"nutrient": code, "target": target,
                         "min_bound": 1900. if code == "DR1TKCAL" else 0.,
                         "max_bound": 2100. if code == "DR1TKCAL" else 10000.,
                         "baseline": 1000.,
                         "rule_provenance": {"planning_role": "active"}})
    stage = {"energy_prescription": {"BMR": 1500., "TDEE": 2200.,
                                     "target_calories": 2000.},
             "nutrient_constraint_envelope": envelope}
    nutrients = {code: 1. for code in s3.NUTRIENT_CODES}
    nutrients.update(DR1TKCAL=250., DR1TPROT=15., DR1TCARB=40.,
                     DR1TTFAT=7., DR1TFIBE=5., DR1TSODI=100.,
                     DR1TPOTA=200.)
    categories = ("cereal_grain", "dal_pulse", "vegetable_sabzi",
                  "vegetable_sabzi", "dairy", "vegetable_sabzi")
    foods = [s3.FoodItem(f"f{i}", f"food {i}", cat, "bowl", 100.,
                         nutrients, data_source="synthetic")
             for i, cat in enumerate(categories)]
    return stage, foods


def test_tiny_nominal_and_robust_revision_matrix_build_without_solving():
    stage, foods = _fixture()
    rules = Restrictions(excluded=frozenset({"f5"}), locked=(("f0", 2),),
                         preferred=frozenset({"f1"}), max_dishes=6)
    previous = {"f0": 1, "f5": 1}
    nominal = build_revision_matrix(stage, foods, rules, previous,
                                    frozenset(), "nominal")
    robust = build_revision_matrix(stage, foods, rules, previous,
                                   frozenset(), "robust_C")
    assert nominal.food_ids == robust.food_ids
    assert "f5" not in nominal.food_ids
    assert nominal.excluded_previous_change_constant == .35
    assert robust.excluded_previous_change_constant == .35
    assert len(robust.c) > len(nominal.c)
    assert nominal.constraints.A.shape[1] == len(nominal.c)
    assert robust.constraints.A.shape[1] == len(robust.c)


def test_independent_stage2_rule_reconstruction_matches_frozen_e3_synthetic():
    stage, items = _fixture()
    s3, e3v = _historical_modules()
    expected_codes = tuple(r["nutrient"] for r in stage["nutrient_constraint_envelope"])
    specs = rule_specs_from_dossier(stage, expected_codes, require_30=False)
    foods = {item.food_id: Food(item.food_id, item.category, item.dietary_type,
                                item.nutrients_per_serving, item.selection_cost)
             for item in items}
    independent = reconstruct_canonical_rows(foods, specs,
                                              tuple(spec.name for spec in specs))
    F = np.asarray([[item.nutrients_per_serving[c] for c in s3.NUTRIENT_CODES]
                    for item in items], dtype=float)
    frozen = e3v.extract_canonical_rules_exact_u2(stage, F)
    assert len(independent) == len(frozen)
    for got, ref in zip(independent, frozen):
        assert got.name == ref["desc"]
        assert got.rhs == ref["b"]
        assert got.scale == ref["scale"]
        np.testing.assert_allclose([got.a[item.food_id] for item in items], ref["a"])
        np.testing.assert_allclose([got.d1[item.food_id] for item in items], ref["d_u1"])
        np.testing.assert_allclose([got.d2[item.food_id] for item in items], ref["d_u2"])
