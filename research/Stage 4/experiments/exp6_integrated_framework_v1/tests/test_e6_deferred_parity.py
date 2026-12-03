"""Future bounded integration gates. Entire module skipped during E4 activity."""
from __future__ import annotations
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("E6_ALLOW_BOUNDED_PARITY") != "1",
    reason="E6 real-solver/production parity deferred until E4 ends and authorized")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e6_contracts import Restrictions
from e6_revision_adapter import _historical_modules, build_revision_matrix
from test_e6_revision_matrix_synthetic import _fixture


def test_nominal_revision_matrix_exact_stage3_capture(monkeypatch):
    """Capture production's real matrix interface without invoking HiGHS."""
    s3, _ = _historical_modules()
    stage, foods = _fixture()
    rules = Restrictions(excluded=frozenset({"f5"}), locked=(("f0", 2),),
                         preferred=frozenset({"f1"}), max_dishes=6)
    previous = {"f0": 1, "f5": 1}
    e6 = build_revision_matrix(stage, foods, rules, previous, frozenset(), "nominal")
    captured = {}
    def capture(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(status=1, x=None, message="matrix captured", fun=None)
    monkeypatch.setattr(s3, "milp", capture)
    s3.solve_meal_plan(stage, foods, time_limit_sec=2., revision_spec={
        "excluded_food_ids": ["f5"], "locked_food_quantities": {"f0": 2},
        "preferred_food_ids": ["f1"], "max_active_dishes": 6,
        "previous_quantities": previous, "change_penalty": .35,
        "dietary_mode": "pure_vegetarian"})
    assert captured
    np.testing.assert_allclose(e6.c, captured["c"])
    np.testing.assert_array_equal(e6.integrality, captured["integrality"])
    np.testing.assert_allclose(e6.bounds.lb, captured["bounds"].lb)
    np.testing.assert_allclose(e6.bounds.ub, captured["bounds"].ub)
    assert (e6.constraints.A != captured["constraints"].A).nnz == 0
    np.testing.assert_allclose(e6.constraints.lb, captured["constraints"].lb)
    np.testing.assert_allclose(e6.constraints.ub, captured["constraints"].ub)


def test_bounded_real_highs_revision_and_full_catalog_validation():
    """Two synthetic solves, each capped at two seconds; never evaluation data."""
    from scipy.optimize import milp
    s3, _ = _historical_modules()
    stage, foods = _fixture()
    rules = Restrictions(excluded=frozenset({"f5"}), locked=(("f0", 2),),
                         max_dishes=6)
    for optimizer in ("nominal", "robust_C"):
        matrix = build_revision_matrix(stage, foods, rules, {"f0": 1, "f5": 1},
                                       frozenset(), optimizer)
        result = milp(c=matrix.c, integrality=matrix.integrality,
                      bounds=matrix.bounds, constraints=matrix.constraints,
                      options={"time_limit": 2., "mip_rel_gap": .01,
                               "presolve": True, "disp": False})
        assert result.status in (0, 1) and result.x is not None
        m = len(matrix.food_ids)
        q = np.rint(result.x[:m]).astype(int)
        assert np.max(np.abs(result.x[:m] - q)) <= 1e-5
        output = s3._build_output_from_quantities(
            q, [f for f in foods if f.food_id in matrix.food_ids],
            s3._parse_stage2_input(stage), {})
        check = s3.validate_candidate(output, foods, stage,
            excluded_ids=["f5"], locked_quantities={"f0": 2},
            max_active_dishes=6, dietary_mode="pure_vegetarian")
        assert check["accepted"]
        assert np.isfinite(result.fun)


def test_production_plan_store_rejects_stale_and_preserves_allergy(tmp_path):
    """Read-only production import; writes only to pytest temporary session store."""
    root = Path(__file__).resolve().parents[5]
    sys.path.insert(0, str(root))
    from backend import plan_store
    dossier = {
        "stage2_counterfactual_prescription": {"synthetic": True},
        "stage3_discrete_meal_synthesis": {
            "accepted": True,
            "solved_food_basket": [{"food_id": "f0", "quantity": 1}],
            "preferences_applied": {"reported_allergies": []},
            "revision": {"excluded_food_ids": []}}}
    record = plan_store.create_session(dossier, session_id="synthetic_e6",
                                       store_dir=tmp_path)
    assert record["current_version"] == 1
    plan_store.flag_allergy("synthetic_e6", "milk", store_dir=tmp_path)
    restored, target = plan_store.rollback_version("synthetic_e6", 1,
                                                   store_dir=tmp_path)
    assert "milk" in restored["preferences"]["reported_allergies"]
    assert "milk" in target["flagged_unsuitable_for_allergies"]
    assert restored["pending_proposals"] == {}
