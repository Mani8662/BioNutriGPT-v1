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
    rules = Restrictions(excluded=frozenset({"f5"}), locked=(("f0", 3),),
                         preferred=frozenset({"f1"}), max_dishes=6)
    previous = {"f0": 1, "f5": 1}
    e6 = build_revision_matrix(stage, foods, rules, previous, frozenset(), "nominal")
    captured = {}
    def capture(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(status=1, x=None, message="matrix captured", fun=None)
    monkeypatch.setattr(s3, "milp", capture)
    s3.solve_meal_plan(stage, foods, time_limit_sec=2., revision_spec={
        "excluded_food_ids": ["f5"], "locked_food_quantities": {"f0": 3},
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


def test_bounded_real_highs_revision_and_full_catalog_validation(tmp_path, record_property):
    """Two synthetic solves, each capped at two seconds; never evaluation data."""
    from scipy.optimize import milp
    s3, _ = _historical_modules()
    stage, foods = _fixture()
    rules = Restrictions(excluded=frozenset({"f5"}), locked=(("f0", 3),),
                         max_dishes=6)
    from e6_executor import Executor, Operation
    from e6_cohorts import CohortManifest, PhaseGate
    from e6_accounted_adapter import AccountedAdapter
    executor = Executor(tmp_path/"actual_solver.jsonl", "development",
        PhaseGate(True,True,True,True,"development"),
        CohortManifest("development",("synthetic",),"synthetic-source","synthetic-exclusions"))
    results=[]
    def backend(**kwargs):
        result=milp(**kwargs)
        results.append(result)
        return {"status":int(result.status),"objective":None if result.fun is None else float(result.fun)}
    adapter=AccountedAdapter(executor,"solver",backend)
    for optimizer in ("nominal", "robust_C"):
        matrix = build_revision_matrix(stage, foods, rules, {"f0": 1, "f5": 1},
                                       frozenset(), optimizer)
        adapter(Operation(optimizer,"assigned_controlled","controlled","synthetic",
            "A" if optimizer=="nominal" else "B","substitution",0,2.),
            dict(c=matrix.c,integrality=matrix.integrality,bounds=matrix.bounds,
                 constraints=matrix.constraints,options={"time_limit":2.,"mip_rel_gap":.01,
                 "presolve":True,"disp":False}), lambda _:None)
        result=results[-1]
        assert result.status in (0, 1) and result.x is not None
        m = len(matrix.food_ids)
        q = np.rint(result.x[:m]).astype(int)
        assert np.max(np.abs(result.x[:m] - q)) <= 1e-5
        output = s3._build_output_from_quantities(
            q, [f for f in foods if f.food_id in matrix.food_ids],
            s3._parse_stage2_input(stage), {})
        check = s3.validate_candidate(output, foods, stage,
            excluded_ids=["f5"], locked_quantities={"f0": 3},
            max_active_dishes=6, dietary_mode="pure_vegetarian")
        assert check["accepted"]
        assert np.isfinite(result.fun)
        # All solver auxiliary variables must obey the actual matrix, not only q.
        assert np.all(result.x >= matrix.bounds.lb - 1e-6)
        assert np.all(result.x <= matrix.bounds.ub + 1e-6)
        ax = matrix.constraints.A @ result.x
        assert np.all(ax >= matrix.constraints.lb - 1e-6)
        assert np.all(ax <= matrix.constraints.ub + 1e-6)
        assert result.fun == pytest.approx(float(matrix.c @ result.x), abs=1e-6)
        from e6_math import (Food, Envelope, rule_specs_from_dossier,
            reconstruct_canonical_rows, verify_revision)
        full = {f.food_id: Food(f.food_id, f.category, f.dietary_type,
            f.nutrients_per_serving, f.selection_cost) for f in foods}
        codes = tuple(r["nutrient"] for r in stage["nutrient_constraint_envelope"])
        specs = rule_specs_from_dossier(stage, codes, require_30=False)
        rows = reconstruct_canonical_rows(full, specs, tuple(r.name for r in specs))
        env = Envelope(2000., {r["nutrient"]:(r["min_bound"],r["max_bound"])
            for r in stage["nutrient_constraint_envelope"]}, codes, 1000.,1000.,
            {}, {}, "pure_vegetarian")
        basket = {fid:int(n) for fid,n in zip(matrix.food_ids,q) if n}
        independent, objective = verify_revision(basket, {"f0":1,"f5":1},
            full, env, rules, frozenset(), None, rows, optimizer)
        assert independent.accepted, independent.errors
        assert objective["total"] == pytest.approx(
            result.fun + matrix.excluded_previous_change_constant, abs=1e-5)

    assert executor.ledger.milp_calls == len(results) == 2
    record_property("actual_solver_calls", executor.ledger.milp_calls)
    executor.close()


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


def test_actual_chat_service_accept_stale_rollback_and_allergy(monkeypatch, tmp_path):
    """Actual service and plan store, synthetic basket; no solver or inference."""
    import copy
    root = Path(__file__).resolve().parents[5]
    sys.path.insert(0, str(root / "backend"))
    import chat_service as chat
    import plan_store
    s3, _ = _historical_modules()
    stage, foods = _fixture()
    q = np.array([3,2,1,1,1,0])
    output = s3._build_output_from_quantities(q,foods,s3._parse_stage2_input(stage),{})
    initial = output.to_dict()
    initial["accepted"] = True
    initial["preferences_applied"] = {"reported_allergies":[],"dietary_mode":"pure_vegetarian"}
    dossier={"stage2_counterfactual_prescription":stage,"stage3_discrete_meal_synthesis":initial}
    plan_store.create_session(dossier,session_id="synthetic_service",store_dir=tmp_path)
    # Replace catalog loading only; acceptance, validation, persistence are real.
    monkeypatch.setattr(chat,"_context",lambda d:(stage,d["stage3_discrete_meal_synthesis"],foods))
    proposal=copy.deepcopy(initial)
    proposal["revision"]={"status":"proposal","proposal_id":"synthetic_proposal",
        "base_fingerprint":chat._fingerprint(stage,initial),"excluded_food_ids":[],
        "dietary_mode":"pure_vegetarian"}
    plan_store.store_pending_proposal("synthetic_service","synthetic_proposal",proposal,{},
                                      "synthetic",store_dir=tmp_path)
    result=chat.accept(dossier,proposal,session_id="synthetic_service",store_dir=tmp_path)
    assert result["plan_version"] == 2
    with pytest.raises(ValueError):
        chat.accept(dossier,proposal,session_id="synthetic_service",store_dir=tmp_path)
    plan_store.flag_allergy("synthetic_service","milk",store_dir=tmp_path)
    restored=chat.rollback("synthetic_service",1,store_dir=tmp_path)
    current=plan_store.get_session("synthetic_service",store_dir=tmp_path)
    assert "milk" in current["preferences"]["reported_allergies"]
    assert restored["plan_version"] == 1 and not current["pending_proposals"]
    from e6_statistics import Outcome
    record=Outcome("synthetic","A","autonomous",None,"accepted","accepted",True,1.,
        "draw",True,False,flagged_unsuitable=True,
        expected_ledger_verified=True,allergy_ledger_complete=True)
    assert record.primary_score == 1 and record.safety_gated_score == 0
