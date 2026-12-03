"""Regression tests for E5 stage timings, shuffled-order flag alignment, pilot reserves, and calibration/evaluation wiring."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

EXP_DIR = Path(__file__).resolve().parents[1]
WORKTREE_ROOT = EXP_DIR.parents[3]
sys.path.insert(0, str(EXP_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import e5_cohort_freeze as cf  # noqa: E402
import e5_pilot_and_runner as runner  # noqa: E402
from e5_controller import RequestResult  # noqa: E402
from e5_core import Food  # noqa: E402
from e5_orchestration import ExecutionGate, make_request_matrix  # noqa: E402
from e5_perturbation import make_u2_tensor  # noqa: E402
from e5_solver_adapter import execute_e5_request  # noqa: E402
from test_e5_audit import _fixture_stage_and_foods  # noqa: E402


def test_five_second_budget_and_stage_timings(monkeypatch):
    """Verify all 8+ stages share one clock and stage_timings are populated on failures too."""
    stage, raw, _ = _fixture_stage_and_foods()
    raw = list(raw)
    ticks = iter([100.0, 100.2, 100.4, 100.6, 106.0, 106.1, 106.2, 106.3])
    monkeypatch.setattr("e5_solver_adapter.monotonic", lambda: next(ticks, 106.5))
    res = execute_e5_request(
        stage,
        raw,
        "pure_vegetarian",
        "full_C",
        budget_seconds=5.0,
        worker_result_reserve_seconds=0.35,
        finalization_reserve_seconds=0.25,
    )
    assert res.status == "deadline_exceeded"
    assert res.elapsed_seconds >= 5.0
    assert res.serialized_response is not None
    assert "preprocessing_s" in res.stage_timings
    assert "serialization_s" in res.stage_timings
    assert "parent_finalization_overhead_s" in res.stage_timings


def test_e4_reservations_and_shuffled_flag_alignment():
    """Verify live E4 reservations and adversarial shuffled-dataframe missingness alignment."""
    rep = cf.verify_e4_reservations_and_pool(root=WORKTREE_ROOT)
    assert rep["gate_ready"] is True
    assert rep["historical_excluded_count"] == 685
    assert rep["e4_reserved_calib_count"] == 25
    assert rep["e4_reserved_eval_count"] == 100
    assert rep["eligible_unused_disjoint_count"] >= 125
    assert rep["e4_outcomes_accessed"] is False

    with pytest.raises(PermissionError, match="authorized"):
        cf.freeze_e5_cohorts(authorized=False, root=WORKTREE_ROOT)

    # Adversarial shuffled SEQN vs missingness flag alignment regression
    elig_df = pd.DataFrame(
        {"SEQN": [300, 100, 200], "feat_a": [30.0, 10.0, 20.0]},
        index=[10, 2, 7],
    )
    flags = pd.DataFrame(
        {"miss_a": [3.0, 1.0, 2.0]},
        index=[10, 2, 7],
    )
    pp_state = SimpleNamespace(base_continuous_cols=["feat_a"], binary_modes=[], nominal_modes=[])
    pp = SimpleNamespace(
        add_clinical_features=lambda c: pd.DataFrame(index=c.index),
        encode_binary_and_nominal=lambda df, b, n: pd.DataFrame(index=df.index),
    )
    target_ids = [200, 300, 100]
    sub_df, mat = cf.align_features_and_flags(elig_df, flags, target_ids, pp_state, pp, ["feat_a", "miss_a"])
    assert list(sub_df["SEQN"]) == [200, 300, 100]
    assert list(mat["feat_a"]) == [20.0, 30.0, 10.0]
    assert list(mat["miss_a"]) == [2.0, 3.0, 1.0]


def test_dry_run_pilot_calibration_and_evaluation_wiring(tmp_path):
    audit = runner.run_dry_run_manifest_audit(root=WORKTREE_ROOT)
    assert audit["zero_milp_solves_executed"] is True
    assert audit["pilot_prespecified_requests"] == 60

    stage, raw, _ = _fixture_stage_and_foods()
    pilot_cases = [{"SEQN": 95000 + i, "stage2_input": copy.deepcopy(stage)} for i in range(5)]

    with pytest.raises(PermissionError, match="authorize"):
        runner.run_deadline_reserve_pilot(authorized=False, pilot_cases=pilot_cases, catalog_rows=raw)

    # Include a failure response with explicit measured overheads in pilot!
    idx_counter = {"n": 0}

    def pilot_req_mock(*args, **kwargs):
        idx_counter["n"] += 1
        is_fail = idx_counter["n"] == 10
        return RequestResult(
            status="deadline_exceeded" if is_fail else "accepted",
            basket=None if is_fail else {"f0": 1, "f1": 1, "f2": 1, "f3": 1, "f4": 1, "f5": 1},
            objective=None if is_fail else 1.0,
            solver_calls=1,
            elapsed_seconds=5.02 if is_fail else 0.40,
            pool_sizes_attempted=(6,),
            rejected_candidates=(),
            deadline_overrun_seconds=0.02 if is_fail else 0.0,
            serialization_seconds=0.015 if is_fail else 0.005,
            serialized_response="{}",
            stage_timings={
                "preprocessing_s": 0.01,
                "ranking_s": 0.01,
                "worker_startup_s": 0.05,
                "matrix_build_s": 0.02,
                "milp_s": 0.25,
                "extraction_s": 0.02,
                "ipc_and_teardown_s": 0.08,
                "verification_s": 0.03 if not is_fail else 0.0,
                "serialization_s": 0.015 if is_fail else 0.005,
                "worker_result_overhead_s": 0.10,
                "parent_finalization_overhead_s": 0.035,
                "os_termination_overhead_s": 0.04 if is_fail else 0.0,
            },
        )

    p_rep = runner.run_deadline_reserve_pilot(
        authorized=True,
        pilot_cases=pilot_cases,
        catalog_rows=raw,
        request_executor=pilot_req_mock,
        output_dir=tmp_path / "pilot_out",
    )
    assert p_rep["pilot_requests"] == 60
    assert p_rep["overrun_count"] == 1
    assert p_rep["recommended_worker_result_reserve_seconds"] == pytest.approx(0.250, abs=1e-6)
    assert p_rep["recommended_finalization_reserve_seconds"] == pytest.approx(0.135, abs=1e-6)

    # Wire calibration + crash recovery + evaluation consuming selected configs
    cal_ids = [81000 + i for i in range(20)]
    ev_ids = [82000 + i for i in range(100)]
    mat = make_request_matrix(
        cal_ids,
        ev_ids,
        e4_reserved_ids={70001},
        historical_excluded_ids={70002},
        reservations_verified=True,
    )
    fids = [str(r["food_id"]) for r in raw]
    ncodes = sorted({str(x["nutrient"]) for x in stage["nutrient_constraint_envelope"]})
    u2_200 = make_u2_tensor(fids, ncodes, frozen_seed=202612032, draws=200)
    fake_foods = {
        str(r["food_id"]): Food(
            str(r["food_id"]),
            str(r["category"]),
            str(r["dietary_type"]),
            "synthetic",
            r["nutrients_per_serving"],
        )
        for r in raw
    }

    def fake_prep(st, rows, mode):
        return SimpleNamespace(foods=fake_foods)

    def ok_req(*args, **kwargs):
        return RequestResult(
            status="accepted",
            basket={"f0": 3, "f1": 1, "f2": 1, "f3": 2, "f4": 1},
            objective=1.0,
            solver_calls=1,
            elapsed_seconds=0.35,
            pool_sizes_attempted=(6,),
            rejected_candidates=(),
            serialization_seconds=0.004,
            serialized_response="{}",
        )

    # Refusing evaluation without calibration selection artifact
    gate_ev = ExecutionGate(True, True, True, True, True, phase_authorized="evaluation")
    with pytest.raises(RuntimeError, match="E5_Calibration_Selection_Artifact"):
        runner.run_gated_phase(
            "evaluation",
            gate=gate_ev,
            matrix=mat,
            cases_by_id={i: {"stage2_input": stage} for i in ev_ids},
            catalogs_by_name={"C0_49": raw, "C250_250": raw, "Cmax_670": raw},
            u2_tensors_by_catalog={"C0_49": u2_200, "C250_250": u2_200, "Cmax_670": u2_200},
            worker_result_reserve_seconds=0.25,
            finalization_reserve_seconds=0.135,
            run_id="ev_no_cal",
            local_dir=tmp_path / "local",
            repo_runs_dir=tmp_path / "runs",
        )

    gate_cal = ExecutionGate(True, True, True, True, True, phase_authorized="calibration")
    crash_n = {"n": 0}

    def crash_on_10(*args, **kwargs):
        crash_n["n"] += 1
        if crash_n["n"] == 10:
            raise RuntimeError("simulated mid-calibration crash")
        return ok_req()

    with pytest.raises(RuntimeError, match="simulated mid-calibration crash"):
        runner.run_gated_phase(
            "calibration",
            gate=gate_cal,
            matrix=mat,
            cases_by_id={i: {"stage2_input": stage} for i in cal_ids},
            catalogs_by_name={"Cmax_670": raw},
            u2_tensors_by_catalog={"Cmax_670": u2_200},
            worker_result_reserve_seconds=0.25,
            finalization_reserve_seconds=0.135,
            run_id="cal_run_1",
            local_dir=tmp_path / "local",
            repo_runs_dir=tmp_path / "runs",
            request_executor=crash_on_10,
            context_preparer=fake_prep,
        )

    cal_seal = runner.run_gated_phase(
        "calibration",
        gate=gate_cal,
        matrix=mat,
        cases_by_id={i: {"stage2_input": stage} for i in cal_ids},
        catalogs_by_name={"Cmax_670": raw},
        u2_tensors_by_catalog={"Cmax_670": u2_200},
        worker_result_reserve_seconds=0.25,
        finalization_reserve_seconds=0.135,
        run_id="cal_run_1",
        local_dir=tmp_path / "local",
        repo_runs_dir=tmp_path / "runs",
        resume=True,
        request_executor=ok_req,
        context_preparer=fake_prep,
    )
    assert cal_seal["n_records"] == 360
    assert cal_seal["interrupted_or_uncertain_requests"] == 1
    assert cal_seal["selected_fixed_config"] in {"fixed_80", "fixed_160"}
    assert cal_seal["selected_adaptive_config"] in {"adaptive_80_160_full", "adaptive_160_320_full"}
