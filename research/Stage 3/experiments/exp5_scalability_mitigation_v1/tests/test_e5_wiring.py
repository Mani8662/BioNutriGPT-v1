"""Tests for E5 5-second end-to-end budget charging, E4 cohort reservations, cohort freeze gate, and runner wiring."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

EXP_DIR = Path(__file__).resolve().parents[1]
WORKTREE_ROOT = EXP_DIR.parents[3]
sys.path.insert(0, str(EXP_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import e5_cohort_freeze as cf  # noqa: E402
import e5_pilot_and_runner as runner  # noqa: E402
from e5_controller import RequestResult, SolverResult  # noqa: E402
from e5_orchestration import ExecutionGate, make_request_matrix  # noqa: E402
from e5_solver_adapter import execute_e5_request  # noqa: E402
from test_e5_audit import _fixture_stage_and_foods  # noqa: E402


def test_five_second_budget_covers_all_eight_stages(monkeypatch):
    """Verify preprocessing, ranking, matrix, solving, extraction, IPC, verification, and serialization share one clock."""
    stage, raw, _ = _fixture_stage_and_foods()
    raw = list(raw)
    # Mock monotonic clock advancing 6.0s during execute_e5_request -> must report deadline_exceeded cleanly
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


def test_e4_reservations_and_cohort_freeze_gate():
    """Verify live E4 reservations (25 calib + 100 eval) & historical union (685) without accessing E4 outcomes."""
    rep = cf.verify_e4_reservations_and_pool(root=WORKTREE_ROOT)
    assert rep["gate_ready"] is True
    assert rep["historical_excluded_count"] == 685
    assert rep["e4_reserved_calib_count"] == 25
    assert rep["e4_reserved_eval_count"] == 100
    assert rep["eligible_unused_disjoint_count"] >= 125
    assert rep["e4_outcomes_accessed"] is False
    assert rep["e5_ids_frozen"] is False
    assert rep["seqn_identifiers_exposed"] is False

    with pytest.raises(PermissionError, match="authorized"):
        cf.freeze_e5_cohorts(authorized=False, root=WORKTREE_ROOT)


def test_dry_run_pilot_and_gated_checkpoint_wiring(tmp_path):
    audit = runner.run_dry_run_manifest_audit(root=WORKTREE_ROOT)
    assert audit["zero_milp_solves_executed"] is True
    assert audit["pilot_prespecified_requests"] == 60
    assert audit["calibration_requests"] == 360
    assert audit["evaluation_requests"] == 3600
    assert audit["e4_reservation_check"]["gate_ready"] is True

    stage, raw, _ = _fixture_stage_and_foods()
    pilot_cases = [{"SEQN": 95000 + i, "stage2_input": copy.deepcopy(stage)} for i in range(5)]

    with pytest.raises(PermissionError, match="authorize"):
        runner.run_deadline_reserve_pilot(authorized=False, pilot_cases=pilot_cases, catalog_rows=raw)

    def mock_req(*args, **kwargs):
        return RequestResult(
            status="accepted",
            basket={"f0": 2},
            objective=1.0,
            solver_calls=1,
            elapsed_seconds=0.42,
            pool_sizes_attempted=(6,),
            rejected_candidates=(),
            worker_overruns_seconds=(0.01,),
            deadline_overrun_seconds=0.0,
            serialization_seconds=0.005,
            serialized_response="{}",
        )

    p_rep = runner.run_deadline_reserve_pilot(
        authorized=True,
        pilot_cases=pilot_cases,
        catalog_rows=raw,
        request_executor=mock_req,
        output_dir=tmp_path / "pilot_out",
    )
    assert p_rep["pilot_requests"] == 60
    assert p_rep["overrun_count"] == 0
    assert (tmp_path / "pilot_out" / "Pilot_Reserve_Measurement_Report.json").exists()

    # Test gated calibration checkpoint + resume + immutable lock
    cal_ids = [81000 + i for i in range(20)]
    ev_ids = [82000 + i for i in range(100)]
    mat = make_request_matrix(
        cal_ids,
        ev_ids,
        e4_reserved_ids={70001},
        historical_excluded_ids={70002},
        reservations_verified=True,
    )
    gate_closed = ExecutionGate(True, True, True, True, True, phase_authorized=None)
    with pytest.raises(PermissionError, match="closed"):
        runner.run_gated_phase(
            "calibration",
            gate=gate_closed,
            matrix=mat,
            cases_by_id={i: {"stage2_input": stage} for i in cal_ids},
            catalogs_by_name={"Cmax_670": raw},
            worker_result_reserve_seconds=0.35,
            finalization_reserve_seconds=0.25,
            run_id="cal_closed",
            local_dir=tmp_path / "local",
            repo_runs_dir=tmp_path / "runs",
        )

    gate_cal = ExecutionGate(True, True, True, True, True, phase_authorized="calibration")
    calls = {"n": 0}

    def flaky_exec(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 11:
            raise RuntimeError("mid-calibration crash")
        return mock_req()

    with pytest.raises(RuntimeError, match="mid-calibration crash"):
        runner.run_gated_phase(
            "calibration",
            gate=gate_cal,
            matrix=mat,
            cases_by_id={i: {"stage2_input": stage} for i in cal_ids},
            catalogs_by_name={"Cmax_670": raw},
            worker_result_reserve_seconds=0.35,
            finalization_reserve_seconds=0.25,
            run_id="cal_resume_test",
            local_dir=tmp_path / "local",
            repo_runs_dir=tmp_path / "runs",
            request_executor=flaky_exec,
        )

    seal = runner.run_gated_phase(
        "calibration",
        gate=gate_cal,
        matrix=mat,
        cases_by_id={i: {"stage2_input": stage} for i in cal_ids},
        catalogs_by_name={"Cmax_670": raw},
        worker_result_reserve_seconds=0.35,
        finalization_reserve_seconds=0.25,
        run_id="cal_resume_test",
        local_dir=tmp_path / "local",
        repo_runs_dir=tmp_path / "runs",
        resume=True,
        request_executor=mock_req,
    )
    assert seal["n_records"] == 360
    assert seal["immutable"] is True
