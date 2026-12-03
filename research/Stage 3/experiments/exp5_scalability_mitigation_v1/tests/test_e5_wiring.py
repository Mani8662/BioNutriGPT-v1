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
        run_id="pilot_test_run",
        local_dir=tmp_path / "pilot_local",
        output_dir=tmp_path / "pilot_out",
    )
    assert p_rep["pilot_requests"] == 60
    assert p_rep["overrun_count"] == 1
    assert p_rep["recommended_worker_result_reserve_seconds"] == pytest.approx(0.250, abs=1e-6)
    assert p_rep["recommended_finalization_reserve_seconds"] == pytest.approx(0.135, abs=1e-6)
    pilot_local_run = tmp_path / "pilot_local" / "pilot_runs" / "pilot_test_run"
    assert (pilot_local_run / "pilot_records_LOCAL.jsonl").exists()
    assert (pilot_local_run / "pilot_worker_timings_LOCAL.jsonl").exists()
    assert (pilot_local_run / "pilot_attempted_requests_LOCAL.jsonl").exists()
    assert (pilot_local_run / "RUN_COMPLETED_IMMUTABLE.json").exists()
    assert (tmp_path / "pilot_out" / "runs" / "pilot_test_run" / "RUN_COMPLETED_IMMUTABLE.json").exists()
    with pytest.raises(FileExistsError):
        runner.run_deadline_reserve_pilot(
            authorized=True,
            pilot_cases=pilot_cases,
            catalog_rows=raw,
            request_executor=pilot_req_mock,
            run_id="pilot_test_run",
            local_dir=tmp_path / "pilot_local",
            output_dir=tmp_path / "pilot_out",
        )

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


def test_ipc_transfer_and_censored_worker_timings(monkeypatch):
    """Verify IPC transfer uses worker_sent_monotonic/ipc_recv_monotonic and censored runs keep None."""
    import e5_solver_adapter as sa
    from e5_controller import SolverResult
    from e5_watchdog import WorkerOutcome

    monkeypatch.setattr(
        sa,
        "run_with_watchdog",
        lambda fn, payload, deadline: WorkerOutcome(
            status="completed",
            value=SolverResult(
                0,
                {"f0": 1},
                1.0,
                "OPTIMAL",
                1,
                stage_timings={
                    "matrix_build_s": 0.02,
                    "milp_s": 0.10,
                    "extraction_s": 0.01,
                    "worker_sent_monotonic": 10.0,
                },
            ),
            stage_timings={
                "worker_startup_s": 0.03,
                "ipc_recv_monotonic": 10.025,
                "ipc_and_teardown_s": 0.03,
                "os_termination_overhead_s": 0.0,
            },
            solver_calls=1,
            elapsed_seconds=0.20,
            deadline_overrun_seconds=0.0,
        ),
    )
    ok_res = sa.watchdog_solve(SimpleNamespace(), ("f0",), "arm_a_nominal_current", 1.0, 0.25)
    assert ok_res.stage_timings["ipc_transfer_s"] == pytest.approx(0.025, abs=1e-9)
    assert ok_res.stage_timings["ipc_and_teardown_s"] == pytest.approx(0.055, abs=1e-9)
    assert ok_res.stage_timings["worker_result_overhead_s"] == pytest.approx(0.065, abs=1e-9)

    monkeypatch.setattr(
        sa,
        "run_with_watchdog",
        lambda fn, payload, deadline: WorkerOutcome(
            status="timeout",
            value=None,
            error="timeout",
            stage_timings={
                "worker_startup_s": 0.03,
                "ipc_and_teardown_s": 0.02,
                "os_termination_overhead_s": 0.04,
            },
            solver_calls=1,
            elapsed_seconds=1.01,
            deadline_overrun_seconds=0.01,
        ),
    )
    to_res = sa.watchdog_solve(SimpleNamespace(), ("f0",), "arm_a_nominal_current", 1.0, 0.25)
    assert to_res.stage_timings["matrix_build_s"] is None
    assert to_res.stage_timings["milp_s"] is None
    assert to_res.stage_timings["extraction_s"] is None
    assert to_res.stage_timings["ipc_transfer_s"] is None
    assert to_res.stage_timings["worker_result_overhead_s"] is None


def test_pilot_safety_guards_call_ceiling_and_accepted_overrun(tmp_path):
    """Verify pilot rejects >90 total MILP calls and rejects accepted responses >5.0s."""
    stage, raw, _ = _fixture_stage_and_foods()
    pilot_cases = [{"SEQN": 96000 + i, "stage2_input": copy.deepcopy(stage)} for i in range(5)]

    def two_calls_per_req(*args, **kwargs):
        return RequestResult(
            status="accepted",
            basket={"f0": 1},
            objective=1.0,
            solver_calls=2,
            elapsed_seconds=0.40,
            pool_sizes_attempted=(6, 12),
            rejected_candidates=(),
            serialization_seconds=0.005,
            serialized_response="{}",
        )

    with pytest.raises(RuntimeError, match="90"):
        runner.run_deadline_reserve_pilot(
            authorized=True,
            pilot_cases=pilot_cases,
            catalog_rows=raw,
            request_executor=two_calls_per_req,
            run_id="pilot_over_90_calls",
            local_dir=tmp_path / "local_calls",
            output_dir=tmp_path / "out_calls",
        )

    def accepted_over_budget(*args, **kwargs):
        return RequestResult(
            status="accepted",
            basket={"f0": 1},
            objective=1.0,
            solver_calls=1,
            elapsed_seconds=5.05,
            pool_sizes_attempted=(6,),
            rejected_candidates=(),
            serialization_seconds=0.005,
            serialized_response="{}",
        )

    with pytest.raises(RuntimeError, match="5.0"):
        runner.run_deadline_reserve_pilot(
            authorized=True,
            pilot_cases=pilot_cases,
            catalog_rows=raw,
            request_executor=accepted_over_budget,
            run_id="pilot_accepted_overrun",
            local_dir=tmp_path / "local_acc",
            output_dir=tmp_path / "out_acc",
        )


def test_verify_pilot_prerequisites_checks(tmp_path, monkeypatch):
    """Verify cohort SHA-256, E4 disjointness, and C_max SHA-256 verification before pilot."""
    import hashlib

    root = tmp_path / "repo"
    exp_dir = root / "research" / "Stage 3" / "experiments" / "exp5_scalability_mitigation_v1"
    e3_exp_dir = root / "research" / "Stage 3" / "experiments" / "exp3_catalog_scalability_v1"
    local_dir = tmp_path / "exp5_local"
    e3_local_dir = tmp_path / "exp3_local"
    for d in (exp_dir, e3_exp_dir, local_dir, e3_local_dir / "catalogs"):
        d.mkdir(parents=True, exist_ok=True)

    def _w(path: Path, obj) -> str:
        raw_bytes = json.dumps(obj, indent=2).encode("utf-8")
        path.write_bytes(raw_bytes)
        return hashlib.sha256(raw_bytes).hexdigest()

    pilot_ids = [95001, 95002, 95003, 95004, 95005]
    cal_ids = [96001 + i for i in range(20)]
    ev_ids = [97001 + i for i in range(100)]
    e4_ids_path = tmp_path / "e4_ids.json"
    _w(
        e4_ids_path,
        {
            "historical_excluded_seqns_sorted": [60001, 60002],
            "calib_seqns_sorted": [70001 + i for i in range(25)],
            "eval_seqns_sorted": [71001 + i for i in range(100)],
        },
    )

    def _write_manifest(p_ids):
        h_ids = _w(
            local_dir / "e5_frozen_cohort_ids_LOCAL.json",
            {
                "pilot_seqns_sorted": sorted(p_ids),
                "calib_seqns_sorted": sorted(cal_ids),
                "eval_seqns_sorted": sorted(ev_ids),
            },
        )
        h_pilot = _w(local_dir / "e5_pilot_cases_LOCAL.json", [{"SEQN": pid} for pid in p_ids])
        h_cal = _w(local_dir / "e5_calib_cases_LOCAL.json", [{"SEQN": cid} for cid in cal_ids])
        h_ev = _w(local_dir / "e5_eval_cases_LOCAL.json", [{"SEQN": eid} for eid in ev_ids])
        _w(
            exp_dir / "E5_Cohort_Freeze_Manifest.json",
            {
                "restricted_local_sha256": {
                    "e5_frozen_cohort_ids_LOCAL.json": h_ids,
                    "e5_pilot_cases_LOCAL.json": h_pilot,
                    "e5_calib_cases_LOCAL.json": h_cal,
                    "e5_eval_cases_LOCAL.json": h_ev,
                }
            },
        )

    _write_manifest(pilot_ids)
    cmax_rows = [{"food_id": f"f{i}"} for i in range(670)]
    h_cmax = _w(e3_local_dir / "catalogs" / "C_max.json", cmax_rows)
    _w(e3_exp_dir / "pre_exec_freeze_manifest.json", {"catalog_sha256": {"C_max": h_cmax}})

    monkeypatch.setattr(cf, "verify_e4_reservations_and_pool", lambda **kwargs: {"gate_ready": True})

    res = runner.verify_pilot_prerequisites(
        root=root,
        exp_dir=exp_dir,
        local_dir=local_dir,
        e3_local_dir=e3_local_dir,
        e4_ids_path=e4_ids_path,
        live_historical_check=True,
    )
    assert res["all_passed"] is True
    assert res["pilot_count"] == 5
    assert res["cmax_catalog_sha256"] == h_cmax

    # Tamper cohort hash
    _w(local_dir / "e5_pilot_cases_LOCAL.json", [{"SEQN": 95001}])
    bad_hash = runner.verify_pilot_prerequisites(
        root=root, exp_dir=exp_dir, local_dir=local_dir, e3_local_dir=e3_local_dir, e4_ids_path=e4_ids_path, live_historical_check=True
    )
    assert bad_hash["all_passed"] is False
    assert any("SHA-256 mismatch" in e for e in bad_hash["errors"])

    # Restore valid hash but overlap with E4
    _write_manifest([70001, 95002, 95003, 95004, 95005])
    bad_overlap = runner.verify_pilot_prerequisites(
        root=root, exp_dir=exp_dir, local_dir=local_dir, e3_local_dir=e3_local_dir, e4_ids_path=e4_ids_path, live_historical_check=True
    )
    assert bad_overlap["all_passed"] is False
    assert any("overlap" in e for e in bad_overlap["errors"])

    # Restore valid pilot IDs, tamper C_max catalog
    _write_manifest(pilot_ids)
    _w(e3_local_dir / "catalogs" / "C_max.json", [{"food_id": "tampered"}])
    bad_cmax = runner.verify_pilot_prerequisites(
        root=root, exp_dir=exp_dir, local_dir=local_dir, e3_local_dir=e3_local_dir, e4_ids_path=e4_ids_path, live_historical_check=True
    )
    assert bad_cmax["all_passed"] is False
    assert any("C_max" in e for e in bad_cmax["errors"])


def test_missing_timestamp_never_zero_and_individual_worker_observations(monkeypatch, tmp_path):
    """Verify missing worker_sent_monotonic/ipc_recv_monotonic stay censored and individual worker observations are preserved."""
    import e5_solver_adapter as sa
    from e5_controller import SolverResult
    from e5_watchdog import WorkerOutcome

    # Missing worker_sent_monotonic must never substitute 0.0
    monkeypatch.setattr(
        sa,
        "run_with_watchdog",
        lambda fn, payload, deadline: WorkerOutcome(
            status="completed",
            value=SolverResult(1, None, message="deadline_before_milp", solver_calls=0, stage_timings={"matrix_build_s": 0.02}),
            stage_timings={"worker_startup_s": 0.01, "ipc_recv_monotonic": 5000.0, "ipc_and_teardown_s": 0.02, "os_termination_overhead_s": 0.0},
            solver_calls=0,
            elapsed_seconds=0.04,
            deadline_overrun_seconds=0.0,
        ),
    )
    miss_ts = sa.watchdog_solve(SimpleNamespace(), ("f0",), "arm_a_nominal_current", 1.0, 0.25)
    assert miss_ts.stage_timings["ipc_transfer_s"] is None
    assert miss_ts.stage_timings["worker_result_overhead_s"] is None

    # Individual worker observations (2 per request -> 120 total) preserved instead of request-level max
    stage, raw, _ = _fixture_stage_and_foods()
    pilot_cases = [{"SEQN": 97000 + i, "stage2_input": copy.deepcopy(stage)} for i in range(5)]

    def two_worker_obs(*args, **kwargs):
        return RequestResult(
            status="accepted",
            basket={"f0": 1},
            objective=1.0,
            solver_calls=1,
            elapsed_seconds=0.35,
            pool_sizes_attempted=(6, 12),
            rejected_candidates=(),
            serialization_seconds=0.005,
            serialized_response="{}",
            stage_timings={
                "preprocessing_s": 0.01,
                "ranking_s": 0.01,
                "verification_s": 0.02,
                "serialization_s": 0.005,
                "worker_result_overhead_s": 0.18,
                "parent_finalization_overhead_s": 0.025,
            },
            worker_stage_observations=(
                {"pool_size": 6, "solver_calls": 1, "worker_result_overhead_s": 0.04, "ipc_transfer_s": 0.01},
                {"pool_size": 12, "solver_calls": 0, "worker_result_overhead_s": 0.18, "ipc_transfer_s": 0.02},
            ),
        )

    rep = runner.run_deadline_reserve_pilot(
        authorized=True,
        pilot_cases=pilot_cases,
        catalog_rows=raw,
        request_executor=two_worker_obs,
        run_id="pilot_indiv_obs",
        local_dir=tmp_path / "local_obs",
        output_dir=tmp_path / "out_obs",
    )
    assert rep["worker_result_overhead_s"]["observed_count"] == 120
    wt_lines = (tmp_path / "local_obs" / "pilot_runs" / "pilot_indiv_obs" / "pilot_worker_timings_LOCAL.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(wt_lines) == 120
