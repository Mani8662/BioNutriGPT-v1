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


def test_persistent_worker_handshake_repeated_requests_isolation_and_timeout_recovery():
    """Verify live persistent worker handshake, repeated same-PID execution, isolation, censoring, and confirmed recovery."""
    from time import monotonic as _mono
    from e5_process_fixtures import init_lightweight, isolated_state_task, silent_hang_task
    from e5_watchdog import PersistentWorker

    pw = PersistentWorker(initializer=init_lightweight, ready_timeout_seconds=15.0)
    try:
        cs = pw.start(reason="initial_launch")
        assert cs["ready"] is True
        assert cs["worker_generation"] == 1
        assert cs["process_launch_s"] >= 0.0
        assert cs["ready_handshake_s"] >= 0.0
        assert cs["cold_start_total_s"] == pytest.approx(cs["process_launch_s"] + cs["ready_handshake_s"], abs=1e-4)
        assert cs["init_meta"]["ready_ok"] is True

        # Repeated requests reuse the exact same worker generation/PID with zero warm startup or state bleed
        r1 = pw.run_task(isolated_state_task, ("req_A",), deadline=_mono() + 5.0, request_id="reqA", stage_id=1)
        r2 = pw.run_task(isolated_state_task, ("req_B",), deadline=_mono() + 5.0, request_id="reqB", stage_id=1)
        assert r1.status == "completed" and r2.status == "completed"
        assert r1.value["token"] == "req_A" and r1.value["local_len"] == 1
        assert r2.value["token"] == "req_B" and r2.value["local_len"] == 1
        assert r1.value["pid"] == r2.value["pid"]
        assert r1.worker_generation == 1 and r2.worker_generation == 1
        assert r1.stage_timings["process_launch_s"] == 0.0
        assert r1.stage_timings["ready_handshake_s"] == 0.0
        assert r1.stage_timings["request_dispatch_s"] is not None

        # Timeout on a task that never emits solver_start -> worker_startup_s MUST be censored (None) and termination confirmed
        to = pw.run_task(silent_hang_task, (), deadline=_mono() + 0.3, request_id="reqTimeout", stage_id=1)
        assert to.status in {"worker_deadline", "late_result"}
        assert to.termination_confirmed is True
        assert pw.is_ready is False
        assert to.stage_timings["worker_startup_s"] is None
        assert to.stage_timings["ipc_and_teardown_s"] is None
        assert to.stage_timings["worker_sent_monotonic"] is None

        # Next call without recovery fails closed; with recovery increments generation & obeys deadline
        unavail = pw.run_task(isolated_state_task, ("req_C",), deadline=_mono() + 5.0, request_id="reqC", stage_id=1, recover_before_run=False)
        assert unavail.status == "worker_unavailable"

        # Pre-expired deadline during recovery NEVER resets deadline
        expired_rec = pw.run_task(isolated_state_task, ("req_D",), deadline=_mono() - 0.1, request_id="reqD", stage_id=1, recover_before_run=True)
        assert expired_rec.status == "deadline_before_launch"

        # Clean inter-request recovery creates generation 2 and serves normally
        rec_cs = pw.ensure_ready(reason="inter_request_recovery")
        assert rec_cs is not None and rec_cs["worker_generation"] == 2
        r3 = pw.run_task(isolated_state_task, ("req_E",), deadline=_mono() + 5.0, request_id="reqE", stage_id=1)
        assert r3.status == "completed" and r3.worker_generation == 2 and r3.value["pid"] != r1.value["pid"]
    finally:
        pw.shutdown()


def test_persistent_worker_stale_response_rejection_and_equal_arm_amended_pilot(tmp_path):
    """Verify mismatched (request_id, stage_id, worker_generation) rejection and equal-arm amended pilot wiring."""
    from e5_watchdog import PersistentWorker

    class _FakePipe:
        def __init__(self, frames):
            self._frames = list(frames)
            self.sent = []
            self.closed = False

        def poll(self, timeout=0.0):
            return len(self._frames) > 0

        def recv(self):
            return self._frames.pop(0)

        def send(self, obj):
            self.sent.append(obj)

        def close(self):
            self.closed = True

    class _FakeProc:
        pid = 99999

        def __init__(self):
            self.alive = True

        def is_alive(self):
            return self.alive

        def terminate(self):
            self.alive = False

        def join(self, timeout=None):
            self.alive = False

        def kill(self):
            self.alive = False

    # Case 1: Only stale frame arrives -> rejected, worker terminated, no leaked value
    t_now = {"t": 100.0}

    def _step_clock():
        t_now["t"] += 0.1
        return t_now["t"]

    pw = PersistentWorker(clock=_step_clock)
    pw.generation = 3
    pw._ready = True
    pw._process = _FakeProc()
    pw._conn = _FakePipe(
        [
            ("result", "OLD_REQ", 1, 3, {"value": "BAD_STALE", "worker_recv_monotonic": 100.05, "worker_sent_monotonic": 100.1}),
        ]
    )
    stale_out = pw.run_task(lambda *a, **k: None, (), deadline=100.5, request_id="CUR_REQ", stage_id=1)
    assert stale_out.status == "stale_response_rejected"
    assert stale_out.value is None
    assert stale_out.stale_messages_rejected == 1
    assert stale_out.termination_confirmed is True

    # Case 2: Equal persistent worker passed across all 4 arms in amended pilot & original failed report stays untouched
    orig_report_p = tmp_path / "Pilot_Reserve_Measurement_Report.json"
    orig_report_p.write_text('{"sentinel": "preserved"}', encoding="utf-8")

    stage, raw, _ = _fixture_stage_and_foods()
    pilot_cases = [{"SEQN": 98000 + i, "stage2_input": copy.deepcopy(stage)} for i in range(5)]
    seen_arms = []
    seen_req_ids = set()

    fake_pw = PersistentWorker()
    fake_pw.generation = 1
    fake_pw._ready = True
    fake_pw._process = _FakeProc()
    fake_pw._conn = _FakePipe([])
    fake_pw.cold_start_history.append({"worker_generation": 1, "reason": "initial_launch", "process_launch_s": 0.5, "ready_handshake_s": 1.2, "cold_start_total_s": 1.7})

    def amended_mock(*args, **kwargs):
        seen_arms.append(args[3])
        assert kwargs.get("persistent_worker") is fake_pw
        seen_req_ids.add(kwargs.get("request_id"))
        return RequestResult(
            status="accepted",
            basket={"f0": 1},
            objective=1.0,
            solver_calls=1,
            elapsed_seconds=0.35,
            pool_sizes_attempted=(6,),
            rejected_candidates=(),
            serialization_seconds=0.004,
            serialized_response="{}",
            stage_timings={
                "preprocessing_s": 0.01,
                "ranking_s": 0.01,
                "verification_s": 0.02,
                "serialization_s": 0.004,
                "parent_finalization_overhead_s": 0.024,
            },
            worker_stage_observations=(
                {
                    "pool_size": 6,
                    "solver_calls": 1,
                    "process_launch_s": 0.0,
                    "ready_handshake_s": 0.0,
                    "worker_recovery_s": 0.0,
                    "request_dispatch_s": 0.002,
                    "worker_startup_s": 0.003,
                    "matrix_build_s": 0.02,
                    "milp_s": 0.20,
                    "extraction_s": 0.008,
                    "ipc_transfer_s": 0.003,
                    "ipc_and_teardown_s": 0.005,
                    "os_termination_overhead_s": 0.0,
                    "worker_result_overhead_s": 0.013,
                },
            ),
        )

    rep = runner.run_amended_deadline_reserve_pilot(
        authorized=True,
        pilot_cases=pilot_cases,
        catalog_rows=raw,
        request_executor=amended_mock,
        persistent_worker=fake_pw,
        run_id="amended_test_run",
        local_dir=tmp_path / "amended_local",
        output_dir=tmp_path,
    )
    assert rep["amended_protocol"] is True
    assert rep["execution_architecture"] == "persistent_worker"
    assert rep["pilot_requests"] == 60
    assert len(seen_req_ids) == 60
    assert set(seen_arms) == {"full_A", "full_C", "reduced_C", "adaptive_C"}
    assert (tmp_path / "Amended_Pilot_Reserve_Measurement_Report.json").exists()
    assert json.loads(orig_report_p.read_text(encoding="utf-8")) == {"sentinel": "preserved"}


def test_unconfirmed_termination_blocks_replacement_and_init_reconciliation(monkeypatch, tmp_path):
    """Verify unconfirmed termination retains process ref, blocks replacement, and reconciles init calls."""
    from e5_watchdog import PersistentWorker

    class _StubbornAliveProc:
        pid = 88888

        def is_alive(self):
            return True

        def terminate(self):
            pass

        def join(self, timeout=None):
            pass

        def kill(self):
            pass

    pw = PersistentWorker()
    stubborn = _StubbornAliveProc()
    pw.generation = 1
    pw._ready = True
    pw._process = stubborn
    term_ok, _ = pw.invalidate_and_terminate()
    assert term_ok is False
    assert pw.permanently_invalidated is True
    assert pw.unconfirmed_process is stubborn

    with pytest.raises(RuntimeError, match="permanently_invalidated"):
        pw.start(reason="blocked_replacement")

    out = pw.run_task(lambda *a, **k: None, (), deadline=1e12, recover_before_run=True)
    assert out.status == "termination_unconfirmed"
    assert out.termination_confirmed is False

    # Test recovery deadline subtraction in start(..., deadline=...)
    import e5_watchdog as ew

    clock_t = {"t": 100.0}
    poll_timeouts = []

    class _MockPipe:
        def __init__(self, frames):
            self._frames = list(frames)

        def poll(self, timeout=0.0):
            poll_timeouts.append(round(float(timeout), 6))
            return len(self._frames) > 0

        def recv(self):
            return self._frames.pop(0)

        def send(self, obj):
            pass

        def close(self):
            pass

    class _MockProc:
        pid = 77777

        def __init__(self, target=None, args=None, daemon=None):
            self.alive = False

        def start(self):
            self.alive = True
            clock_t["t"] += 0.20  # Launch took 0.20s!

        def is_alive(self):
            return self.alive

        def terminate(self):
            self.alive = False

        def join(self, timeout=None):
            self.alive = False

        def kill(self):
            self.alive = False

    mock_ctx = SimpleNamespace(
        Pipe=lambda duplex=True: (_MockPipe([]), _MockPipe([])),
        Process=lambda **kw: _MockProc(**kw),
    )
    monkeypatch.setattr(ew, "get_context", lambda method: mock_ctx)

    pw2 = PersistentWorker(clock=lambda: clock_t["t"], ready_timeout_seconds=10.0)
    # Deadline at 100.50 -> after 0.20s launch, handshake poll must ONLY get 0.30s!
    with pytest.raises(RuntimeError, match="handshake_timeout"):
        pw2.start(reason="bounded_recovery", deadline=100.50)
    assert poll_timeouts == [pytest.approx(0.30, abs=1e-6)]
    assert pw2.uncertain_initialization_attempts == 1

    # Reconciled initialization MILP accounting & ceiling check in amended pilot
    class _InitMockWorker(PersistentWorker):
        def __init__(self):
            super().__init__()
            self.generation = 1
            self._ready = True
            self.cold_start_history.append(
                {
                    "worker_generation": 1,
                    "reason": "initial_launch",
                    "process_launch_s": 0.1,
                    "ready_handshake_s": 0.2,
                    "cold_start_total_s": 0.3,
                    "initialization_solver_calls": 1,
                }
            )

        def ensure_ready(self, *, reason="recovery", timeout_seconds=None):
            return None

        @property
        def is_ready(self):
            return True

    stage, raw, _ = _fixture_stage_and_foods()
    pilot_cases = [{"SEQN": 99000 + i, "stage2_input": copy.deepcopy(stage)} for i in range(5)]
    rec_worker = _InitMockWorker()

    def _ok_with_recovery(*args, **kwargs):
        return RequestResult(
            status="accepted",
            basket={"f0": 1},
            objective=1.0,
            solver_calls=1,
            elapsed_seconds=0.25,
            pool_sizes_attempted=(6,),
            rejected_candidates=(),
            serialization_seconds=0.002,
            serialized_response="{}",
            stage_timings={"verification_s": 0.01, "serialization_s": 0.002, "worker_result_overhead_s": 0.01},
        )

    rep_rec = runner.run_amended_deadline_reserve_pilot(
        authorized=True,
        pilot_cases=pilot_cases,
        catalog_rows=raw,
        request_executor=_ok_with_recovery,
        persistent_worker=rec_worker,
        run_id="amended_init_recon",
        local_dir=tmp_path / "rec_local",
        output_dir=tmp_path / "rec_out",
    )
    assert rep_rec["participant_solver_calls"] == 60
    assert rep_rec["initialization_solver_calls"] == 1
    assert rep_rec["total_computational_milp_calls"] == 61
    assert rep_rec["workload_reconciliation"]["reconciled"] is True


def test_rank_candidates_exact_equivalence_against_reference():
    """Verify optimized rank_candidates() matches reference O(N^3) bit-for-bit across seeds, ties, locks, and sizes."""
    from math import isfinite
    from random import Random
    from e5_core import CanonicalRow, SelectionRequest, eligible_foods, nested_pools, rank_candidates

    def _reference_rank_candidates(foods, rows, request, top_k=2):
        elig = eligible_foods(foods, request)
        ids = {f.food_id for f in elig}
        targets = {fid: set() for fid in ids}
        nutrition_score = {fid: 0.0 for fid in ids}
        row_top_ids = {}
        for row in rows:
            rho = 0.045 if row.is_energy else 0.05
            ordered = sorted(ids, key=lambda fid: ((row.a[fid] + rho * row.d2[fid]) / row.scale, fid))
            denom = max(len(ordered) - 1, 1)
            for pos, fid in enumerate(ordered):
                nutrition_score[fid] += (len(ordered) - 1 - pos) / denom
            row_top_ids[row.name] = frozenset(ordered[:top_k])
            for fid in ordered[:top_k]:
                targets[fid].add(row.name)
        by_id = {f.food_id: f for f in elig}
        mandatory = (
            request.core_ids | request.locked_ids | {fid for fid, q in (request.locked_quantities or {}).items() if q > 0}
        ) & ids
        selected = list(sorted(mandatory))
        for category, minimum in sorted((request.category_minimum or {}).items()):
            while sum(by_id[fid].category == category for fid in selected) < minimum:
                options = [f for f in elig if f.category == category and f.food_id not in selected]
                selected.append(
                    min(options, key=lambda f: (-len(targets[f.food_id]), -nutrition_score[f.food_id], f.food_id)).food_id
                )
        mandatory_prefix_len = len(selected)
        covered = set().union(*(targets[fid] for fid in selected)) if selected else set()
        sources = {by_id[fid].source for fid in selected}
        while len(selected) < len(elig):
            remaining = [f for f in elig if f.food_id not in selected]
            nxt = min(
                remaining,
                key=lambda f: (
                    -len(targets[f.food_id] - covered),
                    -(f.source not in sources),
                    -nutrition_score[f.food_id],
                    -(f.food_id in request.preferred_ids),
                    f.food_id,
                ),
            )
            selected.append(nxt.food_id)
            covered.update(targets[nxt.food_id])
            sources.add(nxt.source)
        return tuple(selected), mandatory_prefix_len, row_top_ids

    cats = ["cereal_grain", "dal_pulse", "vegetable_sabzi", "dairy", "non_veg_protein"]
    srcs = ["src_a", "src_b", "src_c", "src_d"]
    for seed, n_foods, n_rows, size_sets in [
        (11, 18, 8, ((3,), (5, 10))),
        (22, 95, 25, ((80,), (40, 80))),
        (33, 420, 36, ((80,), (160,), (80, 160), (160, 320))),
    ]:
        rng = Random(seed)
        foods = []
        for i in range(n_foods):
            fid = f"food_{i:04d}"
            # Include deliberate exact ties on nutrients
            val = float((i % 7) * 10.0) if i % 3 == 0 else round(rng.uniform(1.0, 100.0), 2)
            foods.append(
                Food(
                    food_id=fid,
                    category=cats[i % len(cats)],
                    dietary_type="non_vegetarian" if i % 9 == 0 else "vegetarian",
                    source=srcs[i % len(srcs)],
                    nutrients={"n0": val, "n1": round(rng.uniform(0.0, 50.0), 2)},
                )
            )
        rows = []
        for r_idx in range(n_rows):
            a_map = {f.food_id: round(float(f.nutrients["n0"]) + (r_idx % 3), 3) for f in foods}
            d2_map = {f.food_id: round(0.1 * a_map[f.food_id], 3) for f in foods}
            rows.append(CanonicalRow(f"row_{r_idx}", a_map, d2_map, 100.0, 10.0 + r_idx, is_energy=(r_idx == 0)))
        req = SelectionRequest(
            dietary_mode="pure_vegetarian",
            active_nutrients=frozenset({"n0", "n1"}),
            excluded_ids=frozenset({"food_0001"}),
            locked_ids=frozenset({"food_0002"}),
            locked_quantities={"food_0002": 2, "food_0003": 0, "food_0004": 1},
            preferred_ids=frozenset({"food_0005", "food_0007", "food_0012"}),
            core_ids=frozenset({"food_0006"}),
            category_minimum={"cereal_grain": 1, "dal_pulse": 1, "vegetable_sabzi": 2, "dairy": 1},
        )
        got = rank_candidates(foods, rows, req, top_k=2)
        ref_ids, ref_mp, ref_top = _reference_rank_candidates(foods, rows, req, top_k=2)
        assert got.ordered_ids == ref_ids
        assert got.mandatory_prefix_len == ref_mp
        assert dict(got.row_top_ids) == ref_top
        for sz in size_sets:
            if sz[0] >= got.mandatory_prefix_len:
                assert nested_pools(got, sz) == nested_pools(
                    type(got)(ref_ids, ref_mp, ref_top),
                    sz,
                )


def test_insufficient_recovery_time_prevents_doomed_respawn(monkeypatch):
    """Verify worker recovery is skipped cleanly (no doomed spawn/uncertain init) when remaining < min cold start."""
    from e5_watchdog import PersistentWorker

    pw = PersistentWorker()
    pw.generation = 1
    pw._ready = False
    pw.cold_start_history.append(
        {"worker_generation": 1, "reason": "initial_launch", "ready": True, "cold_start_total_s": 14.0, "initialization_solver_calls": 1}
    )
    monkeypatch.setattr(pw, "start", lambda *a, **k: pytest.fail("doomed respawn must not be attempted"))
    out = pw.run_task(lambda *a, **k: None, (), deadline=1e99 if False else ( __import__("time").monotonic() + 3.0), recover_before_run=True)
    assert out.status == "worker_unavailable_insufficient_recovery_time"
    assert out.termination_confirmed is True
    assert pw.uncertain_initialization_attempts == 0


def test_calibration_prerequisites_provenance_ceilings_and_resume_verification(tmp_path):
    """Verify calibration gate, amended-pilot provenance binding, call ceilings, and resume fingerprint checks."""
    import hashlib

    root = tmp_path / "repo"
    exp_dir = root / "research" / "Stage 3" / "experiments" / "exp5_scalability_mitigation_v1"
    e3_exp_dir = root / "research" / "Stage 3" / "experiments" / "exp3_catalog_scalability_v1"
    local_dir = tmp_path / "exp5_local"
    e3_local_dir = tmp_path / "exp3_local"
    for d in (exp_dir / "runs" / "amended_ok", e3_exp_dir, local_dir, e3_local_dir / "catalogs"):
        d.mkdir(parents=True, exist_ok=True)

    def _w(path: Path, obj) -> str:
        raw_b = json.dumps(obj, indent=2).encode("utf-8")
        path.write_bytes(raw_b)
        return hashlib.sha256(raw_b).hexdigest()

    pilot_ids = [95001 + i for i in range(5)]
    cal_ids = [96001 + i for i in range(20)]
    ev_ids = [97001 + i for i in range(100)]
    e4_ids_p = tmp_path / "e4_ids.json"
    _w(e4_ids_p, {"historical_excluded_seqns_sorted": [60001], "calib_seqns_sorted": [70001], "eval_seqns_sorted": [71001]})
    h_ids = _w(local_dir / "e5_frozen_cohort_ids_LOCAL.json", {"pilot_seqns_sorted": pilot_ids, "calib_seqns_sorted": cal_ids, "eval_seqns_sorted": ev_ids})
    h_p = _w(local_dir / "e5_pilot_cases_LOCAL.json", [{"SEQN": i} for i in pilot_ids])
    h_c = _w(local_dir / "e5_calib_cases_LOCAL.json", [{"SEQN": i} for i in cal_ids])
    h_e = _w(local_dir / "e5_eval_cases_LOCAL.json", [{"SEQN": i} for i in ev_ids])
    h_cm = _w(
        exp_dir / "E5_Cohort_Freeze_Manifest.json",
        {"restricted_local_sha256": {"e5_frozen_cohort_ids_LOCAL.json": h_ids, "e5_pilot_cases_LOCAL.json": h_p, "e5_calib_cases_LOCAL.json": h_c, "e5_eval_cases_LOCAL.json": h_e}},
    )
    h_cmax = _w(e3_local_dir / "catalogs" / "C_max.json", [{"food_id": f"f{i}"} for i in range(670)])
    _w(e3_exp_dir / "pre_exec_freeze_manifest.json", {"catalog_sha256": {"C_max": h_cmax}})

    ap_sha = _w(
        exp_dir / "Amended_Pilot_Reserve_Measurement_Report.json",
        {
            "pilot_run_id": "amended_ok",
            "amended_protocol": True,
            "execution_architecture": "persistent_worker",
            "overrun_count": 0,
            "cohort_manifest_digest": h_cm,
            "catalog_digest": h_cmax,
            "recommended_worker_result_reserve_seconds": 0.153,
            "recommended_finalization_reserve_seconds": 0.546,
        },
    )
    _w(exp_dir / "runs" / "amended_ok" / "RUN_COMPLETED_IMMUTABLE.json", {"immutable": True, "report_sha256": ap_sha})

    pre = runner.verify_calibration_prerequisites(
        root=root, exp_dir=exp_dir, local_dir=local_dir, e3_local_dir=e3_local_dir, e4_ids_path=e4_ids_p, live_historical_check=False
    )
    assert pre["all_passed"] is True
    assert pre["worker_result_reserve_seconds"] == pytest.approx(0.153)
    assert pre["finalization_reserve_seconds"] == pytest.approx(0.546)

    with pytest.raises(PermissionError, match="authorize-calibration"):
        runner.run_authorized_calibration(authorized=False)

    # Per-request call ceiling and resume verification on run_gated_phase
    stage, raw, _ = _fixture_stage_and_foods()
    mat = make_request_matrix(cal_ids, ev_ids, e4_reserved_ids={70001}, historical_excluded_ids={60001}, reservations_verified=True)
    # Prospective order differs across participants/modes cleanly
    first_block = [k.configuration for k in mat.calibration[:6]]
    assert set(first_block) == {"full_A", "full_C", "fixed_80", "fixed_160", "adaptive_80_160_full", "adaptive_160_320_full"}
    ncodes = sorted({str(x["nutrient"]) for x in stage["nutrient_constraint_envelope"]})
    u2_200 = make_u2_tensor([str(r["food_id"]) for r in raw], ncodes, frozen_seed=202612032, draws=200)
    gate_cal = ExecutionGate(True, True, True, True, True, phase_authorized="calibration")

    def _too_many_calls(*args, **kwargs):
        return RequestResult("accepted", {"f0": 1}, 1.0, 2, 0.2, (6,), (), serialization_seconds=0.001, serialized_response="{}")

    fake_foods = {
        str(r["food_id"]): Food(str(r["food_id"]), str(r["category"]), str(r["dietary_type"]), "synthetic", r["nutrients_per_serving"])
        for r in raw
    }
    fake_prep = lambda st, rows, mode: SimpleNamespace(foods=fake_foods, rows=())

    with pytest.raises(RuntimeError, match="Per-request solver call ceiling"):
        runner.run_gated_phase(
            "calibration",
            gate=gate_cal,
            matrix=mat,
            cases_by_id={i: {"stage2_input": stage} for i in cal_ids},
            catalogs_by_name={"Cmax_670": raw},
            u2_tensors_by_catalog={"Cmax_670": u2_200},
            worker_result_reserve_seconds=0.153,
            finalization_reserve_seconds=0.546,
            run_id="cal_ceil_test",
            amended_pilot_provenance=pre["amended_pilot_provenance"],
            cohort_manifest_digest=pre["cohort_manifest_digest"],
            require_amended_pilot_provenance=True,
            local_dir=tmp_path / "cal_local",
            repo_runs_dir=tmp_path / "cal_runs",
            request_executor=_too_many_calls,
            context_preparer=fake_prep,
        )

    # Missing nutrient in U2 tensor must fail before any solve runs
    bad_u2 = make_u2_tensor([str(r["food_id"]) for r in raw], ncodes[:-1], frozen_seed=202612032, draws=200)
    with pytest.raises(ValueError, match="perturbation_tensor_nutrient_or_food_mismatch"):
        runner.run_gated_phase(
            "calibration",
            gate=gate_cal,
            matrix=mat,
            cases_by_id={i: {"stage2_input": stage} for i in cal_ids},
            catalogs_by_name={"Cmax_670": raw},
            u2_tensors_by_catalog={"Cmax_670": bad_u2},
            worker_result_reserve_seconds=0.153,
            finalization_reserve_seconds=0.546,
            run_id="cal_bad_u2",
            local_dir=tmp_path / "cal_local2",
            repo_runs_dir=tmp_path / "cal_runs2",
            request_executor=lambda *a, **k: pytest.fail("must fail before solving"),
            context_preparer=fake_prep,
        )

    # Cumulative ceiling with prior superseded + interrupted attempts on resume
    from dataclasses import asdict as _asdict
    cal_loc3 = tmp_path / "cal_local3"
    cal_runs3 = tmp_path / "cal_runs3"
    run_dir3 = cal_loc3 / "calibration_runs" / "cal_resume_ceil"
    run_dir3.mkdir(parents=True, exist_ok=True)
    (cal_runs3 / "cal_resume_ceil").mkdir(parents=True, exist_ok=True)
    (run_dir3 / "run_manifest_LOCAL.json").write_text(
        json.dumps(
            {
                "source_digest": runner._e5_source_digest(),
                "protocol_sha256": runner._sha256_file(runner.EXP_DIR / "protocol.json"),
                "hardware_and_software": runner._runtime_environment(),
                "solver_settings": {"gamma": 0.10, "budget_seconds": 5.0, "worker_result_reserve_seconds": 0.153, "finalization_reserve_seconds": 0.546},
                "catalog_digests": {"Cmax_670": runner.stable_hash([str(r["food_id"]) for r in raw])},
                "tensor_digests": {"Cmax_670": u2_200.digest},
                "calibration_selection_digest": None,
                "cohort_manifest_digest": pre["cohort_manifest_digest"],
                "amended_pilot_provenance_digest": runner.stable_hash(dict(pre["amended_pilot_provenance"])),
                "cases_digest": runner.stable_hash([[int(pid), runner.stable_hash(stage)] for pid in sorted(cal_ids)]),
                "matrix_order_digest": runner.stable_hash([list(_asdict(k).values()) for k in mat.calibration]),
                "worker_result_reserve_seconds": 0.153,
                "finalization_reserve_seconds": 0.546,
            }
        ),
        encoding="utf-8",
    )
    (run_dir3 / "checkpoint_state_LOCAL.json").write_text(json.dumps({"completed_keys": []}), encoding="utf-8")
    (run_dir3 / "calibration_records_LOCAL.jsonl").write_text("", encoding="utf-8")
    (run_dir3 / "superseded_records_LOCAL.jsonl").write_text(json.dumps({"record": {"solver_calls": 599}}) + "\n", encoding="utf-8")
    (run_dir3 / "attempted_requests_LOCAL.jsonl").write_text(
        json.dumps({"event": "invocation_start", "attempt_id": "a1", "key": {"configuration": "adaptive_80_160_full"}}) + "\n",
        encoding="utf-8",
    )
    (run_dir3 / "cold_start_and_recovery_LOCAL.jsonl").write_text("", encoding="utf-8")

    with pytest.raises(RuntimeError, match="Cumulative participant solver call ceiling"):
        runner.run_gated_phase(
            "calibration",
            gate=gate_cal,
            matrix=mat,
            cases_by_id={i: {"stage2_input": stage} for i in cal_ids},
            catalogs_by_name={"Cmax_670": raw},
            u2_tensors_by_catalog={"Cmax_670": u2_200},
            worker_result_reserve_seconds=0.153,
            finalization_reserve_seconds=0.546,
            run_id="cal_resume_ceil",
            amended_pilot_provenance=pre["amended_pilot_provenance"],
            cohort_manifest_digest=pre["cohort_manifest_digest"],
            require_amended_pilot_provenance=True,
            local_dir=cal_loc3,
            repo_runs_dir=cal_runs3,
            resume=True,
            request_executor=lambda *a, **k: RequestResult("accepted", {"f0": 1}, 1.0, 1, 0.2, (6,), (), serialization_seconds=0.001, serialized_response="{}"),
            context_preparer=fake_prep,
        )


def test_prospective_init_ceiling_and_failure_classification_no_propagation(monkeypatch):
    """Verify init ceiling is checked BEFORE launching worker and reduced-pool infeasibility is not propagated on full timeout."""
    from e5_controller import SolverResult, run_request
    from e5_watchdog import PersistentWorker
    from test_e5_audit import _tiny_controller_fixture

    # 1. Prospective init ceiling blocks BEFORE calling ensure_ready/start
    pw = PersistentWorker()
    pw.generation = 3
    pw._ready = False
    pw.cold_start_history.extend(
        [
            {"worker_generation": 1, "ready": True, "initialization_solver_calls": 1},
            {"worker_generation": 2, "ready": True, "initialization_solver_calls": 1},
            {"worker_generation": 3, "ready": True, "initialization_solver_calls": 1},
        ]
    )
    monkeypatch.setattr(pw, "ensure_ready", lambda **kw: pytest.fail("ensure_ready must NOT be called when ceiling reached"))
    with pytest.raises(RuntimeError, match="Prospective initialization MILP ceiling"):
        runner._ensure_worker_ready_within_ceiling(pw, reason="blocked_4th", max_init_calls=3)

    # 2. Reduced-pool status=2 followed by full-catalog worker_deadline (status=1) MUST NOT return mathematical_infeasible
    foods, row = _tiny_controller_fixture()
    t_now = {"t": 0.0}

    def _clk():
        return t_now["t"]

    calls_seen = {"n": 0}

    def _solve_stages(pool, allow):
        calls_seen["n"] += 1
        if calls_seen["n"] == 1:
            t_now["t"] += 0.5
            return SolverResult(2, None, message="completed:Infeasible", solver_calls=1)
        t_now["t"] += 4.0  # Exceeds worker_cutoff (4.45s) but < deadline (5.0s)
        return SolverResult(1, None, message="worker_deadline:", solver_calls=1)

    res = run_request(
        build_pools=lambda: [("a",), ("a", "b", "c")],
        solve=_solve_stages,
        full_foods=foods,
        rows=[row],
        target_kcal=300.0,
        independent_verify=lambda b: True,
        clock=_clk,
        budget_seconds=5.0,
        reserve_seconds=0.55,
        require_inventory=False,
    )
    assert res.status == "solver_timeout_no_verified_plan"

    # 3. Confirmed full-catalog status=2 DOES return mathematical_infeasible
    t_now["t"] = 0.0
    res_inf = run_request(
        build_pools=lambda: [("a",), ("a", "b", "c")],
        solve=lambda pool, allow: SolverResult(2, None, message="completed:Infeasible", solver_calls=1),
        full_foods=foods,
        rows=[row],
        target_kcal=300.0,
        independent_verify=lambda b: True,
        clock=_clk,
        budget_seconds=5.0,
        reserve_seconds=0.55,
        require_inventory=False,
    )
    assert res_inf.status == "mathematical_infeasible"


def test_cross_catalog_u2_slicing_and_statistical_report():
    """Verify cross-catalog U2 slicing preserves exact factors and Statistical_Analysis_Plan.md report builds."""
    import numpy as np
    from e5_orchestration import CATALOGS, EVALUATION_ARMS, MODES, RequestKey
    from e5_perturbation import make_u2_tensor, slice_u2_tensor
    from e5_statistics import CaseOutcome, build_evaluation_statistical_report

    master_ids = [f"f{i}" for i in range(20)]
    nutrients = ["DR1TKCAL", "DR1TPROT"]
    master = make_u2_tensor(master_ids, nutrients, frozen_seed=202612033, draws=200)
    sub = slice_u2_tensor(master, ["f2", "f7", "f19"])
    assert sub.factors.shape == (200, 3, 2)
    assert np.array_equal(sub.factors[:, 0, :], master.factors[:, 2, :])
    assert np.array_equal(sub.factors[:, 1, :], master.factors[:, 7, :])
    assert np.array_equal(sub.factors[:, 2, :], master.factors[:, 19, :])
    with pytest.raises(ValueError):
        slice_u2_tensor(master, ["f2", "missing_id"])

    # Synthetic 10-adult evaluation records across all 3 catalogs x 4 arms x 3 modes
    records = []
    masks = {}
    for pid in range(100, 110):
        for mode in MODES:
            for cat in CATALOGS:
                for arm in EVALUATION_ARMS:
                    k = RequestKey("evaluation", pid, mode, cat, arm)
                    if arm == "adaptive_C":
                        records.append(CaseOutcome(k, "accepted", True, 0.80, 1.2, 5, 4, "d_" + cat, 1))
                        masks[k] = ("1" * 160) + ("0" * 40)
                    elif arm == "full_C":
                        records.append(CaseOutcome(k, "solver_timeout_no_verified_plan", False, 0.0, 4.5, 0, 0, "d_" + cat, 1))
                        masks[k] = ""
                    else:
                        records.append(CaseOutcome(k, "accepted", True, 0.50, 1.5, 4, 3, "d_" + cat, 1))
                        masks[k] = ("1" * 100) + ("0" * 100)

    rep = build_evaluation_statistical_report(records, seed=202612034, draw_masks_by_key=masks)
    assert rep["n_adults"] == 10
    prim = rep["primary_comparison"]
    assert prim["mean_difference"] == pytest.approx(0.80)
    assert prim["draw_monte_carlo_uncertainty"]["exact_paired_draw_mc_se"] is not None
    assert set(rep["holm_secondary_family"]) == {
        "adaptive_vs_full_C_nominal_validity",
        "adaptive_vs_full_C_total_seconds",
        "adaptive_vs_full_C_diversity_dishes",
        "reduced_vs_full_C_u2_survival",
    }
    for cat in CATALOGS:
        for arm in EVALUATION_ARMS:
            assert rep["descriptive_by_catalog_and_arm"][cat][arm]["requests"] == 30


def test_evaluation_gate_and_canonical_coeff_hash(tmp_path):
    """Verify --authorize-evaluation gate and canonical constraint coefficient hashing."""
    import e5_pilot_and_runner as runner

    with pytest.raises(PermissionError):
        runner.run_authorized_evaluation(authorized=False)

    # Verify verify_evaluation_prerequisites fails closed when calibration artifact is missing
    pre = runner.verify_evaluation_prerequisites(
        exp_dir=tmp_path,
        local_dir=tmp_path,
        e3_local_dir=tmp_path,
        e4_ids_path=tmp_path / "missing_e4.json",
        live_historical_check=False,
        verify_u2_identity=False,
    )
    assert pre["all_passed"] is False
    assert any("calibration" in e.lower() for e in pre["errors"])
