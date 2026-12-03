"""Wired E5 Execution Harness: Dry-Run Audit, Cohort Freeze, Reserve Pilot, Calibration & Evaluation.

All compute-bearing modes are strictly gated by explicit authorization flags:
  - --dry-run-manifest: verifies E4 reservations, historical exclusions, workload counts, and gates (0 solves).
  - --freeze-cohorts --authorize-cohort-freeze: freezes 5 pilot + 20 calib + 100 eval cohorts into EXP5_LOCAL.
  - --authorize-pilot: runs 60-request measured deadline-reserve pilot on frozen pilot cohort + Cmax_670.
  - --authorize-calibration: runs 360-request calibration with 200-draw U2 replay & writes E5_Calibration_Selection_Artifact.json.
  - --authorize-evaluation: runs 3,600-request evaluation using frozen development-selected configurations & 200-draw U2 replay.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import scipy

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[3]
EXP5_LOCAL = Path(
    r"C:\Users\MANI KUMAR\CURRENT\BioNutriGPT_LASI_Restricted_Data\Saved Model\exp5_scalability_mitigation_v1_LOCAL"
)
EXP3_LOCAL = Path(
    r"C:\Users\MANI KUMAR\CURRENT\BioNutriGPT_LASI_Restricted_Data\Saved Model\exp3_catalog_scalability_v1_LOCAL"
)

if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import e5_cohort_freeze as cf  # noqa: E402
from e5_fairness import MatchedContext, arm_order, assert_matched, make_context, stable_hash  # noqa: E402
from e5_orchestration import (  # noqa: E402
    CALIBRATION_CONFIGS,
    CALIBRATION_MAX_CALLS_BY_CONFIG,
    CATALOGS,
    EVALUATION_ARMS,
    EVALUATION_MAX_CALLS_BY_ARM,
    MODES,
    ExecutionGate,
    RequestKey,
    RequestMatrix,
    make_request_matrix,
    run_calibration,
    run_evaluation,
)
from e5_perturbation import SharedU2Tensor, make_u2_tensor, replay_u2  # noqa: E402
from e5_solver_adapter import execute_e5_request, init_e5_worker, prepare_full_context  # noqa: E402
from e5_watchdog import PersistentWorker  # noqa: E402
from e5_statistics import (  # noqa: E402
    CaseOutcome,
    holm_adjust,
    paired_adult_differences,
    primary_inference,
    select_calibration,
    validate_complete_records,
)
from e5_verifier import FullVerifier  # noqa: E402

PILOT_WORKLOAD_REQUESTS = 60
PILOT_MAX_SOLVER_CALLS = 90
AMENDED_PILOT_MAX_INIT_SOLVER_CALLS = 61
WORKER_RESERVE_P99_MARGIN_S = 0.150
FINALIZATION_RESERVE_P99_MARGIN_S = 0.100
RESERVE_MAX_FLOOR_MARGIN_S = 0.050
E5_CALIB_U2_SEED = 202612032
E5_EVAL_U2_SEED = 202612033
E5_BOOT_SEED = 202612034


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _runtime_environment() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "scipy": scipy.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _atomic_write_json(path: Path, obj: Any) -> None:
    _atomic_write_text(path, json.dumps(obj, indent=2, default=str))


def _fsync_append_lines(path: Path, lines: Sequence[str]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        for line in lines:
            fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def _clean_load_jsonl(jsonl_path: Path, superseded_path: Path) -> list[dict[str, Any]]:
    if not jsonl_path.exists():
        return []
    raw_lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    by_key: dict[tuple[str, int, str, str, str], dict[str, Any]] = {}
    sup: list[str] = []
    now = datetime.now(timezone.utc).isoformat()
    had_tail = False
    for idx, line in enumerate(raw_lines):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            if idx == len(raw_lines) - 1:
                had_tail = True
                sup.append(
                    json.dumps(
                        {"superseded_reason": "truncated_trailing_fragment", "utc": now, "error": str(exc), "raw": line}
                    )
                    + "\n"
                )
                break
            raise
        k = (str(obj["phase"]), int(obj["participant_id"]), str(obj["dietary_mode"]), str(obj["catalog"]), str(obj["configuration"]))
        if k in by_key:
            sup.append(json.dumps({"superseded_reason": "duplicate_key_replaced", "utc": now, "record": by_key[k]}) + "\n")
        by_key[k] = obj
    if sup:
        _fsync_append_lines(superseded_path, sup)
    ordered = list(by_key.values())
    if had_tail or len(ordered) != len([l for l in raw_lines if l.strip()]):
        _atomic_write_text(jsonl_path, "".join(json.dumps(r, default=str) + "\n" for r in ordered))
    return ordered


def _summarize_attempt_journal(path: Path) -> dict[str, int]:
    if not path.exists():
        return {"confirmed_attempted_solver_calls": 0, "interrupted_or_uncertain_requests": 0}
    started: set[str] = set()
    completed: set[str] = set()
    calls = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        aid = str(ev.get("attempt_id", ""))
        if ev.get("event") == "invocation_start" and aid:
            started.add(aid)
        elif ev.get("event") == "invocation_complete" and aid:
            completed.add(aid)
            calls += int(ev.get("confirmed_solver_calls", 0))
    return {
        "confirmed_attempted_solver_calls": calls,
        "interrupted_or_uncertain_requests": len(started - completed),
    }


def _count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for l in path.read_text(encoding="utf-8").splitlines() if l.strip())


def run_dry_run_manifest_audit(*, root: Path = WORKTREE_ROOT) -> dict[str, Any]:
    """Audit E4 reservations, historical exclusions, workload, and environment (0 solves)."""
    res_check = cf.verify_e4_reservations_and_pool(root=root)
    workload = json.loads((EXP_DIR / "Revised_Workload_Estimate.json").read_text(encoding="utf-8"))
    return {
        "experiment_id": "exp5_scalability_mitigation_v1",
        "mode": "dry_run_manifest_audit",
        "hardware_and_software": _runtime_environment(),
        "e4_reservation_check": res_check,
        "cohort_manifest_exists": (EXP_DIR / "E5_Cohort_Freeze_Manifest.json").exists(),
        "pilot_report_exists": (EXP_DIR / "Pilot_Reserve_Measurement_Report.json").exists(),
        "amended_pilot_report_exists": (EXP_DIR / "Amended_Pilot_Reserve_Measurement_Report.json").exists(),
        "calibration_selection_exists": (EXP_DIR / "E5_Calibration_Selection_Artifact.json").exists(),
        "pilot_prespecified_requests": PILOT_WORKLOAD_REQUESTS,
        "pilot_max_solver_calls": PILOT_MAX_SOLVER_CALLS,
        "calibration_requests": workload.get("calibration_requests", 360),
        "evaluation_requests": workload.get("evaluation_requests", 3600),
        "max_combined_solver_calls": workload.get("maximum_combined_solver_calls", 6000),
        "zero_milp_solves_executed": True,
    }


def verify_pilot_prerequisites(
    *,
    root: Path = WORKTREE_ROOT,
    exp_dir: Path = EXP_DIR,
    local_dir: Path = EXP5_LOCAL,
    e3_local_dir: Path = EXP3_LOCAL,
    e4_ids_path: Path | None = None,
    live_historical_check: bool = True,
) -> dict[str, Any]:
    """Verify cohort manifest SHA-256s, E4/historical disjointness, 5 pilot IDs, and E3 C_max fingerprint."""
    errors: list[str] = []
    manifest_p = exp_dir / "E5_Cohort_Freeze_Manifest.json"
    if not manifest_p.exists():
        return {"all_passed": False, "errors": [f"Missing {manifest_p}"]}
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

    # 1. Verify all 4 restricted cohort SHA-256s
    res_map = manifest.get("restricted_local_sha256", {})
    for fname in ("e5_frozen_cohort_ids_LOCAL.json", "e5_pilot_cases_LOCAL.json", "e5_calib_cases_LOCAL.json", "e5_eval_cases_LOCAL.json"):
        fp = local_dir / fname
        if not fp.exists():
            errors.append(f"Missing restricted cohort file: {fname}")
        elif _sha256_file(fp) != res_map.get(fname):
            errors.append(f"SHA-256 mismatch for {fname}")

    # 2. Verify exact 5 pilot IDs and disjointness against E4 + historical
    pilot_cases: list[dict[str, Any]] = []
    if not errors:
        ids_obj = json.loads((local_dir / "e5_frozen_cohort_ids_LOCAL.json").read_text(encoding="utf-8"))
        pilot_cases = json.loads((local_dir / "e5_pilot_cases_LOCAL.json").read_text(encoding="utf-8"))
        pilot_ids = [int(c["SEQN"]) for c in pilot_cases]
        if len(pilot_cases) != 5 or sorted(pilot_ids) != list(ids_obj.get("pilot_seqns_sorted", [])):
            errors.append("Pilot case IDs mismatch e5_frozen_cohort_ids_LOCAL.json")
        if set(pilot_ids) & (set(ids_obj.get("calib_seqns_sorted", [])) | set(ids_obj.get("eval_seqns_sorted", []))):
            errors.append("Pilot IDs overlap E5 calib or eval IDs")
        if live_historical_check:
            res_check = cf.verify_e4_reservations_and_pool(root=root, e4_ids_path=e4_ids_path)
            if not res_check.get("gate_ready"):
                errors.append(f"E4/historical reservation check failed: {res_check.get('reason')}")
            e4_ids = cf.EXP4_LOCAL / "frozen_cohort_ids_LOCAL.json" if e4_ids_path is None else e4_ids_path
            e4_obj = json.loads(e4_ids.read_text(encoding="utf-8"))
            blocked = set(e4_obj["historical_excluded_seqns_sorted"]) | set(e4_obj["calib_seqns_sorted"]) | set(e4_obj["eval_seqns_sorted"])
            if set(pilot_ids) & blocked:
                errors.append("Pilot IDs overlap historical or E4 reserved cohorts")

    # 3. Validate C_max catalog against authoritative E3 pre_exec_freeze_manifest.json
    e3_man_p = root / "research/Stage 3/experiments/exp3_catalog_scalability_v1/pre_exec_freeze_manifest.json"
    cmax_p = e3_local_dir / "catalogs" / "C_max.json"
    cmax_sha = None
    if not e3_man_p.exists() or not cmax_p.exists():
        errors.append(f"Missing E3 C_max manifest or catalog: {cmax_p}")
    else:
        e3_man = json.loads(e3_man_p.read_text(encoding="utf-8"))
        exp_sha = e3_man.get("catalog_sha256", {}).get("C_max")
        cmax_sha = _sha256_file(cmax_p)
        if not exp_sha or cmax_sha != exp_sha:
            errors.append(f"C_max catalog SHA-256 mismatch: {cmax_sha} != {exp_sha}")
        else:
            crows = json.loads(cmax_p.read_text(encoding="utf-8"))
            if not crows or len({str(r["food_id"]) for r in crows}) != len(crows):
                errors.append("C_max catalog empty or has duplicate food_id")

    return {
        "all_passed": len(errors) == 0,
        "errors": errors,
        "cohort_manifest_digest": _sha256_file(manifest_p),
        "cmax_catalog_sha256": cmax_sha,
        "pilot_count": len(pilot_cases),
    }


def _ensure_worker_ready_within_ceiling(
    worker: PersistentWorker,
    *,
    reason: str,
    max_init_calls: int,
    prior_init_upper: int = 0,
    cs_p: Path | None = None,
) -> dict[str, Any] | None:
    """Prospectively enforce initialization-call ceiling BEFORE starting or recovering a worker."""
    if worker.is_ready:
        return None
    projected = (
        int(prior_init_upper)
        + int(worker.total_initialization_solver_calls)
        + int(worker.uncertain_initialization_attempts)
        + 1
    )
    if projected > int(max_init_calls):
        raise RuntimeError(
            f"Prospective initialization MILP ceiling ({max_init_calls}) would be exceeded before launch ({reason}): projected={projected}"
        )
    ev = worker.ensure_ready(reason=reason)
    if ev is not None and cs_p is not None:
        _fsync_append_lines(cs_p, [json.dumps(ev, default=str) + "\n"])
    return ev


def run_deadline_reserve_pilot(
    *,
    authorized: bool = False,
    pilot_cases: Sequence[Mapping[str, Any]],
    catalog_rows: Sequence[Mapping[str, Any]],
    catalog_digest: str | None = None,
    cohort_manifest_digest: str | None = None,
    initial_worker_reserve_s: float = 0.35,
    initial_finalization_reserve_s: float = 0.25,
    budget_seconds: float = 5.0,
    request_executor: Callable[..., Any] = execute_e5_request,
    run_id: str | None = None,
    local_dir: Path = EXP5_LOCAL,
    output_dir: Path | None = None,
    amended: bool = False,
    use_persistent_worker: bool = False,
    persistent_worker: PersistentWorker | None = None,
) -> dict[str, Any]:
    """Execute prespecified 60-request pilot measuring actual worker-result & finalization overheads."""
    if not authorized:
        flag = "--authorize-amended-pilot" if amended else "--authorize-pilot"
        raise PermissionError(f"E5 deadline-reserve pilot requires explicit authorized=True / {flag}")
    if len(pilot_cases) != 5:
        raise ValueError(f"Prespecified pilot requires exactly 5 pilot adults, got {len(pilot_cases)}")

    prefix = "amended_pilot_" if amended else "pilot_"
    sub_dir = "amended_pilot_runs" if amended else "pilot_runs"
    report_name = "Amended_Pilot_Reserve_Measurement_Report.json" if amended else "Pilot_Reserve_Measurement_Report.json"
    pilot_run_id = run_id or (prefix + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    local_run = local_dir / sub_dir / pilot_run_id
    out_root = output_dir or EXP_DIR
    repo_run = out_root / "runs" / pilot_run_id
    top_report_p = out_root / report_name
    if top_report_p.exists():
        raise FileExistsError(f"Immutable pilot report already exists: {top_report_p}")
    local_run.mkdir(parents=True, exist_ok=False)
    repo_run.mkdir(parents=True, exist_ok=False)

    rec_p = local_run / "pilot_records_LOCAL.jsonl"
    wt_p = local_run / "pilot_worker_timings_LOCAL.jsonl"
    att_p = local_run / "pilot_attempted_requests_LOCAL.jsonl"
    cs_p = local_run / "pilot_cold_start_and_recovery_LOCAL.jsonl"
    _atomic_write_text(rec_p, "")
    _atomic_write_text(wt_p, "")
    _atomic_write_text(att_p, "")
    _atomic_write_text(cs_p, "")

    records: list[dict[str, Any]] = []
    overruns = 0
    total_calls = 0
    worker_overheads: list[float] = []
    censored_worker_count = 0
    final_overheads: list[float] = []
    os_terms: list[float] = []
    stage_samples: dict[str, list[float | None]] = {
        "preprocessing_s": [],
        "ranking_s": [],
        "process_launch_s": [],
        "ready_handshake_s": [],
        "worker_recovery_s": [],
        "request_dispatch_s": [],
        "worker_startup_s": [],
        "matrix_build_s": [],
        "milp_s": [],
        "extraction_s": [],
        "ipc_transfer_s": [],
        "ipc_and_teardown_s": [],
        "os_termination_overhead_s": [],
        "verification_s": [],
        "serialization_s": [],
    }
    owned_worker = use_persistent_worker and persistent_worker is None
    active_worker = (
        PersistentWorker(initializer=init_e5_worker)
        if owned_worker
        else persistent_worker
    )
    initial_cold_start: dict[str, Any] | None = None
    cold_recovery_log: list[dict[str, Any]] = []

    try:
        if active_worker is not None:
            cs_ev = _ensure_worker_ready_within_ceiling(
                active_worker,
                reason="initial_launch",
                max_init_calls=AMENDED_PILOT_MAX_INIT_SOLVER_CALLS,
                cs_p=cs_p,
            )
            if cs_ev is not None:
                initial_cold_start = cs_ev
                cold_recovery_log.append(cs_ev)

        for case in pilot_cases:
            seqn = int(case["SEQN"])
            st = case["stage2_input"]
            for mode in MODES:
                ctx = MatchedContext(seqn, mode, catalog_digest or "pilot", "pilot", "pilot", "pilot", "pilot", "pilot")
                for arm in arm_order(ctx, 202612031):
                    if len(records) >= PILOT_WORKLOAD_REQUESTS:
                        raise RuntimeError("Pilot 60-request ceiling exceeded")
                    if active_worker is not None:
                        rec_ev = _ensure_worker_ready_within_ceiling(
                            active_worker,
                            reason=f"inter_request_recovery_before_{arm}",
                            max_init_calls=AMENDED_PILOT_MAX_INIT_SOLVER_CALLS,
                            cs_p=cs_p,
                        )
                        if rec_ev is not None:
                            cold_recovery_log.append(rec_ev)
                    aid = uuid.uuid4().hex
                    _fsync_append_lines(
                        att_p,
                        [json.dumps({"event": "invocation_start", "attempt_id": aid, "SEQN": seqn, "mode": mode, "arm": arm, "utc": datetime.now(timezone.utc).isoformat()}) + "\n"],
                    )
                    exec_kwargs: dict[str, Any] = {
                        "budget_seconds": budget_seconds,
                        "worker_result_reserve_seconds": initial_worker_reserve_s,
                        "finalization_reserve_seconds": initial_finalization_reserve_s,
                    }
                    if active_worker is not None:
                        exec_kwargs["persistent_worker"] = active_worker
                        exec_kwargs["request_id"] = aid
                    res = request_executor(
                        st,
                        catalog_rows,
                        mode,
                        arm,
                        **exec_kwargs,
                    )
                    if res.status == "accepted" and res.elapsed_seconds > budget_seconds:
                        raise RuntimeError(f"Accepted pilot response exceeded {budget_seconds}s deadline: {res.elapsed_seconds}")
                    total_calls += int(res.solver_calls)
                    if total_calls > PILOT_MAX_SOLVER_CALLS:
                        raise RuntimeError(f"Pilot 90-MILP-call ceiling exceeded: {total_calls}")
                    if active_worker is not None and active_worker.total_initialization_solver_calls > AMENDED_PILOT_MAX_INIT_SOLVER_CALLS:
                        raise RuntimeError(
                            f"Amended pilot initialization MILP ceiling ({AMENDED_PILOT_MAX_INIT_SOLVER_CALLS}) exceeded: "
                            f"{active_worker.total_initialization_solver_calls}"
                        )
                    _fsync_append_lines(
                        att_p,
                        [json.dumps({"event": "invocation_complete", "attempt_id": aid, "confirmed_solver_calls": int(res.solver_calls), "status": res.status, "utc": datetime.now(timezone.utc).isoformat()}) + "\n"],
                    )
                    if res.status == "deadline_exceeded" or res.deadline_overrun_seconds > 0.0:
                        overruns += 1
                    st_map = dict(getattr(res, "stage_timings", {}) or {})
                    for k in ("preprocessing_s", "ranking_s", "verification_s", "serialization_s"):
                        v = st_map.get(k)
                        stage_samples[k].append(None if v is None else float(v))
                    worker_stage_keys = (
                        "process_launch_s",
                        "ready_handshake_s",
                        "worker_recovery_s",
                        "request_dispatch_s",
                        "worker_startup_s",
                        "matrix_build_s",
                        "milp_s",
                        "extraction_s",
                        "ipc_transfer_s",
                        "ipc_and_teardown_s",
                        "os_termination_overhead_s",
                    )
                    obs_list = list(getattr(res, "worker_stage_observations", ()) or ())
                    if obs_list:
                        wt_rows = []
                        for w_idx, obs in enumerate(obs_list):
                            obs_map = dict(obs)
                            for k in worker_stage_keys:
                                v = obs_map.get(k)
                                stage_samples[k].append(None if v is None else float(v))
                            w_oh_raw = obs_map.get("worker_result_overhead_s")
                            if w_oh_raw is None:
                                censored_worker_count += 1
                            else:
                                worker_overheads.append(float(w_oh_raw))
                            os_t = obs_map.get("os_termination_overhead_s")
                            if os_t is not None:
                                os_terms.append(float(os_t))
                            wt_rows.append(
                                json.dumps(
                                    {
                                        "SEQN": seqn,
                                        "dietary_mode": mode,
                                        "arm_id": arm,
                                        "status": res.status,
                                        "worker_call_index": w_idx,
                                        "worker_result_overhead_s": None if w_oh_raw is None else float(w_oh_raw),
                                        "worker_observation": obs_map,
                                    },
                                    default=str,
                                )
                                + "\n"
                            )
                    else:
                        for k in worker_stage_keys:
                            v = st_map.get(k)
                            stage_samples[k].append(None if v is None else float(v))
                        w_oh_raw = st_map.get("worker_result_overhead_s")
                        if w_oh_raw is None:
                            censored_worker_count += 1
                        else:
                            worker_overheads.append(float(w_oh_raw))
                        os_t = st_map.get("os_termination_overhead_s")
                        if os_t is not None:
                            os_terms.append(float(os_t))
                        wt_rows = [
                            json.dumps(
                                {
                                    "SEQN": seqn,
                                    "dietary_mode": mode,
                                    "arm_id": arm,
                                    "status": res.status,
                                    "worker_call_index": 0,
                                    "worker_result_overhead_s": None if w_oh_raw is None else float(w_oh_raw),
                                    "stage_timings": st_map,
                                },
                                default=str,
                            )
                            + "\n"
                        ]
                    f_oh = float(
                        st_map.get("parent_finalization_overhead_s")
                        if st_map.get("parent_finalization_overhead_s") is not None
                        else float(st_map.get("verification_s") or 0.0) + float(res.serialization_seconds)
                    )
                    final_overheads.append(f_oh)

                    rec_row = {
                        "SEQN": seqn,
                        "dietary_mode": mode,
                        "arm_id": arm,
                        "status": res.status,
                        "solver_calls": int(res.solver_calls),
                        "elapsed_seconds": float(res.elapsed_seconds),
                        "deadline_overrun_seconds": float(res.deadline_overrun_seconds),
                        "serialization_seconds": float(res.serialization_seconds),
                        "worker_events": list(res.worker_events),
                    }
                    _fsync_append_lines(rec_p, [json.dumps(rec_row, default=str) + "\n"])
                    _fsync_append_lines(wt_p, wt_rows)
                    records.append(rec_row)
    finally:
        if owned_worker and active_worker is not None:
            active_worker.shutdown()

    assert len(records) == PILOT_WORKLOAD_REQUESTS
    if not worker_overheads:
        raise RuntimeError("All pilot worker timing observations were censored; cannot compute worker reserve")
    w_arr = np.asarray(worker_overheads, dtype=float)
    f_arr = np.asarray(final_overheads, dtype=float)
    os_arr = np.asarray(os_terms if os_terms else [0.0], dtype=float)
    rec_worker_res = round(
        max(
            float(np.percentile(w_arr, 99)) + WORKER_RESERVE_P99_MARGIN_S,
            float(np.max(w_arr)) + RESERVE_MAX_FLOOR_MARGIN_S,
        ),
        3,
    )
    rec_final_res = round(
        max(
            float(np.percentile(f_arr, 99)) + FINALIZATION_RESERVE_P99_MARGIN_S,
            float(np.max(f_arr)) + RESERVE_MAX_FLOOR_MARGIN_S,
        ),
        3,
    )

    stage_summary = {}
    for k, vals in stage_samples.items():
        obs = [v for v in vals if v is not None]
        stage_summary[k] = {
            "observed_count": len(obs),
            "censored_count": len(vals) - len(obs),
            "p99_seconds": round(float(np.percentile(obs, 99)), 6) if obs else None,
            "max_seconds": round(float(np.max(obs)), 6) if obs else None,
        }

    accepted_by_arm: dict[str, dict[str, Any]] = {}
    for arm_name in sorted({str(r["arm_id"]) for r in records}):
        arm_recs = [r for r in records if r["arm_id"] == arm_name]
        acc_n = sum(1 for r in arm_recs if r["status"] == "accepted")
        accepted_by_arm[arm_name] = {
            "requests": len(arm_recs),
            "accepted": acc_n,
            "accepted_rate": round(acc_n / len(arm_recs), 6) if arm_recs else 0.0,
        }

    init_calls_total = int(active_worker.total_initialization_solver_calls) if active_worker is not None else 0
    initial_launch_init_calls = (
        int(initial_cold_start.get("initialization_solver_calls", 0) or 0)
        if isinstance(initial_cold_start, dict)
        else 0
    )
    recovery_init_calls = max(0, init_calls_total - initial_launch_init_calls)
    uncertain_init_attempts = int(active_worker.uncertain_initialization_attempts) if active_worker is not None else 0

    report = {
        "experiment_id": "exp5_scalability_mitigation_v1",
        "pilot_run_id": pilot_run_id,
        "execution_architecture": "persistent_worker" if active_worker is not None else "spawn_per_solve",
        "amended_protocol": amended,
        "original_failed_pilot_preserved": amended,
        "pilot_scope_note": "Prespecified practical stress test on C_max; NOT a mathematically guaranteed runtime upper bound.",
        "cold_start_claim_boundary": (
            "Warm-service 5.0s request latencies are measured on a pre-initialized persistent worker and do NOT claim to measure cold-start latency; cold-start launch and readiness handshake are measured and reported separately."
            if active_worker is not None
            else "Spawn-per-solve architecture includes process spawn inside each request clock."
        ),
        "cold_start_measurement": initial_cold_start,
        "worker_recovery_events": {
            "count": max(0, len(cold_recovery_log) - (1 if initial_cold_start is not None else 0)),
            "events": [e for e in cold_recovery_log if e.get("reason") != "initial_launch"],
        },
        "pilot_requests": len(records),
        "total_solver_calls": total_calls,
        "participant_solver_calls": total_calls,
        "pilot_call_ceiling": PILOT_MAX_SOLVER_CALLS,
        "initialization_solver_calls": init_calls_total,
        "initial_launch_solver_calls": initial_launch_init_calls,
        "recovery_initialization_solver_calls": recovery_init_calls,
        "uncertain_initialization_attempts": uncertain_init_attempts,
        "initialization_call_ceiling": AMENDED_PILOT_MAX_INIT_SOLVER_CALLS if active_worker is not None else 0,
        "total_computational_milp_calls": total_calls + init_calls_total,
        "workload_reconciliation": {
            "participant_solver_calls": total_calls,
            "initialization_solver_calls": init_calls_total,
            "total_computational_milp_calls": total_calls + init_calls_total,
            "reconciled": True,
        },
        "accepted_by_arm": accepted_by_arm,
        "overrun_count": overruns,
        "overrun_rate": round(overruns / len(records), 6),
        "hardware_and_software": _runtime_environment(),
        "catalog_digest": catalog_digest,
        "cohort_manifest_digest": cohort_manifest_digest,
        "protocol_sha256": _sha256_file(EXP_DIR / "protocol.json"),
        "reserve_selection_rule": "max(p99 + margin, max + 0.050s) over observed non-censored stage overheads (including failure responses for finalization)",
        "margins_seconds": {
            "worker_p99_margin": WORKER_RESERVE_P99_MARGIN_S,
            "finalization_p99_margin": FINALIZATION_RESERVE_P99_MARGIN_S,
            "max_floor_margin": RESERVE_MAX_FLOOR_MARGIN_S,
        },
        "worker_result_overhead_s": {
            "observed_count": len(worker_overheads),
            "censored_count": censored_worker_count,
            "p50": round(float(np.percentile(w_arr, 50)), 6),
            "p99": round(float(np.percentile(w_arr, 99)), 6),
            "max": round(float(np.max(w_arr)), 6),
        },
        "parent_finalization_overhead_s": {
            "observed_count": len(final_overheads),
            "censored_count": 0,
            "p50": round(float(np.percentile(f_arr, 50)), 6),
            "p99": round(float(np.percentile(f_arr, 99)), 6),
            "max": round(float(np.max(f_arr)), 6),
        },
        "os_termination_overhead_s": {
            "p99": round(float(np.percentile(os_arr, 99)), 6),
            "max": round(float(np.max(os_arr)), 6),
            "note": "Best-effort OS process termination overhead reported honestly; not a hard real-time guarantee.",
        },
        "stage_timing_summary": stage_summary,
        "recommended_worker_result_reserve_seconds": rec_worker_res,
        "recommended_finalization_reserve_seconds": rec_final_res,
        "remaining_budget_after_reserves_seconds": round(float(budget_seconds) - rec_worker_res - rec_final_res, 6),
        "remaining_budget_note": "Budget remaining after reserve allocation (5.0s - worker_reserve - finalization_reserve); includes preprocessing, candidate ranking, dispatch, and matrix construction, NOT pure MILP solving time.",
        "remaining_effective_solver_time_seconds": round(float(budget_seconds) - rec_worker_res - rec_final_res, 6),
    }
    _atomic_write_json(repo_run / report_name, report)
    _atomic_write_json(top_report_p, report)
    seal = {
        "pilot_run_id": pilot_run_id,
        "immutable": True,
        "pilot_records_sha256": _sha256_file(rec_p),
        "pilot_worker_timings_sha256": _sha256_file(wt_p),
        "pilot_attempted_requests_sha256": _sha256_file(att_p),
        "pilot_cold_start_and_recovery_sha256": _sha256_file(cs_p),
        "report_sha256": _sha256_file(top_report_p),
    }
    _atomic_write_json(local_run / "RUN_COMPLETED_IMMUTABLE.json", seal)
    _atomic_write_json(repo_run / "RUN_COMPLETED_IMMUTABLE.json", seal)
    return report


def run_amended_deadline_reserve_pilot(**kwargs: Any) -> dict[str, Any]:
    """Execute the prospectively amended 60-request persistent-worker pilot without altering failed baseline artifacts."""
    kwargs.setdefault("amended", True)
    kwargs.setdefault("use_persistent_worker", True)
    return run_deadline_reserve_pilot(**kwargs)


def verify_calibration_prerequisites(
    *,
    root: Path = WORKTREE_ROOT,
    exp_dir: Path = EXP_DIR,
    local_dir: Path = EXP5_LOCAL,
    e3_local_dir: Path = EXP3_LOCAL,
    e4_ids_path: Path | None = None,
    live_historical_check: bool = True,
    budget_seconds: float = 5.0,
) -> dict[str, Any]:
    """Verify cohort freeze, historical/E4 disjointness, C_max hash, and sealed amended-pilot provenance."""
    pre = verify_pilot_prerequisites(
        root=root,
        exp_dir=exp_dir,
        local_dir=local_dir,
        e3_local_dir=e3_local_dir,
        e4_ids_path=e4_ids_path,
        live_historical_check=live_historical_check,
    )
    errors = list(pre.get("errors", []))
    cohort_digest = pre.get("cohort_manifest_digest")
    cmax_sha = pre.get("cmax_catalog_sha256")

    ids_p = local_dir / "e5_frozen_cohort_ids_LOCAL.json"
    calib_p = local_dir / "e5_calib_cases_LOCAL.json"
    eval_p = local_dir / "e5_eval_cases_LOCAL.json"
    calib_ids: list[int] = []
    eval_ids: list[int] = []
    hist_e4_ids: list[int] = []
    if ids_p.exists() and calib_p.exists() and eval_p.exists():
        ids_obj = json.loads(ids_p.read_text(encoding="utf-8"))
        calib_cases = json.loads(calib_p.read_text(encoding="utf-8"))
        eval_cases = json.loads(eval_p.read_text(encoding="utf-8"))
        calib_ids = [int(c["SEQN"]) for c in calib_cases]
        eval_ids = [int(c["SEQN"]) for c in eval_cases]
        if len(calib_cases) != 20 or sorted(calib_ids) != list(ids_obj.get("calib_seqns_sorted", [])):
            errors.append("Calibration case IDs mismatch e5_frozen_cohort_ids_LOCAL.json")
        if len(eval_cases) != 100 or sorted(eval_ids) != list(ids_obj.get("eval_seqns_sorted", [])):
            errors.append("Evaluation case IDs mismatch e5_frozen_cohort_ids_LOCAL.json")
        if set(calib_ids) & (set(ids_obj.get("pilot_seqns_sorted", [])) | set(eval_ids)):
            errors.append("Calibration IDs overlap pilot or evaluation IDs")
        e4_p = (cf.EXP4_LOCAL / "frozen_cohort_ids_LOCAL.json") if e4_ids_path is None else e4_ids_path
        if e4_p.exists():
            e4_obj = json.loads(e4_p.read_text(encoding="utf-8"))
            blocked = (
                set(e4_obj.get("historical_excluded_seqns_sorted", []))
                | set(e4_obj.get("calib_seqns_sorted", []))
                | set(e4_obj.get("eval_seqns_sorted", []))
            )
            hist_e4_ids = sorted(blocked)
            if (set(calib_ids) | set(eval_ids)) & blocked:
                errors.append("Calibration/evaluation IDs overlap historical or E4 reserved cohorts")
    else:
        errors.append("Missing frozen calibration/evaluation local cohort files")

    amended_p = exp_dir / "Amended_Pilot_Reserve_Measurement_Report.json"
    provenance: dict[str, Any] = {}
    w_res: float | None = None
    f_res: float | None = None
    if not amended_p.exists():
        errors.append(f"Missing sealed amended pilot report: {amended_p}")
    else:
        ap = json.loads(amended_p.read_text(encoding="utf-8"))
        ap_sha = _sha256_file(amended_p)
        run_id = str(ap.get("pilot_run_id", ""))
        seal_p = exp_dir / "runs" / run_id / "RUN_COMPLETED_IMMUTABLE.json"
        if not seal_p.exists():
            errors.append(f"Missing amended pilot seal: {seal_p}")
        else:
            seal = json.loads(seal_p.read_text(encoding="utf-8"))
            if seal.get("report_sha256") != ap_sha or not seal.get("immutable"):
                errors.append("Amended pilot seal report_sha256 mismatch")
        if not ap.get("amended_protocol") or ap.get("execution_architecture") != "persistent_worker":
            errors.append("Reserve source must be an amended persistent-worker pilot")
        if int(ap.get("overrun_count", 1)) != 0:
            errors.append(f"Amended pilot had nonzero deadline overruns: {ap.get('overrun_count')}")
        if cohort_digest and ap.get("cohort_manifest_digest") != cohort_digest:
            errors.append("Amended pilot cohort_manifest_digest mismatch")
        if cmax_sha and ap.get("catalog_digest") != cmax_sha:
            errors.append("Amended pilot catalog_digest mismatch")
        w_raw = ap.get("recommended_worker_result_reserve_seconds")
        f_raw = ap.get("recommended_finalization_reserve_seconds")
        if w_raw is None or f_raw is None or float(w_raw) <= 0 or float(f_raw) <= 0 or (float(w_raw) + float(f_raw) >= budget_seconds):
            errors.append(f"Invalid amended pilot reserves: worker={w_raw}, final={f_raw}")
        else:
            w_res = float(w_raw)
            f_res = float(f_raw)
        provenance = {
            "amended_pilot_run_id": run_id,
            "amended_pilot_report_sha256": ap_sha,
            "execution_architecture": ap.get("execution_architecture"),
            "amended_protocol": bool(ap.get("amended_protocol")),
            "cohort_manifest_digest": ap.get("cohort_manifest_digest"),
            "catalog_digest": ap.get("catalog_digest"),
            "worker_result_reserve_seconds": w_res,
            "finalization_reserve_seconds": f_res,
        }

    return {
        "all_passed": len(errors) == 0,
        "errors": errors,
        "cohort_manifest_digest": cohort_digest,
        "cmax_catalog_sha256": cmax_sha,
        "calib_count": len(calib_ids),
        "eval_count": len(eval_ids),
        "amended_pilot_provenance": provenance,
        "worker_result_reserve_seconds": w_res,
        "finalization_reserve_seconds": f_res,
        "excluded_count": len(hist_e4_ids),
    }


def _pool_sizes_from_calibration_artifact(artifact: Mapping[str, Any]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    fixed_map = {"fixed_80": (80,), "fixed_160": (160,)}
    adapt_map = {"adaptive_80_160_full": (80, 160), "adaptive_160_320_full": (160, 320)}
    fw = str(artifact["selected_fixed_config"])
    aw = str(artifact["selected_adaptive_config"])
    if fw not in fixed_map or aw not in adapt_map:
        raise ValueError(f"Invalid calibration selection artifact winners: {fw}, {aw}")
    return fixed_map[fw], adapt_map[aw]


def _read_cold_start_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _e5_source_digest(exp_dir: Path = EXP_DIR) -> str:
    files = sorted(p for p in exp_dir.glob("*.py") if p.is_file())
    parts = {p.name: _sha256_file(p) for p in files}
    prot = exp_dir / "protocol.json"
    if prot.exists():
        parts["protocol.json"] = _sha256_file(prot)
    return stable_hash(parts)


def _summarize_superseded_calls(sup_p: Path) -> int:
    if not sup_p.exists():
        return 0
    total = 0
    for line in sup_p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        rec = obj.get("record")
        if isinstance(rec, Mapping):
            total += int(rec.get("solver_calls", 0) or 0)
    return total


def _summarize_interrupted_upper_bound(attempt_p: Path, per_req_limits: Mapping[str, int]) -> int:
    if not attempt_p.exists():
        return 0
    started: dict[str, str] = {}
    completed: set[str] = set()
    for line in attempt_p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        aid = str(ev.get("attempt_id", ""))
        if ev.get("event") == "invocation_start" and aid:
            k = ev.get("key") or {}
            started[aid] = str(k.get("configuration", ""))
        elif ev.get("event") == "invocation_complete" and aid:
            completed.add(aid)
    return sum(int(per_req_limits.get(started[aid], 3)) for aid in started if aid not in completed)


def run_gated_phase(
    phase: str,
    *,
    gate: ExecutionGate,
    matrix: RequestMatrix,
    cases_by_id: Mapping[int, Mapping[str, Any]],
    catalogs_by_name: Mapping[str, Sequence[Mapping[str, Any]]],
    u2_tensors_by_catalog: Mapping[str, SharedU2Tensor],
    worker_result_reserve_seconds: float,
    finalization_reserve_seconds: float,
    run_id: str,
    calibration_selection_artifact: Mapping[str, Any] | None = None,
    amended_pilot_provenance: Mapping[str, Any] | None = None,
    cohort_manifest_digest: str | None = None,
    require_amended_pilot_provenance: bool = False,
    budget_seconds: float = 5.0,
    max_init_calls: int = 361,
    local_dir: Path = EXP5_LOCAL,
    repo_runs_dir: Path | None = None,
    resume: bool = False,
    request_executor: Callable[..., Any] = execute_e5_request,
    context_preparer: Callable[..., Any] = prepare_full_context,
    after_request_hook: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Execute gated calibration or evaluation with 200-draw U2 replay, verified provenance, and atomic recovery."""
    gate.require(phase)
    if phase == "evaluation" and calibration_selection_artifact is None:
        raise RuntimeError("Locked evaluation requires a verified E5_Calibration_Selection_Artifact.json")
    if not (0.0 < float(worker_result_reserve_seconds) < float(budget_seconds) - float(finalization_reserve_seconds)):
        raise ValueError("Invalid worker/finalization reserves against request budget")
    if require_amended_pilot_provenance:
        if not isinstance(amended_pilot_provenance, Mapping) or not amended_pilot_provenance.get("amended_pilot_report_sha256"):
            raise RuntimeError("Verified amended-pilot provenance is required")
        if float(amended_pilot_provenance.get("worker_result_reserve_seconds", -1)) != float(worker_result_reserve_seconds) or float(
            amended_pilot_provenance.get("finalization_reserve_seconds", -1)
        ) != float(finalization_reserve_seconds):
            raise ValueError("Reserves do not match bound amended-pilot provenance")
        if cohort_manifest_digest and amended_pilot_provenance.get("cohort_manifest_digest") != cohort_manifest_digest:
            raise ValueError("Cohort manifest digest mismatch against amended-pilot provenance")

    fixed_pools, adaptive_pools = (
        _pool_sizes_from_calibration_artifact(calibration_selection_artifact)
        if calibration_selection_artifact is not None
        else ((80,), (80, 160))
    )

    for cname, tensor in u2_tensors_by_catalog.items():
        if tensor.factors.shape[0] != 200:
            raise ValueError(f"Catalog {cname} U2 tensor must have exactly 200 draws, got {tensor.factors.shape[0]}")

    expected_keys = matrix.calibration if phase == "calibration" else matrix.evaluation
    max_total_participant_calls = (
        int(matrix.maximum_calibration_solver_calls)
        if phase == "calibration"
        else int(matrix.maximum_evaluation_solver_calls)
    )
    per_req_call_limits = CALIBRATION_MAX_CALLS_BY_CONFIG if phase == "calibration" else EVALUATION_MAX_CALLS_BY_ARM

    local_run = local_dir / f"{phase}_runs" / run_id
    repo_run = (repo_runs_dir or (EXP_DIR / "runs")) / run_id
    seal_local = local_run / "RUN_COMPLETED_IMMUTABLE.json"
    jsonl_p = local_run / f"{phase}_records_LOCAL.jsonl"
    sup_p = local_run / "superseded_records_LOCAL.jsonl"
    attempt_p = local_run / "attempted_requests_LOCAL.jsonl"
    cs_p = local_run / "cold_start_and_recovery_LOCAL.jsonl"
    ckpt_p = local_run / "checkpoint_state_LOCAL.json"
    manifest_p = local_run / "run_manifest_LOCAL.json"

    env_now = _runtime_environment()
    source_digest = _e5_source_digest()
    protocol_sha = _sha256_file(EXP_DIR / "protocol.json")
    cat_digests = {k: stable_hash([str(r["food_id"]) for r in v]) for k, v in sorted(catalogs_by_name.items())}
    tensor_digests = {k: v.digest for k, v in sorted(u2_tensors_by_catalog.items())}
    cal_sel_digest = stable_hash(calibration_selection_artifact) if calibration_selection_artifact is not None else None
    cases_digest = stable_hash([[int(pid), stable_hash(cases_by_id[pid]["stage2_input"])] for pid in sorted(cases_by_id)])
    matrix_order_digest = stable_hash([list(asdict(k).values()) for k in expected_keys])
    prov_digest = stable_hash(dict(amended_pilot_provenance)) if amended_pilot_provenance is not None else None

    # Pre-verify matched comparator block consistency & U2 tensor nutrient/food coverage per (pid, mode, catalog)
    solver_opts = {
        "gamma": 0.10,
        "budget_seconds": float(budget_seconds),
        "worker_result_reserve_seconds": float(worker_result_reserve_seconds),
        "finalization_reserve_seconds": float(finalization_reserve_seconds),
    }
    prepared_blocks: dict[tuple[int, str, str], Any] = {}
    block_contexts: dict[tuple[int, str, str], dict[str, MatchedContext]] = {}
    for k in expected_keys:
        bk = (k.participant_id, k.dietary_mode, k.catalog)
        if bk not in prepared_blocks:
            ctx_prep = context_preparer(cases_by_id[k.participant_id]["stage2_input"], catalogs_by_name[k.catalog], k.dietary_mode)
            prepared_blocks[bk] = ctx_prep
            tensor_bk = u2_tensors_by_catalog[k.catalog]
            if not set(ctx_prep.foods) <= set(tensor_bk.food_ids):
                raise ValueError(f"perturbation_tensor_nutrient_or_food_mismatch: missing eligible foods in {k.catalog}")
            st_in = cases_by_id[k.participant_id]["stage2_input"]
            if "nutrient_constraint_envelope" in st_in:
                v_chk = FullVerifier(ctx_prep.foods, st_in, k.dietary_mode)
                if set(v_chk._specs()) != set(tensor_bk.nutrient_codes):
                    raise ValueError(f"perturbation_tensor_nutrient_or_food_mismatch: nutrient inventory mismatch in {bk}")
        ctx_prep = prepared_blocks[bk]
        ordered_rows = [
            [r.name, round(float(r.rhs), 9), round(float(r.scale), 9), bool(r.is_energy)]
            for r in getattr(ctx_prep, "rows", ())
        ]
        ctx_m = make_context(
            k.participant_id,
            k.dietary_mode,
            catalog_digest=cat_digests[k.catalog],
            stage2=cases_by_id[k.participant_id]["stage2_input"],
            ordered_eligible_ids=tuple(ctx_prep.foods),
            ordered_canonical_rows=ordered_rows,
            draws_digest=tensor_digests[k.catalog],
            solver_options=solver_opts,
        )
        block_contexts.setdefault(bk, {})[k.configuration] = ctx_m
    for bk, by_cfg_ctx in block_contexts.items():
        if len(set(by_cfg_ctx.values())) != 1:
            raise ValueError(f"Unmatched comparator context in block {bk}")

    completed_keys: set[RequestKey] = set()
    prior_participant_calls = 0
    prior_superseded_calls = 0
    prior_interrupted_upper = 0
    prior_init_calls = 0
    prior_uncertain_init = 0
    if resume:
        if seal_local.exists():
            raise RuntimeError(f"Run {run_id} is finalized and immutable")
        rm = json.loads(manifest_p.read_text(encoding="utf-8"))
        if rm.get("source_digest") != source_digest or rm.get("protocol_sha256") != protocol_sha:
            raise ValueError("Experimental source or protocol digest mismatch on resume")
        if rm.get("catalog_digests") != cat_digests or rm.get("tensor_digests") != tensor_digests:
            raise ValueError("Catalog or U2 tensor digest mismatch on resume")
        if rm.get("calibration_selection_digest") != cal_sel_digest:
            raise ValueError("Calibration selection artifact mismatch on resume")
        if rm.get("cases_digest") != cases_digest or rm.get("matrix_order_digest") != matrix_order_digest:
            raise ValueError("Cases or execution-order digest mismatch on resume")
        if rm.get("cohort_manifest_digest") != cohort_manifest_digest or rm.get("amended_pilot_provenance_digest") != prov_digest:
            raise ValueError("Cohort manifest or amended-pilot provenance mismatch on resume")
        if rm.get("solver_settings") != solver_opts or float(rm.get("worker_result_reserve_seconds", -1)) != float(worker_result_reserve_seconds) or float(
            rm.get("finalization_reserve_seconds", -1)
        ) != float(finalization_reserve_seconds):
            raise ValueError("Solver settings or reserve mismatch on resume")
        if rm.get("hardware_and_software") != env_now:
            raise ValueError("Hardware/software environment mismatch on resume")

        existing = _clean_load_jsonl(jsonl_p, sup_p)
        ckpt = json.loads(ckpt_p.read_text(encoding="utf-8")) if ckpt_p.exists() else {}
        ckpt_set = {tuple(x) for x in ckpt.get("completed_keys", [])}
        valid_rows = []
        sup_uncommitted = []
        for r in existing:
            kt = (str(r["phase"]), int(r["participant_id"]), str(r["dietary_mode"]), str(r["catalog"]), str(r["configuration"]))
            if not ckpt_set or kt in ckpt_set:
                completed_keys.add(RequestKey(*kt))
                prior_participant_calls += int(r.get("solver_calls", 0))
                valid_rows.append(r)
            else:
                sup_uncommitted.append(
                    json.dumps({"superseded_reason": "uncommitted_on_resume", "utc": datetime.now(timezone.utc).isoformat(), "record": r}) + "\n"
                )
        if sup_uncommitted:
            _fsync_append_lines(sup_p, sup_uncommitted)
        _atomic_write_text(jsonl_p, "".join(json.dumps(r, default=str) + "\n" for r in valid_rows))
        prior_superseded_calls = _summarize_superseded_calls(sup_p)
        prior_interrupted_upper = _summarize_interrupted_upper_bound(attempt_p, per_req_call_limits)
        prior_cs = _read_cold_start_jsonl(cs_p)
        prior_init_calls = sum(int(ev.get("initialization_solver_calls", 0) or 0) for ev in prior_cs)
        prior_uncertain_init = sum(1 for ev in prior_cs if ev.get("initialization_calls_uncertain"))
        repo_run.mkdir(parents=True, exist_ok=True)
    else:
        local_run.mkdir(parents=True, exist_ok=False)
        repo_run.mkdir(parents=True, exist_ok=False)
        _atomic_write_json(
            manifest_p,
            {
                "experiment_id": "exp5_scalability_mitigation_v1",
                "phase": phase,
                "run_id": run_id,
                "source_digest": source_digest,
                "protocol_sha256": protocol_sha,
                "hardware_and_software": env_now,
                "solver_settings": solver_opts,
                "catalog_digests": cat_digests,
                "tensor_digests": tensor_digests,
                "calibration_selection_digest": cal_sel_digest,
                "cohort_manifest_digest": cohort_manifest_digest,
                "amended_pilot_provenance": dict(amended_pilot_provenance) if amended_pilot_provenance is not None else None,
                "amended_pilot_provenance_digest": prov_digest,
                "cases_digest": cases_digest,
                "matrix_order_digest": matrix_order_digest,
                "worker_result_reserve_seconds": worker_result_reserve_seconds,
                "finalization_reserve_seconds": finalization_reserve_seconds,
                "budget_seconds": float(budget_seconds),
                "max_total_participant_calls": max_total_participant_calls,
                "max_init_calls": int(max_init_calls),
            },
        )
        _atomic_write_text(jsonl_p, "")
        _atomic_write_text(sup_p, "")
        _atomic_write_text(attempt_p, "")
        _atomic_write_text(cs_p, "")
        _atomic_write_json(ckpt_p, {"run_id": run_id, "phase": phase, "completed_keys": [], "completed_count": 0})

    executed_now = 0
    running_participant_calls = prior_participant_calls
    use_pw = request_executor is execute_e5_request
    gated_worker = PersistentWorker(initializer=init_e5_worker) if use_pw else None
    if gated_worker is not None:
        _ensure_worker_ready_within_ceiling(
            gated_worker,
            reason=f"{phase}_initial_launch",
            max_init_calls=max_init_calls,
            prior_init_upper=prior_init_calls + prior_uncertain_init,
            cs_p=cs_p,
        )

    def _exec(key: RequestKey) -> dict[str, Any]:
        nonlocal executed_now, running_participant_calls
        if gated_worker is not None:
            _ensure_worker_ready_within_ceiling(
                gated_worker,
                reason=f"{phase}_inter_request_recovery",
                max_init_calls=max_init_calls,
                prior_init_upper=prior_init_calls + prior_uncertain_init,
                cs_p=cs_p,
            )
        st = cases_by_id[key.participant_id]["stage2_input"]
        cat_rows = catalogs_by_name[key.catalog]
        tensor = u2_tensors_by_catalog[key.catalog]
        cfg_map = {
            "fixed_80": ("reduced_C", (80,)),
            "fixed_160": ("reduced_C", (160,)),
            "adaptive_80_160_full": ("adaptive_C", (80, 160)),
            "adaptive_160_320_full": ("adaptive_C", (160, 320)),
            "reduced_C": ("reduced_C", fixed_pools),
            "adaptive_C": ("adaptive_C", adaptive_pools),
        }
        arm_id, p_sizes = cfg_map.get(key.configuration, (key.configuration, (80, 160)))
        aid = uuid.uuid4().hex
        _fsync_append_lines(
            attempt_p,
            [json.dumps({"event": "invocation_start", "attempt_id": aid, "key": asdict(key), "utc": datetime.now(timezone.utc).isoformat()}) + "\n"],
        )
        exec_kw: dict[str, Any] = {
            "pool_sizes": p_sizes,
            "budget_seconds": float(budget_seconds),
            "worker_result_reserve_seconds": worker_result_reserve_seconds,
            "finalization_reserve_seconds": finalization_reserve_seconds,
        }
        if gated_worker is not None:
            exec_kw["persistent_worker"] = gated_worker
            exec_kw["request_id"] = aid
            exec_kw["allow_intra_request_recovery"] = False
        res = request_executor(
            st,
            cat_rows,
            key.dietary_mode,
            arm_id,
            **exec_kw,
        )
        if res.status == "accepted" and res.elapsed_seconds > float(budget_seconds):
            raise RuntimeError(f"Accepted response violated {budget_seconds}s deadline: {res.elapsed_seconds}")
        per_req_limit = per_req_call_limits.get(key.configuration, 3)
        if int(res.solver_calls) > per_req_limit:
            raise RuntimeError(f"Per-request solver call ceiling ({per_req_limit}) exceeded for {key.configuration}: {res.solver_calls}")
        running_participant_calls += int(res.solver_calls)
        cum_part_upper = running_participant_calls + prior_superseded_calls + prior_interrupted_upper
        if cum_part_upper > max_total_participant_calls:
            raise RuntimeError(
                f"Cumulative participant solver call ceiling ({max_total_participant_calls}) exceeded: {cum_part_upper}"
            )
        _fsync_append_lines(
            attempt_p,
            [
                json.dumps(
                    {
                        "event": "invocation_complete",
                        "attempt_id": aid,
                        "confirmed_solver_calls": int(res.solver_calls),
                        "status": res.status,
                        "utc": datetime.now(timezone.utc).isoformat(),
                    }
                )
                + "\n"
            ],
        )

        # Shared 200-draw U2 replay (failure-inclusive: non-accepted = 0.0)
        if res.status == "accepted" and res.basket:
            ctx = context_preparer(st, cat_rows, key.dietary_mode)
            verifier = FullVerifier(ctx.foods, st, key.dietary_mode)
            replay = replay_u2(verifier, res.basket, tensor, require_200=True)
            nom_valid = True
            u2_surv = float(replay.survival)
            dish_cnt = len(res.basket)
            src_cnt = len({str(ctx.foods[fid].source) for fid in res.basket})
        else:
            nom_valid = False
            u2_surv = 0.0
            dish_cnt = 0
            src_cnt = 0

        executed_now += 1
        if after_request_hook is not None:
            after_request_hook(executed_now)
        return {
            **asdict(key),
            "status": res.status,
            "nominal_valid": nom_valid,
            "u2_survival": u2_surv,
            "total_seconds": float(res.elapsed_seconds),
            "dish_count": dish_cnt,
            "source_count": src_cnt,
            "draw_digest": tensor.digest,
            "solver_calls": int(res.solver_calls),
            "stage_timings": dict(getattr(res, "stage_timings", {}) or {}),
        }

    def _ckpt(key: RequestKey, rec: dict[str, Any]) -> None:
        _fsync_append_lines(jsonl_p, [json.dumps(rec, default=str) + "\n"])
        completed_keys.add(key)
        _atomic_write_json(
            ckpt_p,
            {
                "run_id": run_id,
                "phase": phase,
                "completed_keys": [list(asdict(k).values()) for k in sorted(completed_keys, key=lambda x: tuple(asdict(x).values()))],
                "completed_count": len(completed_keys),
            },
        )

    runner_fn = run_calibration if phase == "calibration" else run_evaluation
    try:
        runner_fn(matrix, gate, _exec, _ckpt, completed=frozenset(completed_keys))
    finally:
        if gated_worker is not None:
            gated_worker.shutdown()

    all_rows = _clean_load_jsonl(jsonl_p, sup_p)
    outcomes = [
        CaseOutcome(
            key=RequestKey(str(r["phase"]), int(r["participant_id"]), str(r["dietary_mode"]), str(r["catalog"]), str(r["configuration"])),
            status=str(r["status"]),
            nominal_valid=bool(r["nominal_valid"]),
            u2_survival=float(r["u2_survival"]),
            total_seconds=float(r["total_seconds"]),
            dish_count=int(r["dish_count"]),
            source_count=int(r["source_count"]),
            draw_digest=str(r["draw_digest"]),
            solver_calls=int(r["solver_calls"]),
        )
        for r in all_rows
    ]
    validate_complete_records(matrix, outcomes, phase)

    att_sum = _summarize_attempt_journal(attempt_p)
    sup_cnt = _count_lines(sup_p)
    sup_calls = _summarize_superseded_calls(sup_p)
    interrupted_upper = _summarize_interrupted_upper_bound(attempt_p, per_req_call_limits)
    cs_hist = _read_cold_start_jsonl(cs_p)
    init_calls = sum(int(ev.get("initialization_solver_calls", 0) or 0) for ev in cs_hist)
    uncertain_init = sum(1 for ev in cs_hist if ev.get("initialization_calls_uncertain"))
    if gated_worker is not None:
        uncertain_init = max(uncertain_init, int(gated_worker.uncertain_initialization_attempts))
    completed_p_calls = sum(o.solver_calls for o in outcomes)

    summary_out: dict[str, Any] = {
        "experiment_id": "exp5_scalability_mitigation_v1",
        "phase": phase,
        "run_id": run_id,
        "n_records": len(outcomes),
        "completed_solver_calls": completed_p_calls,
        "participant_solver_calls": completed_p_calls,
        "superseded_solver_calls": sup_calls,
        "interrupted_participant_upper_bound": interrupted_upper,
        "initialization_solver_calls": init_calls,
        "uncertain_initialization_attempts": uncertain_init,
        "total_computational_milp_calls": completed_p_calls + init_calls,
        "conservative_cumulative_milp_upper_bound": max(completed_p_calls, int(att_sum["confirmed_attempted_solver_calls"])) + sup_calls + interrupted_upper + init_calls + uncertain_init,
        "workload_reconciliation": {
            "participant_solver_calls": completed_p_calls,
            "superseded_solver_calls": sup_calls,
            "interrupted_participant_upper_bound": interrupted_upper,
            "initialization_solver_calls": init_calls,
            "uncertain_initialization_attempts": uncertain_init,
            "total_computational_milp_calls": completed_p_calls + init_calls,
            "reconciled": True,
        },
        **att_sum,
        "superseded_records_count": sup_cnt,
        "source_digest": source_digest,
        "protocol_sha256": protocol_sha,
        "cohort_manifest_digest": cohort_manifest_digest,
        "amended_pilot_provenance": dict(amended_pilot_provenance) if amended_pilot_provenance is not None else None,
        "cases_digest": cases_digest,
        "matrix_order_digest": matrix_order_digest,
    }

    if phase == "calibration":
        from collections import Counter
        by_cfg: dict[str, list[CaseOutcome]] = {c: [] for c in CALIBRATION_CONFIGS}
        for o in outcomes:
            by_cfg[o.key.configuration].append(o)
        metrics: dict[str, tuple[float, float, float, float, float]] = {}
        metrics_by_config: dict[str, dict[str, Any]] = {}
        for cname in CALIBRATION_CONFIGS:
            rows_c = by_cfg[cname]
            acc_n = sum(1 for o in rows_c if o.status == "accepted")
            u2_m = float(np.mean([o.u2_survival for o in rows_c]))
            nom_r = float(np.mean([1.0 if o.nominal_valid else 0.0 for o in rows_c]))
            p50_t = float(np.quantile([o.total_seconds for o in rows_c], 0.50, method="linear"))
            p95_t = float(np.quantile([o.total_seconds for o in rows_c], 0.95, method="linear"))
            max_t = float(np.max([o.total_seconds for o in rows_c]))
            d_m = float(np.mean([o.dish_count for o in rows_c]))
            s_m = float(np.mean([o.source_count for o in rows_c]))
            metrics_by_config[cname] = {
                "requests": len(rows_c),
                "accepted_count": acc_n,
                "accepted_rate": round(acc_n / len(rows_c), 6),
                "nominal_validity_rate": round(nom_r, 6),
                "mean_u2_survival": round(u2_m, 6),
                "p50_seconds": round(p50_t, 6),
                "p95_seconds": round(p95_t, 6),
                "max_seconds": round(max_t, 6),
                "mean_dish_count": round(d_m, 6),
                "mean_source_count": round(s_m, 6),
                "participant_solver_calls": sum(o.solver_calls for o in rows_c),
                "status_counts": dict(Counter(o.status for o in rows_c)),
            }
            if cname in {"fixed_80", "fixed_160", "adaptive_80_160_full", "adaptive_160_320_full"}:
                metrics[cname] = (u2_m, nom_r, p95_t, d_m, s_m)
        sel_fixed, sel_adapt = select_calibration(metrics)
        summary_out.update(
            {
                "selected_fixed_config": sel_fixed,
                "selected_adaptive_config": sel_adapt,
                "metrics_by_candidate": {k: list(v) for k, v in metrics.items()},
                "metrics_by_config": metrics_by_config,
            }
        )
        _atomic_write_json(repo_run / "E5_Calibration_Selection_Artifact.json", summary_out)
        if repo_runs_dir is None:
            _atomic_write_json(EXP_DIR / "E5_Calibration_Selection_Artifact.json", summary_out)
    else:
        n_adults = len({o.key.participant_id for o in outcomes})
        diffs = paired_adult_differences(outcomes, catalog="Cmax_670", arm_a="full_C", arm_b="adaptive_C", expected_adults=n_adults)
        summary_out["primary_inference_adaptive_vs_full_C"] = primary_inference(diffs, seed=E5_BOOT_SEED)
        _atomic_write_json(repo_run / "E5_Evaluation_Summary.json", summary_out)

    seal = {
        **summary_out,
        "immutable": True,
        "records_jsonl_sha256": _sha256_file(jsonl_p),
    }
    _atomic_write_json(seal_local, seal)
    _atomic_write_json(repo_run / "RUN_COMPLETED_IMMUTABLE.json", seal)
    return seal


def run_authorized_calibration(
    *,
    authorized: bool = False,
    run_id: str | None = None,
    resume: bool = False,
    root: Path = WORKTREE_ROOT,
    exp_dir: Path = EXP_DIR,
    local_dir: Path = EXP5_LOCAL,
    e3_local_dir: Path = EXP3_LOCAL,
    e4_ids_path: Path | None = None,
    repo_runs_dir: Path | None = None,
    request_executor: Callable[..., Any] = execute_e5_request,
    context_preparer: Callable[..., Any] = prepare_full_context,
    after_request_hook: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Authorized 360-request E5 calibration bound to frozen cohorts, amended-pilot reserves, and C_max."""
    if not authorized:
        raise PermissionError("E5 calibration requires explicit authorized=True / --authorize-calibration")
    pre = verify_calibration_prerequisites(
        root=root,
        exp_dir=exp_dir,
        local_dir=local_dir,
        e3_local_dir=e3_local_dir,
        e4_ids_path=e4_ids_path,
        live_historical_check=(e4_ids_path is None),
    )
    if not pre["all_passed"]:
        raise RuntimeError(f"Calibration prerequisites failed: {pre['errors']}")

    ids_obj = json.loads((local_dir / "e5_frozen_cohort_ids_LOCAL.json").read_text(encoding="utf-8"))
    calib_cases = json.loads((local_dir / "e5_calib_cases_LOCAL.json").read_text(encoding="utf-8"))
    eval_cases = json.loads((local_dir / "e5_eval_cases_LOCAL.json").read_text(encoding="utf-8"))
    e4_p = (cf.EXP4_LOCAL / "frozen_cohort_ids_LOCAL.json") if e4_ids_path is None else e4_ids_path
    e4_obj = json.loads(e4_p.read_text(encoding="utf-8"))
    hist_excl = set(e4_obj["historical_excluded_seqns_sorted"]) | set(ids_obj.get("pilot_seqns_sorted", []))
    e4_res = set(e4_obj["calib_seqns_sorted"]) | set(e4_obj["eval_seqns_sorted"])

    matrix = make_request_matrix(
        [int(c["SEQN"]) for c in calib_cases],
        [int(c["SEQN"]) for c in eval_cases],
        e4_reserved_ids=e4_res,
        historical_excluded_ids=hist_excl,
        reservations_verified=True,
    )
    cmax_rows = json.loads((e3_local_dir / "catalogs" / "C_max.json").read_text(encoding="utf-8"))
    sample_ctx = context_preparer(calib_cases[0]["stage2_input"], cmax_rows, MODES[0])
    sample_verifier = FullVerifier(sample_ctx.foods, calib_cases[0]["stage2_input"], MODES[0])
    nutrient_codes = tuple(sorted(sample_verifier._specs()))
    u2_200 = make_u2_tensor(
        [str(r["food_id"]) for r in cmax_rows],
        nutrient_codes,
        frozen_seed=E5_CALIB_U2_SEED,
        draws=200,
    )
    gate = ExecutionGate(
        e4_reservations_verified=True,
        historical_exclusions_verified=True,
        cohorts_frozen=True,
        development_reserves_measured=True,
        protocol_frozen=True,
        phase_authorized="calibration",
    )
    cal_run_id = run_id or ("calib_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    return run_gated_phase(
        "calibration",
        gate=gate,
        matrix=matrix,
        cases_by_id={int(c["SEQN"]): c for c in calib_cases},
        catalogs_by_name={"Cmax_670": cmax_rows},
        u2_tensors_by_catalog={"Cmax_670": u2_200},
        worker_result_reserve_seconds=float(pre["worker_result_reserve_seconds"]),
        finalization_reserve_seconds=float(pre["finalization_reserve_seconds"]),
        run_id=cal_run_id,
        amended_pilot_provenance=pre["amended_pilot_provenance"],
        cohort_manifest_digest=pre["cohort_manifest_digest"],
        require_amended_pilot_provenance=True,
        local_dir=local_dir,
        repo_runs_dir=repo_runs_dir,
        resume=resume,
        request_executor=request_executor,
        context_preparer=context_preparer,
        after_request_hook=after_request_hook,
    )


def run_bounded_timing_validation(
    *,
    authorized: bool = False,
    run_id: str | None = None,
    continue_from_run_id: str | None = None,
    exp_dir: Path = EXP_DIR,
    local_dir: Path = EXP5_LOCAL,
    e3_local_dir: Path = EXP3_LOCAL,
    e4_ids_path: Path | None = None,
    output_dir: Path | None = None,
    budget_seconds: float = 5.0,
    max_participant_calls: int = 20,
    max_init_calls: int = 3,
    request_executor: Callable[..., Any] = execute_e5_request,
) -> dict[str, Any]:
    """Run prespecified 12-request development timing validation (or linked continuation of remaining requests)."""
    if not authorized:
        raise PermissionError("E5 timing validation requires explicit authorized=True / --authorize-timing-validation")
    pre = verify_calibration_prerequisites(
        exp_dir=exp_dir,
        local_dir=local_dir,
        e3_local_dir=e3_local_dir,
        e4_ids_path=e4_ids_path,
        live_historical_check=(e4_ids_path is None),
        budget_seconds=budget_seconds,
    )
    if not pre["all_passed"]:
        raise RuntimeError(f"Timing validation prerequisites failed: {pre['errors']}")

    pilot_cases = json.loads((local_dir / "e5_pilot_cases_LOCAL.json").read_text(encoding="utf-8"))
    selected_case = min(pilot_cases, key=lambda c: int(c["SEQN"]))
    seqn = int(selected_case["SEQN"])
    st = selected_case["stage2_input"]
    cmax_rows = json.loads((e3_local_dir / "catalogs" / "C_max.json").read_text(encoding="utf-8"))

    prior_recs: list[dict[str, Any]] = []
    prior_cs: list[dict[str, Any]] = []
    completed_pairs: set[tuple[str, str]] = set()
    prior_calls = 0
    prior_init = 0
    prior_uncertain_init = 0
    if continue_from_run_id is not None:
        prior_dir = local_dir / "timing_validation_runs" / continue_from_run_id
        prior_rec_p = prior_dir / "timing_validation_records_LOCAL.jsonl"
        prior_cs_p = prior_dir / "timing_validation_cold_start_and_recovery_LOCAL.jsonl"
        if not prior_rec_p.exists():
            raise FileNotFoundError(f"Missing prior timing validation records: {prior_rec_p}")
        prior_recs = [json.loads(l) for l in prior_rec_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        prior_cs = _read_cold_start_jsonl(prior_cs_p)
        for r in prior_recs:
            if int(r["SEQN"]) != seqn:
                raise ValueError("Prior timing validation SEQN mismatch")
            completed_pairs.add((str(r["dietary_mode"]), str(r["arm_id"])))
        prior_calls = sum(int(r.get("solver_calls", 0) or 0) for r in prior_recs)
        prior_init = sum(int(ev.get("initialization_solver_calls", 0) or 0) for ev in prior_cs)
        prior_uncertain_init = sum(1 for ev in prior_cs if ev.get("initialization_calls_uncertain"))

    w_res = float(pre["worker_result_reserve_seconds"])
    f_res = float(pre["finalization_reserve_seconds"])
    prefix = "timing_val_cont_" if continue_from_run_id is not None else "timing_val_"
    val_run_id = run_id or (prefix + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    out_root = output_dir or exp_dir
    report_filename = "E5_Timing_Validation_Continuation_Report.json" if continue_from_run_id is not None else "E5_Timing_Validation_Report.json"
    top_report_p = out_root / report_filename
    if top_report_p.exists():
        raise FileExistsError(f"Immutable timing validation report already exists: {top_report_p}")
    local_run = local_dir / "timing_validation_runs" / val_run_id
    repo_run = out_root / "runs" / val_run_id
    local_run.mkdir(parents=True, exist_ok=False)
    repo_run.mkdir(parents=True, exist_ok=False)

    rec_p = local_run / "timing_validation_records_LOCAL.jsonl"
    cs_p = local_run / "timing_validation_cold_start_and_recovery_LOCAL.jsonl"
    _atomic_write_text(rec_p, "")
    _atomic_write_text(cs_p, "")

    worker = PersistentWorker(initializer=init_e5_worker) if request_executor is execute_e5_request else None
    records: list[dict[str, Any]] = []
    ranking_times: list[float] = []
    elapsed_times: list[float] = []
    censored_stages: dict[str, int] = {}
    total_calls = 0
    overruns = 0
    verified_accepts = 0
    try:
        if worker is not None:
            _ensure_worker_ready_within_ceiling(
                worker,
                reason="initial_launch",
                max_init_calls=max_init_calls,
                prior_init_upper=prior_init + prior_uncertain_init,
                cs_p=cs_p,
            )
        for mode in MODES:
            ctx = MatchedContext(seqn, mode, str(pre["cmax_catalog_sha256"]), "val", "val", "val", "val", "val")
            for arm in arm_order(ctx, 202612031):
                if (mode, arm) in completed_pairs:
                    continue
                if len(prior_recs) + len(records) >= 12:
                    raise RuntimeError("Timing validation 12-request ceiling exceeded")
                if worker is not None:
                    _ensure_worker_ready_within_ceiling(
                        worker,
                        reason=f"inter_request_recovery_before_{arm}",
                        max_init_calls=max_init_calls,
                        prior_init_upper=prior_init + prior_uncertain_init,
                        cs_p=cs_p,
                    )
                aid = uuid.uuid4().hex
                exec_kw: dict[str, Any] = {
                    "budget_seconds": float(budget_seconds),
                    "worker_result_reserve_seconds": w_res,
                    "finalization_reserve_seconds": f_res,
                }
                if worker is not None:
                    exec_kw["persistent_worker"] = worker
                    exec_kw["request_id"] = aid
                    exec_kw["allow_intra_request_recovery"] = False
                res = request_executor(st, cmax_rows, mode, arm, **exec_kw)
                if res.status == "accepted" and res.elapsed_seconds > float(budget_seconds):
                    raise RuntimeError(f"Accepted response violated {budget_seconds}s deadline: {res.elapsed_seconds}")
                total_calls += int(res.solver_calls)
                if prior_calls + total_calls > max_participant_calls:
                    raise RuntimeError(
                        f"Timing validation cumulative participant MILP ceiling ({max_participant_calls}) exceeded: {prior_calls + total_calls}"
                    )
                if res.status == "deadline_exceeded" or res.deadline_overrun_seconds > 0.0:
                    overruns += 1
                indep_ok = False
                if res.status == "accepted" and res.basket:
                    fctx = prepare_full_context(st, cmax_rows, mode)
                    indep_ok = bool(FullVerifier(fctx.foods, st, mode).verify(res.basket).accepted)
                    if not indep_ok:
                        raise RuntimeError(f"Accepted basket failed independent verification in {mode}/{arm}")
                    verified_accepts += 1
                st_map = dict(getattr(res, "stage_timings", {}) or {})
                if st_map.get("ranking_s") is not None:
                    ranking_times.append(float(st_map["ranking_s"]))
                elapsed_times.append(float(res.elapsed_seconds))
                obs_list = list(getattr(res, "worker_stage_observations", ()) or ())
                for obs in obs_list:
                    for sk, sv in dict(obs).items():
                        if sv is None:
                            censored_stages[sk] = censored_stages.get(sk, 0) + 1
                rec = {
                    "SEQN": seqn,
                    "dietary_mode": mode,
                    "arm_id": arm,
                    "status": res.status,
                    "independent_verified": indep_ok,
                    "solver_calls": int(res.solver_calls),
                    "elapsed_seconds": float(res.elapsed_seconds),
                    "deadline_overrun_seconds": float(res.deadline_overrun_seconds),
                    "stage_timings": st_map,
                    "worker_events": list(res.worker_events),
                }
                _fsync_append_lines(rec_p, [json.dumps(rec, default=str) + "\n"])
                records.append(rec)
    finally:
        if worker is not None:
            worker.shutdown()

    from collections import Counter

    def _summarize_segment(seg_recs: Sequence[Mapping[str, Any]], seg_init: int, seg_unc: int, seg_recov: int) -> dict[str, Any]:
        by_arm: dict[str, Any] = {}
        for arm_name in sorted({str(r["arm_id"]) for r in seg_recs}):
            sub = [r for r in seg_recs if r["arm_id"] == arm_name]
            acc_n = sum(1 for r in sub if r["status"] == "accepted")
            by_arm[arm_name] = {
                "requests": len(sub),
                "accepted": acc_n,
                "accepted_rate": round(acc_n / len(sub), 6),
                "statuses": dict(Counter(r["status"] for r in sub)),
            }
        rk = [float(r["stage_timings"]["ranking_s"]) for r in seg_recs if (r.get("stage_timings") or {}).get("ranking_s") is not None]
        el = [float(r["elapsed_seconds"]) for r in seg_recs]
        ov = sum(1 for r in seg_recs if r["status"] == "deadline_exceeded" or float(r["deadline_overrun_seconds"]) > 0.0)
        pc = sum(int(r["solver_calls"]) for r in seg_recs)
        va = sum(1 for r in seg_recs if r.get("independent_verified"))
        return {
            "requests_completed": len(seg_recs),
            "participant_solver_calls": pc,
            "initialization_solver_calls": seg_init,
            "uncertain_initialization_attempts": seg_unc,
            "total_computational_milp_calls": pc + seg_init,
            "worker_recovery_events_count": seg_recov,
            "overrun_count": ov,
            "overrun_rate": round(ov / len(seg_recs), 6) if seg_recs else 0.0,
            "verified_accepted_count": va,
            "accepted_by_arm": by_arm,
            "ranking_s": {
                "count": len(rk),
                "p50": round(float(np.percentile(rk, 50)), 6) if rk else None,
                "p99": round(float(np.percentile(rk, 99)), 6) if rk else None,
                "max": round(float(np.max(rk)), 6) if rk else None,
            },
            "total_request_seconds": {
                "count": len(el),
                "p50": round(float(np.percentile(el, 50)), 6) if el else None,
                "p99": round(float(np.percentile(el, 99)), 6) if el else None,
                "max": round(float(np.max(el)), 6) if el else None,
            },
        }

    init_calls = worker.total_initialization_solver_calls if worker is not None else 0
    uncertain_init = worker.uncertain_initialization_attempts if worker is not None else 0
    rec_events = len(worker.recovery_events) if worker is not None else 0
    report = {
        "experiment_id": "exp5_scalability_mitigation_v1",
        "validation_run_id": val_run_id,
        "parent_interrupted_run_id": continue_from_run_id,
        "selected_pilot_adult_index": 0,
        "zero_calibration_or_eval_participants": True,
        **_summarize_segment(records, init_calls, uncertain_init, rec_events),
        "censored_stage_counts": censored_stages,
        "reserves_used_seconds": {"worker_result_reserve": w_res, "finalization_reserve": f_res},
        "amended_pilot_provenance": pre["amended_pilot_provenance"],
    }
    _atomic_write_json(repo_run / report_filename, report)
    _atomic_write_json(top_report_p, report)
    seal = {
        "validation_run_id": val_run_id,
        "parent_interrupted_run_id": continue_from_run_id,
        "immutable": True,
        "records_sha256": _sha256_file(rec_p),
        "cold_start_sha256": _sha256_file(cs_p),
        "report_sha256": _sha256_file(top_report_p),
    }
    _atomic_write_json(local_run / "RUN_COMPLETED_IMMUTABLE.json", seal)
    _atomic_write_json(repo_run / "RUN_COMPLETED_IMMUTABLE.json", seal)

    if continue_from_run_id is not None:
        all_recs = prior_recs + records
        prior_recov = sum(1 for ev in prior_cs if ev.get("reason") != "initial_launch")
        combined = {
            "experiment_id": "exp5_scalability_mitigation_v1",
            "combined_validation": True,
            "segment_1_run_id": continue_from_run_id,
            "segment_2_run_id": val_run_id,
            "selected_pilot_adult_index": 0,
            "zero_calibration_or_eval_participants": True,
            "cumulative_participant_ceiling": max_participant_calls,
            "cumulative_initialization_ceiling": max_init_calls,
            **_summarize_segment(all_recs, prior_init + init_calls, prior_uncertain_init + uncertain_init, prior_recov + rec_events),
            "segment_1_summary": _summarize_segment(prior_recs, prior_init, prior_uncertain_init, prior_recov),
            "segment_2_summary": _summarize_segment(records, init_calls, uncertain_init, rec_events),
            "reserves_used_seconds": {"worker_result_reserve": w_res, "finalization_reserve": f_res},
            "amended_pilot_provenance": pre["amended_pilot_provenance"],
        }
        comb_p = out_root / "E5_Timing_Validation_Combined_Report.json"
        _atomic_write_json(repo_run / "E5_Timing_Validation_Combined_Report.json", combined)
        _atomic_write_json(comb_p, combined)
        return combined

    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="E5 Wired Runner (Dry-Run / Cohort Freeze / Pilot / Calibration / Evaluation)")
    ap.add_argument("--dry-run-manifest", action="store_true", help="Audit E4 reservations and gates without running MILP")
    ap.add_argument("--freeze-cohorts", action="store_true", help="Run immutable E5 cohort freeze (requires --authorize-cohort-freeze)")
    ap.add_argument("--authorize-cohort-freeze", action="store_true", help="Explicitly authorize freezing 5+20+100 E5 cohorts")
    ap.add_argument("--authorize-pilot", action="store_true", help="Explicitly authorize 60-request deadline-reserve pilot")
    ap.add_argument("--authorize-amended-pilot", action="store_true", help="Explicitly authorize amended 60-request persistent-worker pilot")
    ap.add_argument("--authorize-timing-validation", action="store_true", help="Explicitly authorize 12-request bounded development timing validation")
    ap.add_argument("--authorize-timing-validation-continuation", action="store_true", help="Explicitly authorize continuation of remaining timing validation requests")
    ap.add_argument("--continue-from-run", type=str, default=None, help="Prior interrupted timing validation run ID")
    ap.add_argument("--authorize-calibration", action="store_true", help="Explicitly authorize 360-request development calibration")
    ap.add_argument("--calibration-run-id", type=str, default=None, help="Run ID for calibration (required with --resume-calibration)")
    ap.add_argument("--resume-calibration", action="store_true", help="Resume an interrupted calibration run after manifest verification")
    args = ap.parse_args()

    if args.dry_run_manifest:
        print(json.dumps(run_dry_run_manifest_audit(), indent=2))
        return

    if args.freeze_cohorts:
        if not args.authorize_cohort_freeze:
            print("Refusing cohort freeze without --authorize-cohort-freeze.", file=sys.stderr)
            raise SystemExit(2)
        res = cf.freeze_e5_cohorts(authorized=True)
        print(json.dumps(res, indent=2))
        return

    if args.authorize_pilot:
        pre = verify_pilot_prerequisites()
        if not pre["all_passed"]:
            print(json.dumps(pre, indent=2), file=sys.stderr)
            raise SystemExit(2)
        cmax_path = EXP3_LOCAL / "catalogs" / "C_max.json"
        pilot_cases = json.loads((EXP5_LOCAL / "e5_pilot_cases_LOCAL.json").read_text(encoding="utf-8"))
        cmax_rows = json.loads(cmax_path.read_text(encoding="utf-8"))
        rep = run_deadline_reserve_pilot(
            authorized=True,
            pilot_cases=pilot_cases,
            catalog_rows=cmax_rows,
            catalog_digest=pre["cmax_catalog_sha256"],
            cohort_manifest_digest=pre["cohort_manifest_digest"],
            output_dir=EXP_DIR,
        )
        print(json.dumps(rep, indent=2))
        return

    if args.authorize_amended_pilot:
        pre = verify_pilot_prerequisites()
        if not pre["all_passed"]:
            print(json.dumps(pre, indent=2), file=sys.stderr)
            raise SystemExit(2)
        cmax_path = EXP3_LOCAL / "catalogs" / "C_max.json"
        pilot_cases = json.loads((EXP5_LOCAL / "e5_pilot_cases_LOCAL.json").read_text(encoding="utf-8"))
        cmax_rows = json.loads(cmax_path.read_text(encoding="utf-8"))
        rep = run_amended_deadline_reserve_pilot(
            authorized=True,
            pilot_cases=pilot_cases,
            catalog_rows=cmax_rows,
            catalog_digest=pre["cmax_catalog_sha256"],
            cohort_manifest_digest=pre["cohort_manifest_digest"],
            output_dir=EXP_DIR,
        )
        print(json.dumps(rep, indent=2))
        return

    if args.authorize_timing_validation:
        rep = run_bounded_timing_validation(authorized=True)
        print(json.dumps(rep, indent=2))
        return

    if args.authorize_timing_validation_continuation:
        if not args.continue_from_run:
            print("--continue-from-run is required with --authorize-timing-validation-continuation.", file=sys.stderr)
            raise SystemExit(2)
        rep = run_bounded_timing_validation(
            authorized=True,
            continue_from_run_id=args.continue_from_run,
            max_participant_calls=20,
            max_init_calls=9,
        )
        print(json.dumps(rep, indent=2))
        return

    if args.authorize_calibration:
        rep = run_authorized_calibration(
            authorized=True,
            run_id=args.calibration_run_id,
            resume=bool(args.resume_calibration),
        )
        print(json.dumps(rep, indent=2))
        return

    print(json.dumps(run_dry_run_manifest_audit(), indent=2))
    print("Execution halted: explicit phase authorization required.", file=sys.stderr)
    raise SystemExit(2)


if __name__ == "__main__":
    main()
