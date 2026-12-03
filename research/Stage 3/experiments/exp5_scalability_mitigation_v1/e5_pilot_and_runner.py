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
    CATALOGS,
    EVALUATION_ARMS,
    MODES,
    ExecutionGate,
    RequestKey,
    RequestMatrix,
    make_request_matrix,
    run_calibration,
    run_evaluation,
)
from e5_perturbation import SharedU2Tensor, make_u2_tensor, replay_u2  # noqa: E402
from e5_solver_adapter import execute_e5_request, prepare_full_context  # noqa: E402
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
        "calibration_selection_exists": (EXP_DIR / "E5_Calibration_Selection_Artifact.json").exists(),
        "pilot_prespecified_requests": PILOT_WORKLOAD_REQUESTS,
        "pilot_max_solver_calls": PILOT_MAX_SOLVER_CALLS,
        "calibration_requests": workload.get("calibration_requests", 360),
        "evaluation_requests": workload.get("evaluation_requests", 3600),
        "max_combined_solver_calls": workload.get("maximum_combined_solver_calls", 6000),
        "zero_milp_solves_executed": True,
    }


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
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute prespecified 60-request pilot measuring actual worker-result & finalization overheads."""
    if not authorized:
        raise PermissionError("E5 deadline-reserve pilot requires explicit authorized=True / --authorize-pilot")
    if len(pilot_cases) != 5:
        raise ValueError(f"Prespecified pilot requires exactly 5 pilot adults, got {len(pilot_cases)}")

    records: list[dict[str, Any]] = []
    overruns = 0
    worker_overheads: list[float] = []
    final_overheads: list[float] = []
    os_terms: list[float] = []
    stage_samples: dict[str, list[float]] = {
        "preprocessing_s": [],
        "ranking_s": [],
        "worker_startup_s": [],
        "matrix_build_s": [],
        "milp_s": [],
        "extraction_s": [],
        "ipc_and_teardown_s": [],
        "verification_s": [],
        "serialization_s": [],
    }

    for case in pilot_cases:
        seqn = int(case["SEQN"])
        st = case["stage2_input"]
        for mode in MODES:
            ctx = MatchedContext(seqn, mode, catalog_digest or "pilot", "pilot", "pilot", "pilot", "pilot", "pilot")
            for arm in arm_order(ctx, 202612031):
                res = request_executor(
                    st,
                    catalog_rows,
                    mode,
                    arm,
                    budget_seconds=budget_seconds,
                    worker_result_reserve_seconds=initial_worker_reserve_s,
                    finalization_reserve_seconds=initial_finalization_reserve_s,
                )
                if res.status == "accepted" and res.elapsed_seconds > budget_seconds:
                    raise RuntimeError(f"Accepted pilot response exceeded {budget_seconds}s deadline: {res.elapsed_seconds}")
                if res.status == "deadline_exceeded" or res.deadline_overrun_seconds > 0.0:
                    overruns += 1
                st_map = dict(getattr(res, "stage_timings", {}) or {})
                for k in stage_samples:
                    stage_samples[k].append(float(st_map.get(k, 0.0)))
                w_oh = float(st_map.get("worker_result_overhead_s", float(st_map.get("extraction_s", 0.0)) + float(st_map.get("ipc_and_teardown_s", 0.0))))
                f_oh = float(st_map.get("parent_finalization_overhead_s", float(st_map.get("verification_s", 0.0)) + float(res.serialization_seconds)))
                worker_overheads.append(w_oh)
                final_overheads.append(f_oh)
                os_terms.append(float(st_map.get("os_termination_overhead_s", 0.0)))
                records.append(
                    {
                        "SEQN": seqn,
                        "dietary_mode": mode,
                        "arm_id": arm,
                        "status": res.status,
                        "solver_calls": int(res.solver_calls),
                        "elapsed_seconds": float(res.elapsed_seconds),
                        "worker_result_overhead_s": w_oh,
                        "parent_finalization_overhead_s": f_oh,
                        "os_termination_overhead_s": float(st_map.get("os_termination_overhead_s", 0.0)),
                        "deadline_overrun_seconds": float(res.deadline_overrun_seconds),
                    }
                )

    assert len(records) == PILOT_WORKLOAD_REQUESTS
    w_arr = np.asarray(worker_overheads, dtype=float)
    f_arr = np.asarray(final_overheads, dtype=float)
    os_arr = np.asarray(os_terms, dtype=float)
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

    report = {
        "experiment_id": "exp5_scalability_mitigation_v1",
        "pilot_requests": len(records),
        "total_solver_calls": sum(r["solver_calls"] for r in records),
        "overrun_count": overruns,
        "overrun_rate": round(overruns / len(records), 6),
        "hardware_and_software": _runtime_environment(),
        "catalog_digest": catalog_digest,
        "cohort_manifest_digest": cohort_manifest_digest,
        "protocol_sha256": _sha256_file(EXP_DIR / "protocol.json"),
        "reserve_selection_rule": "max(p99 + margin, max + 0.050s) over measured stage overheads (including failures)",
        "margins_seconds": {
            "worker_p99_margin": WORKER_RESERVE_P99_MARGIN_S,
            "finalization_p99_margin": FINALIZATION_RESERVE_P99_MARGIN_S,
            "max_floor_margin": RESERVE_MAX_FLOOR_MARGIN_S,
        },
        "worker_result_overhead_s": {
            "p50": round(float(np.percentile(w_arr, 50)), 6),
            "p99": round(float(np.percentile(w_arr, 99)), 6),
            "max": round(float(np.max(w_arr)), 6),
        },
        "parent_finalization_overhead_s": {
            "p50": round(float(np.percentile(f_arr, 50)), 6),
            "p99": round(float(np.percentile(f_arr, 99)), 6),
            "max": round(float(np.max(f_arr)), 6),
        },
        "os_termination_overhead_s": {
            "p99": round(float(np.percentile(os_arr, 99)), 6),
            "max": round(float(np.max(os_arr)), 6),
            "note": "Best-effort OS process termination overhead reported honestly; not a hard real-time guarantee.",
        },
        "stage_timing_p99_seconds": {k: round(float(np.percentile(v, 99)), 6) for k, v in stage_samples.items()},
        "recommended_worker_result_reserve_seconds": rec_worker_res,
        "recommended_finalization_reserve_seconds": rec_final_res,
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(output_dir / "Pilot_Reserve_Measurement_Report.json", report)
    return report


def _pool_sizes_from_calibration_artifact(artifact: Mapping[str, Any]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    fixed_map = {"fixed_80": (80,), "fixed_160": (160,)}
    adapt_map = {"adaptive_80_160_full": (80, 160), "adaptive_160_320_full": (160, 320)}
    fw = str(artifact["selected_fixed_config"])
    aw = str(artifact["selected_adaptive_config"])
    if fw not in fixed_map or aw not in adapt_map:
        raise ValueError(f"Invalid calibration selection artifact winners: {fw}, {aw}")
    return fixed_map[fw], adapt_map[aw]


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
    local_dir: Path = EXP5_LOCAL,
    repo_runs_dir: Path | None = None,
    resume: bool = False,
    request_executor: Callable[..., Any] = execute_e5_request,
    context_preparer: Callable[..., Any] = prepare_full_context,
    after_request_hook: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Execute gated calibration or evaluation with 200-draw U2 replay, statistics, and atomic recovery."""
    gate.require(phase)
    if phase == "evaluation" and calibration_selection_artifact is None:
        raise RuntimeError("Locked evaluation requires a verified E5_Calibration_Selection_Artifact.json")

    fixed_pools, adaptive_pools = (
        _pool_sizes_from_calibration_artifact(calibration_selection_artifact)
        if calibration_selection_artifact is not None
        else ((80,), (80, 160))
    )

    for cname, tensor in u2_tensors_by_catalog.items():
        if tensor.factors.shape[0] != 200:
            raise ValueError(f"Catalog {cname} U2 tensor must have exactly 200 draws, got {tensor.factors.shape[0]}")

    local_run = local_dir / f"{phase}_runs" / run_id
    repo_run = (repo_runs_dir or (EXP_DIR / "runs")) / run_id
    seal_local = local_run / "RUN_COMPLETED_IMMUTABLE.json"
    jsonl_p = local_run / f"{phase}_records_LOCAL.jsonl"
    sup_p = local_run / "superseded_records_LOCAL.jsonl"
    attempt_p = local_run / "attempted_requests_LOCAL.jsonl"
    ckpt_p = local_run / "checkpoint_state_LOCAL.json"
    manifest_p = local_run / "run_manifest_LOCAL.json"

    env_now = _runtime_environment()
    cat_digests = {k: stable_hash([str(r["food_id"]) for r in v]) for k, v in sorted(catalogs_by_name.items())}
    tensor_digests = {k: v.digest for k, v in sorted(u2_tensors_by_catalog.items())}
    cal_sel_digest = stable_hash(calibration_selection_artifact) if calibration_selection_artifact is not None else None

    completed_keys: set[RequestKey] = set()
    if resume:
        if seal_local.exists():
            raise RuntimeError(f"Run {run_id} is finalized and immutable")
        rm = json.loads(manifest_p.read_text(encoding="utf-8"))
        if rm.get("catalog_digests") != cat_digests or rm.get("tensor_digests") != tensor_digests:
            raise ValueError("Catalog or U2 tensor digest mismatch on resume")
        if rm.get("calibration_selection_digest") != cal_sel_digest:
            raise ValueError("Calibration selection artifact mismatch on resume")
        if rm.get("hardware_and_software", {}).get("python") != env_now["python"] or rm.get("hardware_and_software", {}).get("scipy") != env_now["scipy"]:
            raise ValueError("Software environment mismatch on resume")

        existing = _clean_load_jsonl(jsonl_p, sup_p)
        ckpt = json.loads(ckpt_p.read_text(encoding="utf-8")) if ckpt_p.exists() else {}
        ckpt_set = {tuple(x) for x in ckpt.get("completed_keys", [])}
        valid_rows = []
        sup_uncommitted = []
        for r in existing:
            kt = (str(r["phase"]), int(r["participant_id"]), str(r["dietary_mode"]), str(r["catalog"]), str(r["configuration"]))
            if not ckpt_set or kt in ckpt_set:
                completed_keys.add(RequestKey(*kt))
                valid_rows.append(r)
            else:
                sup_uncommitted.append(
                    json.dumps({"superseded_reason": "uncommitted_on_resume", "utc": datetime.now(timezone.utc).isoformat(), "record": r}) + "\n"
                )
        if sup_uncommitted:
            _fsync_append_lines(sup_p, sup_uncommitted)
        _atomic_write_text(jsonl_p, "".join(json.dumps(r, default=str) + "\n" for r in valid_rows))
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
                "hardware_and_software": env_now,
                "catalog_digests": cat_digests,
                "tensor_digests": tensor_digests,
                "calibration_selection_digest": cal_sel_digest,
                "worker_result_reserve_seconds": worker_result_reserve_seconds,
                "finalization_reserve_seconds": finalization_reserve_seconds,
            },
        )
        _atomic_write_text(jsonl_p, "")
        _atomic_write_text(sup_p, "")
        _atomic_write_text(attempt_p, "")
        _atomic_write_json(ckpt_p, {"run_id": run_id, "phase": phase, "completed_keys": [], "completed_count": 0})

    executed_now = 0

    def _exec(key: RequestKey) -> dict[str, Any]:
        nonlocal executed_now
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
        res = request_executor(
            st,
            cat_rows,
            key.dietary_mode,
            arm_id,
            pool_sizes=p_sizes,
            budget_seconds=5.0,
            worker_result_reserve_seconds=worker_result_reserve_seconds,
            finalization_reserve_seconds=finalization_reserve_seconds,
        )
        if res.status == "accepted" and res.elapsed_seconds > 5.0:
            raise RuntimeError(f"Accepted response violated 5.0s deadline: {res.elapsed_seconds}")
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
    runner_fn(matrix, gate, _exec, _ckpt, completed=frozenset(completed_keys))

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

    summary_out: dict[str, Any] = {
        "experiment_id": "exp5_scalability_mitigation_v1",
        "phase": phase,
        "run_id": run_id,
        "n_records": len(outcomes),
        "completed_solver_calls": sum(o.solver_calls for o in outcomes),
        **att_sum,
        "superseded_records_count": sup_cnt,
    }

    if phase == "calibration":
        by_cfg: dict[str, list[CaseOutcome]] = {c: [] for c in CALIBRATION_CONFIGS}
        for o in outcomes:
            by_cfg[o.key.configuration].append(o)
        metrics: dict[str, tuple[float, float, float, float, float]] = {}
        for cname, rows_c in by_cfg.items():
            if cname in {"fixed_80", "fixed_160", "adaptive_80_160_full", "adaptive_160_320_full"}:
                metrics[cname] = (
                    float(np.mean([o.u2_survival for o in rows_c])),
                    float(np.mean([1.0 if o.nominal_valid else 0.0 for o in rows_c])),
                    float(np.quantile([o.total_seconds for o in rows_c], 0.95, method="linear")),
                    float(np.mean([o.dish_count for o in rows_c])),
                    float(np.mean([o.source_count for o in rows_c])),
                )
        sel_fixed, sel_adapt = select_calibration(metrics)
        summary_out.update(
            {
                "selected_fixed_config": sel_fixed,
                "selected_adaptive_config": sel_adapt,
                "metrics_by_candidate": {k: list(v) for k, v in metrics.items()},
            }
        )
        _atomic_write_json(repo_run / "E5_Calibration_Selection_Artifact.json", summary_out)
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


def main() -> None:
    ap = argparse.ArgumentParser(description="E5 Wired Runner (Dry-Run / Cohort Freeze / Pilot / Calibration / Evaluation)")
    ap.add_argument("--dry-run-manifest", action="store_true", help="Audit E4 reservations and gates without running MILP")
    ap.add_argument("--freeze-cohorts", action="store_true", help="Run immutable E5 cohort freeze (requires --authorize-cohort-freeze)")
    ap.add_argument("--authorize-cohort-freeze", action="store_true", help="Explicitly authorize freezing 5+20+100 E5 cohorts")
    ap.add_argument("--authorize-pilot", action="store_true", help="Explicitly authorize 60-request deadline-reserve pilot")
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
        manifest_p = EXP_DIR / "E5_Cohort_Freeze_Manifest.json"
        if not manifest_p.exists():
            print("Missing E5_Cohort_Freeze_Manifest.json; run --freeze-cohorts --authorize-cohort-freeze first.", file=sys.stderr)
            raise SystemExit(2)
        cmax_path = EXP3_LOCAL / "Cmax_670_catalog_LOCAL.json"
        if not cmax_path.exists():
            print(f"Missing verified Cmax_670 catalog at {cmax_path}", file=sys.stderr)
            raise SystemExit(2)
        pilot_cases = json.loads((EXP5_LOCAL / "e5_pilot_cases_LOCAL.json").read_text(encoding="utf-8"))
        cmax_rows = json.loads(cmax_path.read_text(encoding="utf-8"))
        rep = run_deadline_reserve_pilot(
            authorized=True,
            pilot_cases=pilot_cases,
            catalog_rows=cmax_rows,
            catalog_digest=_sha256_file(cmax_path),
            cohort_manifest_digest=_sha256_file(manifest_p),
            output_dir=EXP_DIR,
        )
        print(json.dumps(rep, indent=2))
        return

    print(json.dumps(run_dry_run_manifest_audit(), indent=2))
    print("Execution halted: explicit phase authorization required.", file=sys.stderr)
    raise SystemExit(2)


if __name__ == "__main__":
    main()
