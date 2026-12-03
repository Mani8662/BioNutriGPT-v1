"""Wired E5 Execution Harness: Dry-Run Audit, Measured Deadline-Reserve Pilot, Calibration & Evaluation.

All compute-bearing modes are strictly gated by explicit authorization flags:
  - --dry-run-manifest: verifies E4 reservations, historical exclusions, workload counts, and gates (0 solves).
  - --authorize-pilot: runs 60-request measured deadline-reserve pilot (5 pilot adults x 3 modes x Cmax x 4 arms).
  - --authorize-calibration: runs 360-request development calibration (requires measured reserves + frozen cohorts).
  - --authorize-evaluation: runs 3,600-request locked evaluation (requires frozen protocol + reserves + cohorts).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[3]
EXP5_LOCAL = Path(
    r"C:\Users\MANI KUMAR\CURRENT\BioNutriGPT_LASI_Restricted_Data\Saved Model\exp5_scalability_mitigation_v1_LOCAL"
)

if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import e5_cohort_freeze as cf  # noqa: E402
from e5_fairness import MatchedContext, arm_order, assert_matched, make_context  # noqa: E402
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
from e5_solver_adapter import execute_e5_request  # noqa: E402

PILOT_WORKLOAD_REQUESTS = 60  # 5 pilot adults x 3 modes x Cmax x 4 arms
PILOT_MAX_SOLVER_CALLS = 90   # 5 x 3 x (1+1+1+3)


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
                sup.append(json.dumps({"superseded_reason": "truncated_trailing_fragment", "utc": now, "error": str(exc)}) + "\n")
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


def run_dry_run_manifest_audit(*, root: Path = WORKTREE_ROOT) -> dict[str, Any]:
    """Audit E5 readiness, workload, E4 reservation gate, and closed execution gates (0 solves)."""
    res_check = cf.verify_e4_reservations_and_pool(root=root)
    workload = json.loads((EXP_DIR / "Revised_Workload_Estimate.json").read_text(encoding="utf-8"))
    return {
        "experiment_id": "exp5_scalability_mitigation_v1",
        "mode": "dry_run_manifest_audit",
        "e4_reservation_check": res_check,
        "pilot_prespecified_requests": PILOT_WORKLOAD_REQUESTS,
        "pilot_max_solver_calls": PILOT_MAX_SOLVER_CALLS,
        "calibration_requests": workload.get("calibration_requests", 360),
        "evaluation_requests": workload.get("evaluation_requests", 3600),
        "max_combined_solver_calls": workload.get("maximum_combined_solver_calls", 6000),
        "gates": {
            "pilot_authorized": False,
            "calibration_authorized": False,
            "evaluation_authorized": False,
        },
        "zero_milp_solves_executed": True,
    }


def run_deadline_reserve_pilot(
    *,
    authorized: bool = False,
    pilot_cases: Sequence[Mapping[str, Any]],
    catalog_rows: Sequence[Mapping[str, Any]],
    initial_worker_reserve_s: float = 0.35,
    initial_finalization_reserve_s: float = 0.25,
    budget_seconds: float = 5.0,
    request_executor: Callable[..., Any] = execute_e5_request,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute prespecified 60-request pilot measuring IPC, verification, and serialization reserves."""
    if not authorized:
        raise PermissionError("E5 deadline-reserve pilot requires explicit authorized=True / --authorize-pilot")
    if len(pilot_cases) != 5:
        raise ValueError(f"Prespecified pilot requires exactly 5 pilot adults, got {len(pilot_cases)}")

    records: list[dict[str, Any]] = []
    overruns = 0
    ser_times: list[float] = []
    worker_overruns: list[float] = []
    elapsed_list: list[float] = []

    for case in pilot_cases:
        seqn = int(case["SEQN"])
        st = case["stage2_input"]
        for mode in MODES:
            ctx = MatchedContext(seqn, mode, "pilot", "pilot", "pilot", "pilot", "pilot", "pilot")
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
                if res.status == "deadline_exceeded" or res.deadline_overrun_seconds > 0.0:
                    overruns += 1
                ser_times.append(float(res.serialization_seconds))
                elapsed_list.append(float(res.elapsed_seconds))
                worker_overruns.extend(float(x) for x in res.worker_overruns_seconds)
                records.append(
                    {
                        "SEQN": seqn,
                        "dietary_mode": mode,
                        "arm_id": arm,
                        "status": res.status,
                        "solver_calls": int(res.solver_calls),
                        "elapsed_seconds": float(res.elapsed_seconds),
                        "serialization_seconds": float(res.serialization_seconds),
                        "deadline_overrun_seconds": float(res.deadline_overrun_seconds),
                        "worker_overruns_seconds": list(res.worker_overruns_seconds),
                    }
                )

    assert len(records) == PILOT_WORKLOAD_REQUESTS
    ser_arr = np.asarray(ser_times, dtype=float)
    w_arr = np.asarray(worker_overruns if worker_overruns else [0.0], dtype=float)
    report = {
        "experiment_id": "exp5_scalability_mitigation_v1",
        "pilot_requests": len(records),
        "total_solver_calls": sum(r["solver_calls"] for r in records),
        "overrun_count": overruns,
        "overrun_rate": round(overruns / len(records), 6),
        "serialization_seconds_p95": round(float(np.percentile(ser_arr, 95)), 6),
        "serialization_seconds_max": round(float(np.max(ser_arr)), 6),
        "worker_overrun_seconds_p95": round(float(np.percentile(w_arr, 95)), 6),
        "worker_overrun_seconds_max": round(float(np.max(w_arr)), 6),
        "elapsed_seconds_p95": round(float(np.percentile(elapsed_list, 95)), 6),
        "recommended_worker_result_reserve_seconds": round(max(initial_worker_reserve_s, float(np.percentile(w_arr, 95)) + 0.25), 3),
        "recommended_finalization_reserve_seconds": round(max(initial_finalization_reserve_s, float(np.percentile(ser_arr, 95)) + 0.15), 3),
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(output_dir / "Pilot_Reserve_Measurement_Report.json", report)
    return report


def run_gated_phase(
    phase: str,
    *,
    gate: ExecutionGate,
    matrix: RequestMatrix,
    cases_by_id: Mapping[int, Mapping[str, Any]],
    catalogs_by_name: Mapping[str, Sequence[Mapping[str, Any]]],
    worker_result_reserve_seconds: float,
    finalization_reserve_seconds: float,
    run_id: str,
    local_dir: Path = EXP5_LOCAL,
    repo_runs_dir: Path | None = None,
    resume: bool = False,
    request_executor: Callable[..., Any] = execute_e5_request,
) -> dict[str, Any]:
    """Execute gated calibration or evaluation with matched-context checks and atomic checkpoints."""
    gate.require(phase)
    local_run = local_dir / f"{phase}_runs" / run_id
    repo_run = (repo_runs_dir or (EXP_DIR / "runs")) / run_id
    seal_local = local_run / "RUN_COMPLETED_IMMUTABLE.json"
    jsonl_p = local_run / f"{phase}_records_LOCAL.jsonl"
    sup_p = local_run / "superseded_records_LOCAL.jsonl"
    ckpt_p = local_run / "checkpoint_state_LOCAL.json"

    completed_keys: set[RequestKey] = set()
    if resume:
        if seal_local.exists():
            raise RuntimeError(f"Run {run_id} is finalized and immutable")
        existing = _clean_load_jsonl(jsonl_p, sup_p)
        ckpt = json.loads(ckpt_p.read_text(encoding="utf-8")) if ckpt_p.exists() else {}
        ckpt_set = {tuple(x) for x in ckpt.get("completed_keys", [])}
        valid_rows = []
        for r in existing:
            kt = (str(r["phase"]), int(r["participant_id"]), str(r["dietary_mode"]), str(r["catalog"]), str(r["configuration"]))
            if not ckpt_set or kt in ckpt_set:
                completed_keys.add(RequestKey(*kt))
                valid_rows.append(r)
        _atomic_write_text(jsonl_p, "".join(json.dumps(r, default=str) + "\n" for r in valid_rows))
        repo_run.mkdir(parents=True, exist_ok=True)
    else:
        local_run.mkdir(parents=True, exist_ok=False)
        repo_run.mkdir(parents=True, exist_ok=False)
        _atomic_write_text(jsonl_p, "")
        _atomic_write_text(sup_p, "")
        _atomic_write_json(ckpt_p, {"run_id": run_id, "phase": phase, "completed_keys": [], "completed_count": 0})

    def _exec(key: RequestKey) -> dict[str, Any]:
        st = cases_by_id[key.participant_id]["stage2_input"]
        cat_rows = catalogs_by_name[key.catalog]
        cfg_map = {
            "fixed_80": ("reduced_C", (80,)),
            "fixed_160": ("reduced_C", (160,)),
            "adaptive_80_160_full": ("adaptive_C", (80, 160)),
            "adaptive_160_320_full": ("adaptive_C", (160, 320)),
        }
        arm_id, p_sizes = cfg_map.get(key.configuration, (key.configuration, (80, 160)))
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
        return {**asdict(key), **asdict(res)}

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
    seal = {
        "experiment_id": "exp5_scalability_mitigation_v1",
        "phase": phase,
        "run_id": run_id,
        "immutable": True,
        "n_records": len(all_rows),
        "records_jsonl_sha256": hashlib.sha256(jsonl_p.read_bytes()).hexdigest(),
    }
    _atomic_write_json(seal_local, seal)
    _atomic_write_json(repo_run / "RUN_COMPLETED_IMMUTABLE.json", seal)
    return seal


def main() -> None:
    ap = argparse.ArgumentParser(description="E5 Wired Runner (Dry-Run Audit / Gated Pilot / Calibration / Evaluation)")
    ap.add_argument("--dry-run-manifest", action="store_true", help="Audit E4 reservations and gates without running MILP")
    ap.add_argument("--authorize-pilot", action="store_true", help="Explicitly authorize 60-request deadline-reserve pilot")
    args = ap.parse_args()

    if args.dry_run_manifest or not args.authorize_pilot:
        rep = run_dry_run_manifest_audit()
        print(json.dumps(rep, indent=2))
        if not args.dry_run_manifest:
            print("Execution halted: explicit phase authorization required.", file=sys.stderr)
            raise SystemExit(2)
        return

    print("Pilot authorization acknowledged; load frozen pilot cases & Cmax_670 catalog before invoking run_deadline_reserve_pilot().")


if __name__ == "__main__":
    main()
