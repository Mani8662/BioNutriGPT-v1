"""Locked Evaluation Runner for Experiment 4 (N_eval = 100 disjoint adults x 3 modes = 300/config).

Features:
  - Strict preflight gate verifying every SHA-256 binding in Frozen_Artifact_Manifest.json,
    cohort disjointness (100 eval vs 25 calib vs 685 historical union), and perturbation archives.
  - All 9 frozen evaluation configurations from Frozen_Parameters.json (zero parameter retuning).
  - Deterministic per-participant randomized configuration permutation (seed 202612021).
  - Order-preserving symmetric Arm A / Arm G_per5s nominal reference sharing with exact
    catalog_and_case_fingerprint verification before any reuse (and --no-reference-reuse option).
  - Immutable execution directories (eval_<UTC>), durable fsync atomic checkpoints, and --resume
    recovery without exposing individual participant identifiers in nonrestricted outputs.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import random
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import scipy

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[3]
EXP4_LOCAL = Path(
    r"C:\Users\MANI KUMAR\CURRENT\BioNutriGPT_LASI_Restricted_Data\Saved Model\exp4_mathematical_novelty_v1_LOCAL"
)

for sub in ("Stage 3",):
    p = str(REPO_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import stage3_milp_solver as s3  # noqa: E402
import e4_independent as ind  # noqa: E402
import e4_solvers  # noqa: E402
import e4_statistics  # noqa: E402
import verify_e4_evaluation as ver_mod  # noqa: E402

MODES = ver_mod.MODES
SUITE_KEYS = ver_mod.SUITE_KEYS
E4_SCHEDULE_SEED = ver_mod.E4_SCHEDULE_SEED


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def _load_food_catalog(repo_root: Path) -> tuple[list[s3.FoodItem], list[dict[str, Any]], list[str]]:
    cat_path = repo_root / "Stage 3/food_composition_cooked_sourced.json"
    raw_rows = sorted(json.loads(cat_path.read_text(encoding="utf-8")), key=lambda r: str(r["food_id"]))
    foods = sorted(s3.load_food_database(cat_path), key=lambda f: f.food_id)
    fids = [str(r["food_id"]) for r in raw_rows]
    return foods, raw_rows, fids


def build_participant_schedule(
    seqns_sorted: Sequence[int],
    frozen_specs: Sequence[Mapping[str, Any]],
    seed: int = E4_SCHEDULE_SEED,
) -> list[dict[str, Any]]:
    """Deterministic per-participant randomized arm permutation across all 9 frozen configs."""
    cfg_ids = [str(s["config_id"]) for s in frozen_specs]
    schedule: list[dict[str, Any]] = []
    for seqn in sorted(int(s) for s in seqns_sorted):
        permuted = list(cfg_ids)
        random.Random(f"{seed}:{seqn}").shuffle(permuted)
        schedule.append({"SEQN": seqn, "config_order": permuted})
    return schedule


def _serialize_ref_cache(ref_cache: Mapping[tuple[int, str], dict[str, Any]]) -> dict[str, Any]:
    return {f"{seqn}::{mode}": entry for (seqn, mode), entry in sorted(ref_cache.items())}


def _deserialize_ref_cache(raw: Mapping[str, Any]) -> dict[tuple[int, str], dict[str, Any]]:
    out: dict[tuple[int, str], dict[str, Any]] = {}
    for k, v in raw.items():
        seqn_s, mode = k.split("::", 1)
        out[(int(seqn_s), mode)] = dict(v)
    return out


def _clean_load_existing_jsonl(
    jsonl_path: Path,
    superseded_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Load complete records from JSONL, preserving duplicates/truncated tail in superseded_records_LOCAL.jsonl."""
    if not jsonl_path.exists():
        return []
    raw_lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    clean_rows: dict[tuple[str, int, str], dict[str, Any]] = {}
    superseded_entries: list[str] = []
    now_utc = datetime.now(timezone.utc).isoformat()
    had_corrupt_tail = False
    for idx, line in enumerate(raw_lines):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            if idx == len(raw_lines) - 1:
                had_corrupt_tail = True
                superseded_entries.append(
                    json.dumps(
                        {
                            "superseded_reason": "truncated_trailing_fragment",
                            "superseded_utc": now_utc,
                            "error": str(exc),
                            "raw_fragment": line,
                        },
                        default=str,
                    )
                    + "\n"
                )
                break
            raise
        key = (str(obj["config_id"]), int(obj["SEQN"]), str(obj["dietary_mode"]))
        if key in clean_rows:
            superseded_entries.append(
                json.dumps(
                    {
                        "superseded_reason": "duplicate_key_replaced",
                        "superseded_utc": now_utc,
                        "record": clean_rows[key],
                    },
                    default=str,
                )
                + "\n"
            )
        clean_rows[key] = obj
    ordered = list(clean_rows.values())
    if superseded_entries and superseded_path is not None:
        _fsync_append_lines(superseded_path, superseded_entries)
    if had_corrupt_tail or len(ordered) != len([l for l in raw_lines if l.strip()]):
        _atomic_write_text(jsonl_path, "".join(json.dumps(r, default=str) + "\n" for r in ordered))
    return ordered


def _count_jsonl_lines(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def build_solver_kwargs(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Build exact keyword arguments accepted by e4_solvers.solve_e4_case (preserves Arm B default target_weight=1.0)."""
    return {
        "time_limit_sec": float(spec.get("time_limit_sec", 5.0)),
        "lambda_base": float(spec.get("lambda_base", 100.0)),
        "eta": float(spec.get("eta", 0.25)),
        "arm_e_energy_rho": float(spec.get("arm_e_energy_rho", 0.045)),
        "arm_e_other_rho": float(spec.get("arm_e_other_rho", 0.050)),
        "delta": float(spec.get("delta", 0.05)),
        "reference_time_limit_sec": spec.get("reference_time_limit_sec"),
        "budget_mode": str(spec.get("budget_mode", "per_solve_equal")),
    }


def _summarize_attempt_journal(path: Path) -> dict[str, int]:
    """Summarize confirmed completed calls separately from interrupted/uncertain invocations."""
    if not path.exists():
        return {
            "confirmed_attempted_milp_calls": 0,
            "interrupted_or_uncertain_invocations": 0,
            "invocation_start_count": 0,
            "invocation_complete_count": 0,
        }
    started: set[str] = set()
    completed: set[str] = set()
    confirmed_calls = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        etype = ev.get("event")
        aid = str(ev.get("attempt_id", ""))
        if etype == "invocation_start" and aid:
            started.add(aid)
        elif etype == "invocation_complete" and aid:
            completed.add(aid)
            confirmed_calls += int(ev.get("confirmed_milp_call_count", 0))
        elif etype == "cache_reuse_hit":
            confirmed_calls += 0
    return {
        "confirmed_attempted_milp_calls": confirmed_calls,
        "interrupted_or_uncertain_invocations": len(started - completed),
        "invocation_start_count": len(started),
        "invocation_complete_count": len(completed),
    }


def execute_locked_evaluation(
    *,
    authorized: bool = False,
    run_id: str | None = None,
    resume_run_id: str | None = None,
    allow_reference_reuse: bool = True,
    exp_dir: Path | None = None,
    repo_root: Path | None = None,
    local_dir: Path | None = None,
    manifest_path: Path | None = None,
    live_historical_check: bool = True,
    expected_calib_count: int = 25,
    expected_eval_count: int = 100,
    expected_env: Mapping[str, str] | None = None,
    solver_fn: Callable[..., dict[str, Any]] | None = None,
    n_boot: int = e4_statistics.N_BOOT,
    n_perm: int = e4_statistics.N_PERM,
    after_unit_hook: Callable[[int, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Execute or resume locked E4 evaluation inside an immutable timestamped run directory."""
    if not authorized:
        raise PermissionError(
            "Locked evaluation execution requires explicit authorized=True / --authorize-locked-evaluation"
        )

    ed = exp_dir or EXP_DIR
    rr = repo_root or REPO_ROOT
    ld = local_dir or EXP4_LOCAL
    mp = manifest_path or (ed / "Frozen_Artifact_Manifest.json")
    solve = solver_fn or e4_solvers.solve_e4_case

    # Step 1: Strict preflight gate (including frozen software environment) BEFORE touching evaluation cases
    preflight = ver_mod.run_preflight_checks(
        exp_dir=ed,
        repo_root=rr,
        local_dir=ld,
        manifest_path=mp,
        live_historical_check=live_historical_check,
        expected_calib_count=expected_calib_count,
        expected_eval_count=expected_eval_count,
        expected_env=expected_env,
    )
    if not preflight["all_passed"]:
        raise RuntimeError(f"E4 Preflight check failed: {preflight['errors']}")

    frozen_specs = ver_mod.load_frozen_eval_specs(ed / "Frozen_Parameters.json")
    spec_by_id = {str(s["config_id"]): s for s in frozen_specs}

    eval_cases = sorted(
        json.loads((ld / "eval_cases_LOCAL.json").read_text(encoding="utf-8")),
        key=lambda c: int(c["SEQN"]),
    )
    case_map = {int(c["SEQN"]): c for c in eval_cases}
    foods, food_rows, fids_sorted = _load_food_catalog(rr)
    fid_to_col = {fid: i for i, fid in enumerate(fids_sorted)}

    # Step 2: Immutable directory initialization or resume validation
    if resume_run_id is not None and run_id is not None and resume_run_id != run_id:
        raise ValueError("Cannot pass conflicting run_id and resume_run_id")

    active_run_id = resume_run_id or run_id or ("eval_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    local_run_dir = ld / "evaluation_runs" / active_run_id
    repo_run_dir = ed / "runs" / active_run_id

    local_seal = local_run_dir / "RUN_COMPLETED_IMMUTABLE.json"
    repo_seal = repo_run_dir / "RUN_COMPLETED_IMMUTABLE.json"
    jsonl_path = local_run_dir / "evaluation_records_LOCAL.jsonl"
    superseded_path = local_run_dir / "superseded_records_LOCAL.jsonl"
    attempted_path = local_run_dir / "attempted_calls_LOCAL.jsonl"
    ckpt_path = local_run_dir / "checkpoint_state_LOCAL.json"
    ref_cache_path = local_run_dir / "ref_cache_5s_LOCAL.json"
    run_manifest_path = local_run_dir / "run_manifest_LOCAL.json"

    schedule = build_participant_schedule([int(c["SEQN"]) for c in eval_cases], frozen_specs, seed=E4_SCHEDULE_SEED)
    schedule_sha = hashlib.sha256(json.dumps(schedule, sort_keys=True).encode("utf-8")).hexdigest()
    manifest_sha = _sha256_file(mp)
    current_env = preflight["environment_audit"]["actual"]

    completed_units: set[tuple[int, str]] = set()
    ref_cache_5s: dict[tuple[int, str], dict[str, Any]] = {}
    prior_elapsed_wall_s = 0.0

    if resume_run_id is not None:
        if not local_run_dir.exists():
            raise FileNotFoundError(f"Cannot resume missing run directory: {local_run_dir}")
        if local_seal.exists() or repo_seal.exists():
            raise RuntimeError(f"Execution directory {active_run_id} is finalized and immutable; resume refused")
        rm = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        if rm.get("manifest_sha256") != manifest_sha:
            raise ValueError("Artifact manifest SHA-256 changed since interrupted run started")
        if bool(rm.get("allow_reference_reuse")) != bool(allow_reference_reuse):
            raise ValueError("Cannot change allow_reference_reuse on resume")
        if rm.get("schedule_sha256") != schedule_sha:
            raise ValueError("Execution schedule hash mismatch on resume")
        saved_env = rm.get("hardware_and_software", {})
        for ek in ("python", "scipy", "numpy"):
            if saved_env.get(ek) != current_env.get(ek):
                raise ValueError(f"Software environment mismatch on resume for {ek}: {current_env.get(ek)} != {saved_env.get(ek)}")

        existing_rows = _clean_load_existing_jsonl(jsonl_path, superseded_path=superseded_path)
        by_unit: dict[tuple[int, str], set[str]] = {}
        for r in existing_rows:
            by_unit.setdefault((int(r["SEQN"]), str(r["config_id"])), set()).add(str(r["dietary_mode"]))
        ckpt = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {}
        ckpt_units = {(int(u[0]), str(u[1])) for u in ckpt.get("completed_units", [])}
        for uk, modes_present in by_unit.items():
            if len(modes_present) == len(MODES) and (not ckpt_units or uk in ckpt_units):
                completed_units.add(uk)
        # Preserve any uncommitted partial-unit records into superseded_records_LOCAL.jsonl before cleaning JSONL
        uncommitted = [r for r in existing_rows if (int(r["SEQN"]), str(r["config_id"])) not in completed_units]
        if uncommitted:
            now_utc = datetime.now(timezone.utc).isoformat()
            _fsync_append_lines(
                superseded_path,
                [
                    json.dumps(
                        {"superseded_reason": "interrupted_partial_unit_on_resume", "superseded_utc": now_utc, "record": r},
                        default=str,
                    )
                    + "\n"
                    for r in uncommitted
                ],
            )
        clean_committed = [r for r in existing_rows if (int(r["SEQN"]), str(r["config_id"])) in completed_units]
        _atomic_write_text(jsonl_path, "".join(json.dumps(r, default=str) + "\n" for r in clean_committed))
        prior_elapsed_wall_s = float(ckpt.get("elapsed_wall_seconds", 0.0))
        if ref_cache_path.exists():
            ref_cache_5s = _deserialize_ref_cache(json.loads(ref_cache_path.read_text(encoding="utf-8")))
        repo_run_dir.mkdir(parents=True, exist_ok=True)
    else:
        if local_run_dir.exists() or repo_run_dir.exists():
            raise FileExistsError(
                f"Immutable run directory {active_run_id} already exists; use --resume or a fresh run ID"
            )
        local_run_dir.mkdir(parents=True, exist_ok=False)
        repo_run_dir.mkdir(parents=True, exist_ok=False)
        _atomic_write_json(
            run_manifest_path,
            {
                "experiment_id": "exp4_mathematical_novelty_v1",
                "run_id": active_run_id,
                "started_utc": datetime.now(timezone.utc).isoformat(),
                "allow_reference_reuse": bool(allow_reference_reuse),
                "manifest_sha256": manifest_sha,
                "schedule_seed": E4_SCHEDULE_SEED,
                "schedule_sha256": schedule_sha,
                "hardware_and_software": current_env,
                "n_participants": len(eval_cases),
                "n_configs": len(frozen_specs),
                "total_units": len(eval_cases) * len(frozen_specs),
            },
        )
        _atomic_write_text(jsonl_path, "")
        _atomic_write_text(superseded_path, "")
        _atomic_write_text(attempted_path, "")
        _atomic_write_json(ref_cache_path, {})
        _atomic_write_json(
            ckpt_path,
            {
                "run_id": active_run_id,
                "completed_units": [],
                "completed_count": 0,
                "total_units": len(eval_cases) * len(frozen_specs),
                "confirmed_attempted_milp_calls": 0,
                "interrupted_or_uncertain_invocations": 0,
                "superseded_records_count": 0,
                "elapsed_wall_seconds": 0.0,
            },
        )

    total_units = len(eval_cases) * len(frozen_specs)
    t_session0 = time.perf_counter()

    with np.load(ld / "eval_perturbations_LOCAL.npz", allow_pickle=False) as npz:
        units_executed_now = 0
        for item in schedule:
            seqn = int(item["SEQN"])
            case = case_map[seqn]
            st = case["stage2_input"]
            for slot_idx, cid in enumerate(item["config_order"]):
                unit_key = (seqn, cid)
                if unit_key in completed_units:
                    continue

                spec = spec_by_id[cid]
                unit_rows: list[dict[str, Any]] = []
                ref_cache_updated = False

                for mode_idx, mode in enumerate(MODES):
                    binding = e4_solvers.catalog_and_case_fingerprint(st, foods, mode)
                    kw = build_solver_kwargs(spec)

                    reference_produced_by: str | None = None
                    reference_produced_slot: int | None = None

                    def _invoke_with_journal(call_kw: dict[str, Any], *, ref_reused_flag: bool) -> dict[str, Any]:
                        attempt_id = uuid.uuid4().hex
                        _fsync_append_lines(
                            attempted_path,
                            [
                                json.dumps(
                                    {
                                        "event": "invocation_start",
                                        "attempt_id": attempt_id,
                                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                        "SEQN": seqn,
                                        "config_id": cid,
                                        "dietary_mode": mode,
                                        "slot_idx": slot_idx,
                                        "reference_reused": ref_reused_flag,
                                        "is_resume_session": resume_run_id is not None,
                                    }
                                )
                                + "\n"
                            ],
                        )
                        out = solve(st, foods, mode, spec["arm_id"], **call_kw)
                        confirmed_cnt = int(
                            out.get(
                                "milp_call_count",
                                2 if cid == "arm_g_matched_total_5s_split_1p5_3p5_delta0p20" else 1,
                            )
                        )
                        _fsync_append_lines(
                            attempted_path,
                            [
                                json.dumps(
                                    {
                                        "event": "invocation_complete",
                                        "attempt_id": attempt_id,
                                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                        "SEQN": seqn,
                                        "config_id": cid,
                                        "dietary_mode": mode,
                                        "slot_idx": slot_idx,
                                        "confirmed_milp_call_count": confirmed_cnt,
                                        "reference_reused": bool(out.get("reference_reused", ref_reused_flag)),
                                        "accepted": bool(out.get("accepted", False)),
                                        "failure_code": out.get("failure_code"),
                                        "is_resume_session": resume_run_id is not None,
                                    }
                                )
                                + "\n"
                            ],
                        )
                        return out

                    if cid == "arm_a_nominal_current":
                        raw_cached = ref_cache_5s.get((seqn, mode)) if allow_reference_reuse else None
                        cached = (
                            raw_cached
                            if raw_cached is not None and (seqn, str(raw_cached["produced_by_config"])) in completed_units
                            else None
                        )
                        if cached is not None:
                            if cached.get("input_fingerprint") != binding:
                                raise ValueError("Cached nominal reference fingerprint mismatch for Arm A reuse")
                            if float(cached.get("budget_sec", -1.0)) != 5.0:
                                raise ValueError("Cached nominal reference budget mismatch for Arm A reuse")
                            res = copy.deepcopy(cached["nominal_record"])
                            res["milp_call_count"] = 0
                            res["effective_arm_milp_calls"] = 1
                            res["reference_reused"] = True
                            reference_produced_by = str(cached["produced_by_config"])
                            reference_produced_slot = int(cached["slot_idx"])
                            _fsync_append_lines(
                                attempted_path,
                                [
                                    json.dumps(
                                        {
                                            "event": "cache_reuse_hit",
                                            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                            "SEQN": seqn,
                                            "config_id": cid,
                                            "dietary_mode": mode,
                                            "slot_idx": slot_idx,
                                            "confirmed_milp_call_count": 0,
                                            "is_resume_session": resume_run_id is not None,
                                        }
                                    )
                                    + "\n"
                                ],
                            )
                        else:
                            res = _invoke_with_journal(kw, ref_reused_flag=False)
                            res["input_fingerprint"] = binding
                            res["milp_call_count"] = 1
                            res["effective_arm_milp_calls"] = 1
                            res["reference_reused"] = False
                            if allow_reference_reuse:
                                ref_cache_5s[(seqn, mode)] = {
                                    "input_fingerprint": binding,
                                    "budget_sec": 5.0,
                                    "produced_by_config": cid,
                                    "slot_idx": slot_idx,
                                    "nominal_record": copy.deepcopy(res),
                                }
                                ref_cache_updated = True

                    elif cid == "arm_g_per_solve_5s_delta0p20":
                        raw_cached = ref_cache_5s.get((seqn, mode)) if allow_reference_reuse else None
                        cached = (
                            raw_cached
                            if raw_cached is not None and (seqn, str(raw_cached["produced_by_config"])) in completed_units
                            else None
                        )
                        if cached is not None:
                            if cached.get("input_fingerprint") != binding:
                                raise ValueError("Cached Arm A reference fingerprint mismatch for Arm G reuse")
                            if float(cached.get("budget_sec", -1.0)) != 5.0:
                                raise ValueError("Cached Arm A reference budget mismatch for Arm G reuse")
                            kw["reference_bundle"] = copy.deepcopy(cached["nominal_record"])
                            reference_produced_by = str(cached["produced_by_config"])
                            reference_produced_slot = int(cached["slot_idx"])
                        res = _invoke_with_journal(kw, ref_reused_flag=(cached is not None))
                        res["input_fingerprint"] = binding
                        res["effective_arm_milp_calls"] = 2
                        if cached is None and allow_reference_reuse and res.get("reference_record") is not None:
                            ref_bundle = copy.deepcopy(res["reference_record"])
                            ref_bundle["input_fingerprint"] = binding
                            ref_cache_5s[(seqn, mode)] = {
                                "input_fingerprint": binding,
                                "budget_sec": 5.0,
                                "produced_by_config": cid,
                                "slot_idx": slot_idx,
                                "nominal_record": ref_bundle,
                            }
                            ref_cache_updated = True
                    else:
                        res = _invoke_with_journal(kw, ref_reused_flag=False)
                        res["input_fingerprint"] = binding
                        if "milp_call_count" not in res:
                            res["milp_call_count"] = 2 if cid == "arm_g_matched_total_5s_split_1p5_3p5_delta0p20" else 1
                        res["effective_arm_milp_calls"] = int(res["milp_call_count"])

                    # Independent zero-solver verification per instance
                    ver = ind.verify_arm_record_independently(
                        res,
                        str(spec["short_arm"]),
                        food_rows,
                        st,
                        mode,
                        lam=float(spec.get("lambda_base", 100.0)),
                        eta=float(spec.get("eta", 0.25)),
                        arm_e_energy_rho=float(spec.get("arm_e_energy_rho", 0.045)),
                        arm_e_other_rho=float(spec.get("arm_e_other_rho", 0.050)),
                    )
                    ok = bool(ver.get("nominal_valid"))
                    rec = {
                        "split": "eval",
                        "run_id": active_run_id,
                        "config_id": cid,
                        "arm_id": spec["arm_id"],
                        "short_arm": spec["short_arm"],
                        "SEQN": seqn,
                        "dietary_mode": mode,
                        "execution_slot_idx": slot_idx,
                        "mode_order_idx": mode_idx,
                        "configured_time_limit_sec": float(spec.get("time_limit_sec", 5.0)),
                        "configured_ref_budget_s": spec.get("reference_time_limit_sec"),
                        "configured_robust_budget_s": float(spec.get("time_limit_sec", 5.0)),
                        **res,
                        "reference_produced_by_config": reference_produced_by,
                        "reference_produced_slot_idx": reference_produced_slot,
                        "independent_nominal_valid": ok,
                        "independent_objective_a": ver.get("objective_a"),
                        "independent_objective": ver.get("independent_objective"),
                        "canonical_rows_checked": ver.get("canonical_rows_checked"),
                        "rho_min_u1": ver.get("rho_min_u1") if ok else None,
                        "rho_min_u2": ver.get("rho_min_u2") if ok else None,
                        "l1_target_error": ver.get("l1_target_error") if ok else None,
                        "survival_rates": {},
                    }
                    unit_rows.append(rec)

                # Vectorized 200-draw evaluation across all 6 suites (failed nominal = 0.0)
                q_mat = np.zeros((len(unit_rows), len(fids_sorted)), dtype=np.int64)
                nom_mask = np.zeros(len(unit_rows), dtype=bool)
                for r_i, rec in enumerate(unit_rows):
                    if rec["independent_nominal_valid"]:
                        nom_mask[r_i] = True
                        for item_b in rec["basket"]:
                            q_mat[r_i, fid_to_col[str(item_b["food_id"])]] = int(item_b["quantity"])
                s2_unit = [st] * len(unit_rows)
                for sk in SUITE_KEYS:
                    _, surv = ind.evaluate_baskets_vectorized(q_mat, s2_unit, nom_mask, npz[sk])
                    for r_i, rec in enumerate(unit_rows):
                        rec["survival_rates"][sk] = round(float(surv[r_i]), 6) if rec["independent_nominal_valid"] else 0.0

                # Durable append + atomic cache + atomic checkpoint
                _fsync_append_lines(jsonl_path, [json.dumps(r, default=str) + "\n" for r in unit_rows])
                if ref_cache_updated:
                    _atomic_write_json(ref_cache_path, _serialize_ref_cache(ref_cache_5s))
                completed_units.add(unit_key)
                units_executed_now += 1
                elapsed_total = round(prior_elapsed_wall_s + (time.perf_counter() - t_session0), 3)
                attempt_summary = _summarize_attempt_journal(attempted_path)
                superseded_cnt = _count_jsonl_lines(superseded_path)
                _atomic_write_json(
                    ckpt_path,
                    {
                        "run_id": active_run_id,
                        "completed_units": [[int(s), str(c)] for s, c in sorted(completed_units)],
                        "completed_count": len(completed_units),
                        "total_units": total_units,
                        "confirmed_attempted_milp_calls": attempt_summary["confirmed_attempted_milp_calls"],
                        "interrupted_or_uncertain_invocations": attempt_summary["interrupted_or_uncertain_invocations"],
                        "superseded_records_count": superseded_cnt,
                        "elapsed_wall_seconds": elapsed_total,
                    },
                )
                if after_unit_hook is not None:
                    after_unit_hook(units_executed_now, {"config_id": cid, "slot_idx": slot_idx})

        # Step 3: Post-run full independent verification & statistical analysis
        all_records = _clean_load_existing_jsonl(jsonl_path, superseded_path=superseded_path)
        ver_report = ver_mod.verify_evaluation_records(
            all_records,
            frozen_specs,
            food_rows,
            fids_sorted,
            npz,
            case_map,
            allow_reference_reuse=allow_reference_reuse,
        )
        if not ver_report["all_checks_passed"]:
            raise RuntimeError(f"Post-run independent verification failed: {ver_report['structural_errors']}")

    attempt_summary = _summarize_attempt_journal(attempted_path)
    superseded_cnt = _count_jsonl_lines(superseded_path)
    completed_record_calls = int(ver_report["actual_unique_milp_calls"])
    ver_report["run_id"] = active_run_id
    ver_report["completed_record_milp_calls"] = completed_record_calls
    ver_report["confirmed_attempted_milp_calls"] = attempt_summary["confirmed_attempted_milp_calls"]
    ver_report["interrupted_or_uncertain_invocations"] = attempt_summary["interrupted_or_uncertain_invocations"]
    ver_report["superseded_records_count"] = superseded_cnt

    stats_report = e4_statistics.compute_e4_statistical_report(
        all_records,
        run_id=active_run_id,
        allow_reference_reuse=allow_reference_reuse,
        n_boot=n_boot,
        n_perm=n_perm,
    )
    stats_report["completed_record_milp_calls"] = completed_record_calls
    stats_report["confirmed_attempted_milp_calls"] = attempt_summary["confirmed_attempted_milp_calls"]
    stats_report["interrupted_or_uncertain_invocations"] = attempt_summary["interrupted_or_uncertain_invocations"]
    stats_report["superseded_records_count"] = superseded_cnt
    total_wall_s = round(prior_elapsed_wall_s + (time.perf_counter() - t_session0), 2)
    stats_report["measured_wall_seconds"] = total_wall_s
    stats_report["measured_wall_hours"] = round(total_wall_s / 3600.0, 4)
    stats_report["hardware_and_software"] = current_env
    stats_md = e4_statistics.render_statistics_markdown(stats_report)

    # Write nonrestricted aggregate outputs into runs/<run_id>
    ver_path = repo_run_dir / "Evaluation_Independent_Verification_Report.json"
    stat_json_path = repo_run_dir / "Evaluation_Statistics.json"
    stat_md_path = repo_run_dir / "Evaluation_Results.md"
    _atomic_write_json(ver_path, ver_report)
    _atomic_write_json(stat_json_path, stats_report)
    _atomic_write_text(stat_md_path, stats_md)

    seal = {
        "experiment_id": "exp4_mathematical_novelty_v1",
        "run_id": active_run_id,
        "finalized_utc": datetime.now(timezone.utc).isoformat(),
        "immutable": True,
        "allow_reference_reuse": bool(allow_reference_reuse),
        "n_participants": len(eval_cases),
        "n_records": len(all_records),
        "completed_record_milp_calls": completed_record_calls,
        "confirmed_attempted_milp_calls": attempt_summary["confirmed_attempted_milp_calls"],
        "interrupted_or_uncertain_invocations": attempt_summary["interrupted_or_uncertain_invocations"],
        "superseded_records_count": superseded_cnt,
        "measured_wall_seconds": total_wall_s,
        "configured_aggregate_solver_allowance_sec": 13500.0 if allow_reference_reuse else 15000.0,
        "output_sha256": {
            "Evaluation_Independent_Verification_Report.json": _sha256_file(ver_path),
            "Evaluation_Statistics.json": _sha256_file(stat_json_path),
            "Evaluation_Results.md": _sha256_file(stat_md_path),
        },
        "restricted_records_jsonl_sha256": _sha256_file(jsonl_path),
    }
    _atomic_write_json(repo_seal, seal)
    _atomic_write_json(local_seal, seal)
    return seal


def main() -> None:
    ap = argparse.ArgumentParser(description="Experiment 4 Locked Evaluation Runner (N_eval=100)")
    ap.add_argument("--preflight-only", action="store_true", help="Run SHA-256 + cohort disjointness + env preflight only and exit")
    ap.add_argument("--authorize-locked-evaluation", action="store_true", help="Explicitly authorize locked N_eval=100 MILP execution")
    ap.add_argument("--run-id", type=str, default=None, help="Explicit immutable run ID for a fresh run")
    ap.add_argument("--resume", type=str, default=None, help="Resume an interrupted unfinalized run ID")
    ap.add_argument("--no-reference-reuse", action="store_true", help="Disable symmetric Arm A/G_per5s reuse (3,300 MILP calls, 15,000 s ceiling)")
    args = ap.parse_args()

    if args.preflight_only:
        rep = ver_mod.run_preflight_checks()
        print(json.dumps(rep, indent=2))
        if not rep["all_passed"]:
            raise SystemExit(1)
        return

    if not args.authorize_locked_evaluation:
        print(
            json.dumps(
                {
                    "error": "Locked evaluation execution requires --authorize-locked-evaluation (or use --preflight-only).",
                    "evaluation_executed": False,
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        raise SystemExit(2)

    seal = execute_locked_evaluation(
        authorized=True,
        run_id=args.run_id,
        resume_run_id=args.resume,
        allow_reference_reuse=not args.no_reference_reuse,
    )
    print(json.dumps(seal, indent=2))


if __name__ == "__main__":
    main()
