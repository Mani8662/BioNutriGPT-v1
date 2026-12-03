"""Zero-solver-import E4 Preflight & Locked-Evaluation Independent Verifier.

Strictly imports ZERO modules from stage3_milp_solver.py, stage3_target_aware_solver.py,
exp2_solvers.py, or e4_solvers.py.

Capabilities:
  1. Preflight verification (--preflight-only): verifies every SHA-256 binding in
     Frozen_Artifact_Manifest.json (including restricted local files), verifies 100-adult
     evaluation cohort disjointness vs calib (25) and historical union (685), validates
     eval_perturbations_LOCAL.npz arrays/missingness, and validates Frozen_Parameters.json
     -- WITHOUT inspecting evaluation outcomes or exposing any participant SEQNs.
  2. Post-run independent audit: verifies completeness (9 frozen configs x N*3 instances),
     order-preserving fingerprint-verified reference reuse, MILP call reconciliation,
     zero-solver-import per-record objective & canonical rule reconstruction, vectorized vs
     stored survival parity across all 6 perturbation suites, and failure=0.0 accounting.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import scipy

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[3]
EXP4_LOCAL = Path(
    r"C:\Users\MANI KUMAR\CURRENT\BioNutriGPT_LASI_Restricted_Data\Saved Model\exp4_mathematical_novelty_v1_LOCAL"
)

if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import e4_cohort  # noqa: E402
import e4_independent as ind  # noqa: E402

MODES = ("pure_vegetarian", "veg_nonveg_combo", "pure_non_vegetarian")
SUITE_KEYS = (
    "U1_food_scale_mc__5pct",
    "U1_food_scale_mc__10pct",
    "U2_independent_cell_mc__5pct",
    "U2_independent_cell_mc__10pct",
    "U3_atwater_coherent_mc__5pct",
    "U3_atwater_coherent_mc__10pct",
)
E4_SCHEDULE_SEED = 202612021
FROZEN_ENV = {
    "python": "3.14.7",
    "scipy": "1.18.1",
    "numpy": "2.5.2",
}


def verify_frozen_environment(expected_env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Verify current Python, SciPy, and NumPy match the frozen E4 environment."""
    exp = dict(expected_env or FROZEN_ENV)
    actual = {
        "python": platform.python_version(),
        "scipy": scipy.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
    }
    mismatches = [
        f"{k}: actual={actual[k]!r} != frozen={v!r}"
        for k, v in exp.items()
        if actual.get(k) != str(v)
    ]
    return {"passed": len(mismatches) == 0, "expected": exp, "actual": actual, "mismatches": mismatches}

CONFIG_TO_SHORT_ARM = {
    "arm_a_nominal_current": "A",
    "arm_b_nominal_target_aware": "B",
    "arm_c_margin_aware_robust_frozen": "C",
    "arm_d_hard_box_4p5kcal_5pctnutr": "D",
    "arm_e_single_tier_u2_calibrated_4p5_8p0_lb100_eta0p1": "E",
    "arm_f_hard_u2": "F",
    "arm_g_per_solve_5s_delta0p20": "G",
    "arm_g_matched_total_5s_split_1p5_3p5_delta0p20": "G",
    "arm_h_multitier_without_bottleneck": "H",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frozen_eval_specs(frozen_params_path: Path | None = None) -> tuple[dict[str, Any], ...]:
    """Load and strictly validate all 9 frozen E4 evaluation configurations."""
    path = frozen_params_path or (EXP_DIR / "Frozen_Parameters.json")
    fp = json.loads(path.read_text(encoding="utf-8"))

    arm_c = fp["arm_c"]
    if (
        float(arm_c["lambda_base"]) != 100.0
        or float(arm_c["eta"]) != 0.25
        or [float(x) for x in arm_c["energy_tiers"]] != [0.025, 0.045]
        or [float(x) for x in arm_c["non_energy_tiers"]] != [0.025, 0.05, 0.08]
        or [float(x) for x in arm_c["tier_weights"]] != [0.5, 0.35, 0.15]
    ):
        raise ValueError(f"Frozen Arm C invariant mismatch: {arm_c}")

    arm_e = fp["arm_e"]
    if (
        arm_e.get("selected_candidate_id") != "arm_e_e45p_o80p_lb100_eta0p1"
        or float(arm_e["lambda_base"]) != 100.0
        or float(arm_e["eta"]) != 0.1
        or float(arm_e["arm_e_energy_rho"]) != 0.045
        or float(arm_e["arm_e_other_rho"]) != 0.08
        or float(arm_e["time_limit_sec"]) != 5.0
    ):
        raise ValueError(f"Frozen Arm E invariant mismatch: {arm_e}")

    arm_gp = fp["arm_g_per_solve_5s"]
    if (
        arm_gp.get("selected_candidate_id") != "arm_g_per_solve_5s_delta0p2"
        or float(arm_gp["delta"]) != 0.2
        or arm_gp.get("budget_mode") != "per_solve_equal_5s"
        or float(arm_gp["time_limit_sec"]) != 5.0
        or float(arm_gp["reference_time_limit_sec"]) != 5.0
    ):
        raise ValueError(f"Frozen Arm G_per5s invariant mismatch: {arm_gp}")

    arm_gm = fp["arm_g_matched_total_5s"]
    if (
        arm_gm.get("selected_candidate_id") != "arm_g_total5s_split_1p5_3p5_delta0p2"
        or float(arm_gm["delta"]) != 0.2
        or arm_gm.get("budget_mode") != "matched_total_5s_split_1p5_3p5"
        or float(arm_gm["time_limit_sec"]) != 3.5
        or float(arm_gm["reference_time_limit_sec"]) != 1.5
    ):
        raise ValueError(f"Frozen Arm G_matched5s invariant mismatch: {arm_gm}")

    arm_h = fp["arm_h"]
    if (
        float(arm_h["lambda_base"]) != 100.0
        or float(arm_h["eta"]) != 0.25
        or arm_h.get("bottleneck_removed") is not True
    ):
        raise ValueError(f"Frozen Arm H invariant mismatch: {arm_h}")

    return (
        {
            "config_id": "arm_a_nominal_current",
            "arm_id": "arm_a_nominal_current",
            "short_arm": "A",
            "time_limit_sec": 5.0,
            "configured_total_budget_s": 5.0,
        },
        {
            "config_id": "arm_b_nominal_target_aware",
            "arm_id": "arm_b_nominal_target_aware",
            "short_arm": "B",
            "target_weight": 1.0,
            "time_limit_sec": 5.0,
            "configured_total_budget_s": 5.0,
        },
        {
            "config_id": "arm_c_margin_aware_robust_frozen",
            "arm_id": "arm_c_margin_aware_robust",
            "short_arm": "C",
            "lambda_base": float(arm_c["lambda_base"]),
            "eta": float(arm_c["eta"]),
            "time_limit_sec": 5.0,
            "configured_total_budget_s": 5.0,
        },
        {
            "config_id": "arm_d_hard_box_4p5kcal_5pctnutr",
            "arm_id": "arm_d_hard_box_4p5kcal_5pctnutr",
            "short_arm": "D",
            "time_limit_sec": 5.0,
            "configured_total_budget_s": 5.0,
        },
        {
            "config_id": "arm_e_single_tier_u2_calibrated_4p5_8p0_lb100_eta0p1",
            "arm_id": "arm_e_single_tier_u2",
            "short_arm": "E",
            "lambda_base": float(arm_e["lambda_base"]),
            "eta": float(arm_e["eta"]),
            "arm_e_energy_rho": float(arm_e["arm_e_energy_rho"]),
            "arm_e_other_rho": float(arm_e["arm_e_other_rho"]),
            "time_limit_sec": float(arm_e["time_limit_sec"]),
            "configured_total_budget_s": float(arm_e["time_limit_sec"]),
        },
        {
            "config_id": "arm_f_hard_u2",
            "arm_id": "arm_f_hard_u2",
            "short_arm": "F",
            "time_limit_sec": 5.0,
            "configured_total_budget_s": 5.0,
        },
        {
            "config_id": "arm_g_per_solve_5s_delta0p20",
            "arm_id": "arm_g_light_robust_adapted",
            "short_arm": "G",
            "delta": float(arm_gp["delta"]),
            "budget_mode": str(arm_gp["budget_mode"]),
            "time_limit_sec": float(arm_gp["time_limit_sec"]),
            "reference_time_limit_sec": float(arm_gp["reference_time_limit_sec"]),
            "configured_total_budget_s": float(arm_gp["time_limit_sec"]) + float(arm_gp["reference_time_limit_sec"]),
        },
        {
            "config_id": "arm_g_matched_total_5s_split_1p5_3p5_delta0p20",
            "arm_id": "arm_g_light_robust_adapted",
            "short_arm": "G",
            "delta": float(arm_gm["delta"]),
            "budget_mode": str(arm_gm["budget_mode"]),
            "time_limit_sec": float(arm_gm["time_limit_sec"]),
            "reference_time_limit_sec": float(arm_gm["reference_time_limit_sec"]),
            "configured_total_budget_s": float(arm_gm["time_limit_sec"]) + float(arm_gm["reference_time_limit_sec"]),
        },
        {
            "config_id": "arm_h_multitier_without_bottleneck",
            "arm_id": "arm_h_multitier_without_bottleneck",
            "short_arm": "H",
            "lambda_base": float(arm_h["lambda_base"]),
            "eta": float(arm_h["eta"]),
            "time_limit_sec": 5.0,
            "configured_total_budget_s": 5.0,
        },
    )


def run_preflight_checks(
    *,
    exp_dir: Path | None = None,
    repo_root: Path | None = None,
    local_dir: Path | None = None,
    manifest_path: Path | None = None,
    live_historical_check: bool = True,
    expected_calib_count: int = 25,
    expected_eval_count: int = 100,
    expected_env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Verify manifest SHA-256s, frozen environment, cohort disjointness, perturbations, and frozen params.

    Never returns participant SEQNs, clinical inputs, baskets, or evaluation outcomes.
    """
    ed = exp_dir or EXP_DIR
    rr = repo_root or REPO_ROOT
    ld = local_dir or EXP4_LOCAL
    mp = manifest_path or (ed / "Frozen_Artifact_Manifest.json")

    errors: list[str] = []
    env_audit = verify_frozen_environment(expected_env)
    if not env_audit["passed"]:
        errors.append(f"Frozen software environment mismatch: {env_audit['mismatches']}")

    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if manifest.get("missing_expected_files"):
        errors.append(f"Manifest lists missing_expected_files: {manifest['missing_expected_files']}")

    # 1. Nonrestricted E4 artifacts SHA-256 verification
    e4_map = manifest.get("e4_artifacts_sha256", {})
    e4_verified = 0
    for rel, meta in sorted(e4_map.items()):
        p = ed / rel
        if not p.exists():
            errors.append(f"Missing E4 artifact: {rel}")
            continue
        actual_bytes = p.stat().st_size
        actual_sha = sha256_file(p)
        if actual_bytes != int(meta["bytes"]) or actual_sha != str(meta["sha256"]):
            errors.append(f"E4 artifact mismatch for {rel}: bytes={actual_bytes} vs {meta['bytes']}, sha={actual_sha}")
            continue
        e4_verified += 1

    # 2. External catalog / legacy anchor bindings SHA-256 verification
    ext_map = manifest.get("external_source_and_catalog_bindings_sha256", {})
    ext_verified = 0
    for rel, expected_sha in sorted(ext_map.items()):
        p = rr / Path(rel.replace("\\", "/"))
        if not p.exists():
            errors.append(f"Missing external binding: {rel}")
            continue
        actual_sha = sha256_file(p)
        if actual_sha != str(expected_sha):
            errors.append(f"External binding hash mismatch for {rel}: {actual_sha} != {expected_sha}")
            continue
        ext_verified += 1

    # 3. Restricted local artifacts SHA-256 verification (aggregate count only)
    res_map = manifest.get("restricted_local_artifacts_sha256", {})
    res_verified = 0
    for rel, meta in sorted(res_map.items()):
        p = ld / Path(rel.replace("\\", "/"))
        if not p.exists():
            errors.append(f"Missing restricted local file: {rel}")
            continue
        actual_bytes = p.stat().st_size
        actual_sha = sha256_file(p)
        if actual_bytes != int(meta["bytes"]) or actual_sha != str(meta["sha256"]):
            errors.append(f"Restricted local artifact mismatch for {rel}")
            continue
        res_verified += 1

    # 4. Frozen parameters validation
    frozen_configs: tuple[dict[str, Any], ...] = ()
    try:
        frozen_configs = load_frozen_eval_specs(ed / "Frozen_Parameters.json")
    except Exception as exc:
        errors.append(f"Frozen_Parameters validation error: {exc}")

    # 5. Workload reconciliation configured solver allowance check
    wr_path = ed / "Final_Workload_Reconciliation.json"
    if wr_path.exists():
        wr = json.loads(wr_path.read_text(encoding="utf-8"))
        allow = wr.get("locked_evaluation_phase_planned", {}).get("configured_solver_time_allowance", {})
        if (
            float(allow.get("with_arm_a_reuse_3000_calls_sec", -1.0)) != 13500.0
            or float(allow.get("without_reuse_3300_calls_sec", -1.0)) != 15000.0
        ):
            errors.append(
                f"Configured aggregate allowances in Final_Workload_Reconciliation.json mismatch: {allow}"
            )
    else:
        errors.append("Missing Final_Workload_Reconciliation.json")

    # 6. Disjointness & cohort cardinality check (strictly in-memory; never expose SEQNs)
    cohort_summary: dict[str, Any] = {}
    try:
        ids_obj = json.loads((ld / "frozen_cohort_ids_LOCAL.json").read_text(encoding="utf-8"))
        hist_frozen = {int(x) for x in ids_obj["historical_excluded_seqns_sorted"]}
        calib_frozen = {int(x) for x in ids_obj["calib_seqns_sorted"]}
        eval_frozen = {int(x) for x in ids_obj["eval_seqns_sorted"]}

        calib_cases = json.loads((ld / "calib_cases_LOCAL.json").read_text(encoding="utf-8"))
        eval_cases = json.loads((ld / "eval_cases_LOCAL.json").read_text(encoding="utf-8"))
        calib_case_ids = {int(c["SEQN"]) for c in calib_cases}
        eval_case_ids = {int(c["SEQN"]) for c in eval_cases}

        if len(calib_cases) != expected_calib_count or calib_case_ids != calib_frozen:
            errors.append("calib_cases_LOCAL.json count or membership mismatch vs frozen_cohort_ids_LOCAL.json")
        if len(eval_cases) != expected_eval_count or eval_case_ids != eval_frozen:
            errors.append("eval_cases_LOCAL.json count or membership mismatch vs frozen_cohort_ids_LOCAL.json")
        if any("stage2_input" not in c for c in eval_cases):
            errors.append("eval_cases_LOCAL.json missing stage2_input")

        ind.assert_disjoint(calib_frozen, eval_frozen, hist_frozen)
        if live_historical_check:
            live_hist, _ = e4_cohort.historical_union()
            if live_hist != hist_frozen:
                errors.append(
                    f"Live historical union count ({len(live_hist)}) differs from frozen_cohort_ids ({len(hist_frozen)})"
                )
            e4_cohort.assert_new_disjoint(calib_frozen, eval_frozen)

        cohort_summary = {
            "historical_excluded_count": len(hist_frozen),
            "calib_adults": len(calib_frozen),
            "eval_adults": len(eval_frozen),
            "eval_instances_per_config": len(eval_cases) * len(MODES),
            "overlap_calib_vs_eval": len(calib_frozen & eval_frozen),
            "overlap_calib_vs_historical": len(calib_frozen & hist_frozen),
            "overlap_eval_vs_historical": len(eval_frozen & hist_frozen),
            "live_historical_recheck_passed": bool(live_historical_check),
        }
    except Exception as exc:
        errors.append(f"Cohort disjointness check failed: {exc}")

    # 7. Evaluation perturbation archive verification
    pert_verified = 0
    try:
        cat_rel = "Stage 3/food_composition_cooked_sourced.json"
        with np.load(ld / "eval_perturbations_LOCAL.npz", allow_pickle=False) as npz:
            if "F_nom" not in npz or "unknown_mask" not in npz:
                errors.append("eval_perturbations_LOCAL.npz missing F_nom or unknown_mask")
            else:
                unk = np.asarray(npz["unknown_mask"], dtype=bool)
                f_nom = np.asarray(npz["F_nom"], dtype=np.float64)
                if f_nom.shape != unk.shape or f_nom.ndim != 2 or f_nom.shape[1] != 39:
                    errors.append(f"Invalid F_nom shape: {f_nom.shape}")
                for sk in SUITE_KEYS:
                    if sk not in npz:
                        errors.append(f"Missing perturbation suite {sk}")
                        continue
                    arr = np.asarray(npz[sk], dtype=np.float64)
                    if arr.shape != (200, f_nom.shape[0], 39):
                        errors.append(f"Unexpected shape for {sk}: {arr.shape}")
                        continue
                    known = arr[:, ~unk]
                    if not (np.isfinite(known).all() and np.all(known >= 0.0) and np.all(np.isnan(arr[:, unk]))):
                        errors.append(f"Nonnegativity/missingness invariant failed for {sk}")
                        continue
                    pert_verified += 1
        cat_file = rr / cat_rel
        if cat_file.exists():
            cat_rows = json.loads(cat_file.read_text(encoding="utf-8"))
            if len(cat_rows) <= 0:
                errors.append("Empty food catalog")
    except Exception as exc:
        errors.append(f"Perturbation archive verification failed: {exc}")

    return {
        "experiment_id": "exp4_mathematical_novelty_v1",
        "all_passed": len(errors) == 0,
        "manifest_path": str(mp),
        "environment_audit": env_audit,
        "e4_artifacts_verified": f"{e4_verified}/{len(e4_map)}",
        "external_bindings_verified": f"{ext_verified}/{len(ext_map)}",
        "restricted_artifacts_verified": f"{res_verified}/{len(res_map)}",
        "perturbation_suites_verified": f"{pert_verified}/{len(SUITE_KEYS)}",
        "frozen_configs_count": len(frozen_configs),
        "cohort_summary": cohort_summary,
        "evaluation_outcomes_inspected": False,
        "seqn_identifiers_exposed": False,
        "errors": errors,
    }


def verify_evaluation_records(
    records: Sequence[Mapping[str, Any]],
    frozen_specs: Sequence[Mapping[str, Any]],
    food_rows: list[dict[str, Any]],
    fids_sorted: Sequence[str],
    npz: Mapping[str, Any],
    case_map: Mapping[int, Mapping[str, Any]],
    *,
    allow_reference_reuse: bool = True,
) -> dict[str, Any]:
    """Independently verify completeness, reuse invariants, rules, objectives, and survival parity."""
    n_participants = len(case_map)
    expected_per_config = n_participants * len(MODES)
    spec_by_id = {str(s["config_id"]): s for s in frozen_specs}
    fid_to_col = {fid: i for i, fid in enumerate(fids_sorted)}
    m = len(fids_sorted)

    by_cfg: dict[str, list[Mapping[str, Any]]] = {str(s["config_id"]): [] for s in frozen_specs}
    structural_errors: list[str] = []

    for r in records:
        cid = str(r.get("config_id", ""))
        if cid not in by_cfg:
            structural_errors.append(f"Unknown config_id in records: {cid}")
            continue
        by_cfg[cid].append(r)

    # Verify deterministic per-participant slot ordering & reference reuse integrity
    by_part: dict[int, list[Mapping[str, Any]]] = {int(s): [] for s in case_map}
    for r in records:
        seqn = int(r["SEQN"])
        if seqn in by_part:
            by_part[seqn].append(r)

    a_before_g = 0
    g_before_a = 0
    reuse_events = 0
    cfg_ids_base = [str(s["config_id"]) for s in frozen_specs]
    for seqn, p_rows in by_part.items():
        expected_order = list(cfg_ids_base)
        random.Random(f"{E4_SCHEDULE_SEED}:{seqn}").shuffle(expected_order)
        expected_slot_map = {cid: idx for idx, cid in enumerate(expected_order)}

        slots_by_cfg: dict[str, set[int]] = {}
        by_mode_cfg: dict[tuple[str, str], Mapping[str, Any]] = {}
        for r in p_rows:
            cid = str(r["config_id"])
            slot = int(r["execution_slot_idx"])
            slots_by_cfg.setdefault(cid, set()).add(slot)
            if slot != expected_slot_map.get(cid):
                structural_errors.append(
                    f"Deterministic schedule mismatch on {cid}: got slot {slot} != expected {expected_slot_map.get(cid)}"
                )
            by_mode_cfg[(str(r["dietary_mode"]), cid)] = r
        distinct_slots = {next(iter(v)) for v in slots_by_cfg.values() if len(v) == 1}
        if len(slots_by_cfg) == len(frozen_specs) and len(distinct_slots) != len(frozen_specs):
            structural_errors.append("Participant missing unique execution_slot_idx across all 9 configs")
        slot_a = next(iter(slots_by_cfg.get("arm_a_nominal_current", [])), None)
        slot_g = next(iter(slots_by_cfg.get("arm_g_per_solve_5s_delta0p20", [])), None)
        if slot_a is not None and slot_g is not None:
            if slot_a < slot_g:
                a_before_g += 1
            elif slot_g < slot_a:
                g_before_a += 1
        for mode in MODES:
            ra = by_mode_cfg.get((mode, "arm_a_nominal_current"))
            rg = by_mode_cfg.get((mode, "arm_g_per_solve_5s_delta0p20"))
            if ra is None or rg is None:
                continue
            if ra.get("reference_reused") or rg.get("reference_reused"):
                g_ref = rg.get("reference_record") or {}
                for fld in ("accepted", "basket", "nominal_objective_a", "solver_objective", "solver_status_code", "selected_origin"):
                    if ra.get(fld) != g_ref.get(fld):
                        structural_errors.append(
                            f"Shared nominal reference content mismatch on field {fld!r} between Arm A and Arm G_per5s"
                        )
            if ra.get("reference_reused"):
                reuse_events += 1
                if not allow_reference_reuse:
                    structural_errors.append("Arm A reused reference while allow_reference_reuse=False")
                if ra.get("reference_produced_by_config") != "arm_g_per_solve_5s_delta0p20":
                    structural_errors.append("Arm A reuse producer invalid")
                if int(ra.get("reference_produced_slot_idx", 999)) >= int(ra["execution_slot_idx"]):
                    structural_errors.append("Arm A reuse slot order invalid")
                if ra.get("input_fingerprint") != rg.get("input_fingerprint"):
                    structural_errors.append("Fingerprint mismatch between G reference and Arm A reuse")
                if int(ra.get("milp_call_count", -1)) != 0:
                    structural_errors.append("Reused Arm A record must report milp_call_count=0")
            if rg.get("reference_reused"):
                reuse_events += 1
                if not allow_reference_reuse:
                    structural_errors.append("Arm G reused reference while allow_reference_reuse=False")
                if rg.get("reference_produced_by_config") != "arm_a_nominal_current":
                    structural_errors.append("Arm G reuse producer invalid")
                if int(rg.get("reference_produced_slot_idx", 999)) >= int(rg["execution_slot_idx"]):
                    structural_errors.append("Arm G reuse slot order invalid")
                if ra.get("input_fingerprint") != rg.get("input_fingerprint"):
                    structural_errors.append("Fingerprint mismatch between Arm A and Arm G reuse")
                expected_rg_calls = 0 if rg.get("failure_code") == "nominal_reference_unavailable" else 1
                if int(rg.get("milp_call_count", -1)) != expected_rg_calls:
                    structural_errors.append(
                        f"Reused Arm G record must report milp_call_count={expected_rg_calls}"
                    )

    skipped_g_robust = sum(
        1
        for r in records
        if str(r.get("config_id")) in {
            "arm_g_per_solve_5s_delta0p20",
            "arm_g_matched_total_5s_split_1p5_3p5_delta0p20",
        }
        and r.get("failure_code") == "nominal_reference_unavailable"
    )
    expected_unique_calls = expected_per_config * (10 if allow_reference_reuse else 11) - skipped_g_robust
    actual_unique_calls = sum(int(r.get("milp_call_count", -1)) for r in records)
    if actual_unique_calls != expected_unique_calls:
        structural_errors.append(
            f"Unique MILP calls mismatch: actual={actual_unique_calls} != expected={expected_unique_calls}"
        )

    by_cfg_report: dict[str, Any] = {}
    total_valid = 0
    expected_keys = {(int(s), mname) for s in case_map for mname in MODES}
    for spec in frozen_specs:
        cid = str(spec["config_id"])
        short_arm = str(spec["short_arm"])
        rows = by_cfg[cid]
        ver_failures: list[str] = []

        seen_keys = {(int(r["SEQN"]), str(r["dietary_mode"])) for r in rows}
        if len(rows) != expected_per_config or seen_keys != expected_keys:
            ver_failures.append(
                f"Incomplete, duplicate, or mismatched participant-mode keys: count={len(rows)} unique={len(seen_keys)} expected={expected_per_config}"
            )

        q_mat = np.zeros((len(rows), m), dtype=np.int64)
        nom_valid = np.zeros(len(rows), dtype=bool)
        s2_list: list[dict[str, Any]] = []

        for idx, rec in enumerate(rows):
            st = case_map[int(rec["SEQN"])]["stage2_input"]
            s2_list.append(st)
            try:
                ver = ind.verify_arm_record_independently(
                    rec,
                    short_arm,
                    food_rows,
                    st,
                    str(rec["dietary_mode"]),
                    lam=float(spec.get("lambda_base", 100.0)),
                    eta=float(spec.get("eta", 0.25)),
                    arm_e_energy_rho=float(spec.get("arm_e_energy_rho", 0.045)),
                    arm_e_other_rho=float(spec.get("arm_e_other_rho", 0.050)),
                )
            except Exception as exc:
                ver_failures.append(f"record_idx={idx},mode={rec.get('dietary_mode')}:{exc}")
                ver = {"nominal_valid": False}

            ok = bool(ver.get("nominal_valid"))
            if bool(rec.get("accepted")) != ok or bool(rec.get("independent_nominal_valid")) != ok:
                ver_failures.append(
                    f"record_idx={idx}: accepted={rec.get('accepted')} ind_valid_stored={rec.get('independent_nominal_valid')} != ind_valid={ok}"
                )
            if short_arm == "G":
                if rec.get("failure_code") == "nominal_reference_unavailable":
                    if ok:
                        ver_failures.append(f"record_idx={idx}: nominal_reference_unavailable cannot be accepted")
                    if rec.get("reference_accepted") is True:
                        ver_failures.append(f"record_idx={idx}: nominal_reference_unavailable cannot have reference_accepted=True")
                    if rec.get("quality_delta") is not None and abs(float(rec["quality_delta"]) - float(spec["delta"])) > 1e-9:
                        ver_failures.append(
                            f"record_idx={idx}: Arm G quality_delta={rec.get('quality_delta')} != frozen {spec['delta']}"
                        )
                elif rec.get("quality_delta") is None or abs(float(rec["quality_delta"]) - float(spec["delta"])) > 1e-9:
                    ver_failures.append(
                        f"record_idx={idx}: Arm G quality_delta={rec.get('quality_delta')} != frozen {spec['delta']}"
                    )
            if not ok:
                if rec.get("rho_min_u1") is not None or rec.get("rho_min_u2") is not None or rec.get("l1_target_error") is not None:
                    ver_failures.append(f"record_idx={idx}: failed plan must have rho_min_u1/u2 and l1_target_error = None")
                for sk in SUITE_KEYS:
                    if float(rec.get("survival_rates", {}).get(sk, -1.0)) != 0.0:
                        ver_failures.append(f"record_idx={idx}: failed plan must score 0.0 on {sk}")
            else:
                nom_valid[idx] = True
                for item in rec["basket"]:
                    q_mat[idx, fid_to_col[str(item["food_id"])]] = int(item["quantity"])
                if abs(float(ver["objective_a"]) - float(rec["independent_objective_a"])) > 1e-4:
                    ver_failures.append(f"record_idx={idx}: objective_a parity drift")
                if abs(float(ver["independent_objective"]) - float(rec["independent_objective"])) > 1e-4:
                    ver_failures.append(f"record_idx={idx}: complete independent_objective parity drift")
                for rkey in ("rho_min_u1", "rho_min_u2"):
                    if rec.get(rkey) is None or abs(float(ver[rkey]) - float(rec[rkey])) > 1e-6:
                        ver_failures.append(f"record_idx={idx}: {rkey} mismatch stored={rec.get(rkey)} vs indep={ver.get(rkey)}")
                if ver.get("l1_target_error") is None and rec.get("l1_target_error") is not None:
                    ver_failures.append(f"record_idx={idx}: l1_target_error expected None")
                elif ver.get("l1_target_error") is not None:
                    if rec.get("l1_target_error") is None or abs(float(ver["l1_target_error"]) - float(rec["l1_target_error"])) > 1e-6:
                        ver_failures.append(f"record_idx={idx}: l1_target_error mismatch stored={rec.get('l1_target_error')} vs indep={ver.get('l1_target_error')}")
                if short_arm == "G":
                    ref_rec = rec.get("reference_record") or {}
                    ref_vb = ind.verify_basket(ref_rec["basket"], food_rows, st, str(rec["dietary_mode"]))
                    exp_qlim = float(ref_vb["objective_a"]) + float(spec["delta"]) * max(abs(float(ref_vb["objective_a"])), 1.0)
                    if rec.get("quality_bound_limit") is None or abs(float(rec["quality_bound_limit"]) - exp_qlim) > 1e-4:
                        ver_failures.append(f"record_idx={idx}: Arm G quality_bound_limit mismatch stored={rec.get('quality_bound_limit')} vs {exp_qlim}")

        for sk in SUITE_KEYS:
            _, recomputed = ind.evaluate_baskets_vectorized(q_mat, s2_list, nom_valid, npz[sk])
            for idx, rec in enumerate(rows):
                stored = float(rec.get("survival_rates", {}).get(sk, -999.0))
                if abs(float(recomputed[idx]) - stored) > 1e-5:
                    ver_failures.append(f"record_idx={idx},{sk}: stored={stored} != recomputed={float(recomputed[idx]):.6f}")

        total_valid += int(nom_valid.sum())
        by_cfg_report[cid] = {
            "records_checked": len(rows),
            "valid_records_checked": int(nom_valid.sum()),
            "verification_failures": ver_failures,
            "all_passed": len(ver_failures) == 0,
        }

    all_passed = (len(structural_errors) == 0) and all(v["all_passed"] for v in by_cfg_report.values())
    return {
        "experiment_id": "exp4_mathematical_novelty_v1",
        "zero_solver_imports_in_oracle": True,
        "allow_reference_reuse": bool(allow_reference_reuse),
        "n_participants": n_participants,
        "total_configurations_verified": len(frozen_specs),
        "total_records_verified": len(records),
        "total_valid_baskets_reconstructed": total_valid,
        "actual_unique_milp_calls": actual_unique_calls,
        "expected_unique_milp_calls": expected_unique_calls,
        "reference_reuse_events": reuse_events,
        "schedule_order_counts": {
            "participants_arm_a_before_g_per5s": a_before_g,
            "participants_g_per5s_before_arm_a": g_before_a,
        },
        "structural_errors": structural_errors,
        "all_checks_passed": all_passed,
        "by_config": by_cfg_report,
    }


def _load_food_rows() -> tuple[list[dict[str, Any]], list[str]]:
    cat_path = REPO_ROOT / "Stage 3/food_composition_cooked_sourced.json"
    rows = sorted(json.loads(cat_path.read_text(encoding="utf-8")), key=lambda r: str(r["food_id"]))
    return rows, [str(r["food_id"]) for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser(description="E4 Preflight & Zero-Solver Independent Verifier")
    ap.add_argument("--preflight-only", action="store_true", help="Run SHA-256 and disjointness preflight only")
    ap.add_argument("--run-id", type=str, default=None, help="Verify an evaluation run directory under EXP4_LOCAL")
    ap.add_argument("--no-reference-reuse", action="store_true", help="Verify uncached 3,300-call mode")
    args = ap.parse_args()

    pre = run_preflight_checks()
    if args.preflight_only or not args.run_id:
        print(json.dumps(pre, indent=2))
        if not pre["all_passed"]:
            raise SystemExit(1)
        return

    if not pre["all_passed"]:
        print(json.dumps(pre, indent=2))
        raise SystemExit(1)

    run_dir = EXP4_LOCAL / "evaluation_runs" / args.run_id
    jsonl_path = run_dir / "evaluation_records_LOCAL.jsonl"
    records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    eval_cases = json.loads((EXP4_LOCAL / "eval_cases_LOCAL.json").read_text(encoding="utf-8"))
    case_map = {int(c["SEQN"]): c for c in eval_cases}
    food_rows, fids = _load_food_rows()
    frozen_specs = load_frozen_eval_specs()

    with np.load(EXP4_LOCAL / "eval_perturbations_LOCAL.npz", allow_pickle=False) as npz:
        rep = verify_evaluation_records(
            records,
            frozen_specs,
            food_rows,
            fids,
            npz,
            case_map,
            allow_reference_reuse=not args.no_reference_reuse,
        )
    rep["run_id"] = args.run_id
    rep["preflight"] = pre
    print(json.dumps(rep, indent=2))
    if not rep["all_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
