"""Lightweight synthetic & mocked execution-runner tests for locked E4 evaluation infrastructure."""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_DIR.parents[3]

if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import e4_cohort  # noqa: E402
import e4_independent as ind  # noqa: E402
import e4_solvers  # noqa: E402
import e4_statistics  # noqa: E402
import run_e4_evaluation as runner  # noqa: E402
import verify_e4_evaluation as ver_mod  # noqa: E402


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


_SYNTH_CACHE: tuple[list[dict[str, Any]], dict[str, Any], dict[str, list[dict[str, Any]]]] | None = None


def _find_synthetic_feasible_setup(repo_root: Path) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Construct a completely synthetic nonrestricted Stage 2 dossier + 3 valid mode baskets from repo food catalog."""
    global _SYNTH_CACHE
    if _SYNTH_CACHE is not None:
        return copy.deepcopy(_SYNTH_CACHE)

    cat_path = repo_root / "Stage 3/food_composition_cooked_sourced.json"
    food_rows = sorted(json.loads(cat_path.read_text(encoding="utf-8")), key=lambda r: str(r["food_id"]))

    if str(repo_root / "Stage 3") not in sys.path:
        sys.path.insert(0, str(repo_root / "Stage 3"))
    import stage3_milp_solver as s3

    foods_obj = s3.load_food_database()
    report_only_codes = {"DR1TALCO", "DR1TCAFF", "DR1TLYCO", "DR1TLZ", "DR1TFA", "DR1TFF", "DR1TACAR", "DR1TBCAR", "DR1TRET"}
    target_kcal = 1800.0
    envelope = []
    for code in ind.ALL_NUTRIENT_CODES:
        scale = float(ind.TARGET_SCALES[code])
        role = "report_only" if code in report_only_codes else ("target_only" if code == "DR1TKCAL" else "hard_and_target")
        base_v = 6000.0 if code == "DR1TSODI" else (1000.0 if code == "DR1TPOTA" else scale)
        envelope.append(
            {
                "nutrient": code,
                "min_bound": 0.0,
                "max_bound": scale * 25.0,
                "target": scale,
                "baseline": base_v,
                "rule_provenance": {"planning_role": role},
            }
        )
    stage2_input = {
        "energy_prescription": {"BMR": 1400.0, "TDEE": 1800.0, "target_calories": target_kcal},
        "nutrient_constraint_envelope": envelope,
        "patient_metadata": {"activity_level": "sedentary"},
    }
    baskets: dict[str, list[dict[str, Any]]] = {}
    for mname in ver_mod.MODES:
        res = e4_solvers.solve_e4_arm(stage2_input, foods_obj, mname, "arm_f_hard_u2", time_limit_sec=1.5)
        assert res["accepted"], f"Synthetic hard-U2 feasible solve failed for {mname}: {res}"
        ind.verify_basket(res["basket"], food_rows, stage2_input, mname)
        baskets[mname] = res["basket"]

    _SYNTH_CACHE = (food_rows, stage2_input, baskets)
    return copy.deepcopy(_SYNTH_CACHE)


def _build_synthetic_sandbox(tmp_path: Path, n_eval: int = 2) -> dict[str, Any]:
    """Create a complete temporary E4 repo/local sandbox with valid manifest SHA-256 bindings."""
    exp_dir = tmp_path / "exp"
    local_dir = tmp_path / "local"
    exp_dir.mkdir(parents=True)
    local_dir.mkdir(parents=True)

    # Copy real nonrestricted Frozen_Parameters.json & Final_Workload_Reconciliation.json
    shutil.copy2(EXP_DIR / "Frozen_Parameters.json", exp_dir / "Frozen_Parameters.json")
    shutil.copy2(EXP_DIR / "Final_Workload_Reconciliation.json", exp_dir / "Final_Workload_Reconciliation.json")

    food_rows, st, baskets = _find_synthetic_feasible_setup(REPO_ROOT)

    calib_seqns = [80001]
    eval_seqns = [90001 + i for i in range(n_eval)]
    hist_seqns = [70001, 70002]
    ids_payload = {
        "historical_excluded_seqns_sorted": hist_seqns,
        "calib_seqns_sorted": calib_seqns,
        "eval_seqns_sorted": eval_seqns,
    }
    calib_cases = [{"SEQN": s, "stage2_input": st} for s in calib_seqns]
    eval_cases = [{"SEQN": s, "stage2_input": copy.deepcopy(st)} for s in eval_seqns]

    (local_dir / "frozen_cohort_ids_LOCAL.json").write_text(json.dumps(ids_payload), encoding="utf-8")
    (local_dir / "calib_cases_LOCAL.json").write_text(json.dumps(calib_cases), encoding="utf-8")
    (local_dir / "eval_cases_LOCAL.json").write_text(json.dumps(eval_cases), encoding="utf-8")
    (local_dir / "calib_perturbations_LOCAL.npz").write_bytes(b"calib_dummy")
    (local_dir / "eval_perturbations_LOCAL.npz").write_bytes(b"")  # replaced right below

    arrs, _ = e4_cohort.generate_perturbation_suite(202612023, n_draws=200)
    np.savez_compressed(local_dir / "eval_perturbations_LOCAL.npz", **arrs)

    cal_runs_dir = local_dir / "calibration_runs" / "calib_synth"
    cal_runs_dir.mkdir(parents=True)
    (cal_runs_dir / "calibration_records_LOCAL.jsonl").write_text("{}\n", encoding="utf-8")

    e4_map = {}
    for fname in ("Frozen_Parameters.json", "Final_Workload_Reconciliation.json"):
        fp = exp_dir / fname
        e4_map[fname] = {"bytes": fp.stat().st_size, "sha256": _sha256_file(fp)}

    res_map = {}
    for rel in (
        "frozen_cohort_ids_LOCAL.json",
        "calib_cases_LOCAL.json",
        "eval_cases_LOCAL.json",
        "calib_perturbations_LOCAL.npz",
        "eval_perturbations_LOCAL.npz",
        "calibration_runs\\calib_synth\\calibration_records_LOCAL.jsonl",
    ):
        rp = local_dir / Path(rel.replace("\\", "/"))
        res_map[rel] = {"bytes": rp.stat().st_size, "sha256": _sha256_file(rp)}

    cat_rel = "Stage 3\\food_composition_cooked_sourced.json"
    ext_map = {cat_rel: _sha256_file(REPO_ROOT / "Stage 3/food_composition_cooked_sourced.json")}

    manifest = {
        "experiment_id": "exp4_mathematical_novelty_v1",
        "missing_expected_files": [],
        "e4_artifacts_sha256": e4_map,
        "external_source_and_catalog_bindings_sha256": ext_map,
        "restricted_local_artifacts_sha256": res_map,
    }
    manifest_path = exp_dir / "Frozen_Artifact_Manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "exp_dir": exp_dir,
        "local_dir": local_dir,
        "manifest_path": manifest_path,
        "food_rows": food_rows,
        "stage2_input": st,
        "baskets": baskets,
        "eval_seqns": eval_seqns,
    }


def _make_mock_solver(
    food_rows: list[dict[str, Any]],
    baskets: dict[str, list[dict[str, Any]]],
    *,
    fail_arm_mode: set[tuple[str, str]] | None = None,
):
    """Fast deterministic solver mock producing independently valid records + exact objectives."""
    fail_set = fail_arm_mode or set()
    by_id = {r["food_id"]: r for r in food_rows}
    calls: list[dict[str, Any]] = []

    def mock_solve(
        stage2_input: dict[str, Any],
        food_db: Any,
        dietary_mode: str,
        arm_id: str,
        **kw: Any,
    ) -> dict[str, Any]:
        calls.append({"arm_id": arm_id, "mode": dietary_mode, "has_ref_bundle": kw.get("reference_bundle") is not None})
        basket = copy.deepcopy(baskets[dietary_mode])
        selected = [by_id[x["food_id"]] for x in basket]
        q = [int(x["quantity"]) for x in basket]
        rules = ind.canonical_rules(stage2_input, selected)
        obj_a = e4_solvers.compute_nominal_objective_a(basket, by_id, stage2_input)

        short_map = {
            "arm_a_nominal_current": "A",
            "arm_b_nominal_target_aware": "B",
            "arm_c_margin_aware_robust": "C",
            "arm_d_hard_box_4p5kcal_5pctnutr": "D",
            "arm_e_single_tier_u2": "E",
            "arm_f_hard_u2": "F",
            "arm_g_light_robust_adapted": "G",
            "arm_h_multitier_without_bottleneck": "H",
        }
        short = short_map[arm_id]
        env = {x["nutrient"]: x for x in stage2_input["nutrient_constraint_envelope"]}
        req_codes = {k for k, x in env.items() if (x.get("rule_provenance") or {}).get("planning_role") not in {"report_only", "exposure_reporting"}}
        elig = [f for f in food_rows if not (dietary_mode == "pure_vegetarian" and f.get("dietary_type") == "non_vegetarian") and not req_codes.intersection(f.get("unknown_nutrients") or [])]

        if (arm_id, dietary_mode) in fail_set:
            return {
                "accepted": False,
                "basket": [],
                "solver_status_code": 1,
                "status_message": "mock_timeout",
                "mip_gap": None,
                "mip_dual_bound": None,
                "optimality_status": "time_limit_nonoptimal_incumbent",
                "incumbent_available": False,
                "selected_origin": None,
                "failure_code": "time_limit_or_no_valid_incumbent",
                "solver_outcome_label": "timeout_unresolved_no_plan",
                "solve_wall_ms": 5000.0,
                "solve_cpu_ms": 4950.0,
                "robust_solve_wall_ms": 5000.0,
                "robust_solve_cpu_ms": 4950.0,
                "total_solver_wall_ms_including_ref": 5000.0,
                "variable_count": 166,
                "constraint_count": 136,
                "solver_objective": None,
                "nominal_objective_a": None,
                "nominal_reference": None,
                "quality_delta": None,
                "quality_bound_limit": None,
                "milp_call_count": 1,
                "reference_reused": False,
                "budget_mode": str(kw.get("budget_mode", "per_solve_equal")),
            }

        ind_obj = ind.reconstruct_objective(
            short,
            obj_a,
            rules,
            q,
            lam=float(kw.get("lambda_base", 100.0)),
            eta=float(kw.get("eta", 0.25)),
            arm_e_energy_rho=float(kw.get("arm_e_energy_rho", 0.045)),
            arm_e_other_rho=float(kw.get("arm_e_other_rho", 0.050)),
            stage2=stage2_input,
            eligible_foods=elig,
            selected_foods=selected,
        )

        ref_rec = None
        ref_reused = kw.get("reference_bundle") is not None
        milp_calls = 1
        ref_obj = None
        q_delta = None
        q_lim = None
        if arm_id == "arm_g_light_robust_adapted":
            binding = e4_solvers.catalog_and_case_fingerprint(stage2_input, food_db, dietary_mode)
            if kw.get("reference_bundle") is not None:
                if kw["reference_bundle"].get("input_fingerprint") != binding:
                    raise ValueError("nominal reference belongs to a different case/catalog/mode")
                ref_rec = kw["reference_bundle"]
            else:
                milp_calls = 2
                ref_rec = {
                    "accepted": True,
                    "basket": basket,
                    "solver_status_code": 0,
                    "status_message": "mock_opt",
                    "mip_gap": 0.0,
                    "mip_dual_bound": obj_a,
                    "optimality_status": "proven_optimal_zero_gap",
                    "incumbent_available": True,
                    "selected_origin": "solver",
                    "failure_code": None,
                    "solver_outcome_label": "verified_valid_within_1pct_gap",
                    "solve_wall_ms": 12.0,
                    "solve_cpu_ms": 12.0,
                    "variable_count": 166,
                    "constraint_count": 136,
                    "solver_objective": obj_a,
                    "nominal_objective_a": obj_a,
                    "input_fingerprint": binding,
                }
            ref_obj = obj_a
            q_delta = float(kw.get("delta", 0.2))
            q_lim = obj_a + q_delta * max(abs(obj_a), 1.0)

        out = {
            "accepted": True,
            "basket": basket,
            "solver_status_code": 0,
            "status_message": "mock_opt",
            "mip_gap": 0.0,
            "mip_dual_bound": ind_obj,
            "optimality_status": "proven_optimal_zero_gap",
            "incumbent_available": True,
            "selected_origin": "solver",
            "failure_code": None,
            "solver_outcome_label": "verified_valid_within_1pct_gap",
            "solve_wall_ms": 10.0,
            "solve_cpu_ms": 10.0,
            "robust_solve_wall_ms": 10.0,
            "robust_solve_cpu_ms": 10.0,
            "total_solver_wall_ms_including_ref": 22.0 if arm_id == "arm_g_light_robust_adapted" else 10.0,
            "variable_count": 356 if short == "C" else 166,
            "constraint_count": 510 if short == "C" else 136,
            "solver_objective": ind_obj,
            "nominal_objective_a": obj_a,
            "nominal_reference": ref_obj,
            "quality_delta": q_delta,
            "quality_bound_limit": q_lim,
            "milp_call_count": milp_calls,
            "reference_reused": ref_reused,
            "reference_record": ref_rec,
            "reference_objective": ref_obj,
            "reference_optimality_status": "proven_optimal_zero_gap" if ref_rec else None,
            "reference_solve_wall_ms": 12.0 if ref_rec else 0.0,
            "reference_solve_cpu_ms": 12.0 if ref_rec else 0.0,
            "budget_mode": str(kw.get("budget_mode", "per_solve_equal")),
        }
        return out

    return mock_solve, calls


def test_zero_solver_imports_in_verifier_and_stats():
    forbidden = {"e4_solvers", "stage3_milp_solver", "stage3_target_aware_solver", "exp2_solvers"}
    for fname in ("verify_e4_evaluation.py", "e4_statistics.py"):
        tree = ast.parse((EXP_DIR / fname).read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
        assert not (imported & forbidden), f"{fname} imported forbidden solver module: {imported & forbidden}"


def test_frozen_specs_and_preflight_tamper_detection(tmp_path):
    sb = _build_synthetic_sandbox(tmp_path, n_eval=2)
    rep = ver_mod.run_preflight_checks(
        exp_dir=sb["exp_dir"],
        repo_root=REPO_ROOT,
        local_dir=sb["local_dir"],
        manifest_path=sb["manifest_path"],
        live_historical_check=False,
        expected_calib_count=1,
        expected_eval_count=2,
    )
    assert rep["all_passed"]
    assert rep["frozen_configs_count"] == 9
    assert rep["seqn_identifiers_exposed"] is False
    assert "90001" not in json.dumps(rep)

    # Tamper Frozen_Parameters -> rejected cleanly
    fp_path = sb["exp_dir"] / "Frozen_Parameters.json"
    orig_fp = fp_path.read_text(encoding="utf-8")
    tampered_fp = json.loads(orig_fp)
    tampered_fp["arm_c"]["eta"] = 0.99
    fp_path.write_text(json.dumps(tampered_fp), encoding="utf-8")
    bad_rep = ver_mod.run_preflight_checks(
        exp_dir=sb["exp_dir"],
        repo_root=REPO_ROOT,
        local_dir=sb["local_dir"],
        manifest_path=sb["manifest_path"],
        live_historical_check=False,
        expected_calib_count=1,
        expected_eval_count=2,
    )
    assert not bad_rep["all_passed"]
    fp_path.write_text(orig_fp, encoding="utf-8")

    # Tamper cohort disjointness -> rejected
    ids_path = sb["local_dir"] / "frozen_cohort_ids_LOCAL.json"
    bad_ids = json.loads(ids_path.read_text(encoding="utf-8"))
    bad_ids["eval_seqns_sorted"][0] = bad_ids["historical_excluded_seqns_sorted"][0]
    ids_path.write_text(json.dumps(bad_ids), encoding="utf-8")
    bad_rep2 = ver_mod.run_preflight_checks(
        exp_dir=sb["exp_dir"],
        repo_root=REPO_ROOT,
        local_dir=sb["local_dir"],
        manifest_path=sb["manifest_path"],
        live_historical_check=False,
        expected_calib_count=1,
        expected_eval_count=2,
    )
    assert not bad_rep2["all_passed"]


def test_order_preserving_reuse_and_no_reuse_modes(tmp_path):
    # Pick 2 SEQNs where one puts Arm A before G_per5s and the other puts G_per5s before Arm A!
    frozen_specs = ver_mod.load_frozen_eval_specs()
    a_first = next(s for s in range(91000, 91200) if (sch := runner.build_participant_schedule([s], frozen_specs)[0]["config_order"]).index("arm_a_nominal_current") < sch.index("arm_g_per_solve_5s_delta0p20"))
    g_first = next(s for s in range(91000, 91200) if (sch := runner.build_participant_schedule([s], frozen_specs)[0]["config_order"]).index("arm_g_per_solve_5s_delta0p20") < sch.index("arm_a_nominal_current"))

    sb = _build_synthetic_sandbox(tmp_path, n_eval=2)
    # Replace eval_seqns with a_first & g_first and refresh hashes cleanly
    for p_file in ("frozen_cohort_ids_LOCAL.json", "eval_cases_LOCAL.json"):
        p = sb["local_dir"] / p_file
        obj = json.loads(p.read_text(encoding="utf-8"))
        if p_file == "frozen_cohort_ids_LOCAL.json":
            obj["eval_seqns_sorted"] = sorted([a_first, g_first])
        else:
            obj[0]["SEQN"], obj[1]["SEQN"] = a_first, g_first
        p.write_text(json.dumps(obj), encoding="utf-8")
    man = json.loads(sb["manifest_path"].read_text(encoding="utf-8"))
    for k in ("frozen_cohort_ids_LOCAL.json", "eval_cases_LOCAL.json"):
        fp = sb["local_dir"] / k
        man["restricted_local_artifacts_sha256"][k] = {"bytes": fp.stat().st_size, "sha256": _sha256_file(fp)}
    sb["manifest_path"].write_text(json.dumps(man, indent=2), encoding="utf-8")

    mock_fn, calls = _make_mock_solver(sb["food_rows"], sb["baskets"])
    seal_reuse = runner.execute_locked_evaluation(
        authorized=True,
        run_id="eval_test_reuse",
        allow_reference_reuse=True,
        exp_dir=sb["exp_dir"],
        repo_root=REPO_ROOT,
        local_dir=sb["local_dir"],
        manifest_path=sb["manifest_path"],
        live_historical_check=False,
        expected_calib_count=1,
        expected_eval_count=2,
        solver_fn=mock_fn,
        n_boot=200,
        n_perm=200,
    )
    assert seal_reuse["n_records"] == 54  # 2 * 3 * 9
    ver_rep = json.loads((sb["exp_dir"] / "runs" / "eval_test_reuse" / "Evaluation_Independent_Verification_Report.json").read_text())
    assert ver_rep["all_checks_passed"]
    assert ver_rep["schedule_order_counts"]["participants_arm_a_before_g_per5s"] == 1
    assert ver_rep["schedule_order_counts"]["participants_g_per5s_before_arm_a"] == 1
    assert ver_rep["reference_reuse_events"] == 6
    assert ver_rep["actual_unique_milp_calls"] == 60  # 6 instances * 10 effective MILP calls/instance

    # Same run without reference reuse -> 66 unique MILP calls, 0 reuse events
    seal_noreuse = runner.execute_locked_evaluation(
        authorized=True,
        run_id="eval_test_noreuse",
        allow_reference_reuse=False,
        exp_dir=sb["exp_dir"],
        repo_root=REPO_ROOT,
        local_dir=sb["local_dir"],
        manifest_path=sb["manifest_path"],
        live_historical_check=False,
        expected_calib_count=1,
        expected_eval_count=2,
        solver_fn=mock_fn,
        n_boot=200,
        n_perm=200,
    )
    ver_no = json.loads((sb["exp_dir"] / "runs" / "eval_test_noreuse" / "Evaluation_Independent_Verification_Report.json").read_text())
    assert ver_no["all_checks_passed"]
    assert ver_no["reference_reuse_events"] == 0
    assert ver_no["actual_unique_milp_calls"] == 66

    # Verify strengthened verifier catches fingerprint, schedule, reference content, radii, L1, and Arm G delta tampering
    jsonl_p = sb["local_dir"] / "evaluation_runs" / "eval_test_reuse" / "evaluation_records_LOCAL.jsonl"
    orig_recs = [json.loads(l) for l in jsonl_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    with np.load(sb["local_dir"] / "eval_perturbations_LOCAL.npz", allow_pickle=False) as npz:
        case_map = {int(c["SEQN"]): c for c in json.loads((sb["local_dir"] / "eval_cases_LOCAL.json").read_text(encoding="utf-8"))}
        fids = [str(r["food_id"]) for r in sb["food_rows"]]

        # (a) Fingerprint mismatch
        t1 = copy.deepcopy(orig_recs)
        next(r for r in t1 if r.get("reference_reused"))["input_fingerprint"] = "0" * 64
        b1 = ver_mod.verify_evaluation_records(t1, frozen_specs, sb["food_rows"], fids, npz, case_map, allow_reference_reuse=True)
        assert not b1["all_checks_passed"] and any("Fingerprint mismatch" in e for e in b1["structural_errors"])

        # (b) Deterministic schedule tampering
        t2 = copy.deepcopy(orig_recs)
        t2[0]["execution_slot_idx"] = (int(t2[0]["execution_slot_idx"]) + 1) % 9
        b2 = ver_mod.verify_evaluation_records(t2, frozen_specs, sb["food_rows"], fids, npz, case_map, allow_reference_reuse=True)
        assert not b2["all_checks_passed"] and any("Deterministic schedule mismatch" in e for e in b2["structural_errors"])

        # (c) Shared reference content tampering
        t3 = copy.deepcopy(orig_recs)
        rg_reused = next(r for r in t3 if r["config_id"] == "arm_g_per_solve_5s_delta0p20")
        rg_reused["reference_record"]["nominal_objective_a"] = -999.0
        b3 = ver_mod.verify_evaluation_records(t3, frozen_specs, sb["food_rows"], fids, npz, case_map, allow_reference_reuse=True)
        assert not b3["all_checks_passed"] and any("Shared nominal reference content mismatch" in e for e in b3["structural_errors"])

        # (d) U2 radius & Arm G delta tampering
        t4 = copy.deepcopy(orig_recs)
        rc = next(r for r in t4 if r["config_id"] == "arm_c_margin_aware_robust_frozen")
        rc["rho_min_u2"] = float(rc["rho_min_u2"]) + 0.01
        rg_m = next(r for r in t4 if r["config_id"] == "arm_g_matched_total_5s_split_1p5_3p5_delta0p20")
        rg_m["quality_delta"] = 0.99
        b4 = ver_mod.verify_evaluation_records(t4, frozen_specs, sb["food_rows"], fids, npz, case_map, allow_reference_reuse=True)
        assert not b4["all_checks_passed"]
        assert not b4["by_config"]["arm_c_margin_aware_robust_frozen"]["all_passed"]
        assert not b4["by_config"]["arm_g_matched_total_5s_split_1p5_3p5_delta0p20"]["all_passed"]


def test_checkpoint_crash_recovery_and_immutable_lock(tmp_path):
    sb = _build_synthetic_sandbox(tmp_path, n_eval=2)
    mock_fn, _ = _make_mock_solver(sb["food_rows"], sb["baskets"])

    class SimulatedCrash(RuntimeError):
        pass

    def crash_after_seven(units_done: int, _info: dict[str, Any]) -> None:
        if units_done == 7:
            raise SimulatedCrash("power lost mid-run")

    with pytest.raises(SimulatedCrash):
        runner.execute_locked_evaluation(
            authorized=True,
            run_id="eval_crash_test",
            exp_dir=sb["exp_dir"],
            repo_root=REPO_ROOT,
            local_dir=sb["local_dir"],
            manifest_path=sb["manifest_path"],
            live_historical_check=False,
            expected_calib_count=1,
            expected_eval_count=2,
            solver_fn=mock_fn,
            after_unit_hook=crash_after_seven,
        )

    # Simulate partial uncommitted record + truncated trailing JSON fragment written during crash
    run_local = sb["local_dir"] / "evaluation_runs" / "eval_crash_test"
    jsonl_p = run_local / "evaluation_records_LOCAL.jsonl"
    partial_rec = json.loads(jsonl_p.read_text(encoding="utf-8").splitlines()[0])
    partial_rec["config_id"] = "arm_h_multitier_without_bottleneck"
    partial_rec["SEQN"] = 99999  # uncommitted partial unit key
    jsonl_p.write_text(
        jsonl_p.read_text(encoding="utf-8") + json.dumps(partial_rec) + "\n" + '{"truncated": true',
        encoding="utf-8",
    )

    # Resume -> finishes exact remaining 11 units cleanly, preserves superseded records & attempted call ledger
    seal = runner.execute_locked_evaluation(
        authorized=True,
        resume_run_id="eval_crash_test",
        exp_dir=sb["exp_dir"],
        repo_root=REPO_ROOT,
        local_dir=sb["local_dir"],
        manifest_path=sb["manifest_path"],
        live_historical_check=False,
        expected_calib_count=1,
        expected_eval_count=2,
        solver_fn=mock_fn,
        n_boot=200,
        n_perm=200,
    )
    assert seal["immutable"] is True
    assert seal["n_records"] == 54
    assert seal["superseded_records_count"] == 2
    assert seal["completed_record_milp_calls"] == seal["confirmed_attempted_milp_calls"]
    assert seal["interrupted_or_uncertain_invocations"] == 0
    sup_lines = [json.loads(l) for l in (run_local / "superseded_records_LOCAL.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    reasons = {x["superseded_reason"] for x in sup_lines}
    assert reasons == {"truncated_trailing_fragment", "interrupted_partial_unit_on_resume"}

    # Attempting to overwrite or resume a finalized immutable directory must fail!
    with pytest.raises(RuntimeError, match="immutable"):
        runner.execute_locked_evaluation(
            authorized=True,
            resume_run_id="eval_crash_test",
            exp_dir=sb["exp_dir"],
            repo_root=REPO_ROOT,
            local_dir=sb["local_dir"],
            manifest_path=sb["manifest_path"],
            live_historical_check=False,
            expected_calib_count=1,
            expected_eval_count=2,
            solver_fn=mock_fn,
        )
    with pytest.raises(FileExistsError):
        runner.execute_locked_evaluation(
            authorized=True,
            run_id="eval_crash_test",
            exp_dir=sb["exp_dir"],
            repo_root=REPO_ROOT,
            local_dir=sb["local_dir"],
            manifest_path=sb["manifest_path"],
            live_historical_check=False,
            expected_calib_count=1,
            expected_eval_count=2,
            solver_fn=mock_fn,
        )


def test_authorization_and_frozen_environment_guards(tmp_path):
    import subprocess

    sb = _build_synthetic_sandbox(tmp_path, n_eval=2)
    mock_fn, _ = _make_mock_solver(sb["food_rows"], sb["baskets"])

    # Direct API call without authorized=True must fail with PermissionError
    with pytest.raises(PermissionError, match="authorize"):
        runner.execute_locked_evaluation(
            authorized=False,
            run_id="eval_unauth",
            exp_dir=sb["exp_dir"],
            repo_root=REPO_ROOT,
            local_dir=sb["local_dir"],
            manifest_path=sb["manifest_path"],
            live_historical_check=False,
            expected_calib_count=1,
            expected_eval_count=2,
            solver_fn=mock_fn,
        )
    assert not (sb["local_dir"] / "evaluation_runs" / "eval_unauth").exists()

    # CLI without --authorize-locked-evaluation and without --preflight-only must exit non-zero cleanly
    proc = subprocess.run(
        [sys.executable, str(EXP_DIR / "run_e4_evaluation.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "authorize-locked-evaluation" in proc.stderr

    # Environment mismatch fails preflight cleanly
    bad_env_rep = ver_mod.run_preflight_checks(
        exp_dir=sb["exp_dir"],
        repo_root=REPO_ROOT,
        local_dir=sb["local_dir"],
        manifest_path=sb["manifest_path"],
        live_historical_check=False,
        expected_calib_count=1,
        expected_eval_count=2,
        expected_env={"python": "3.11.0", "scipy": "1.18.1", "numpy": "2.5.2"},
    )
    assert not bad_env_rep["all_passed"]
    assert not bad_env_rep["environment_audit"]["passed"]


def test_failure_accounting_and_statistics_holm_calibration(tmp_path):
    # Test end-to-end failure=0.0 rule & Holm adjustment on N=4 synthetic participants
    sb = _build_synthetic_sandbox(tmp_path, n_eval=2)
    mock_fn, _ = _make_mock_solver(
        sb["food_rows"],
        sb["baskets"],
        fail_arm_mode={("arm_f_hard_u2", "veg_nonveg_combo")},
    )
    runner.execute_locked_evaluation(
        authorized=True,
        run_id="eval_fail_check",
        exp_dir=sb["exp_dir"],
        repo_root=REPO_ROOT,
        local_dir=sb["local_dir"],
        manifest_path=sb["manifest_path"],
        live_historical_check=False,
        expected_calib_count=1,
        expected_eval_count=2,
        solver_fn=mock_fn,
        n_boot=200,
        n_perm=200,
    )
    stat_rep = json.loads((sb["exp_dir"] / "runs" / "eval_fail_check" / "Evaluation_Statistics.json").read_text())
    stat_md = (sb["exp_dir"] / "runs" / "eval_fail_check" / "Evaluation_Results.md").read_text()
    assert stat_rep["summaries_by_config"]["arm_f_hard_u2"]["nominal_valid_count"] == 4
    assert len(stat_rep["secondary_holm_family_m7"]) == 7
    assert "paired_sign_flip_assumptions" in stat_rep["statistical_assumptions_and_interpretive_guards"]
    assert "NEVER" in stat_rep["statistical_assumptions_and_interpretive_guards"]["nonsignificance_interpretation_rule"]
    assert "90001" not in json.dumps(stat_rep) and "90001" not in stat_md

    # Direct unit test of participant clustering (N=10 clusters, not 30 cells) + exact Holm monotonicity
    synth_rows = []
    cfgs = [
        "arm_a_nominal_current",
        "arm_b_nominal_target_aware",
        "arm_c_margin_aware_robust_frozen",
        "arm_d_hard_box_4p5kcal_5pctnutr",
        "arm_e_single_tier_u2_calibrated_4p5_8p0_lb100_eta0p1",
        "arm_f_hard_u2",
        "arm_g_per_solve_5s_delta0p20",
        "arm_g_matched_total_5s_split_1p5_3p5_delta0p20",
        "arm_h_multitier_without_bottleneck",
    ]
    for p in range(10):
        for mode in ver_mod.MODES:
            for cid in cfgs:
                u2 = 0.90 if cid == "arm_c_margin_aware_robust_frozen" else (0.80 if "arm_e" in cid else 0.70 - 0.02 * (p % 3))
                if cid == "arm_f_hard_u2" and p < 3:
                    valid = False
                    u2 = 0.0
                else:
                    valid = True
                synth_rows.append(
                    {
                        "config_id": cid,
                        "arm_id": cid,
                        "short_arm": ver_mod.CONFIG_TO_SHORT_ARM[cid],
                        "SEQN": 50000 + p,
                        "dietary_mode": mode,
                        "independent_nominal_valid": valid,
                        "solver_outcome_label": "verified_valid_within_1pct_gap" if valid else "solver_reported_infeasible",
                        "optimality_status": "proven_optimal_zero_gap" if valid else "solver_reported_infeasible",
                        "survival_rates": {sk: u2 for sk in e4_statistics.SUITE_KEYS},
                        "rho_min_u1": 0.04 if valid else None,
                        "rho_min_u2": 0.04 if valid else None,
                        "l1_target_error": 0.5 if valid else None,
                        "independent_objective_a": 1.0 if valid else None,
                        "solver_objective": 1.0 if valid else None,
                        "solve_wall_ms": 100.0,
                        "solve_cpu_ms": 95.0,
                        "milp_call_count": 1,
                        "configured_robust_budget_s": 5.0,
                    }
                )
    out = e4_statistics.compute_e4_statistical_report(synth_rows, n_boot=500, n_perm=500)
    assert out["primary_confirmatory_endpoint"]["n_participants"] == 10
    assert out["primary_confirmatory_endpoint"]["mean_diff"] == pytest.approx(0.10, abs=1e-6)
    raw_p = [r["paired_mean_sign_flip_p"] for r in out["secondary_holm_family_m7"]]
    assert [r["holm_adjusted_p"] for r in out["secondary_holm_family_m7"]] == pytest.approx(
        e4_statistics.holm_adjust(raw_p)
    )
    assert out["summaries_by_config"]["arm_f_hard_u2"]["nominal_valid_count"] == 21


def test_actual_solver_interface_signature_binding():
    """Verify exact runner kwargs bind cleanly to e4_solvers.solve_e4_case for all 9 frozen configs."""
    import inspect

    sig_case = inspect.signature(e4_solvers.solve_e4_case)
    sig_arm = inspect.signature(e4_solvers.solve_e4_arm)
    assert float(sig_arm.parameters["target_weight"].default) == 1.0

    frozen_specs = ver_mod.load_frozen_eval_specs()
    assert len(frozen_specs) == 9
    for spec in frozen_specs:
        kw = runner.build_solver_kwargs(spec)
        assert "target_weight" not in kw
        bound = sig_case.bind({}, [], "pure_vegetarian", spec["arm_id"], **kw)
        assert bound.arguments["arm_id"] == spec["arm_id"]
        if spec["short_arm"] == "G":
            kw_reused = {**kw, "reference_bundle": {"accepted": False}}
            sig_case.bind({}, [], "pure_vegetarian", spec["arm_id"], **kw_reused)


def test_arm_g_failure_paths_and_in_solve_crash_journal(tmp_path):
    """Test crash inside solve(), Arm G nominal_reference_unavailable, timeouts, and reuse failures."""
    sb = _build_synthetic_sandbox(tmp_path, n_eval=2)
    base_mock, _ = _make_mock_solver(sb["food_rows"], sb["baskets"])

    # 1. Crash INSIDE solve() on the 3rd invocation -> invocation_start has no invocation_complete
    call_counter = {"n": 0}

    def crash_inside_solve(*args, **kwargs):
        call_counter["n"] += 1
        if call_counter["n"] == 3:
            raise RuntimeError("crash inside MILP solve")
        return base_mock(*args, **kwargs)

    with pytest.raises(RuntimeError, match="crash inside MILP solve"):
        runner.execute_locked_evaluation(
            authorized=True,
            run_id="eval_insolve_crash",
            exp_dir=sb["exp_dir"],
            repo_root=REPO_ROOT,
            local_dir=sb["local_dir"],
            manifest_path=sb["manifest_path"],
            live_historical_check=False,
            expected_calib_count=1,
            expected_eval_count=2,
            solver_fn=crash_inside_solve,
        )

    # Resume with working solver -> interrupted_or_uncertain_invocations == 1, completed cleanly
    seal = runner.execute_locked_evaluation(
        authorized=True,
        resume_run_id="eval_insolve_crash",
        exp_dir=sb["exp_dir"],
        repo_root=REPO_ROOT,
        local_dir=sb["local_dir"],
        manifest_path=sb["manifest_path"],
        live_historical_check=False,
        expected_calib_count=1,
        expected_eval_count=2,
        solver_fn=base_mock,
        n_boot=200,
        n_perm=200,
    )
    assert seal["n_records"] == 54
    assert seal["interrupted_or_uncertain_invocations"] == 1
    # Modes 1 & 2 of the interrupted unit completed before mode 3 crashed, then re-ran on resume
    assert seal["confirmed_attempted_milp_calls"] > seal["completed_record_milp_calls"]

    # 2. Failure paths: Arm A fails -> Arm G_per5s reuses failed ref (nominal_reference_unavailable, quality_delta=None),
    #    Arm G_matched5s timeouts on 1 mode (quality_delta=0.20, accepted=False)
    def failure_path_solver(stage2_input, food_db, dietary_mode, arm_id, **kw):
        if arm_id == "arm_a_nominal_current" and dietary_mode == "pure_vegetarian":
            return {
                "accepted": False,
                "basket": [],
                "solver_status_code": 1,
                "status_message": "timeout",
                "mip_gap": None,
                "mip_dual_bound": None,
                "optimality_status": "time_limit_nonoptimal_incumbent",
                "incumbent_available": False,
                "selected_origin": None,
                "failure_code": "time_limit_or_no_valid_incumbent",
                "solver_outcome_label": "timeout_unresolved_no_plan",
                "solve_wall_ms": 5000.0,
                "solve_cpu_ms": 4900.0,
                "robust_solve_wall_ms": 5000.0,
                "robust_solve_cpu_ms": 4900.0,
                "total_solver_wall_ms_including_ref": 5000.0,
                "variable_count": 166,
                "constraint_count": 136,
                "solver_objective": None,
                "nominal_objective_a": None,
                "nominal_reference": None,
                "quality_delta": None,
                "quality_bound_limit": None,
                "milp_call_count": 1,
                "reference_reused": False,
                "budget_mode": str(kw.get("budget_mode", "per_solve_equal")),
            }
        if arm_id == "arm_g_light_robust_adapted" and kw.get("reference_bundle") is not None and not kw["reference_bundle"].get("accepted"):
            ref_rec = kw["reference_bundle"]
            return {
                "accepted": False,
                "basket": [],
                "solver_status_code": ref_rec.get("solver_status_code"),
                "status_message": "nominal_reference_unavailable",
                "mip_gap": None,
                "mip_dual_bound": None,
                "optimality_status": ref_rec.get("optimality_status"),
                "incumbent_available": False,
                "selected_origin": None,
                "failure_code": "nominal_reference_unavailable",
                "solver_outcome_label": "nominal_reference_unavailable",
                "solve_wall_ms": 0.0,
                "solve_cpu_ms": 0.0,
                "robust_solve_wall_ms": 0.0,
                "robust_solve_cpu_ms": 0.0,
                "total_solver_wall_ms_including_ref": float(ref_rec.get("solve_wall_ms", 0.0)),
                "variable_count": 0,
                "constraint_count": 0,
                "solver_objective": None,
                "nominal_objective_a": None,
                "nominal_reference": None,
                "quality_delta": None,
                "quality_bound_limit": None,
                "milp_call_count": 0,
                "reference_reused": True,
                "reference_accepted": False,
                "reference_record": ref_rec,
                "budget_mode": str(kw.get("budget_mode", "per_solve_equal")),
            }
        if arm_id == "arm_g_light_robust_adapted" and dietary_mode == "veg_nonveg_combo" and str(kw.get("budget_mode", "")).startswith("matched_total"):
            out = base_mock(stage2_input, food_db, dietary_mode, arm_id, **kw)
            out.update(
                {
                    "accepted": False,
                    "basket": [],
                    "solver_status_code": 1,
                    "optimality_status": "time_limit_nonoptimal_incumbent",
                    "selected_origin": None,
                    "failure_code": "time_limit_or_no_valid_incumbent",
                    "solver_outcome_label": "timeout_unresolved_no_plan",
                    "solver_objective": None,
                    "nominal_objective_a": None,
                    "quality_delta": float(kw["delta"]),
                }
            )
            return out
        return base_mock(stage2_input, food_db, dietary_mode, arm_id, **kw)

    seal_f = runner.execute_locked_evaluation(
        authorized=True,
        run_id="eval_g_fail_paths",
        exp_dir=sb["exp_dir"],
        repo_root=REPO_ROOT,
        local_dir=sb["local_dir"],
        manifest_path=sb["manifest_path"],
        live_historical_check=False,
        expected_calib_count=1,
        expected_eval_count=2,
        solver_fn=failure_path_solver,
        n_boot=200,
        n_perm=200,
    )
    ver_f = json.loads((sb["exp_dir"] / "runs" / "eval_g_fail_paths" / "Evaluation_Independent_Verification_Report.json").read_text())
    assert ver_f["all_checks_passed"]
    assert seal_f["n_records"] == 54

    # Verify missing quality_delta on non-nominal_reference_unavailable timeout is STILL rejected!
    jsonl_f = sb["local_dir"] / "evaluation_runs" / "eval_g_fail_paths" / "evaluation_records_LOCAL.jsonl"
    recs_f = [json.loads(l) for l in jsonl_f.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in recs_f:
        if r["config_id"] == "arm_g_matched_total_5s_split_1p5_3p5_delta0p20" and r["failure_code"] == "time_limit_or_no_valid_incumbent":
            r["quality_delta"] = None
            break
    with np.load(sb["local_dir"] / "eval_perturbations_LOCAL.npz", allow_pickle=False) as npz:
        case_map = {int(c["SEQN"]): c for c in json.loads((sb["local_dir"] / "eval_cases_LOCAL.json").read_text(encoding="utf-8"))}
        bad_g = ver_mod.verify_evaluation_records(
            recs_f,
            ver_mod.load_frozen_eval_specs(),
            sb["food_rows"],
            [str(r["food_id"]) for r in sb["food_rows"]],
            npz,
            case_map,
            allow_reference_reuse=True,
        )
        assert not bad_g["all_checks_passed"]
        assert not bad_g["by_config"]["arm_g_matched_total_5s_split_1p5_3p5_delta0p20"]["all_passed"]
