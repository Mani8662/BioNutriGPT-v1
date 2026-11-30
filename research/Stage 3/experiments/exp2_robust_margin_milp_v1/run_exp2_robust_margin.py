"""Experiment 2 Runner: Calibration (N=25), Freezing Weights, Full Eval (N=100 x 3 modes x 4 arms),
and K=200 Vectorized Uncertainty Stress Replay (U1, U2, U3 at +/-5% and +/-10%).

Strictly separates calibration from test data:
  1. --prepare: Builds disjoint cohorts (N_calib=25, N_eval=100 excluding all 440 historical SEQNs)
     and frozen K=200 perturbation archives with distinct seeds.
  2. --calibrate: Runs 6-point weight grid + Arm A & B baselines on N_calib=25, saves all
     calibration results, applies deterministic tie-break/fallback rule, and freezes frozen_weights.json.
  3. --run-full: Verifies frozen_weights.json and protocol bindings, executes all 4 arms on
     N_eval=100 in per-patient balanced permutations, runs vectorized 200-draw replay, and writes outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import scipy

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[3]

for sub in ("Stage 1", "Stage 2", "Stage 3", "research/Stage 3/scripts"):
    p = str(REPO_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import stage3_milp_solver as s3  # noqa: E402
from analyze_exp2_results import compute_full_statistical_report, select_calibration_winner, summarize_arm_records  # noqa: E402
from exp2_cohort_and_perturbations import (  # noqa: E402
    build_and_freeze_perturbations,
    build_disjoint_cohorts,
    sha256_file,
)
from exp2_independent_verifier import (  # noqa: E402
    compute_conditional_l1_target_error,
    compute_robustness_radii,
    evaluate_baskets_vectorized,
    validate_basket_scalar,
)
from exp2_solvers import solve_exp2_arm  # noqa: E402

MODES = ("pure_vegetarian", "veg_nonveg_combo", "pure_non_vegetarian")
ARMS = (
    "arm_a_nominal_current",
    "arm_b_nominal_target_aware",
    "arm_c_margin_aware_robust",
    "arm_d_hard_box_4p5kcal_5pctnutr",
)
SUITE_KEYS = (
    "U1_food_scale_mc__5pct",
    "U1_food_scale_mc__10pct",
    "U2_independent_cell_mc__5pct",
    "U2_independent_cell_mc__10pct",
    "U3_atwater_coherent_mc__5pct",
    "U3_atwater_coherent_mc__10pct",
)
LAMBDA_GRID = (20.0, 50.0, 100.0)
ETA_GRID = (0.10, 0.25)


def _load_food_catalog() -> tuple[list[s3.FoodItem], list[dict[str, Any]], list[str]]:
    raw_rows = json.loads((REPO_ROOT / "Stage 3" / "food_composition_cooked_sourced.json").read_text(encoding="utf-8"))
    raw_rows = sorted(raw_rows, key=lambda r: str(r["food_id"]))
    foods = s3.load_food_database()
    fids = [str(r["food_id"]) for r in raw_rows]
    return foods, raw_rows, fids


def _evaluate_arm_rows_with_npz(
    raw_rows_list: list[dict[str, Any]],
    food_rows: Sequence[Mapping[str, Any]],
    fids_sorted: Sequence[str],
    npz_path: Path,
    case_map: Mapping[int, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    npz = np.load(npz_path, allow_pickle=False)
    F_nom = npz["F_nom"]
    unk_mask = npz["unknown_mask"]
    fid_to_col = {fid: i for i, fid in enumerate(fids_sorted)}

    n = len(raw_rows_list)
    m = len(fids_sorted)
    q_mat = np.zeros((n, m), dtype=np.int64)
    nom_valid = np.zeros(n, dtype=bool)
    s2_list: list[dict[str, Any]] = []

    for idx, rec in enumerate(raw_rows_list):
        st = case_map[int(rec["SEQN"])]["stage2_input"]
        s2_list.append(st)
        ok, errs, totals = validate_basket_scalar(rec["basket"], food_rows, st, rec["dietary_mode"])
        rec["nominal_valid"] = bool(ok)
        rec["nominal_validation_errors"] = errs
        # Reconcile accepted flag with independent validation
        if ok:
            nom_valid[idx] = True
            for item in rec["basket"]:
                q_mat[idx, fid_to_col[str(item["food_id"])]] = int(item["quantity"])
            rad = compute_robustness_radii(rec["basket"], fids_sorted, F_nom, unk_mask, st)
            rec["rho_min_u1"] = rad["rho_min_u1"]
            rec["rho_min_u2"] = rad["rho_min_u2"]
            rec["bottleneck_rule_u1"] = rad["bottleneck_rule_u1"]
            rec["bottleneck_rule_u2"] = rad["bottleneck_rule_u2"]
            rec["l1_target_error"] = compute_conditional_l1_target_error(totals, st, food_rows, rec["dietary_mode"])
        else:
            rec["rho_min_u1"] = None
            rec["rho_min_u2"] = None
            rec["bottleneck_rule_u1"] = None
            rec["bottleneck_rule_u2"] = None
            rec["l1_target_error"] = None
        rec["survival_rates"] = {}

    for sk in SUITE_KEYS:
        _, surv = evaluate_baskets_vectorized(q_mat, s2_list, nom_valid, npz[sk])
        for idx, rec in enumerate(raw_rows_list):
            rec["survival_rates"][sk] = round(float(surv[idx]), 6)
    return raw_rows_list


def run_calibration() -> dict[str, Any]:
    build_disjoint_cohorts()
    build_and_freeze_perturbations()

    calib_cases = json.loads((EXP_DIR / "calib_cases_LOCAL.json").read_text(encoding="utf-8"))
    case_map = {int(c["SEQN"]): c for c in calib_cases}
    foods, food_rows, fids = _load_food_catalog()
    calib_npz = EXP_DIR / "calib_perturbations.npz"

    all_records: list[dict[str, Any]] = []
    # 1. Calib baselines Arm A and Arm B + 6 candidates of Arm C
    configs: list[dict[str, Any]] = [
        {"candidate_id": "baseline_arm_a", "arm_id": "arm_a_nominal_current", "lambda_base": 0.0, "eta": 0.0},
        {"candidate_id": "baseline_arm_b", "arm_id": "arm_b_nominal_target_aware", "lambda_base": 0.0, "eta": 0.0},
    ]
    for lb in LAMBDA_GRID:
        for et in ETA_GRID:
            configs.append({
                "candidate_id": f"arm_c_lb{int(lb)}_eta{str(et).replace('.', 'p')}",
                "arm_id": "arm_c_margin_aware_robust",
                "lambda_base": lb,
                "eta": et,
            })

    cand_summaries: list[dict[str, Any]] = []
    baseline_summaries: dict[str, Any] = {}

    for cfg in configs:
        t0 = time.perf_counter()
        rows: list[dict[str, Any]] = []
        for c in calib_cases:
            for mode in MODES:
                res = solve_exp2_arm(
                    c["stage2_input"], foods, mode, cfg["arm_id"],
                    lambda_base=cfg["lambda_base"], eta=cfg["eta"],
                )
                rows.append({
                    "split": "calib",
                    "candidate_id": cfg["candidate_id"],
                    "arm_id": cfg["arm_id"],
                    "lambda_base": cfg["lambda_base"],
                    "eta": cfg["eta"],
                    "SEQN": int(c["SEQN"]),
                    "dietary_mode": mode,
                    **res,
                })
        rows = _evaluate_arm_rows_with_npz(rows, food_rows, fids, calib_npz, case_map)
        all_records.extend(rows)
        summ = summarize_arm_records(rows, SUITE_KEYS)
        summ["candidate_id"] = cfg["candidate_id"]
        summ["lambda_base"] = cfg["lambda_base"]
        summ["eta"] = cfg["eta"]
        if cfg["candidate_id"].startswith("baseline_"):
            baseline_summaries[cfg["candidate_id"]] = summ
        else:
            cand_summaries.append(summ)
        print(
            f"[Calib {cfg['candidate_id']}] nominal={summ['nominal_valid_count']}/75, "
            f"U2_10pct={summ['survival_by_suite']['U2_independent_cell_mc__10pct']['participant_mean_survival']:.4f}, "
            f"U2_5pct={summ['survival_by_suite']['U2_independent_cell_mc__5pct']['participant_mean_survival']:.4f}, "
            f"rho_u2={summ['conditional_rho_min_u2_mean']} ({time.perf_counter()-t0:.1f}s)"
        )

    calib_rec_path = EXP_DIR / "calibration_records_LOCAL.jsonl"
    calib_rec_path.write_text("".join(json.dumps(r) + "\n" for r in all_records), encoding="utf-8")

    arm_a_valid = int(baseline_summaries["baseline_arm_a"]["nominal_valid_count"])
    selection = select_calibration_winner(arm_a_valid, cand_summaries)

    calib_summary = {
        "n_calib_participants": 25,
        "n_calib_instances": 75,
        "baselines": baseline_summaries,
        "candidates": cand_summaries,
        "selection_decision": selection,
    }
    (EXP_DIR / "calibration_summary.json").write_text(json.dumps(calib_summary, indent=2), encoding="utf-8")

    frozen_weights = {
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "lambda_base": selection["selected_lambda_base"],
        "eta": selection["selected_eta"],
        "selected_candidate_id": selection["selected_candidate_id"],
        "used_fallback_rule": selection["used_fallback_rule"],
        "tier_relative_weights": [0.50, 0.35, 0.15],
        "calibration_summary_sha256": sha256_file(EXP_DIR / "calibration_summary.json"),
        "calibration_records_sha256": sha256_file(calib_rec_path),
    }
    (EXP_DIR / "frozen_weights.json").write_text(json.dumps(frozen_weights, indent=2), encoding="utf-8")
    print("[Calib Selected]", json.dumps(frozen_weights, indent=2))
    return frozen_weights


def run_full_benchmark() -> None:
    fw_path = EXP_DIR / "frozen_weights.json"
    if not fw_path.exists():
        raise RuntimeError("frozen_weights.json missing. Run --calibrate before --run-full.")
    fw = json.loads(fw_path.read_text(encoding="utf-8"))
    lambda_base = float(fw["lambda_base"])
    eta = float(fw["eta"])

    protocol = json.loads((EXP_DIR / "protocol.json").read_text(encoding="utf-8"))
    for rel, expected in protocol["source_bindings_sha256"].items():
        actual = sha256_file(REPO_ROOT / rel)
        if actual != expected:
            raise AssertionError(f"Source binding drifted for {rel}: {actual} != {expected}")

    eval_cases = json.loads((EXP_DIR / "eval_cases_LOCAL.json").read_text(encoding="utf-8"))
    case_map = {int(c["SEQN"]): c for c in eval_cases}
    foods, food_rows, fids = _load_food_catalog()
    eval_npz = EXP_DIR / "eval_perturbations.npz"

    # Deterministic per-patient balanced arm execution order (seeded by 202611301)
    order_rng = random.Random(202611301)
    records_by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in ARMS}
    all_rows: list[dict[str, Any]] = []

    t_start = time.perf_counter()
    for p_idx, case in enumerate(eval_cases):
        arm_order = list(ARMS)
        order_rng.shuffle(arm_order)
        for mode in MODES:
            for arm_id in arm_order:
                res = solve_exp2_arm(
                    case["stage2_input"], foods, mode, arm_id,
                    lambda_base=lambda_base, eta=eta,
                )
                row = {
                    "split": "eval",
                    "case_index": p_idx,
                    "arm_id": arm_id,
                    "arm_exec_order": arm_order,
                    "lambda_base": lambda_base if arm_id == "arm_c_margin_aware_robust" else None,
                    "eta": eta if arm_id == "arm_c_margin_aware_robust" else None,
                    "SEQN": int(case["SEQN"]),
                    "dietary_mode": mode,
                    **res,
                }
                records_by_arm[arm_id].append(row)
        if (p_idx + 1) % 20 == 0 or (p_idx + 1) == len(eval_cases):
            elapsed = time.perf_counter() - t_start
            print(f"[Eval] Completed {p_idx + 1}/{len(eval_cases)} participants ({elapsed:.1f}s)")

    for arm_id in ARMS:
        evaluated = _evaluate_arm_rows_with_npz(records_by_arm[arm_id], food_rows, fids, eval_npz, case_map)
        records_by_arm[arm_id] = evaluated
        all_rows.extend(evaluated)

    rec_path = EXP_DIR / "eval_records_LOCAL.jsonl"
    rec_path.write_text("".join(json.dumps(r) + "\n" for r in all_rows), encoding="utf-8")

    stats = compute_full_statistical_report(records_by_arm, SUITE_KEYS)
    (EXP_DIR / "aggregate_summary.json").write_text(json.dumps(stats["summaries_by_arm"], indent=2), encoding="utf-8")
    (EXP_DIR / "statistical_analysis.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    wall_total = round(time.perf_counter() - t_start, 2)
    exec_log = [
        f"Experiment 2 Full Evaluation Completed UTC: {datetime.now(timezone.utc).isoformat()}",
        f"Total Wall Time Sec: {wall_total}",
        f"Python: {sys.version.splitlines()[0]}",
        f"SciPy: {scipy.__version__}, NumPy: {np.__version__}",
        f"Platform: {platform.platform()}, CPU Count: {os.cpu_count()}",
        f"Frozen Weights Used: lambda_base={lambda_base}, eta={eta} ({fw['selected_candidate_id']})",
        f"Eval Records SHA256: {sha256_file(rec_path)}",
        f"Eval Perturbations NPZ SHA256: {sha256_file(eval_npz)}",
        f"Calibration Summary SHA256: {sha256_file(EXP_DIR / 'calibration_summary.json')}",
    ]
    (EXP_DIR / "execution_log.txt").write_text("\n".join(exec_log) + "\n", encoding="utf-8")
    print(f"[Exp2] DONE in {wall_total}s. Primary C-A U2 10% = {stats['primary_comparison']['mean_diff']:+.4f} {stats['primary_comparison']['cluster_bootstrap_95ci']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--run-full", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps(build_disjoint_cohorts(), indent=2))
        print(json.dumps(build_and_freeze_perturbations(), indent=2))
    elif args.calibrate:
        run_calibration()
    elif args.run_full:
        run_full_benchmark()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
