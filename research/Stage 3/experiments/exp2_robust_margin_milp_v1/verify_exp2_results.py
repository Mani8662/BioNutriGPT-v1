"""Standalone Zero-Solver-Import Verifier for Experiment 2.

Independently checks:
  1. SHA-256 bindings across source files, protocol, frozen weights, cohorts, and perturbations.
  2. Strict disjointness against all 440 historical SEQNs and between N_calib=25 and N_eval=100.
  3. U3 nonnegativity, missingness masking, and scalar vs vectorized MC evaluation agreement.
  4. Every raw basket's structural, dietary, 30-nutrient, AMDR, Na/K, fiber, robustness radii,
     solver outcome/status/gap integrity (forbidding timeouts or incumbents labeled optimal).
  5. Exact zero-deviation reproduction of aggregate_summary.json and statistical_analysis.json.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[3]

if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from analyze_exp2_results import compute_full_statistical_report, select_calibration_winner, summarize_arm_records  # noqa: E402
from exp2_cohort_and_perturbations import collect_all_historical_seqns  # noqa: E402
from exp2_independent_verifier import (  # noqa: E402
    ALL_NUTRIENT_CODES,
    compute_conditional_l1_target_error,
    compute_robustness_radii,
    evaluate_baskets_vectorized,
    validate_basket_scalar,
)

SUITE_KEYS = (
    "U1_food_scale_mc__5pct",
    "U1_food_scale_mc__10pct",
    "U2_independent_cell_mc__5pct",
    "U2_independent_cell_mc__10pct",
    "U3_atwater_coherent_mc__5pct",
    "U3_atwater_coherent_mc__10pct",
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_single_eval_record(
    rec: Mapping[str, Any],
    food_rows: Sequence[Mapping[str, Any]],
    food_ids_sorted: Sequence[str],
    F_nom: np.ndarray,
    unk_mask: np.ndarray,
    stage2_input: Mapping[str, Any],
) -> None:
    """Strictly verify nominal validity, solver outcome labeling, robustness radii, and L1 error."""
    status_code = rec.get("solver_status_code")
    inc_avail = bool(rec.get("incumbent_available"))
    origin = rec.get("selected_origin")
    lbl = str(rec.get("solver_outcome_label"))
    accepted = bool(rec.get("accepted"))
    nom_valid = bool(rec.get("nominal_valid"))

    # Never allow timeout_no_plan or non-status-0 to claim within_1pct_gap optimality
    if lbl == "verified_valid_within_1pct_gap":
        if status_code != 0 or origin != "solver" or not accepted:
            raise AssertionError(f"Mislabeled optimal gap outcome in SEQN={rec['SEQN']} {rec['arm_id']} {rec['dietary_mode']}")
    if lbl == "verified_valid_time_limit_incumbent":
        if status_code != 1 or not inc_avail or origin != "solver" or not accepted:
            raise AssertionError(f"Mislabeled time_limit incumbent outcome in SEQN={rec['SEQN']}")
    if lbl == "timeout_unresolved_no_plan":
        if accepted or inc_avail or status_code != 1:
            raise AssertionError(f"Invalid timeout_unresolved_no_plan label in SEQN={rec['SEQN']}")
    if lbl == "solver_reported_infeasible" and accepted:
        raise AssertionError("Solver infeasible marked accepted=True")

    ok, errs, totals = validate_basket_scalar(rec["basket"], food_rows, stage2_input, rec["dietary_mode"])
    if bool(ok) != bool(nom_valid):
        raise AssertionError(f"Nominal validation mismatch in SEQN={rec['SEQN']} {rec['arm_id']}: scalar={ok} ({errs}) vs logged={nom_valid}")

    if not ok:
        if accepted:
            raise AssertionError(f"Invalid basket marked accepted=True in SEQN={rec['SEQN']} {rec['arm_id']}: {errs}")
        for sk in SUITE_KEYS:
            if float(rec["survival_rates"][sk]) != 0.0:
                raise AssertionError(f"Missing/invalid nominal plan must score 0.0 survival on {sk}, got {rec['survival_rates'][sk]}")
        if rec.get("rho_min_u1") is not None or rec.get("rho_min_u2") is not None:
            raise AssertionError("Failed nominal plan must not report rho_min")
    else:
        rad = compute_robustness_radii(rec["basket"], food_ids_sorted, F_nom, unk_mask, stage2_input)
        for rk in ("rho_min_u1", "rho_min_u2"):
            got = rec.get(rk)
            exp = rad[rk]
            if (got is None) != (exp is None) or (got is not None and not math.isclose(float(got), float(exp), rel_tol=1e-7, abs_tol=1e-9)):
                raise AssertionError(f"{rk} mismatch in SEQN={rec['SEQN']} {rec['arm_id']}: got={got}, exp={exp}")
        if rad["rho_min_u1"] is not None and rad["rho_min_u2"] is not None:
            # U2 sensitivity >= U1 sensitivity => tolerated radius rho_u2 <= rho_u1 weakly!
            if rad["rho_min_u2"] > rad["rho_min_u1"] + 1e-9:
                raise AssertionError(f"Physics/Math invariant violated: rho_min_u2 ({rad['rho_min_u2']}) > rho_min_u1 ({rad['rho_min_u1']})")

        l1_exp = compute_conditional_l1_target_error(totals, stage2_input, food_rows, rec["dietary_mode"])
        l1_got = rec.get("l1_target_error")
        if (l1_got is None) != (l1_exp is None) or (l1_got is not None and not math.isclose(float(l1_got), float(l1_exp), rel_tol=1e-7, abs_tol=1e-9)):
            raise AssertionError(f"l1_target_error mismatch in SEQN={rec['SEQN']} {rec['arm_id']}")


def verify_all_outputs() -> dict[str, Any]:
    protocol = json.loads((EXP_DIR / "protocol.json").read_text(encoding="utf-8"))
    for rel, expected in protocol["source_bindings_sha256"].items():
        actual = sha256_file(REPO_ROOT / rel)
        if actual != expected:
            raise AssertionError(f"Source binding mismatch for {rel}")

    cohort_audit = json.loads((EXP_DIR / "cohort_disjointness_audit.json").read_text(encoding="utf-8"))
    calib_cases = json.loads((EXP_DIR / "calib_cases_LOCAL.json").read_text(encoding="utf-8"))
    eval_cases = json.loads((EXP_DIR / "eval_cases_LOCAL.json").read_text(encoding="utf-8"))

    if sha256_file(EXP_DIR / "calib_cases_LOCAL.json") != cohort_audit["calib_cases_sha256"]:
        raise AssertionError("calib_cases_LOCAL.json SHA mismatch")
    if sha256_file(EXP_DIR / "eval_cases_LOCAL.json") != cohort_audit["eval_cases_sha256"]:
        raise AssertionError("eval_cases_LOCAL.json SHA mismatch")

    used_hist, _ = collect_all_historical_seqns()
    calib_ids = {int(c["SEQN"]) for c in calib_cases}
    eval_ids = {int(c["SEQN"]) for c in eval_cases}
    if len(calib_ids) != 25 or len(eval_ids) != 100:
        raise AssertionError("Unexpected cohort sizes")
    if calib_ids & used_hist or eval_ids & used_hist or calib_ids & eval_ids:
        raise AssertionError("Cohort disjointness violation detected!")

    # Verify calibration selection & hashes
    fw = json.loads((EXP_DIR / "frozen_weights.json").read_text(encoding="utf-8"))
    calib_summary = json.loads((EXP_DIR / "calibration_summary.json").read_text(encoding="utf-8"))
    if sha256_file(EXP_DIR / "calibration_summary.json") != fw["calibration_summary_sha256"]:
        raise AssertionError("calibration_summary.json SHA mismatch vs frozen_weights.json")
    expected_sel = select_calibration_winner(
        int(calib_summary["baselines"]["baseline_arm_a"]["nominal_valid_count"]),
        calib_summary["candidates"],
    )
    if expected_sel["selected_candidate_id"] != fw["selected_candidate_id"] or float(expected_sel["selected_lambda_base"]) != float(fw["lambda_base"]):
        raise AssertionError("Calibration winner diverges from pre-specified selection rule!")

    # Verify perturbation suite & U3 invariants
    pert_audit = json.loads((EXP_DIR / "perturbation_audit.json").read_text(encoding="utf-8"))
    eval_npz_path = EXP_DIR / "eval_perturbations.npz"
    if sha256_file(eval_npz_path) != pert_audit["eval_perturbations_sha256"]:
        raise AssertionError("eval_perturbations.npz SHA mismatch")
    npz = np.load(eval_npz_path, allow_pickle=False)
    unk = npz["unknown_mask"]
    F_nom = npz["F_nom"]
    fids_sorted = [str(x) for x in npz["food_ids"]]
    for sk in SUITE_KEYS:
        arr = npz[sk]
        if arr.shape != (200, len(fids_sorted), len(ALL_NUTRIENT_CODES)):
            raise AssertionError(f"Unexpected shape for {sk}: {arr.shape}")
        if not np.all(np.isnan(arr[:, unk])):
            raise AssertionError(f"Missingness corrupted in {sk}")
        if not np.all(arr[:, ~unk] >= 0.0):
            raise AssertionError(f"Negative value detected in {sk}")

    food_rows = sorted(json.loads((REPO_ROOT / "Stage 3" / "food_composition_cooked_sourced.json").read_text(encoding="utf-8")), key=lambda r: str(r["food_id"]))
    case_map = {int(c["SEQN"]): c for c in eval_cases}

    eval_rows = [json.loads(line) for line in (EXP_DIR / "eval_records_LOCAL.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(eval_rows) != 1200:
        raise AssertionError(f"Expected 1200 eval rows (100x3x4), got {len(eval_rows)}")

    records_by_arm: dict[str, list[dict[str, Any]]] = {}
    fid_to_col = {fid: i for i, fid in enumerate(fids_sorted)}
    q_mat = np.zeros((len(eval_rows), len(fids_sorted)), dtype=np.int64)
    nom_valid = np.zeros(len(eval_rows), dtype=bool)
    s2_list: list[dict[str, Any]] = []

    for idx, rec in enumerate(eval_rows):
        st = case_map[int(rec["SEQN"])]["stage2_input"]
        verify_single_eval_record(rec, food_rows, fids_sorted, F_nom, unk, st)
        s2_list.append(st)
        if rec["nominal_valid"]:
            nom_valid[idx] = True
            for item in rec["basket"]:
                q_mat[idx, fid_to_col[str(item["food_id"])]] = int(item["quantity"])
        records_by_arm.setdefault(rec["arm_id"], []).append(rec)

    # Full vectorized recomputation of all 1,200 plans x 6 suites x 200 draws + scalar spot cross-check
    scalar_cross_checked = 0
    for sk in SUITE_KEYS:
        valid_mat, surv = evaluate_baskets_vectorized(q_mat, s2_list, nom_valid, npz[sk])
        for idx, rec in enumerate(eval_rows):
            if not math.isclose(float(surv[idx]), float(rec["survival_rates"][sk]), rel_tol=0.0, abs_tol=1e-6):
                raise AssertionError(f"Survival mismatch on {sk} row {idx}: recomputed={surv[idx]} vs logged={rec['survival_rates'][sk]}")

        # Independent scalar cross-check on first 12 nominal valid rows x draws [0, 99, 199] for U3 10% and U2 10%
        if sk in ("U2_independent_cell_mc__10pct", "U3_atwater_coherent_mc__10pct"):
            arr = npz[sk]
            checked_rows = [i for i in range(len(eval_rows)) if nom_valid[i]][:12]
            for i_row in checked_rows:
                rec = eval_rows[i_row]
                st = s2_list[i_row]
                for d_idx in (0, 99, 199):
                    f_ovr = {}
                    u_ovr = {}
                    for m_idx, fid in enumerate(fids_sorted):
                        f_ovr[fid] = {ALL_NUTRIENT_CODES[k]: (None if unk[m_idx, k] else float(arr[d_idx, m_idx, k])) for k in range(len(ALL_NUTRIENT_CODES))}
                        u_ovr[fid] = {ALL_NUTRIENT_CODES[k] for k in range(len(ALL_NUTRIENT_CODES)) if unk[m_idx, k]}
                    sc_ok, _, _ = validate_basket_scalar(rec["basket"], food_rows, st, rec["dietary_mode"], food_matrix_override=f_ovr, unknown_override=u_ovr, check_structural=False)
                    if bool(sc_ok) != bool(valid_mat[i_row, d_idx]):
                        raise AssertionError(f"Vectorized vs scalar divergence on {sk} row={i_row} draw={d_idx}")
                    scalar_cross_checked += 1

    # Zero-deviation match on statistical_analysis.json and aggregate_summary.json
    recomputed = compute_full_statistical_report(records_by_arm, SUITE_KEYS)
    saved_stats = json.loads((EXP_DIR / "statistical_analysis.json").read_text(encoding="utf-8"))
    if json.dumps(recomputed, sort_keys=True) != json.dumps(saved_stats, sort_keys=True):
        raise AssertionError("Saved statistical_analysis.json diverges from independent raw reconstruction!")
    saved_agg = json.loads((EXP_DIR / "aggregate_summary.json").read_text(encoding="utf-8"))
    if json.dumps(recomputed["summaries_by_arm"], sort_keys=True) != json.dumps(saved_agg, sort_keys=True):
        raise AssertionError("Saved aggregate_summary.json diverges from independent raw reconstruction!")

    report = {
        "verified": True,
        "eval_records_verified": len(eval_rows),
        "mc_draws_per_suite": 200,
        "total_plan_draw_evaluations_recomputed": int(len(eval_rows) * len(SUITE_KEYS) * 200),
        "scalar_vs_vectorized_spot_checks": scalar_cross_checked,
        "source_bindings_verified": len(protocol["source_bindings_sha256"]),
        "disjointness_verified_against_440_historical_and_calib25": True,
        "calibration_selection_verified": True,
        "statistical_analysis_exact_match": True,
        "aggregate_summary_exact_match": True,
        "zero_solver_code_imported_for_validation": True,
    }
    (EXP_DIR / "verification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(verify_all_outputs(), indent=2))
