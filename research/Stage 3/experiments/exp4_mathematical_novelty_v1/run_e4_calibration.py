"""Development-only E4 Calibration Runner & Independent Verifier (N_calib = 25, 75 instances).

Strictly reads ONLY calib_cases_LOCAL.json and calib_perturbations_LOCAL.npz.
NEVER reads eval_cases_LOCAL.json or eval_perturbations_LOCAL.npz.
"""
from __future__ import annotations

import hashlib
import json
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
import e4_cohort  # noqa: E402
import e4_independent as ind  # noqa: E402
import e4_solvers  # noqa: E402

MODES = ("pure_vegetarian", "veg_nonveg_combo", "pure_non_vegetarian")
SUITE_KEYS = (
    "U1_food_scale_mc__5pct",
    "U1_food_scale_mc__10pct",
    "U2_independent_cell_mc__5pct",
    "U2_independent_cell_mc__10pct",
    "U3_atwater_coherent_mc__5pct",
    "U3_atwater_coherent_mc__10pct",
)
# Full symmetric E2-parity penalty grid x prespecified severity pairs for Arm E
ARM_E_SEVERITIES = ((0.025, 0.025), (0.045, 0.050), (0.045, 0.080))
ARM_E_LAMBDAS = (20.0, 50.0, 100.0)
ARM_E_ETAS = (0.10, 0.25)

# Arm G quality-cap grid & matched-total-budget splits tested strictly on dev N_calib=25
ARM_G_DELTAS = (0.05, 0.10, 0.20)
ARM_G_TOTAL_SPLITS = (
    ("split_1p5_3p5", 1.5, 3.5),
    ("split_2p0_3p0", 2.0, 3.0),
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_food_catalog() -> tuple[list[s3.FoodItem], list[dict[str, Any]], list[str]]:
    cat_path = REPO_ROOT / "Stage 3/food_composition_cooked_sourced.json"
    raw_rows = sorted(json.loads(cat_path.read_text(encoding="utf-8")), key=lambda r: str(r["food_id"]))
    foods = s3.load_food_database()
    fids = [str(r["food_id"]) for r in raw_rows]
    return foods, raw_rows, fids


def _evaluate_and_verify_config_rows(
    rows: list[dict[str, Any]],
    short_arm: str,
    cfg: Mapping[str, Any],
    food_rows: list[dict[str, Any]],
    fids_sorted: Sequence[str],
    npz: Any,
    case_map: Mapping[int, Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    F_nom = npz["F_nom"]
    fid_to_col = {fid: i for i, fid in enumerate(fids_sorted)}
    n = len(rows)
    m = len(fids_sorted)
    q_mat = np.zeros((n, m), dtype=np.int64)
    nom_valid = np.zeros(n, dtype=bool)
    s2_list: list[dict[str, Any]] = []
    ver_failures: list[str] = []

    for idx, rec in enumerate(rows):
        st = case_map[int(rec["SEQN"])]["stage2_input"]
        s2_list.append(st)
        try:
            ver = ind.verify_arm_record_independently(
                rec,
                short_arm,
                food_rows,
                st,
                rec["dietary_mode"],
                lam=float(cfg.get("lambda_base", 100.0)),
                eta=float(cfg.get("eta", 0.25)),
                arm_e_energy_rho=float(cfg.get("arm_e_energy_rho", 0.045)),
                arm_e_other_rho=float(cfg.get("arm_e_other_rho", 0.050)),
            )
        except Exception as exc:
            ver_failures.append(f"SEQN={rec['SEQN']},mode={rec['dietary_mode']}:{exc}")
            ver = {"nominal_valid": False}

        ok = bool(ver.get("nominal_valid"))
        rec["independent_nominal_valid"] = ok
        rec["independent_objective_a"] = ver.get("objective_a")
        rec["independent_objective"] = ver.get("independent_objective")
        rec["canonical_rows_checked"] = ver.get("canonical_rows_checked")
        rec["rho_min_u1"] = ver.get("rho_min_u1")
        rec["rho_min_u2"] = ver.get("rho_min_u2")
        rec["l1_target_error"] = ver.get("l1_target_error")
        rec["survival_rates"] = {}

        if ok:
            nom_valid[idx] = True
            for item in rec["basket"]:
                q_mat[idx, fid_to_col[str(item["food_id"])]] = int(item["quantity"])

    for sk in SUITE_KEYS:
        _, surv = ind.evaluate_baskets_vectorized(q_mat, s2_list, nom_valid, npz[sk])
        for idx, rec in enumerate(rows):
            rec["survival_rates"][sk] = round(float(surv[idx]), 6)

    audit = {
        "records_checked": n,
        "valid_records_checked": int(nom_valid.sum()),
        "verification_failures": ver_failures,
        "all_passed": len(ver_failures) == 0,
    }
    return rows, audit


def _summarize_config(rows: Sequence[Mapping[str, Any]], cfg: Mapping[str, Any]) -> dict[str, Any]:
    seqns = sorted({int(r["SEQN"]) for r in rows})
    by_p: dict[int, list[Mapping[str, Any]]] = {s: [] for s in seqns}
    for r in rows:
        by_p[int(r["SEQN"])].append(r)

    nom_valid_cnt = sum(1 for r in rows if r["independent_nominal_valid"])
    nom_p_rates = [float(np.mean([1.0 if r["independent_nominal_valid"] else 0.0 for r in by_p[s]])) for s in seqns]

    outcomes: dict[str, int] = {}
    for r in rows:
        lbl = str(r["solver_outcome_label"])
        outcomes[lbl] = outcomes.get(lbl, 0) + 1

    uncond_surv: dict[str, float] = {}
    cond_surv: dict[str, float | None] = {}
    for sk in SUITE_KEYS:
        p_uncond = [float(np.mean([float(r["survival_rates"][sk]) for r in by_p[s]])) for s in seqns]
        uncond_surv[sk] = round(float(np.mean(p_uncond)), 6)
        valid_vals = [float(r["survival_rates"][sk]) for r in rows if r["independent_nominal_valid"]]
        cond_surv[sk] = round(float(np.mean(valid_vals)), 6) if valid_vals else None

    rho_u1 = [float(r["rho_min_u1"]) for r in rows if r["independent_nominal_valid"] and r["rho_min_u1"] is not None]
    rho_u2 = [float(r["rho_min_u2"]) for r in rows if r["independent_nominal_valid"] and r["rho_min_u2"] is not None]
    l1_errs = [float(r["l1_target_error"]) for r in rows if r["independent_nominal_valid"] and r["l1_target_error"] is not None]
    sol_objs = [float(r["solver_objective"]) for r in rows if r["independent_nominal_valid"] and r.get("solver_objective") is not None]
    nom_a_objs = [float(r["independent_objective_a"]) for r in rows if r["independent_nominal_valid"] and r.get("independent_objective_a") is not None]
    solve_walls = [float(r["solve_wall_ms"]) for r in rows]
    tot_walls = [float(r.get("total_solver_wall_ms_including_ref", r["solve_wall_ms"])) for r in rows]
    gaps = [float(r["mip_gap"]) for r in rows if r.get("mip_gap") is not None]

    ref_opt_counts: dict[str, int] = {}
    for r in rows:
        st = r.get("reference_optimality_status")
        if st:
            ref_opt_counts[str(st)] = ref_opt_counts.get(str(st), 0) + 1

    return {
        "candidate_id": cfg["candidate_id"],
        "arm_id": cfg["arm_id"],
        "short_arm": cfg["short_arm"],
        "params": {
            k: cfg.get(k)
            for k in (
                "lambda_base",
                "eta",
                "arm_e_energy_rho",
                "arm_e_other_rho",
                "delta",
                "budget_mode",
                "time_limit_sec",
                "reference_time_limit_sec",
            )
            if cfg.get(k) is not None
        },
        "n_participants": len(seqns),
        "n_instances": len(rows),
        "nominal_valid_count": nom_valid_cnt,
        "nominal_valid_rate_participant_avg": round(float(np.mean(nom_p_rates)), 6),
        "solver_outcome_counts": dict(sorted(outcomes.items())),
        "unconditional_survival_participant_avg": uncond_surv,
        "conditional_valid_survival_instance_avg": cond_surv,
        "conditional_rho_min_u1_mean": round(float(np.mean(rho_u1)), 6) if rho_u1 else None,
        "conditional_rho_min_u2_mean": round(float(np.mean(rho_u2)), 6) if rho_u2 else None,
        "conditional_l1_target_error_mean": round(float(np.mean(l1_errs)), 6) if l1_errs else None,
        "conditional_solver_objective_mean": round(float(np.mean(sol_objs)), 6) if sol_objs else None,
        "conditional_nominal_objective_a_mean": round(float(np.mean(nom_a_objs)), 6) if nom_a_objs else None,
        "actual_milp_calls": sum(int(r.get("milp_call_count", 1)) for r in rows),
        "reused_reference_calls": sum(1 for r in rows if r.get("reference_reused")),
        "mean_solve_wall_ms": round(float(np.mean(solve_walls)), 3),
        "median_solve_wall_ms": round(float(np.median(solve_walls)), 3),
        "mean_total_solver_wall_ms_incl_ref": round(float(np.mean(tot_walls)), 3),
        "mean_mip_gap_when_reported": round(float(np.mean(gaps)), 6) if gaps else None,
        "reference_optimality_status_counts": ref_opt_counts or None,
    }


def _select_arm_e_winner(arm_a_valid: int, summaries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    admissible = [c for c in summaries if int(c["nominal_valid_count"]) >= arm_a_valid - 1]
    used_fallback = False
    if not admissible:
        used_fallback = True
        max_nom = max(int(c["nominal_valid_count"]) for c in summaries)
        admissible = [c for c in summaries if int(c["nominal_valid_count"]) == max_nom]

    winner = max(
        admissible,
        key=lambda c: (
            float(c["unconditional_survival_participant_avg"]["U2_independent_cell_mc__10pct"]),
            float(c["unconditional_survival_participant_avg"]["U2_independent_cell_mc__5pct"]),
            float(c["conditional_rho_min_u2_mean"] or -1.0),
            -float(c["params"]["lambda_base"]),
            -float(c["params"]["eta"]),
            -float(c["params"]["arm_e_other_rho"]),
            -float(c["params"]["arm_e_energy_rho"]),
        ),
    )
    return {
        "used_fallback_rule": used_fallback,
        "arm_a_calib_nominal_valid": arm_a_valid,
        "admissible_candidate_ids": [c["candidate_id"] for c in admissible],
        "selected_candidate_id": winner["candidate_id"],
        "selected_params": winner["params"],
        "rejected_candidate_reasons": {
            c["candidate_id"]: (
                "below_nominal_admissibility_threshold"
                if c["candidate_id"] not in {x["candidate_id"] for x in admissible}
                else ("selected" if c["candidate_id"] == winner["candidate_id"] else "lower_dev_u2_selection_score")
            )
            for c in summaries
        },
    }


def _select_arm_g_winner(arm_a_valid: int, summaries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    admissible = [c for c in summaries if int(c["nominal_valid_count"]) >= arm_a_valid - 1]
    used_fallback = False
    if not admissible:
        used_fallback = True
        max_nom = max(int(c["nominal_valid_count"]) for c in summaries)
        admissible = [c for c in summaries if int(c["nominal_valid_count"]) == max_nom]

    winner = max(
        admissible,
        key=lambda c: (
            float(c["unconditional_survival_participant_avg"]["U2_independent_cell_mc__10pct"]),
            float(c["unconditional_survival_participant_avg"]["U2_independent_cell_mc__5pct"]),
            float(c["conditional_rho_min_u2_mean"] or -1.0),
            -float(c["params"]["delta"]),
            -float(c["params"]["reference_time_limit_sec"]),
        ),
    )
    return {
        "used_fallback_rule": used_fallback,
        "arm_a_calib_nominal_valid": arm_a_valid,
        "admissible_candidate_ids": [c["candidate_id"] for c in admissible],
        "selected_candidate_id": winner["candidate_id"],
        "selected_params": winner["params"],
        "rejected_candidate_reasons": {
            c["candidate_id"]: (
                "below_nominal_admissibility_threshold"
                if c["candidate_id"] not in {x["candidate_id"] for x in admissible}
                else ("selected" if c["candidate_id"] == winner["candidate_id"] else "lower_dev_u2_selection_score")
            )
            for c in summaries
        },
    }


def main() -> None:
    cohort_rep = e4_cohort.freeze_e4_cohorts_and_perturbations(force=False)
    calib_cases = json.loads((EXP4_LOCAL / "calib_cases_LOCAL.json").read_text(encoding="utf-8"))
    assert len(calib_cases) == 25
    case_map = {int(c["SEQN"]): c for c in calib_cases}
    foods, food_rows, fids = _load_food_catalog()
    npz = np.load(EXP4_LOCAL / "calib_perturbations_LOCAL.npz", allow_pickle=False)

    run_id = "calib_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_local_dir = EXP4_LOCAL / "calibration_runs" / run_id
    run_local_dir.mkdir(parents=True, exist_ok=True)
    run_repo_dir = EXP_DIR / "runs" / run_id
    run_repo_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1: Anchors (all 75 instances, 5.0 s per solve)
    ref_cache_5s: dict[tuple[int, str], dict[str, Any]] = {}
    ref_cache_by_split: dict[str, dict[tuple[int, str], dict[str, Any]]] = {}

    all_records: list[dict[str, Any]] = []
    anchor_summaries: list[dict[str, Any]] = []
    arm_e_summaries: list[dict[str, Any]] = []
    arm_g_per_solve_summaries: list[dict[str, Any]] = []
    arm_g_matched_total_summaries: list[dict[str, Any]] = []
    ver_audits: dict[str, Any] = {}

    def _run_cfg(cfg: Mapping[str, Any], reuse_map: Mapping[tuple[int, str], dict[str, Any]] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        t_cfg0 = time.perf_counter()
        rows: list[dict[str, Any]] = []
        for c in calib_cases:
            seqn = int(c["SEQN"])
            for mode in MODES:
                kw: dict[str, Any] = {
                    "time_limit_sec": float(cfg.get("time_limit_sec", 5.0)),
                    "lambda_base": float(cfg.get("lambda_base", 100.0)),
                    "eta": float(cfg.get("eta", 0.25)),
                    "arm_e_energy_rho": float(cfg.get("arm_e_energy_rho", 0.045)),
                    "arm_e_other_rho": float(cfg.get("arm_e_other_rho", 0.050)),
                    "delta": float(cfg.get("delta", 0.05)),
                    "reference_time_limit_sec": cfg.get("reference_time_limit_sec"),
                    "budget_mode": str(cfg.get("budget_mode", "per_solve_equal")),
                }
                if reuse_map is not None and (seqn, mode) in reuse_map:
                    kw["reference_bundle"] = reuse_map[(seqn, mode)]
                res = e4_solvers.solve_e4_case(c["stage2_input"], foods, mode, cfg["arm_id"], **kw)
                if cfg["candidate_id"] == "anchor_arm_a_5s":
                    rec_copy = dict(res)
                    rec_copy["input_fingerprint"] = e4_solvers.catalog_and_case_fingerprint(
                        c["stage2_input"], foods, mode
                    )
                    ref_cache_5s[(seqn, mode)] = rec_copy
                rows.append(
                    {
                        "split": "calib",
                        "candidate_id": cfg["candidate_id"],
                        "arm_id": cfg["arm_id"],
                        "SEQN": seqn,
                        "dietary_mode": mode,
                        **res,
                    }
                )
        rows, audit = _evaluate_and_verify_config_rows(rows, cfg["short_arm"], cfg, food_rows, fids, npz, case_map)
        assert audit["all_passed"], f"Verification failure in {cfg['candidate_id']}: {audit['verification_failures']}"
        ver_audits[cfg["candidate_id"]] = audit
        summ = _summarize_config(rows, cfg)
        all_records.extend(rows)
        dt_cfg = time.perf_counter() - t_cfg0
        print(
            f"[{cfg['candidate_id']}] valid={summ['nominal_valid_count']}/75 "
            f"U2_10={summ['unconditional_survival_participant_avg']['U2_independent_cell_mc__10pct']:.4f} "
            f"U2_5={summ['unconditional_survival_participant_avg']['U2_independent_cell_mc__5pct']:.4f} "
            f"rho2={summ['conditional_rho_min_u2_mean']} calls={summ['actual_milp_calls']} ({dt_cfg:.1f}s)",
            flush=True,
        )
        return rows, summ

    t_all0 = time.perf_counter()

    # 1. Anchors A, B, C(frozen), D, F, H(frozen)
    anchor_cfgs = [
        {"candidate_id": "anchor_arm_a_5s", "arm_id": "arm_a_nominal_current", "short_arm": "A", "time_limit_sec": 5.0},
        {"candidate_id": "anchor_arm_b_5s", "arm_id": "arm_b_nominal_target_aware", "short_arm": "B", "time_limit_sec": 5.0},
        {"candidate_id": "anchor_arm_c_frozen_5s", "arm_id": "arm_c_margin_aware_robust", "short_arm": "C", "lambda_base": 100.0, "eta": 0.25, "time_limit_sec": 5.0},
        {"candidate_id": "anchor_arm_d_5s", "arm_id": "arm_d_hard_box_4p5kcal_5pctnutr", "short_arm": "D", "time_limit_sec": 5.0},
        {"candidate_id": "anchor_arm_f_5s", "arm_id": "arm_f_hard_u2", "short_arm": "F", "time_limit_sec": 5.0},
        {"candidate_id": "anchor_arm_h_frozen_5s", "arm_id": "arm_h_multitier_without_bottleneck", "short_arm": "H", "lambda_base": 100.0, "eta": 0.25, "time_limit_sec": 5.0},
    ]
    for ac in anchor_cfgs:
        _, summ = _run_cfg(ac)
        anchor_summaries.append(summ)

    arm_a_valid = int(anchor_summaries[0]["nominal_valid_count"])

    # 2. Fair Arm E grid: 3 severities x 6 penalties = 18 configs
    for erho, orho in ARM_E_SEVERITIES:
        etag = f"e{int(round(erho * 1000))}p_o{int(round(orho * 1000))}p"
        for lb in ARM_E_LAMBDAS:
            for et in ARM_E_ETAS:
                cid = f"arm_e_{etag}_lb{int(lb)}_eta{str(et).replace('.', 'p')}"
                cfg = {
                    "candidate_id": cid,
                    "arm_id": "arm_e_single_tier_u2",
                    "short_arm": "E",
                    "lambda_base": lb,
                    "eta": et,
                    "arm_e_energy_rho": erho,
                    "arm_e_other_rho": orho,
                    "time_limit_sec": 5.0,
                }
                _, summ = _run_cfg(cfg)
                arm_e_summaries.append(summ)

    # 3. Arm G Equal Per-Solve (5.0s ref [reused from A with provenance], 5.0s rob)
    for d in ARM_G_DELTAS:
        cid = f"arm_g_per_solve_5s_delta{str(d).replace('.', 'p')}"
        cfg = {
            "candidate_id": cid,
            "arm_id": "arm_g_light_robust_adapted",
            "short_arm": "G",
            "delta": d,
            "time_limit_sec": 5.0,
            "reference_time_limit_sec": 5.0,
            "budget_mode": "per_solve_equal_5s",
        }
        _, summ = _run_cfg(cfg, reuse_map=ref_cache_5s)
        arm_g_per_solve_summaries.append(summ)

    # 4. Arm G Matched Total 5.0s Budget (test two splits cleanly on dev: 1.5s+3.5s and 2.0s+3.0s)
    for split_id, ref_s, rob_s in ARM_G_TOTAL_SPLITS:
        ref_map: dict[tuple[int, str], dict[str, Any]] = {}
        for c in calib_cases:
            seqn = int(c["SEQN"])
            for mode in MODES:
                ref_rec = e4_solvers.solve_e4_arm(
                    c["stage2_input"], foods, mode, "arm_a_nominal_current", time_limit_sec=ref_s
                )
                ref_rec["input_fingerprint"] = e4_solvers.catalog_and_case_fingerprint(
                    c["stage2_input"], foods, mode
                )
                ref_map[(seqn, mode)] = ref_rec
        ref_cache_by_split[split_id] = ref_map

        for d in ARM_G_DELTAS:
            cid = f"arm_g_total5s_{split_id}_delta{str(d).replace('.', 'p')}"
            cfg = {
                "candidate_id": cid,
                "arm_id": "arm_g_light_robust_adapted",
                "short_arm": "G",
                "delta": d,
                "time_limit_sec": rob_s,
                "reference_time_limit_sec": ref_s,
                "budget_mode": f"matched_total_5s_{split_id}",
            }
            # Count one reference solve explicitly on the first delta; reuse on subsequent deltas of same split
            _, summ = _run_cfg(cfg, reuse_map=ref_map)
            if d == ARM_G_DELTAS[0]:
                # Add counted reference calls for exact provenance accounting of split's shared ref solve
                summ["split_shared_reference_calls"] = 75
                summ["split_shared_reference_wall_ms_mean"] = round(
                    float(np.mean([r["solve_wall_ms"] for r in ref_map.values()])), 3
                )
            arm_g_matched_total_summaries.append(summ)

    # Write restricted per-case records JSONL strictly outside Git repo
    calib_jsonl = run_local_dir / "calibration_records_LOCAL.jsonl"
    calib_jsonl.write_text("".join(json.dumps(r, default=str) + "\n" for r in all_records), encoding="utf-8")

    # Apply deterministic selection rules
    sel_e = _select_arm_e_winner(arm_a_valid, arm_e_summaries)
    sel_g_per_solve = _select_arm_g_winner(arm_a_valid, arm_g_per_solve_summaries)
    sel_g_matched = _select_arm_g_winner(arm_a_valid, arm_g_matched_total_summaries)

    total_calib_wall_s = round(time.perf_counter() - t_all0, 2)
    full_calib_results = {
        "experiment_id": "exp4_mathematical_novelty_v1",
        "run_id": run_id,
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "total_wall_seconds": total_calib_wall_s,
        "cohort_scope": "N_calib=25 disjoint development profiles x 3 modes = 75 instances/config (evaluation untouched)",
        "hardware_and_software": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "scipy": scipy.__version__,
            "numpy": np.__version__,
        },
        "arm_c_frozen_unchanged": {"lambda_base": 100.0, "eta": 0.25, "energy_tiers": [0.025, 0.045], "non_energy_tiers": [0.025, 0.050, 0.080], "tier_weights": [0.50, 0.35, 0.15]},
        "arm_h_frozen_ablation_unchanged": {"lambda_base": 100.0, "eta": 0.25, "bottleneck_removed": True},
        "anchors": anchor_summaries,
        "arm_e_candidates": arm_e_summaries,
        "arm_g_per_solve_candidates": arm_g_per_solve_summaries,
        "arm_g_matched_total_candidates": arm_g_matched_total_summaries,
        "selection_decisions": {
            "arm_e": sel_e,
            "arm_g_per_solve_5s": sel_g_per_solve,
            "arm_g_matched_total_5s": sel_g_matched,
        },
        "restricted_records_jsonl": str(calib_jsonl),
        "restricted_records_sha256": sha256_file(calib_jsonl),
    }

    frozen_params = {
        "experiment_id": "exp4_mathematical_novelty_v1",
        "run_id": run_id,
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "arm_c": {"lambda_base": 100.0, "eta": 0.25, "energy_tiers": [0.025, 0.045], "non_energy_tiers": [0.025, 0.050, 0.080], "tier_weights": [0.50, 0.35, 0.15]},
        "arm_e": {**sel_e["selected_params"], "selected_candidate_id": sel_e["selected_candidate_id"], "used_fallback_rule": sel_e["used_fallback_rule"]},
        "arm_g_per_solve_5s": {**sel_g_per_solve["selected_params"], "selected_candidate_id": sel_g_per_solve["selected_candidate_id"], "used_fallback_rule": sel_g_per_solve["used_fallback_rule"]},
        "arm_g_matched_total_5s": {**sel_g_matched["selected_params"], "selected_candidate_id": sel_g_matched["selected_candidate_id"], "used_fallback_rule": sel_g_matched["used_fallback_rule"]},
        "arm_h": {"lambda_base": 100.0, "eta": 0.25, "bottleneck_removed": True},
    }

    ind_report = {
        "experiment_id": "exp4_mathematical_novelty_v1",
        "run_id": run_id,
        "zero_solver_imports_in_oracle": True,
        "total_configurations_verified": len(ver_audits),
        "total_records_verified": sum(v["records_checked"] for v in ver_audits.values()),
        "total_valid_baskets_reconstructed": sum(v["valid_records_checked"] for v in ver_audits.values()),
        "all_checks_passed": all(v["all_passed"] for v in ver_audits.values()),
        "by_config": ver_audits,
    }

    for target_dir in (EXP_DIR, run_repo_dir):
        (target_dir / "Calibration_Results.json").write_text(json.dumps(full_calib_results, indent=2), encoding="utf-8")
        (target_dir / "Frozen_Parameters.json").write_text(json.dumps(frozen_params, indent=2), encoding="utf-8")
        (target_dir / "Independent_Verification_Report.json").write_text(json.dumps(ind_report, indent=2), encoding="utf-8")

    print("[DONE] Calibration & Freezing Complete:", json.dumps(frozen_params, indent=2), flush=True)


if __name__ == "__main__":
    main()
