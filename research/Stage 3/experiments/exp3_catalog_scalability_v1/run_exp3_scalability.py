"""Execute Experiment 3 Development Smoke Check and Full Scalability Benchmark.

Supports:
  --prepare     Verify & build catalogs, experiment_matrix.json, cohorts, and K=200 perturbations.
  --dev-check   Run N_dev=20 smoke benchmark + memory/monotonicity diagnostics (writes dev_records_LOCAL.jsonl).
  --run-full    Run all 5,540 unique MILP calls & 320 structural pre-MILP logs in experiment_matrix.json
                sequentially with per-patient randomized arm order and atomic resume ledger.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
LOCAL_OUT_DIR = Path(
    r"C:\Users\MANI KUMAR\CURRENT\BioNutriGPT_LASI_Restricted_Data\Saved Model\exp3_catalog_scalability_v1_LOCAL"
)
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from exp3_independent_verifier import (  # noqa: E402
    ALL_NUTRIENT_CODES,
    evaluate_vectorized_mc_survival,
    validate_basket_scalar,
)
from exp3_solvers import food_rows_to_food_items, solve_exp3_arm  # noqa: E402


PERT_KEYS = (
    "U1_food_scale_mc__5pct",
    "U1_food_scale_mc__10pct",
    "U2_independent_cell_mc__5pct",
    "U2_independent_cell_mc__10pct",
    "U3_atwater_coherent_mc__5pct",
    "U3_atwater_coherent_mc__10pct",
)


def load_catalogs_and_items() -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[Any]], dict[str, int]]:
    cdir = LOCAL_OUT_DIR / "catalogs"
    meta = json.loads((EXP_DIR / "catalog_metadata_summary.json").read_text(encoding="utf-8"))
    cats_raw: dict[str, list[dict[str, Any]]] = {}
    cats_s3: dict[str, list[Any]] = {}
    for cid in meta["catalogs"].keys():
        rows = json.loads((cdir / f"{cid}.json").read_text(encoding="utf-8"))
        cats_raw[cid] = rows
        cats_s3[cid] = food_rows_to_food_items(rows)
    return cats_raw, cats_s3, {}


def load_perturbation_suite(npz_path: Path) -> tuple[dict[str, int], dict[str, np.ndarray]]:
    data = np.load(npz_path, allow_pickle=False)
    master_fids = [str(x) for x in data["food_ids"].tolist()]
    master_idx = {fid: i for i, fid in enumerate(master_fids)}
    tensors = {k: np.asarray(data[k], dtype=np.float64) for k in PERT_KEYS}
    return master_idx, tensors


def run_condition_block(
    *,
    conditions: list[dict[str, Any]],
    cases_by_cohort: dict[str, list[dict[str, Any]]],
    sub_seqns: set[int],
    cats_raw: dict[str, list[dict[str, Any]]],
    cats_s3: dict[str, list[Any]],
    master_fid_to_idx: dict[str, int],
    pert_tensors: dict[str, np.ndarray],
    out_jsonl: Path,
    arm_order_seed: int = 202611309,
    measure_tracemalloc_every: int = 1,
) -> dict[str, Any]:
    existing_ids: set[str] = set()
    if out_jsonl.exists():
        with out_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    existing_ids.add(str(rec["record_id"]))

    # Pre-filter cohort & dietary pairs cleanly matching experiment_matrix.json
    dietary_modes = ("pure_vegetarian", "veg_nonveg_combo", "pure_non_vegetarian")
    rng_order = np.random.default_rng(arm_order_seed)

    # Group conditions by (block, cohort, catalog, budget, policy, allow_zero_dairy) so arms randomize per-patient
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for cond in conditions:
        if cond["execution_mode"] in ("reused_from_block1_slice", "reused_slice"):
            continue
        gk = (cond["block"], cond["cohort"], cond["catalog"], float(cond["budget_sec"]), cond["policy"], bool(cond["allow_zero_dairy"]))
        grouped.setdefault(gk, []).append(cond)

    completed_new = 0
    total_target = 0
    t_start = time.perf_counter()

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("a", encoding="utf-8", buffering=1) as fh:
        for gk, group_conds in grouped.items():
            block, cohort_key, cat_id, budget_sec, policy, allow_zd = gk
            food_rows = cats_raw[cat_id]
            food_items = cats_s3[cat_id]
            cohort_cases = cases_by_cohort["N_eval_100" if cohort_key in ("N_eval_100", "N_sub_20") else "N_dev_20"]
            if cohort_key == "N_sub_20":
                cohort_cases = [c for c in cohort_cases if int(c["SEQN"]) in sub_seqns]

            # Exact mode subset matching Block 3 specification (fish_excl targets Combo & PNV)
            allowed_modes = (
                ("veg_nonveg_combo", "pure_non_vegetarian")
                if policy == "fish_excl_strict"
                else dietary_modes
            )

            for case in cohort_cases:
                seqn = int(case["SEQN"])
                st2 = case["stage2_input"]
                for mode in allowed_modes:
                    # Per-(patient, mode) randomized arm order
                    perm_conds = list(group_conds)
                    if len(perm_conds) > 1:
                        order = rng_order.permutation(len(perm_conds))
                        perm_conds = [perm_conds[int(i)] for i in order]
                    for arm_order_idx, cond in enumerate(perm_conds):
                        cid = cond["condition_id"]
                        rec_id = f"{cid}__{seqn}__{mode}"
                        total_target += 1
                        if rec_id in existing_ids:
                            continue

                        do_tm = (completed_new % measure_tracemalloc_every == 0)
                        res = solve_exp3_arm(
                            st2,
                            food_rows,
                            food_items,
                            mode,
                            cond["arm_id"],
                            time_limit_sec=float(budget_sec),
                            policy=policy,
                            allow_zero_dairy=bool(allow_zd),
                            measure_tracemalloc=do_tm,
                        )

                        if res["nominal_valid"]:
                            b_idx = [(master_fid_to_idx[str(x["food_id"])], int(x["quantity"])) for x in res["basket"]]
                            mc = evaluate_vectorized_mc_survival(b_idx, st2, pert_tensors)
                        else:
                            mc = {k: 0.0 for k in PERT_KEYS}

                        row_out = {
                            "record_id": rec_id,
                            "condition_id": cid,
                            "block": block,
                            "cohort": cohort_key,
                            "SEQN": seqn,
                            "dietary_mode": mode,
                            "catalog": cat_id,
                            "solver_ready_foods": cond["solver_ready_foods"],
                            "arm_id": cond["arm_id"],
                            "budget_sec": float(budget_sec),
                            "policy": policy,
                            "allow_zero_dairy": bool(allow_zd),
                            "arm_execution_order_idx": int(arm_order_idx),
                            "mc_survival": {k: round(float(v), 6) for k, v in mc.items()},
                            **res,
                        }
                        fh.write(json.dumps(row_out, ensure_ascii=False) + "\n")
                        existing_ids.add(rec_id)
                        completed_new += 1
                        if completed_new % 25 == 0:
                            fh.flush()
                            el = time.perf_counter() - t_start
                            print(f"[progress] +{completed_new} solves in {el:.1f}s (latest={rec_id} outcome={res['solver_outcome_label']})", flush=True)
        fh.flush()

    elapsed = time.perf_counter() - t_start
    return {
        "completed_new_records": completed_new,
        "total_target_records_in_spec": total_target,
        "elapsed_sec": round(elapsed, 3),
        "out_jsonl": str(out_jsonl),
    }


def check_monotonic_feasibility_on_records(
    jsonl_path: Path,
    cats_raw: dict[str, list[dict[str, Any]]],
    cases_by_seqn: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Audit C0 < C1_rep1 < C2_rep1 < C3 < C_max monotonic plan carryover & flag gaps/timeouts cleanly."""
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    nest_chain = ["C0", "C1_rep1", "C2_rep1", "C3", "C_max"]
    by_key: dict[tuple[int, str, str, float, str], dict[str, Any]] = {}
    for r in rows:
        if r.get("policy") == "standard" and r["catalog"] in nest_chain:
            by_key[(int(r["SEQN"]), r["dietary_mode"], r["arm_id"], float(r["budget_sec"]), r["catalog"])] = r

    carryover_checks = 0
    carryover_failures = 0
    non_monotonic_gap_timeouts: list[dict[str, Any]] = []

    keys_pmab = {(s, m, a, b) for (s, m, a, b, _) in by_key.keys()}
    for (s, m, a, b) in sorted(keys_pmab):
        st2 = cases_by_seqn[s]["stage2_input"]
        present = [c for c in nest_chain if (s, m, a, b, c) in by_key]
        for idx in range(len(present) - 1):
            c_small = present[idx]
            c_large = present[idx + 1]
            r_sm = by_key[(s, m, a, b, c_small)]
            r_lg = by_key[(s, m, a, b, c_large)]
            if r_sm["nominal_valid"]:
                carryover_checks += 1
                ok_carry, errs, _ = validate_basket_scalar(r_sm["basket"], cats_raw[c_large], st2, m, check_structural=True)
                if not ok_carry:
                    carryover_failures += 1
                if not r_lg["nominal_valid"]:
                    non_monotonic_gap_timeouts.append({
                        "SEQN": s,
                        "dietary_mode": m,
                        "arm_id": a,
                        "budget_sec": b,
                        "smaller_valid_catalog": c_small,
                        "larger_missed_catalog": c_large,
                        "larger_outcome": r_lg["solver_outcome_label"],
                        "larger_status": r_lg["solver_status_code"],
                        "larger_mip_gap": r_lg["mip_gap"],
                        "classification": "solver_timeout_or_gap_suboptimality",
                    })
    return {
        "carryover_mathematical_checks": carryover_checks,
        "carryover_mathematical_failures": carryover_failures,
        "monotonicity_invariant_holds": (carryover_failures == 0),
        "larger_catalog_timeout_or_gap_regressions": non_monotonic_gap_timeouts,
        "regression_count": len(non_monotonic_gap_timeouts),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--dev-check", action="store_true")
    parser.add_argument("--run-full", action="store_true")
    args = parser.parse_args()

    if args.prepare:
        import exp3_catalog_builder
        import exp3_cohort_and_perturbations
        exp3_catalog_builder.main()
        exp3_cohort_and_perturbations.build_disjoint_cohorts()
        exp3_cohort_and_perturbations.build_and_freeze_perturbations()
        print("Preparation complete.")
        return

    cats_raw, cats_s3, _ = load_catalogs_and_items()
    matrix = json.loads((EXP_DIR / "experiment_matrix.json").read_text(encoding="utf-8"))
    cohort_audit = json.loads((EXP_DIR / "cohort_disjointness_audit.json").read_text(encoding="utf-8"))
    dev_cases = json.loads((LOCAL_OUT_DIR / "dev_cases_LOCAL.json").read_text(encoding="utf-8"))
    eval_cases = json.loads((LOCAL_OUT_DIR / "eval_cases_LOCAL.json").read_text(encoding="utf-8"))
    sub_seqns = set(int(x) for x in cohort_audit["sub_seqns"])

    if args.dev_check:
        m_idx, pert = load_perturbation_suite(LOCAL_OUT_DIR / "perturbations_dev_LOCAL.npz")
        dev_out = LOCAL_OUT_DIR / "dev_records_LOCAL.jsonl"
        if dev_out.exists():
            dev_out.unlink()

        # Select representative dev conditions covering C0, C_indian, C2_rep1, C_max @ 2s, 5s, 10s + dairy_excl_zero_dairy_ok
        dev_conds: list[dict[str, Any]] = []
        for cat in ("C0", "C_indian", "C2_rep1", "C_max"):
            for arm in ("arm_a_nominal_current", "arm_b_nominal_target_aware", "arm_c_exp2_margin_robust"):
                if cat == "C_indian" and arm == "arm_b_nominal_target_aware":
                    continue
                if cat == "C2_rep1" and arm != "arm_c_exp2_margin_robust":
                    continue
                dev_conds.append({
                    "condition_id": f"DEV_{cat}_{arm}_5s",
                    "block": "dev_smoke",
                    "cohort": "N_dev_20",
                    "catalog": cat,
                    "solver_ready_foods": len([r for r in cats_raw[cat] if not r.get("unknown_active_nutrients")]),
                    "arm_id": arm,
                    "budget_sec": 5.0,
                    "policy": "standard",
                    "allow_zero_dairy": False,
                    "execution_mode": "unique_milp",
                })
        # Also test C_max @ 2s, dairy_excl_zero_dairy_ok @ C_max, and dairy_excl_strict @ C0 (structural skip verification)
        dev_conds.append({
            "condition_id": "DEV_dairy_strict_C0_arm_c_5s",
            "block": "dev_smoke_restr",
            "cohort": "N_dev_20",
            "catalog": "C0",
            "solver_ready_foods": len(cats_raw["C0"]) - 6,
            "arm_id": "arm_c_exp2_margin_robust",
            "budget_sec": 5.0,
            "policy": "dairy_excl_strict",
            "allow_zero_dairy": False,
            "execution_mode": "mixed_milp_and_structural_log",
        })
        dev_conds.append({
            "condition_id": "DEV_C_max_arm_c_exp2_margin_robust_2s",
            "block": "dev_smoke_budget",
            "cohort": "N_dev_20",
            "catalog": "C_max",
            "solver_ready_foods": len(cats_raw["C_max"]) - 6,
            "arm_id": "arm_c_exp2_margin_robust",
            "budget_sec": 2.0,
            "policy": "standard",
            "allow_zero_dairy": False,
            "execution_mode": "unique_milp",
        })
        dev_conds.append({
            "condition_id": "DEV_dairy_zd_C_max_arm_c_5s",
            "block": "dev_smoke_restr",
            "cohort": "N_dev_20",
            "catalog": "C_max",
            "solver_ready_foods": len(cats_raw["C_max"]) - 6,
            "arm_id": "arm_c_exp2_margin_robust",
            "budget_sec": 5.0,
            "policy": "dairy_excl_zero_dairy_ok",
            "allow_zero_dairy": True,
            "execution_mode": "unique_milp",
        })

        summary = run_condition_block(
            conditions=dev_conds,
            cases_by_cohort={"N_dev_20": dev_cases},
            sub_seqns=sub_seqns,
            cats_raw=cats_raw,
            cats_s3=cats_s3,
            master_fid_to_idx=m_idx,
            pert_tensors=pert,
            out_jsonl=dev_out,
        )
        mono = check_monotonic_feasibility_on_records(
            dev_out, cats_raw, {int(c["SEQN"]): c for c in dev_cases}
        )
        # Summarize dev timing & outcome stats
        rows = [json.loads(line) for line in dev_out.read_text(encoding="utf-8").splitlines() if line.strip()]
        by_cid: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            by_cid.setdefault(r["condition_id"], []).append(r)
        diag = {
            "dev_run": summary,
            "monotonic_invariance": mono,
            "by_condition": {
                cid: {
                    "n": len(lst),
                    "valid": sum(1 for x in lst if x["nominal_valid"]),
                    "hit_timeout": sum(1 for x in lst if x["hit_budget_timeout"]),
                    "mean_wall_ms": round(float(np.mean([x["solve_wall_ms"] for x in lst])), 2),
                    "p95_wall_ms": round(float(np.percentile([x["solve_wall_ms"] for x in lst], 95)), 2),
                    "max_vars": max(x["variable_count"] for x in lst),
                    "max_bin_vars": max(x["binary_variable_count"] for x in lst),
                    "mean_u2_pm10": round(float(np.mean([x["mc_survival"]["U2_independent_cell_mc__10pct"] for x in lst])), 4),
                }
                for cid, lst in by_cid.items()
            },
        }
        (EXP_DIR / "dev_smoke_summary.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
        print("DEV CHECK COMPLETE:", json.dumps(diag, indent=2))
        return

    if args.run_full:
        m_idx, pert = load_perturbation_suite(LOCAL_OUT_DIR / "perturbations_eval_LOCAL.npz")
        eval_out = LOCAL_OUT_DIR / "eval_records_LOCAL.jsonl"
        summary = run_condition_block(
            conditions=matrix["conditions"],
            cases_by_cohort={"N_eval_100": eval_cases},
            sub_seqns=sub_seqns,
            cats_raw=cats_raw,
            cats_s3=cats_s3,
            master_fid_to_idx=m_idx,
            pert_tensors=pert,
            out_jsonl=eval_out,
        )
        mono = check_monotonic_feasibility_on_records(
            eval_out, cats_raw, {int(c["SEQN"]): c for c in eval_cases}
        )
        full_diag = {"full_run": summary, "monotonic_invariance": mono}
        (EXP_DIR / "full_execution_summary.json").write_text(json.dumps(full_diag, indent=2), encoding="utf-8")
        print("FULL BENCHMARK COMPLETE:", json.dumps(full_diag, indent=2))


if __name__ == "__main__":
    main()
