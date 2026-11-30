"""Statistical & Scalability Analyzer for Experiment 3 (exp3_catalog_scalability_v1).

Computes exact condition summaries (never double-counting reused slices),
participant-cluster percentile bootstrap 95% CIs (10,000 draws),
two-sided paired mean sign-flip permutation tests (10,000 draws),
full-precision Wilcoxon signed-rank & exact sign p-values,
Holm-Bonferroni adjusted S1 (m=6) and S2 (m=2) confirmatory families,
and strictly separated exploratory scaling, replicate, and C_indian tables.
"""
from __future__ import annotations

import collections
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest, wilcoxon

EXP_DIR = Path(__file__).resolve().parent
LOCAL_OUT_DIR = Path(
    r"C:\Users\MANI KUMAR\CURRENT\BioNutriGPT_LASI_Restricted_Data\Saved Model\exp3_catalog_scalability_v1_LOCAL"
)

BOOT_SEED = 202611308
N_BOOT = 10_000
N_PERM = 10_000

PERT_KEYS = (
    "U1_food_scale_mc__5pct",
    "U1_food_scale_mc__10pct",
    "U2_independent_cell_mc__5pct",
    "U2_independent_cell_mc__10pct",
    "U3_atwater_coherent_mc__5pct",
    "U3_atwater_coherent_mc__10pct",
)


def paired_inference(
    p_a: np.ndarray,
    p_b: np.ndarray,
    rng: np.random.Generator,
    *,
    label: str,
    endpoint: str,
    contrast_name: str,
    n_participants: int,
) -> dict[str, Any]:
    """Paired inference on participant-level averages: contrast = B - A."""
    diff = np.asarray(p_b, dtype=np.float64) - np.asarray(p_a, dtype=np.float64)
    n = len(diff)
    assert n == n_participants
    mean_a = float(np.mean(p_a))
    mean_b = float(np.mean(p_b))
    mean_diff = float(np.mean(diff))

    idx = rng.integers(0, n, size=(N_BOOT, n))
    boot_means = np.mean(diff[idx], axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    # Paired exact mean sign-flip permutation test
    signs = rng.choice([-1.0, 1.0], size=(N_PERM, n))
    perm_means = np.mean(signs * diff[None, :], axis=1)
    perm_p = float((1.0 + np.sum(np.abs(perm_means) >= abs(mean_diff) - 1e-12)) / (N_PERM + 1.0))

    nz = diff[np.abs(diff) > 1e-12]
    n_pos = int(np.sum(nz > 0))
    n_neg = int(np.sum(nz < 0))
    if len(nz) > 0:
        w_stat, w_p = wilcoxon(nz, alternative="two-sided", method="auto")
        s_p = float(binomtest(n_pos, n_pos + n_neg, 0.5, alternative="two-sided").pvalue)
        w_stat_val = float(w_stat)
        w_p_val = float(w_p)
    else:
        w_stat_val = 0.0
        w_p_val = 1.0
        s_p = 1.0

    return {
        "label": label,
        "endpoint": endpoint,
        "contrast": contrast_name,
        "n_participants": n,
        "mean_group_a": round(mean_a, 6),
        "mean_group_b": round(mean_b, 6),
        "mean_diff_b_minus_a": round(mean_diff, 6),
        "cluster_bootstrap_95ci": [round(float(ci_lo), 6), round(float(ci_hi), 6)],
        "perm_two_sided_p": float(perm_p),
        "wilcoxon_stat_non_primary": w_stat_val,
        "wilcoxon_p_non_primary": float(w_p_val),
        "exact_sign_p_non_primary": float(s_p),
        "positive_participants": n_pos,
        "negative_participants": n_neg,
        "zero_diff_participants": int(n - len(nz)),
    }


def apply_holm_bonferroni(items: list[dict[str, Any]], alpha: float = 0.05) -> list[dict[str, Any]]:
    m = len(items)
    order = sorted(range(m), key=lambda i: items[i]["perm_two_sided_p"])
    adj = [0.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        raw_p = items[orig_idx]["perm_two_sided_p"]
        candidate = min(1.0, (m - rank) * raw_p)
        running_max = max(running_max, candidate)
        adj[orig_idx] = running_max
    for i, it in enumerate(items):
        it["holm_adjusted_p"] = float(adj[i])
        it["significant_holm_alpha_0p05"] = bool(adj[i] < alpha)
    return items


def summarize_condition_rows(rows: list[dict[str, Any]], cond_meta: dict[str, Any]) -> dict[str, Any]:
    n = len(rows)
    outcomes = collections.Counter(r["solver_outcome_label"] for r in rows)
    valid_rows = [r for r in rows if r["nominal_valid"]]
    walls = [float(r["solve_wall_ms"]) for r in rows]
    cpus = [float(r["solve_cpu_ms"]) for r in rows]
    ver_ms = [float(r["time_to_verified_solution_ms"]) for r in rows]
    gaps = [float(r["mip_gap"]) for r in rows if r.get("mip_gap") is not None]
    tm_mbs = [float(r["tracemalloc_peak_mb"]) for r in rows if r.get("tracemalloc_peak_mb") is not None]
    ws_mbs = [float(r["process_peak_working_set_mb"]) for r in rows if r.get("process_peak_working_set_mb") is not None]
    r1s = [float(r["rho_min_u1"]) for r in valid_rows if r.get("rho_min_u1") is not None]
    r2s = [float(r["rho_min_u2"]) for r in valid_rows if r.get("rho_min_u2") is not None]
    l1s = [float(r["l1_target_error"]) for r in valid_rows if r.get("l1_target_error") is not None]

    mc_means = {
        k: round(float(np.mean([float(r["mc_survival"][k]) for r in rows])), 6) if n else 0.0
        for k in PERT_KEYS
    }

    return {
        "condition_id": cond_meta["condition_id"],
        "block": cond_meta["block"],
        "cohort": cond_meta["cohort"],
        "catalog": cond_meta["catalog"],
        "solver_ready_foods": cond_meta["solver_ready_foods"],
        "arm_id": cond_meta["arm_id"],
        "budget_sec": cond_meta["budget_sec"],
        "policy": cond_meta["policy"],
        "allow_zero_dairy": cond_meta["allow_zero_dairy"],
        "execution_mode": cond_meta["execution_mode"],
        "reused_from": cond_meta["reused_from"],
        "n_pairs_evaluated": n,
        "nominal_valid_count": len(valid_rows),
        "nominal_valid_rate": round(len(valid_rows) / n, 6) if n else 0.0,
        "outcome_counts": dict(sorted(outcomes.items())),
        "hit_budget_timeout_count": sum(1 for r in rows if r.get("hit_budget_timeout")),
        "hit_budget_timeout_rate": round(sum(1 for r in rows if r.get("hit_budget_timeout")) / n, 6) if n else 0.0,
        "timeout_without_incumbent_count": sum(1 for r in rows if r.get("timeout_without_incumbent")),
        "variable_count": int(max((r["variable_count"] for r in rows), default=0)),
        "binary_variable_count": int(max((r["binary_variable_count"] for r in rows), default=0)),
        "integer_serving_variable_count": int(max((r["integer_serving_variable_count"] for r in rows), default=0)),
        "continuous_variable_count": int(max((r["continuous_variable_count"] for r in rows), default=0)),
        "constraint_count": int(max((r["constraint_count"] for r in rows), default=0)),
        "solve_wall_ms_mean": round(float(np.mean(walls)), 3) if walls else 0.0,
        "solve_wall_ms_median": round(float(np.median(walls)), 3) if walls else 0.0,
        "solve_wall_ms_p95": round(float(np.percentile(walls, 95)), 3) if walls else 0.0,
        "solve_cpu_ms_mean": round(float(np.mean(cpus)), 3) if cpus else 0.0,
        "time_to_verified_solution_ms_mean": round(float(np.mean(ver_ms)), 3) if ver_ms else 0.0,
        "time_to_verified_solution_ms_p95": round(float(np.percentile(ver_ms, 95)), 3) if ver_ms else 0.0,
        "mip_gap_median": round(float(np.median(gaps)), 6) if gaps else None,
        "mip_gap_p95": round(float(np.percentile(gaps, 95)), 6) if gaps else None,
        "tracemalloc_peak_mb_mean": round(float(np.mean(tm_mbs)), 4) if tm_mbs else None,
        "tracemalloc_peak_mb_max": round(float(np.max(tm_mbs)), 4) if tm_mbs else None,
        "process_peak_working_set_mb_max": round(float(np.max(ws_mbs)), 4) if ws_mbs else None,
        "conditional_rho_min_u1_mean": round(float(np.mean(r1s)), 6) if r1s else None,
        "conditional_rho_min_u2_mean": round(float(np.mean(r2s)), 6) if r2s else None,
        "conditional_rho_min_u2_median": round(float(np.median(r2s)), 6) if r2s else None,
        "conditional_l1_target_error_mean": round(float(np.mean(l1s)), 6) if l1s else None,
        "unconditional_mc_survival": mc_means,
    }


def participant_cluster_vectors(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    metric_fn,
    expected_seqns: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Average metric per SEQN in identical sorted SEQN order."""
    by_s_a = collections.defaultdict(list)
    by_s_b = collections.defaultdict(list)
    for r in rows_a:
        by_s_a[int(r["SEQN"])].append(float(metric_fn(r)))
    for r in rows_b:
        by_s_b[int(r["SEQN"])].append(float(metric_fn(r)))
    vec_a = np.asarray([np.mean(by_s_a[s]) for s in expected_seqns], dtype=np.float64)
    vec_b = np.asarray([np.mean(by_s_b[s]) for s in expected_seqns], dtype=np.float64)
    return vec_a, vec_b


def main() -> None:
    matrix = json.loads((EXP_DIR / "experiment_matrix.json").read_text(encoding="utf-8"))
    cohort_audit = json.loads((EXP_DIR / "cohort_disjointness_audit.json").read_text(encoding="utf-8"))
    eval_seqns = sorted(int(x) for x in cohort_audit["eval_seqns"])
    sub_seqns = sorted(int(x) for x in cohort_audit["sub_seqns"])
    sub_set = set(sub_seqns)

    eval_path = LOCAL_OUT_DIR / "eval_records_LOCAL.jsonl"
    raw_rows = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_cond: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in raw_rows:
        by_cond[r["condition_id"]].append(r)

    def resolve_cond_rows(cond: dict[str, Any]) -> list[dict[str, Any]]:
        if cond["execution_mode"] in ("reused_from_block1_slice", "reused_slice"):
            src = by_cond[cond["reused_from"]]
            if cond["cohort"] == "N_sub_20":
                return [r for r in src if int(r["SEQN"]) in sub_set]
            return list(src)
        return list(by_cond[cond["condition_id"]])

    resolved_rows: dict[str, list[dict[str, Any]]] = {}
    summaries: dict[str, dict[str, Any]] = {}
    for cond in matrix["conditions"]:
        rlist = resolve_cond_rows(cond)
        resolved_rows[cond["condition_id"]] = rlist
        summaries[cond["condition_id"]] = summarize_condition_rows(rlist, cond)

    rng = np.random.default_rng(BOOT_SEED)
    u2_10 = lambda r: float(r["mc_survival"]["U2_independent_cell_mc__10pct"])  # noqa: E731
    u3_10 = lambda r: float(r["mc_survival"]["U3_atwater_coherent_mc__10pct"])  # noqa: E731
    nom_v = lambda r: 1.0 if r["nominal_valid"] else 0.0  # noqa: E731

    # 1. Primary Confirmatory Endpoint (N_eval=100)
    va, vb = participant_cluster_vectors(
        resolved_rows["B1_C0_arm_c_exp2_margin_robust_5s"],
        resolved_rows["B1_C_max_arm_c_exp2_margin_robust_5s"],
        u2_10,
        eval_seqns,
    )
    primary = paired_inference(
        va, vb, rng,
        label="Primary_ArmC_Cmax_vs_C0_U2pm10",
        endpoint="U2_pm10_mc_survival",
        contrast_name="Arm C @ C_max minus Arm C @ C0 (5.0s, N_eval=100)",
        n_participants=100,
    )

    # 2. Secondary Family S1 (N_eval=100, Holm m=6)
    s1_specs = [
        ("S1_1_ArmC_vs_ArmA_Cmax_U2pm10", "B1_C_max_arm_a_nominal_current_5s", "B1_C_max_arm_c_exp2_margin_robust_5s", u2_10, "U2_pm10_mc_survival", "Arm C minus Arm A @ C_max (U2 +/-10%)"),
        ("S1_2_ArmC_vs_ArmA_Cmax_NomValid", "B1_C_max_arm_a_nominal_current_5s", "B1_C_max_arm_c_exp2_margin_robust_5s", nom_v, "nominal_valid_rate", "Arm C minus Arm A @ C_max (Nominal Valid)"),
        ("S1_3_ArmC_Cmax_vs_C0_NomValid", "B1_C0_arm_c_exp2_margin_robust_5s", "B1_C_max_arm_c_exp2_margin_robust_5s", nom_v, "nominal_valid_rate", "Arm C @ C_max minus C0 (Nominal Valid)"),
        ("S1_4_ArmA_Cmax_vs_C0_U2pm10", "B1_C0_arm_a_nominal_current_5s", "B1_C_max_arm_a_nominal_current_5s", u2_10, "U2_pm10_mc_survival", "Arm A @ C_max minus C0 (U2 +/-10%)"),
        ("S1_5_ArmA_Cmax_vs_C0_NomValid", "B1_C0_arm_a_nominal_current_5s", "B1_C_max_arm_a_nominal_current_5s", nom_v, "nominal_valid_rate", "Arm A @ C_max minus C0 (Nominal Valid)"),
        ("S1_6_ArmB_Cmax_vs_C0_U2pm10", "B1_C0_arm_b_nominal_target_aware_5s", "B1_C_max_arm_b_nominal_target_aware_5s", u2_10, "U2_pm10_mc_survival", "Arm B @ C_max minus C0 (U2 +/-10%)"),
    ]
    s1_results = []
    for lbl, ca, cb, mfn, ep, cname in s1_specs:
        pa, pb = participant_cluster_vectors(resolved_rows[ca], resolved_rows[cb], mfn, eval_seqns)
        s1_results.append(paired_inference(pa, pb, rng, label=lbl, endpoint=ep, contrast_name=cname, n_participants=100))
    s1_results = apply_holm_bonferroni(s1_results, alpha=0.05)

    # 3. Secondary Family S2 (Block 3 Restrictions on N_sub=20, Holm m=2)
    s2_specs = [
        ("S2_1_DairyExclZeroOK_ArmC_Cmax_vs_C0", "B3_dairy_excl_zero_dairy_ok_C0_arm_c_exp2_margin_robust_5s", "B3_dairy_excl_zero_dairy_ok_C_max_arm_c_exp2_margin_robust_5s", nom_v, "nominal_valid_rate", "Dairy Excl (allow_zero_dairy=True): Arm C @ C_max minus C0"),
        ("S2_2_FishExcl_ArmC_Cmax_vs_C0", "B3_fish_excl_strict_C0_arm_c_exp2_margin_robust_5s", "B3_fish_excl_strict_C_max_arm_c_exp2_margin_robust_5s", nom_v, "nominal_valid_rate", "Fish Excl: Arm C @ C_max minus C0"),
    ]
    s2_results = []
    for lbl, ca, cb, mfn, ep, cname in s2_specs:
        pa, pb = participant_cluster_vectors(resolved_rows[ca], resolved_rows[cb], mfn, sub_seqns)
        s2_results.append(paired_inference(pa, pb, rng, label=lbl, endpoint=ep, contrast_name=cname, n_participants=20))
    s2_results = apply_holm_bonferroni(s2_results, alpha=0.05)

    # 4. Strictly Exploratory Contrasts (Composition replicates, Block 4 C_indian, U3 +/-10%)
    exploratory_specs = [
        ("EXP_U3pm10_ArmC_Cmax_vs_C0_Neval", "B1_C0_arm_c_exp2_margin_robust_5s", "B1_C_max_arm_c_exp2_margin_robust_5s", u3_10, eval_seqns, "U3_pm10_mc_survival", "Exploratory: Arm C @ C_max - C0 (U3 +/-10%)"),
        ("EXP_Block4_ArmC_Cindian_vs_C0_U2pm10", "B4_C0_arm_c_exp2_margin_robust_5s", "B4_C_indian_arm_c_exp2_margin_robust_5s", u2_10, sub_seqns, "U2_pm10_mc_survival", "Exploratory Block 4: Arm C @ C_indian - C0 (N_sub=20)"),
        ("EXP_Block4_ArmC_Cindian_vs_C0_NomValid", "B4_C0_arm_c_exp2_margin_robust_5s", "B4_C_indian_arm_c_exp2_margin_robust_5s", nom_v, sub_seqns, "nominal_valid_rate", "Exploratory Block 4: Arm C @ C_indian - C0 Nominal Valid (N_sub=20)"),
        ("EXP_Block4_ArmA_Cindian_vs_C0_U2pm10", "B4_C0_arm_a_nominal_current_5s", "B4_C_indian_arm_a_nominal_current_5s", u2_10, sub_seqns, "U2_pm10_mc_survival", "Exploratory Block 4: Arm A @ C_indian - C0 (N_sub=20)"),
        ("EXP_Block2b_Rep2_vs_Rep1_100_ArmC_U2pm10", "B2b_C1_rep1_arm_c_exp2_margin_robust_5s", "B2b_C1_rep2_arm_c_exp2_margin_robust_5s", u2_10, sub_seqns, "U2_pm10_mc_survival", "Exploratory Block 2b: Arm C @ C1_rep2 - C1_rep1 (N_sub=20)"),
        ("EXP_Block2b_Rep2_vs_Rep1_250_ArmC_U2pm10", "B2b_C2_rep1_arm_c_exp2_margin_robust_5s", "B2b_C2_rep2_arm_c_exp2_margin_robust_5s", u2_10, sub_seqns, "U2_pm10_mc_survival", "Exploratory Block 2b: Arm C @ C2_rep2 - C2_rep1 (N_sub=20)"),
    ]
    exploratory_results = []
    for lbl, ca, cb, mfn, seq_list, ep, cname in exploratory_specs:
        pa, pb = participant_cluster_vectors(resolved_rows[ca], resolved_rows[cb], mfn, seq_list)
        exploratory_results.append(paired_inference(pa, pb, rng, label=lbl, endpoint=ep, contrast_name=cname, n_participants=len(seq_list)))

    # 5. Dietary mode breakdown for Block 1
    by_mode: dict[str, dict[str, Any]] = {}
    for cid in [c["condition_id"] for c in matrix["conditions"] if c["block"] == "block1_confirmatory_scaling"]:
        rlist = resolved_rows[cid]
        by_mode[cid] = {}
        for mode in ("pure_vegetarian", "veg_nonveg_combo", "pure_non_vegetarian"):
            subm = [r for r in rlist if r["dietary_mode"] == mode]
            by_mode[cid][mode] = {
                "n": len(subm),
                "nominal_valid_rate": round(sum(1 for x in subm if x["nominal_valid"]) / len(subm), 6),
                "mean_u2_pm10": round(float(np.mean([float(x["mc_survival"]["U2_independent_cell_mc__10pct"]) for x in subm])), 6),
                "mean_wall_ms": round(float(np.mean([float(x["solve_wall_ms"]) for x in subm])), 2),
                "timeout_rate": round(sum(1 for x in subm if x["hit_budget_timeout"]) / len(subm), 6),
            }

    agg_out = {
        "experiment_id": "exp3_catalog_scalability_v1",
        "unique_milp_records_loaded": len(raw_rows),
        "condition_summaries": summaries,
        "block1_dietary_mode_breakdown": by_mode,
    }
    stat_out = {
        "experiment_id": "exp3_catalog_scalability_v1",
        "bootstrap_draws": N_BOOT,
        "permutation_draws": N_PERM,
        "inference_seed": BOOT_SEED,
        "primary_confirmatory": primary,
        "secondary_family_S1_holm_m6": s1_results,
        "secondary_family_S2_holm_m2": s2_results,
        "exploratory_contrasts_no_equivalence_claims": exploratory_results,
    }

    (EXP_DIR / "aggregate_summary.json").write_text(json.dumps(agg_out, indent=2), encoding="utf-8")
    (EXP_DIR / "statistical_analysis.json").write_text(json.dumps(stat_out, indent=2), encoding="utf-8")
    print("Analysis complete! Primary contrast:", json.dumps(primary, indent=2))


if __name__ == "__main__":
    main()
