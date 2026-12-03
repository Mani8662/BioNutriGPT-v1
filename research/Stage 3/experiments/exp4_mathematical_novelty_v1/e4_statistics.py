"""Statistical Analysis & Restricted-Data-Safe Report Builder for Experiment 4.

Implements the frozen E4 statistical analysis plan:
  - Participant-cluster aggregation over each adult's 3 dietary modes (N=100 clusters).
  - Failure-inclusive unconditional survival accounting (invalid/timed-out plans score 0.0).
  - Primary confirmatory endpoint (alpha=0.05): Arm C - Arm E on U2 +/-10% survival.
  - Prespecified 7-contrast Holm-Bonferroni secondary family (alpha=0.05).
  - Exploratory conditional joint-valid contrasts & nominal L1 / solver runtime summaries.
  - Never exposes participant SEQN identifiers or per-participant records.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import binomtest, wilcoxon

EXP_DIR = Path(__file__).resolve().parent
EXP4_LOCAL = Path(
    r"C:\Users\MANI KUMAR\CURRENT\BioNutriGPT_LASI_Restricted_Data\Saved Model\exp4_mathematical_novelty_v1_LOCAL"
)

E4_BOOT_SEED = 20261202
N_BOOT = 10000
N_PERM = 10000

SUITE_KEYS = (
    "U1_food_scale_mc__5pct",
    "U1_food_scale_mc__10pct",
    "U2_independent_cell_mc__5pct",
    "U2_independent_cell_mc__10pct",
    "U3_atwater_coherent_mc__5pct",
    "U3_atwater_coherent_mc__10pct",
)

STATISTICAL_ASSUMPTIONS_AND_GUARDS = {
    "primary_arm_c_vs_e_scope": (
        "Evaluates frozen multi-tier Arm C (100.0, 0.25) against a prespecified "
        "development-calibrated single-tier alternative Arm E (e45p_o80p, lambda=100, eta=0.10); "
        "this is NOT proof that every conceivable single-tier severity or penalty configuration "
        "has been eliminated."
    ),
    "paired_sign_flip_assumptions": (
        "Exact finite-sample Type-I error control of the two-sided paired sign-flip test requires "
        "symmetry (sign-exchangeability) around zero of the paired participant difference distribution "
        "D_i = Y_bar_{i,A} - Y_bar_{i,B} under H_0. Under strongly skewed differences, finite-sample "
        "sign invariance does not hold exactly and inference relies on asymptotic mean behavior; "
        "supplementary two-sided Wilcoxon signed-rank and exact binomial sign tests are reported "
        "at full precision as sensitivity checks (noting their median/sign estimands differ from "
        "the arithmetic mean difference)."
    ),
    "nonsignificance_interpretation_rule": (
        "Confidence intervals crossing zero or p >= 0.05 indicate insufficient evidence of a difference "
        "and MUST NEVER be interpreted as evidence of equivalence, non-inferiority, or parity."
    ),
    "shared_perturbation_dependence_note": (
        "All 100 participants share the frozen K=200 evaluation perturbation suites "
        "(eval_perturbations_LOCAL.npz, seed=202612023); participant-cluster bootstrap CIs reflect "
        "finite-sample participant variability conditional on those frozen perturbation draws rather "
        "than independent perturbation-catalog resampling variance."
    ),
    "repeated_measures_clustering": (
        "The 300 instances/arm represent 100 independent adults across 3 correlated dietary modes; "
        "all inferential tests average the 3 modes within participant (N=100) before resampling/testing."
    ),
}


def paired_mean_bootstrap_and_permutation(
    diffs: np.ndarray,
    seed: int = E4_BOOT_SEED,
    n_boot: int = N_BOOT,
    n_perm: int = N_PERM,
) -> dict[str, Any]:
    """Participant-cluster 95% percentile bootstrap CI + two-sided paired sign-flip mean test."""
    diffs = np.asarray(diffs, dtype=np.float64)
    n = len(diffs)
    if n == 0:
        raise ValueError("Cannot run paired test on zero participants")
    mean_diff = float(np.mean(diffs))
    rng = np.random.default_rng(seed)

    boot_idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[boot_idx].mean(axis=1)
    ci95 = [round(float(np.percentile(boot_means, 2.5)), 6), round(float(np.percentile(boot_means, 97.5)), 6)]

    # Sign-flip permutation test under symmetry/exchangeability around 0
    signs = rng.choice(np.asarray([-1.0, 1.0]), size=(n_perm, n))
    perm_means = (signs * diffs[None, :]).mean(axis=1)
    p_perm = float((1 + np.sum(np.abs(perm_means) >= abs(mean_diff) - 1e-12)) / (n_perm + 1))

    # Supplementary full-precision sensitivity tests
    nonzero = diffs[np.abs(diffs) > 1e-12]
    if len(nonzero) == 0:
        w_p = 1.0
        s_p = 1.0
    else:
        w_p = float(wilcoxon(nonzero, alternative="two-sided", zero_method="wilcox").pvalue)
        n_pos = int(np.sum(nonzero > 0))
        s_p = float(binomtest(n_pos, len(nonzero), p=0.5, alternative="two-sided").pvalue)

    pos_cnt = int(np.sum(diffs > 1e-12))
    neg_cnt = int(np.sum(diffs < -1e-12))
    tie_cnt = int(n - pos_cnt - neg_cnt)

    return {
        "n_participants": int(n),
        "mean_diff": round(mean_diff, 6),
        "sd_diff": round(float(np.std(diffs, ddof=1)) if n > 1 else 0.0, 6),
        "median_diff": round(float(np.median(diffs)), 6),
        "cluster_bootstrap_95ci": ci95,
        "paired_mean_sign_flip_p": p_perm,
        "supplementary_wilcoxon_p": w_p,
        "supplementary_exact_sign_p": s_p,
        "concordance": {"arm_a_higher": pos_cnt, "tied": tie_cnt, "arm_b_higher": neg_cnt},
        "nonsignificance_note": "p >= 0.05 or CI spanning 0 does NOT establish equivalence.",
    }


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    prev_max = 0.0
    for rank, orig_idx in enumerate(order):
        val = min(1.0, float(p_values[orig_idx]) * (m - rank))
        val = max(prev_max, val)
        prev_max = val
        adj[orig_idx] = float(val)
    return adj


def _is_valid(row: Mapping[str, Any]) -> bool:
    return bool(row.get("independent_nominal_valid", row.get("accepted", False)))


def summarize_config_records(
    rows: Sequence[Mapping[str, Any]],
    *,
    seed: int = E4_BOOT_SEED,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Summarize one frozen E4 evaluation configuration without exposing SEQNs."""
    seqns = sorted({int(r["SEQN"]) for r in rows})
    by_p: dict[int, list[Mapping[str, Any]]] = {s: [] for s in seqns}
    for r in rows:
        by_p[int(r["SEQN"])].append(r)

    outcomes: dict[str, int] = {}
    opt_counts: dict[str, int] = {}
    ref_opt_counts: dict[str, int] = {}
    for r in rows:
        lbl = str(r.get("solver_outcome_label", "unknown"))
        outcomes[lbl] = outcomes.get(lbl, 0) + 1
        ost = str(r.get("optimality_status", "unknown"))
        opt_counts[ost] = opt_counts.get(ost, 0) + 1
        rost = r.get("reference_optimality_status")
        if rost:
            ref_opt_counts[str(rost)] = ref_opt_counts.get(str(rost), 0) + 1

    nom_p_rates = [float(np.mean([1.0 if _is_valid(r) else 0.0 for r in by_p[s]])) for s in seqns]
    nom_valid_cnt = sum(1 for r in rows if _is_valid(r))

    survival_summary: dict[str, Any] = {}
    for sk in SUITE_KEYS:
        p_vals = np.asarray(
            [
                float(np.mean([float(r["survival_rates"][sk]) if _is_valid(r) else 0.0 for r in by_p[s]]))
                for s in seqns
            ],
            dtype=np.float64,
        )
        cond_vals = [float(r["survival_rates"][sk]) for r in rows if _is_valid(r)]
        rng = np.random.default_rng(seed)
        boot = p_vals[rng.integers(0, len(p_vals), size=(n_boot, len(p_vals)))].mean(axis=1)
        survival_summary[sk] = {
            "unconditional_participant_mean": round(float(p_vals.mean()), 6),
            "unconditional_participant_95ci": [
                round(float(np.percentile(boot, 2.5)), 6),
                round(float(np.percentile(boot, 97.5)), 6),
            ],
            "conditional_valid_instance_mean": round(float(np.mean(cond_vals)), 6) if cond_vals else None,
            "conditional_valid_n": len(cond_vals),
        }

    rho_u1 = [float(r["rho_min_u1"]) for r in rows if _is_valid(r) and r.get("rho_min_u1") is not None]
    rho_u2 = [float(r["rho_min_u2"]) for r in rows if _is_valid(r) and r.get("rho_min_u2") is not None]
    l1_errs = [float(r["l1_target_error"]) for r in rows if _is_valid(r) and r.get("l1_target_error") is not None]
    obj_a = [float(r["independent_objective_a"]) for r in rows if _is_valid(r) and r.get("independent_objective_a") is not None]
    sol_obj = [float(r["solver_objective"]) for r in rows if _is_valid(r) and r.get("solver_objective") is not None]

    rob_walls = [float(r.get("robust_solve_wall_ms", r.get("solve_wall_ms", 0.0))) for r in rows]
    tot_walls = [float(r.get("total_solver_wall_ms_including_ref", r.get("solve_wall_ms", 0.0))) for r in rows]
    cpu_ms = [float(r.get("solve_cpu_ms", 0.0)) for r in rows]
    gaps = [float(r["mip_gap"]) for r in rows if r.get("mip_gap") is not None]

    cfg_ref = float(rows[0].get("configured_ref_budget_s") or 0.0)
    cfg_rob = float(rows[0].get("configured_robust_budget_s", rows[0].get("configured_time_limit_sec", 5.0)) or 5.0)
    configured_allowance_sec = len(rows) * (cfg_ref + cfg_rob)

    return {
        "config_id": str(rows[0]["config_id"]),
        "arm_id": str(rows[0]["arm_id"]),
        "short_arm": str(rows[0]["short_arm"]),
        "n_participants": len(seqns),
        "n_instances": len(rows),
        "nominal_valid_count": nom_valid_cnt,
        "nominal_valid_rate_participant_avg": round(float(np.mean(nom_p_rates)), 6),
        "solver_outcome_counts": dict(sorted(outcomes.items())),
        "optimality_status_counts": dict(sorted(opt_counts.items())),
        "reference_optimality_status_counts": dict(sorted(ref_opt_counts.items())) if ref_opt_counts else None,
        "survival_by_suite": survival_summary,
        "conditional_rho_min_u1_mean": round(float(np.mean(rho_u1)), 6) if rho_u1 else None,
        "conditional_rho_min_u2_mean": round(float(np.mean(rho_u2)), 6) if rho_u2 else None,
        "conditional_l1_target_error_mean": round(float(np.mean(l1_errs)), 6) if l1_errs else None,
        "conditional_nominal_objective_a_mean": round(float(np.mean(obj_a)), 6) if obj_a else None,
        "conditional_solver_objective_mean": round(float(np.mean(sol_obj)), 6) if sol_obj else None,
        "actual_milp_calls_in_slot": sum(int(r.get("milp_call_count", 1)) for r in rows),
        "effective_arm_milp_calls": sum(int(r.get("effective_arm_milp_calls", r.get("milp_call_count", 1))) for r in rows),
        "reference_reuse_events": sum(1 for r in rows if r.get("reference_reused")),
        "configured_solver_time_allowance_sec": round(configured_allowance_sec, 3),
        "timing_and_gaps": {
            "mean_robust_wall_ms": round(float(np.mean(rob_walls)), 3),
            "median_robust_wall_ms": round(float(np.median(rob_walls)), 3),
            "p95_robust_wall_ms": round(float(np.percentile(rob_walls, 95)), 3),
            "mean_total_solver_wall_ms_incl_ref": round(float(np.mean(tot_walls)), 3),
            "median_total_solver_wall_ms_incl_ref": round(float(np.median(tot_walls)), 3),
            "mean_cpu_ms": round(float(np.mean(cpu_ms)), 3),
            "mean_mip_gap_when_reported": round(float(np.mean(gaps)), 6) if gaps else None,
            "n_mip_gap_reported": len(gaps),
        },
    }


def _participant_vector(rows: Sequence[Mapping[str, Any]], seqns: Sequence[int], getter: Any) -> np.ndarray:
    by_p: dict[int, list[Mapping[str, Any]]] = {s: [] for s in seqns}
    for r in rows:
        by_p[int(r["SEQN"])].append(r)
    return np.asarray([float(np.mean([getter(r) for r in by_p[s]])) for s in seqns], dtype=np.float64)


def _paired_contrast(
    rows_a: Sequence[Mapping[str, Any]],
    rows_b: Sequence[Mapping[str, Any]],
    seqns: Sequence[int],
    contrast_id: str,
    description: str,
    cfg_a: str,
    cfg_b: str,
    getter: Any,
    *,
    seed: int = E4_BOOT_SEED,
    n_boot: int = N_BOOT,
    n_perm: int = N_PERM,
) -> dict[str, Any]:
    va = _participant_vector(rows_a, seqns, getter)
    vb = _participant_vector(rows_b, seqns, getter)
    res = paired_mean_bootstrap_and_permutation(va - vb, seed=seed, n_boot=n_boot, n_perm=n_perm)
    return {
        "contrast_id": contrast_id,
        "description": description,
        "arm_a": cfg_a,
        "arm_b": cfg_b,
        "mean_arm_a": round(float(va.mean()), 6),
        "mean_arm_b": round(float(vb.mean()), 6),
        **res,
    }


def _conditional_joint_contrast(
    rows_a: Sequence[Mapping[str, Any]],
    rows_b: Sequence[Mapping[str, Any]],
    contrast_id: str,
    cfg_a: str,
    cfg_b: str,
    field_name: str,
    getter: Any | None = None,
    *,
    seed: int = E4_BOOT_SEED,
    n_boot: int = N_BOOT,
    n_perm: int = N_PERM,
) -> dict[str, Any]:
    map_a = {(int(r["SEQN"]), str(r["dietary_mode"])): r for r in rows_a}
    map_b = {(int(r["SEQN"]), str(r["dietary_mode"])): r for r in rows_b}
    by_p: dict[int, list[tuple[float, float]]] = {}
    pairs_n = 0
    for key, ra in sorted(map_a.items()):
        rb = map_b.get(key)
        if not rb:
            continue
        va = getter(ra) if getter is not None else ra.get(field_name)
        vb = getter(rb) if getter is not None else rb.get(field_name)
        if _is_valid(ra) and _is_valid(rb) and va is not None and vb is not None:
            by_p.setdefault(key[0], []).append((float(va), float(vb)))
            pairs_n += 1
    if not by_p:
        return {
            "contrast_id": contrast_id,
            "arm_a": cfg_a,
            "arm_b": cfg_b,
            "jointly_valid_pairs": 0,
            "n_participants": 0,
            "mean_arm_a": None,
            "mean_arm_b": None,
            "mean_diff": None,
            "exploratory_note": "Zero jointly valid participant-mode pairs.",
        }
    seqns = sorted(by_p)
    va_vec = np.asarray([np.mean([x[0] for x in by_p[s]]) for s in seqns], dtype=np.float64)
    vb_vec = np.asarray([np.mean([x[1] for x in by_p[s]]) for s in seqns], dtype=np.float64)
    res = paired_mean_bootstrap_and_permutation(va_vec - vb_vec, seed=seed, n_boot=n_boot, n_perm=n_perm)
    return {
        "contrast_id": contrast_id,
        "arm_a": cfg_a,
        "arm_b": cfg_b,
        "jointly_valid_pairs": pairs_n,
        "mean_arm_a": round(float(va_vec.mean()), 6),
        "mean_arm_b": round(float(vb_vec.mean()), 6),
        **res,
    }


def compute_e4_statistical_report(
    records: Sequence[Mapping[str, Any]],
    *,
    run_id: str | None = None,
    seed: int = E4_BOOT_SEED,
    n_boot: int = N_BOOT,
    n_perm: int = N_PERM,
    allow_reference_reuse: bool = True,
) -> dict[str, Any]:
    """Compute primary C-vs-E test, 7 Holm-adjusted secondary tests, and exploratory summaries."""
    by_cfg: dict[str, list[Mapping[str, Any]]] = {}
    for r in records:
        by_cfg.setdefault(str(r["config_id"]), []).append(r)

    required_cfgs = (
        "arm_a_nominal_current",
        "arm_b_nominal_target_aware",
        "arm_c_margin_aware_robust_frozen",
        "arm_d_hard_box_4p5kcal_5pctnutr",
        "arm_e_single_tier_u2_calibrated_4p5_8p0_lb100_eta0p1",
        "arm_f_hard_u2",
        "arm_g_per_solve_5s_delta0p20",
        "arm_g_matched_total_5s_split_1p5_3p5_delta0p20",
        "arm_h_multitier_without_bottleneck",
    )
    missing = [c for c in required_cfgs if c not in by_cfg]
    if missing:
        raise ValueError(f"Missing required evaluation configurations: {missing}")

    summaries = {cid: summarize_config_records(by_cfg[cid], seed=seed, n_boot=n_boot) for cid in required_cfgs}
    seqns = sorted({int(r["SEQN"]) for r in by_cfg["arm_a_nominal_current"]})

    arm_b = by_cfg["arm_b_nominal_target_aware"]
    arm_c = by_cfg["arm_c_margin_aware_robust_frozen"]
    arm_d = by_cfg["arm_d_hard_box_4p5kcal_5pctnutr"]
    arm_e = by_cfg["arm_e_single_tier_u2_calibrated_4p5_8p0_lb100_eta0p1"]
    arm_f = by_cfg["arm_f_hard_u2"]
    arm_gp = by_cfg["arm_g_per_solve_5s_delta0p20"]
    arm_gm = by_cfg["arm_g_matched_total_5s_split_1p5_3p5_delta0p20"]
    arm_h = by_cfg["arm_h_multitier_without_bottleneck"]

    u2_10 = lambda r: float(r["survival_rates"]["U2_independent_cell_mc__10pct"]) if _is_valid(r) else 0.0
    nom_fn = lambda r: 1.0 if _is_valid(r) else 0.0

    # Primary confirmatory comparison (alpha=0.05)
    primary = _paired_contrast(
        arm_c,
        arm_e,
        seqns,
        "C_vs_E_U2_10pct",
        "PRIMARY: Frozen Arm C vs dev-calibrated single-tier Arm E on unconditional U2 +/-10% survival",
        "arm_c_margin_aware_robust_frozen",
        "arm_e_single_tier_u2_calibrated_4p5_8p0_lb100_eta0p1",
        u2_10,
        seed=seed,
        n_boot=n_boot,
        n_perm=n_perm,
    )
    primary["comparison_scope_note"] = STATISTICAL_ASSUMPTIONS_AND_GUARDS["primary_arm_c_vs_e_scope"]

    # Prespecified 7-contrast Holm-Bonferroni secondary family
    secondary_raw = [
        _paired_contrast(
            arm_c, arm_gm, seqns,
            "S1_C_vs_G_matched5s_U2_10pct",
            "Arm C - Arm G (matched total 5.0s: 1.5s ref + 3.5s rob) on unconditional U2 +/-10%",
            "arm_c_margin_aware_robust_frozen", "arm_g_matched_total_5s_split_1p5_3p5_delta0p20",
            u2_10, seed=seed, n_boot=n_boot, n_perm=n_perm,
        ),
        _paired_contrast(
            arm_c, arm_gp, seqns,
            "S2_C_vs_G_per5s_U2_10pct",
            "Arm C - Arm G (per-solve 5.0s + 5.0s) on unconditional U2 +/-10%",
            "arm_c_margin_aware_robust_frozen", "arm_g_per_solve_5s_delta0p20",
            u2_10, seed=seed, n_boot=n_boot, n_perm=n_perm,
        ),
        _paired_contrast(
            arm_c, arm_h, seqns,
            "S3_C_vs_H_U2_10pct",
            "Arm C - Arm H (fixed-parameter bottleneck ablation) on unconditional U2 +/-10%",
            "arm_c_margin_aware_robust_frozen", "arm_h_multitier_without_bottleneck",
            u2_10, seed=seed, n_boot=n_boot, n_perm=n_perm,
        ),
        _paired_contrast(
            arm_c, arm_f, seqns,
            "S4_C_vs_F_U2_10pct",
            "Arm C - Arm F (matched U2 hard box) on unconditional U2 +/-10%",
            "arm_c_margin_aware_robust_frozen", "arm_f_hard_u2",
            u2_10, seed=seed, n_boot=n_boot, n_perm=n_perm,
        ),
        _paired_contrast(
            arm_c, arm_f, seqns,
            "S5_C_vs_F_nominal_valid",
            "Arm C - Arm F nominal valid rate (hard U2 feasibility impact)",
            "arm_c_margin_aware_robust_frozen", "arm_f_hard_u2",
            nom_fn, seed=seed, n_boot=n_boot, n_perm=n_perm,
        ),
        _paired_contrast(
            arm_c, arm_gm, seqns,
            "S6_C_vs_G_matched5s_nominal_valid",
            "Arm C - Arm G (matched total 5.0s) nominal valid rate (quality-cap feasibility impact)",
            "arm_c_margin_aware_robust_frozen", "arm_g_matched_total_5s_split_1p5_3p5_delta0p20",
            nom_fn, seed=seed, n_boot=n_boot, n_perm=n_perm,
        ),
        _paired_contrast(
            arm_c, arm_d, seqns,
            "S7_C_vs_D_U2_10pct",
            "Arm C - Arm D (legacy hard U1 box) on unconditional U2 +/-10%",
            "arm_c_margin_aware_robust_frozen", "arm_d_hard_box_4p5kcal_5pctnutr",
            u2_10, seed=seed, n_boot=n_boot, n_perm=n_perm,
        ),
    ]
    holm_p = holm_adjust([row["paired_mean_sign_flip_p"] for row in secondary_raw])
    for row, hp in zip(secondary_raw, holm_p):
        row["holm_adjusted_p"] = hp
        row["holm_significant_alpha05"] = bool(hp < 0.05)

    # Exploratory conditional joint-valid contrasts (strictly exploratory)
    exploratory = [
        _conditional_joint_contrast(arm_c, arm_b, "EXP_C_vs_B_L1_error_joint", "arm_c_margin_aware_robust_frozen", "arm_b_nominal_target_aware", "l1_target_error", seed=seed, n_boot=n_boot, n_perm=n_perm),
        _conditional_joint_contrast(arm_c, arm_e, "EXP_C_vs_E_rho_min_u2_joint", "arm_c_margin_aware_robust_frozen", "arm_e_single_tier_u2_calibrated_4p5_8p0_lb100_eta0p1", "rho_min_u2", seed=seed, n_boot=n_boot, n_perm=n_perm),
        _conditional_joint_contrast(arm_c, arm_gm, "EXP_C_vs_G_matched5s_U2_10pct_joint", "arm_c_margin_aware_robust_frozen", "arm_g_matched_total_5s_split_1p5_3p5_delta0p20", "u2_10", getter=u2_10, seed=seed, n_boot=n_boot, n_perm=n_perm),
        _conditional_joint_contrast(arm_c, arm_gp, "EXP_C_vs_G_per5s_U2_10pct_joint", "arm_c_margin_aware_robust_frozen", "arm_g_per_solve_5s_delta0p20", "u2_10", getter=u2_10, seed=seed, n_boot=n_boot, n_perm=n_perm),
        _conditional_joint_contrast(arm_c, arm_f, "EXP_C_vs_F_U2_10pct_joint", "arm_c_margin_aware_robust_frozen", "arm_f_hard_u2", "u2_10", getter=u2_10, seed=seed, n_boot=n_boot, n_perm=n_perm),
        _conditional_joint_contrast(arm_c, arm_h, "EXP_C_vs_H_rho_min_u2_joint", "arm_c_margin_aware_robust_frozen", "arm_h_multitier_without_bottleneck", "rho_min_u2", seed=seed, n_boot=n_boot, n_perm=n_perm),
    ]

    return {
        "experiment_id": "exp4_mathematical_novelty_v1",
        "run_id": run_id,
        "seed": seed,
        "bootstrap_draws": n_boot,
        "sign_flip_permutation_draws": n_perm,
        "n_participants": len(seqns),
        "n_instances_per_config": len(seqns) * 3,
        "allow_reference_reuse": bool(allow_reference_reuse),
        "configured_aggregate_solver_allowance_sec": 13500.0 if allow_reference_reuse else 15000.0,
        "actual_unique_milp_calls": sum(int(s["actual_milp_calls_in_slot"]) for s in summaries.values()),
        "statistical_assumptions_and_interpretive_guards": STATISTICAL_ASSUMPTIONS_AND_GUARDS,
        "summaries_by_config": summaries,
        "primary_confirmatory_endpoint": primary,
        "secondary_holm_family_m7": secondary_raw,
        "exploratory_conditional_joint_contrasts": exploratory,
        "seqn_identifiers_exposed": False,
    }


def render_statistics_markdown(rep: Mapping[str, Any]) -> str:
    """Render concise aggregate Markdown summary without any participant identifiers."""
    lines = [
        f"# Experiment 4 Locked Evaluation Results (`{rep.get('run_id', 'synthetic')}`)",
        "",
        f"- **Participants:** `{rep['n_participants']}` adults × `3` modes = `{rep['n_instances_per_config']}` instances/configuration",
        f"- **Unique MILP Calls:** `{rep['actual_unique_milp_calls']}` | **Configured Solver Allowance:** `{rep['configured_aggregate_solver_allowance_sec']:.1f} s` *(configured ceiling, distinct from measured runtime)*",
        f"- **Resampling Seed:** `{rep['seed']}` (`{rep['bootstrap_draws']}` cluster bootstrap draws, `{rep['sign_flip_permutation_draws']}` paired sign-flip draws)",
        "",
        "## 1. Per-Configuration Aggregate Performance (Failure-Inclusive)",
        "",
        "| Configuration | Nom Valid | Uncond. `U1 ±10%` | Uncond. `U2 ±5%` | Uncond. `U2 ±10%` (95% CI) | Uncond. `U3 ±10%` | Cond. $\\rho_{\\min}^{\\text{U2}}$ | Cond. $L_1$ | Mean Rob / Tot Wall (ms) |",
        "|---|---:|---:|---:|---|---:|---:|---:|---|",
    ]
    for cid, s in rep["summaries_by_config"].items():
        u1 = s["survival_by_suite"]["U1_food_scale_mc__10pct"]["unconditional_participant_mean"]
        u2_5 = s["survival_by_suite"]["U2_independent_cell_mc__5pct"]["unconditional_participant_mean"]
        u2_10_s = s["survival_by_suite"]["U2_independent_cell_mc__10pct"]
        u2_10 = u2_10_s["unconditional_participant_mean"]
        ci = u2_10_s["unconditional_participant_95ci"]
        u3 = s["survival_by_suite"]["U3_atwater_coherent_mc__10pct"]["unconditional_participant_mean"]
        rho2 = s["conditional_rho_min_u2_mean"]
        l1 = s["conditional_l1_target_error_mean"]
        tg = s["timing_and_gaps"]
        lines.append(
            f"| `{cid}` | {s['nominal_valid_count']}/{s['n_instances']} | {u1:.4f} | {u2_5:.4f} | "
            f"**{u2_10:.4f}** (`[{ci[0]:.4f}, {ci[1]:.4f}]`) | {u3:.4f} | "
            f"{f'{rho2:.5f}' if rho2 is not None else '—'} | {f'{l1:.4f}' if l1 is not None else '—'} | "
            f"{tg['mean_robust_wall_ms']:.1f} / {tg['mean_total_solver_wall_ms_incl_ref']:.1f} |"
        )

    p = rep["primary_confirmatory_endpoint"]
    lines.extend([
        "",
        "## 2. Primary Confirmatory Contrast (`alpha = 0.05`)",
        f"- **`{p['contrast_id']}`:** mean diff = `{p['mean_diff']:+.6f}` (`Arm C = {p['mean_arm_a']:.4f}` vs `Arm E = {p['mean_arm_b']:.4f}`), 95% cluster CI `[{p['cluster_bootstrap_95ci'][0]:+.6f}, {p['cluster_bootstrap_95ci'][1]:+.6f}]`, sign-flip `p = {p['paired_mean_sign_flip_p']:.6g}` (Wilcoxon `p = {p['supplementary_wilcoxon_p']:.6g}`, sign `p = {p['supplementary_exact_sign_p']:.6g}`).",
        f"- *Scope Note:* {p['comparison_scope_note']}",
        "",
        "## 3. Prespecified Holm-Bonferroni Secondary Family (`m = 7`, `alpha = 0.05`)",
        "",
        "| Contrast | Mean Diff | 95% Cluster CI | Raw Sign-Flip `p` | Holm Adj. `p` | Wilcoxon `p` |",
        "|---|---:|---|---:|---:|---:|",
    ])
    for row in rep["secondary_holm_family_m7"]:
        ci = row["cluster_bootstrap_95ci"]
        lines.append(
            f"| `{row['contrast_id']}` | {row['mean_diff']:+.6f} | `[{ci[0]:+.6f}, {ci[1]:+.6f}]` | "
            f"{row['paired_mean_sign_flip_p']:.6g} | {row['holm_adjusted_p']:.6g} | {row['supplementary_wilcoxon_p']:.6g} |"
        )

    g = rep["statistical_assumptions_and_interpretive_guards"]
    lines.extend([
        "",
        "## 4. Methodological Assumptions & Interpretive Boundaries",
        f"- **Paired Sign-Flip Assumptions:** {g['paired_sign_flip_assumptions']}",
        f"- **Nonsignificance Rule:** {g['nonsignificance_interpretation_rule']}",
        f"- **Shared Perturbation Suite:** {g['shared_perturbation_dependence_note']}",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="E4 Locked Evaluation Statistical Analyzer")
    ap.add_argument("--run-id", type=str, required=True, help="Evaluation run ID under EXP4_LOCAL/evaluation_runs")
    ap.add_argument("--no-reference-reuse", action="store_true", help="Report uncached 3,300-call mode")
    args = ap.parse_args()

    jsonl_path = EXP4_LOCAL / "evaluation_runs" / args.run_id / "evaluation_records_LOCAL.jsonl"
    records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rep = compute_e4_statistical_report(
        records,
        run_id=args.run_id,
        allow_reference_reuse=not args.no_reference_reuse,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
