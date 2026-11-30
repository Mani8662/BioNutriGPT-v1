"""Statistical Analysis & Calibration Selection Module for Experiment 2.

Primary estimand: Participant-averaged mean compliance difference (Arm C - Arm A on frozen U2 10%).
Primary inferential procedure: 10,000-draw participant-cluster percentile bootstrap 95% CI
paired with two-sided paired mean-difference sign-flip permutation test (seed 20261130).
Supplementary sensitivity tests: Two-sided Wilcoxon signed-rank and exact sign test.
All CIs explicitly reflect finite-sample participant variability conditional on frozen test catalogs.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import binomtest, wilcoxon

BOOT_SEED = 20261130
N_BOOT = 10000
N_PERM = 10000
MODES = ("pure_vegetarian", "veg_nonveg_combo", "pure_non_vegetarian")


def paired_mean_bootstrap_and_permutation(
    diffs: np.ndarray,
    seed: int = BOOT_SEED,
    n_boot: int = N_BOOT,
    n_perm: int = N_PERM,
) -> dict[str, Any]:
    """Primary inferential test for paired participant mean difference E[Delta_i] = 0."""
    n = len(diffs)
    mean_diff = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[boot_idx].mean(axis=1)
    ci95 = [round(float(np.percentile(boot_means, 2.5)), 6), round(float(np.percentile(boot_means, 97.5)), 6)]

    # Exact / Monte Carlo sign-flip permutation test on mean difference
    signs = rng.choice(np.asarray([-1.0, 1.0]), size=(n_perm, n))
    perm_means = (signs * diffs[None, :]).mean(axis=1)
    p_perm = float((1 + np.sum(np.abs(perm_means) >= abs(mean_diff) - 1e-12)) / (n_perm + 1))

    # Supplementary location/sign tests (estimand differs from arithmetic mean)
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
        "cluster_bootstrap_95ci": ci95,
        "paired_mean_permutation_p": float(p_perm),
        "supplementary_wilcoxon_p": float(w_p),
        "supplementary_exact_sign_p": float(s_p),
        "concordance": {"arm_a_higher": pos_cnt, "tied": tie_cnt, "arm_b_higher": neg_cnt},
        "ci_scope_note": "Conditional on fixed frozen 200-draw test perturbation catalogs; CI crossing zero does not establish equivalence.",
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
        adj[orig_idx] = round(val, 8)
    return adj


def summarize_arm_records(rows: Sequence[Mapping[str, Any]], suite_keys: Sequence[str]) -> dict[str, Any]:
    """Summarize one arm over all N*3 instances (missing nominal plan scores 0.0 survival)."""
    seqns = sorted({int(r["SEQN"]) for r in rows})
    by_p: dict[int, list[Mapping[str, Any]]] = {s: [] for s in seqns}
    for r in rows:
        by_p[int(r["SEQN"])].append(r)

    outcomes: dict[str, int] = {}
    for r in rows:
        lbl = str(r["solver_outcome_label"])
        outcomes[lbl] = outcomes.get(lbl, 0) + 1

    nom_valid_rates = [float(np.mean([1.0 if r["nominal_valid"] else 0.0 for r in by_p[s]])) for s in seqns]
    nom_total = sum(1 for r in rows if r["nominal_valid"])

    survival_summary: dict[str, Any] = {}
    for sk in suite_keys:
        p_vals = [float(np.mean([float(r["survival_rates"][sk]) for r in by_p[s]])) for s in seqns]
        cell_vals = [float(r["survival_rates"][sk]) for r in rows]
        rng = np.random.default_rng(BOOT_SEED)
        arr = np.asarray(p_vals, dtype=np.float64)
        boot = arr[rng.integers(0, len(arr), size=(N_BOOT, len(arr)))].mean(axis=1)
        survival_summary[sk] = {
            "participant_mean_survival": round(float(arr.mean()), 6),
            "participant_95ci": [round(float(np.percentile(boot, 2.5)), 6), round(float(np.percentile(boot, 97.5)), 6)],
            "cell_mean_survival": round(float(np.mean(cell_vals)), 6),
        }

    wall_ms = [float(r["solve_wall_ms"]) for r in rows]
    cpu_ms = [float(r["solve_cpu_ms"]) for r in rows]
    gaps = [float(r["mip_gap"]) for r in rows if r.get("mip_gap") is not None]
    rho_u1 = [float(r["rho_min_u1"]) for r in rows if r["nominal_valid"] and r.get("rho_min_u1") is not None]
    rho_u2 = [float(r["rho_min_u2"]) for r in rows if r["nominal_valid"] and r.get("rho_min_u2") is not None]
    l1_errs = [float(r["l1_target_error"]) for r in rows if r["nominal_valid"] and r.get("l1_target_error") is not None]

    return {
        "n_participants": len(seqns),
        "n_instances": len(rows),
        "nominal_valid_count": nom_total,
        "nominal_valid_rate_participant_avg": round(float(np.mean(nom_valid_rates)), 6),
        "solver_outcome_counts": dict(sorted(outcomes.items())),
        "survival_by_suite": survival_summary,
        "conditional_rho_min_u1_mean": round(float(np.mean(rho_u1)), 6) if rho_u1 else None,
        "conditional_rho_min_u1_n": len(rho_u1),
        "conditional_rho_min_u2_mean": round(float(np.mean(rho_u2)), 6) if rho_u2 else None,
        "conditional_rho_min_u2_n": len(rho_u2),
        "conditional_l1_target_error_mean": round(float(np.mean(l1_errs)), 6) if l1_errs else None,
        "conditional_l1_target_error_n": len(l1_errs),
        "timing_and_gaps": {
            "mean_wall_ms": round(float(np.mean(wall_ms)), 3),
            "median_wall_ms": round(float(np.median(wall_ms)), 3),
            "p95_wall_ms": round(float(np.percentile(wall_ms, 95)), 3),
            "mean_cpu_ms": round(float(np.mean(cpu_ms)), 3),
            "mean_mip_gap_when_reported": round(float(np.mean(gaps)), 6) if gaps else None,
            "n_mip_gap_reported": len(gaps),
        },
    }


def select_calibration_winner(
    calib_arm_a_valid: int,
    candidate_summaries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Deterministic tie-breaking & fallback rule on N_calib=25 before seeing N_eval=100."""
    admissible = [c for c in candidate_summaries if int(c["nominal_valid_count"]) >= calib_arm_a_valid - 1]
    used_fallback = False
    if not admissible:
        used_fallback = True
        max_nom = max(int(c["nominal_valid_count"]) for c in candidate_summaries)
        admissible = [c for c in candidate_summaries if int(c["nominal_valid_count"]) == max_nom]

    winner = max(
        admissible,
        key=lambda c: (
            float(c["survival_by_suite"]["U2_independent_cell_mc__10pct"]["participant_mean_survival"]),
            float(c["survival_by_suite"]["U2_independent_cell_mc__5pct"]["participant_mean_survival"]),
            float(c["conditional_rho_min_u2_mean"] or -1.0),
            -float(c["lambda_base"]),
            -float(c["eta"]),
        ),
    )
    return {
        "used_fallback_rule": used_fallback,
        "arm_a_calib_nominal_valid": calib_arm_a_valid,
        "admissible_candidate_ids": [c["candidate_id"] for c in admissible],
        "selected_candidate_id": winner["candidate_id"],
        "selected_lambda_base": winner["lambda_base"],
        "selected_eta": winner["eta"],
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
    label: str,
    arm_a: str,
    arm_b: str,
    getter: Any,
) -> dict[str, Any]:
    va = _participant_vector(rows_a, seqns, getter)
    vb = _participant_vector(rows_b, seqns, getter)
    res = paired_mean_bootstrap_and_permutation(va - vb)
    return {
        "contrast": label,
        "arm_a": arm_a,
        "arm_b": arm_b,
        "mean_arm_a": round(float(va.mean()), 6),
        "mean_arm_b": round(float(vb.mean()), 6),
        **res,
    }


def _conditional_joint_contrast(
    rows_a: Sequence[Mapping[str, Any]],
    rows_b: Sequence[Mapping[str, Any]],
    label: str,
    arm_a: str,
    arm_b: str,
    field_name: str,
) -> dict[str, Any]:
    map_a = {(int(r["SEQN"]), r["dietary_mode"]): r for r in rows_a}
    map_b = {(int(r["SEQN"]), r["dietary_mode"]): r for r in rows_b}
    by_p: dict[int, list[tuple[float, float]]] = {}
    pairs_n = 0
    for key, ra in sorted(map_a.items()):
        rb = map_b.get(key)
        if not rb:
            continue
        if ra["nominal_valid"] and rb["nominal_valid"] and ra.get(field_name) is not None and rb.get(field_name) is not None:
            by_p.setdefault(key[0], []).append((float(ra[field_name]), float(rb[field_name])))
            pairs_n += 1
    seqns = sorted(by_p)
    va = np.asarray([np.mean([x[0] for x in by_p[s]]) for s in seqns], dtype=np.float64)
    vb = np.asarray([np.mean([x[1] for x in by_p[s]]) for s in seqns], dtype=np.float64)
    res = paired_mean_bootstrap_and_permutation(va - vb)
    return {
        "contrast": label,
        "arm_a": arm_a,
        "arm_b": arm_b,
        "jointly_valid_pairs": pairs_n,
        "mean_arm_a": round(float(va.mean()), 6),
        "mean_arm_b": round(float(vb.mean()), 6),
        **res,
    }


def compute_full_statistical_report(
    records_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
    suite_keys: Sequence[str],
) -> dict[str, Any]:
    summaries = {arm: summarize_arm_records(rows, suite_keys) for arm, rows in sorted(records_by_arm.items())}
    seqns = sorted({int(r["SEQN"]) for r in records_by_arm["arm_a_nominal_current"]})

    arm_a = records_by_arm["arm_a_nominal_current"]
    arm_b = records_by_arm["arm_b_nominal_target_aware"]
    arm_c = records_by_arm["arm_c_margin_aware_robust"]
    arm_d = records_by_arm["arm_d_hard_box_4p5kcal_5pctnutr"]

    primary = _paired_contrast(
        arm_c, arm_a, seqns,
        "PRIMARY: Arm C - Arm A on U2 +/-10% survival (N=100)",
        "arm_c_margin_aware_robust", "arm_a_nominal_current",
        lambda r: r["survival_rates"]["U2_independent_cell_mc__10pct"],
    )
    primary["holm_adjusted_p"] = primary["paired_mean_permutation_p"]

    s1 = [
        _paired_contrast(arm_c, arm_b, seqns, "S1.1: C - B on U2 +/-10%", "arm_c_margin_aware_robust", "arm_b_nominal_target_aware", lambda r: r["survival_rates"]["U2_independent_cell_mc__10pct"]),
        _paired_contrast(arm_c, arm_a, seqns, "S1.2: C - A on U2 +/-5%", "arm_c_margin_aware_robust", "arm_a_nominal_current", lambda r: r["survival_rates"]["U2_independent_cell_mc__5pct"]),
        _paired_contrast(arm_c, arm_a, seqns, "S1.3: C - A on U1 +/-10%", "arm_c_margin_aware_robust", "arm_a_nominal_current", lambda r: r["survival_rates"]["U1_food_scale_mc__10pct"]),
        _paired_contrast(arm_c, arm_b, seqns, "S1.4: C - B on U1 +/-10%", "arm_c_margin_aware_robust", "arm_b_nominal_target_aware", lambda r: r["survival_rates"]["U1_food_scale_mc__10pct"]),
        _paired_contrast(arm_c, arm_a, seqns, "S1.5: C - A on U3 +/-10%", "arm_c_margin_aware_robust", "arm_a_nominal_current", lambda r: r["survival_rates"]["U3_atwater_coherent_mc__10pct"]),
        _paired_contrast(arm_c, arm_b, seqns, "S1.6: C - B on U3 +/-10%", "arm_c_margin_aware_robust", "arm_b_nominal_target_aware", lambda r: r["survival_rates"]["U3_atwater_coherent_mc__10pct"]),
    ]
    for row, hp in zip(s1, holm_adjust([x["paired_mean_permutation_p"] for x in s1])):
        row["holm_adjusted_p"] = hp

    s2 = [
        _paired_contrast(arm_c, arm_a, seqns, "S2.1: C - A nominal valid rate", "arm_c_margin_aware_robust", "arm_a_nominal_current", lambda r: 1.0 if r["nominal_valid"] else 0.0),
        _paired_contrast(arm_c, arm_b, seqns, "S2.2: C - B nominal valid rate", "arm_c_margin_aware_robust", "arm_b_nominal_target_aware", lambda r: 1.0 if r["nominal_valid"] else 0.0),
        _paired_contrast(arm_c, arm_d, seqns, "S2.3: C - D nominal valid rate", "arm_c_margin_aware_robust", "arm_d_hard_box_4p5kcal_5pctnutr", lambda r: 1.0 if r["nominal_valid"] else 0.0),
    ]
    for row, hp in zip(s2, holm_adjust([x["paired_mean_permutation_p"] for x in s2])):
        row["holm_adjusted_p"] = hp

    s3 = [
        _conditional_joint_contrast(arm_c, arm_a, "S3.1: C - A min robustness radius rho_U2 (jointly valid)", "arm_c_margin_aware_robust", "arm_a_nominal_current", "rho_min_u2"),
        _conditional_joint_contrast(arm_c, arm_b, "S3.2: C - B min robustness radius rho_U2 (jointly valid)", "arm_c_margin_aware_robust", "arm_b_nominal_target_aware", "rho_min_u2"),
        _conditional_joint_contrast(arm_c, arm_b, "S3.3: C - B nominal L1 target error (jointly valid)", "arm_c_margin_aware_robust", "arm_b_nominal_target_aware", "l1_target_error"),
    ]
    for row, hp in zip(s3, holm_adjust([x["paired_mean_permutation_p"] for x in s3])):
        row["holm_adjusted_p"] = hp

    return {
        "seed": BOOT_SEED,
        "bootstrap_draws": N_BOOT,
        "mean_permutation_draws": N_PERM,
        "summaries_by_arm": summaries,
        "primary_comparison": primary,
        "secondary_family_S1_survival": s1,
        "secondary_family_S2_nominal_validity": s2,
        "secondary_family_S3_conditional_tradeoffs": s3,
    }
