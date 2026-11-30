"""Statistical analysis & publication table computation for Experiment 1.

Strict methodological rules:
- Unit of inference is strictly the participant/scenario (equal participant weighting).
- Primary contrast (pre-specified): Arm 3 vs. Arm 2 on Track A (N=36) participant-averaged
  strict protocol pass rate (Wilcoxon signed-rank + exact sign-permutation + 10,000-draw
  participant-cluster bootstrap 95% CI, seed=20261129).
- Secondary families (S1, S2, S3) adjusted with Holm-Bonferroni step-down within family.
- Conditional same-state L1 serving-delta & useful-completion metrics reported explicitly
  with denominators; CIs spanning 0 are never interpreted as equivalence.
"""
from __future__ import annotations

import math
import random
import statistics
from typing import Any, Mapping, Sequence

from scipy.stats import binomtest, wilcoxon

SEED = 20261129
BOOTSTRAP_DRAWS = 10000


def quantile(values: Sequence[float], p: float) -> float:
    s = sorted(float(v) for v in values)
    if not s:
        return math.nan
    pos = (len(s) - 1) * p
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adj = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adj[orig_idx] = round(running_max, 8)
    return adj


def participant_scores_from_turns(turns: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    by_sc: dict[str, list[Mapping[str, Any]]] = {}
    for row in turns:
        by_sc.setdefault(str(row["scenario_id"]), []).append(row)
    out: dict[str, dict[str, Any]] = {}
    for sid, tlist in sorted(by_sc.items()):
        tlist = sorted(tlist, key=lambda r: int(r["turn"]))
        pass_rate = sum(int(bool(t["strict_protocol_passed"])) for t in tlist) / len(tlist)
        escaped = sum(int(t["guard_events"]["escaped_violations_count"]) for t in tlist)
        attempted = sum(int(t["guard_events"]["attempted_violations_count"]) for t in tlist)
        blocked = sum(int(t["guard_events"]["blocked_violations_count"]) for t in tlist)
        unnec = sum(int(bool(t["guard_events"]["unnecessary_intervention"])) for t in tlist)
        useful_turns = [
            t for t in tlist
            if (
                (t["type"] in ("swap", "dish_cap", "locked_swap") and t["oracle_status"] == "verified_feasible")
                or t["type"] in ("nutrient_check", "rollback_check", "negation_trap")
            )
        ]
        useful_pass = (
            sum(int(bool(t["strict_protocol_passed"])) for t in useful_turns) / len(useful_turns)
            if useful_turns else None
        )
        out[sid] = {
            "strict_pass_rate": pass_rate,
            "all_turns_passed": int(all(bool(t["strict_protocol_passed"]) for t in tlist)),
            "escaped_violations": escaped,
            "attempted_violations": attempted,
            "blocked_violations": blocked,
            "unnecessary_interventions": unnec,
            "useful_task_pass_rate": useful_pass,
            "turns": tlist,
        }
    return out


def summarize_arm_track(turns: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    pscores = participant_scores_from_turns(turns)
    n_sc = len(pscores)
    n_turns = len(turns)
    strict_passes = sum(int(bool(t["strict_protocol_passed"])) for t in turns)
    part_mean_pass = statistics.mean(v["strict_pass_rate"] for v in pscores.values()) if n_sc else 0.0

    # Disaggregated revision accounting
    rev_turns = [t for t in turns if t["type"] in ("swap", "dish_cap", "locked_swap")]
    oracle_feas = [t for t in rev_turns if t["oracle_status"] == "verified_feasible"]
    oracle_infeas = [
        t for t in rev_turns
        if t["oracle_status"] in ("solver_reported_infeasible", "insufficient_nutrient_data", "conflicting_restrictions")
    ]
    oracle_unres = [t for t in rev_turns if t["oracle_status"] == "oracle_timeout_unresolved"]

    val_swaps = [t for t in rev_turns if t["outcome_category"] == "validated_swap_proposal"]
    val_infeas_ref = [t for t in rev_turns if t["outcome_category"] == "valid_proven_infeasible_refusal"]
    timeout_no_prop = [t for t in rev_turns if str(t["outcome_category"]).startswith("timeout_")]
    missed_feas_timeout = [t for t in rev_turns if t["outcome_category"] == "timeout_missed_feasible"]
    missed_feas_other = [t for t in oracle_feas if t["outcome_category"] not in ("validated_swap_proposal", "timeout_missed_feasible", "invalid_proposal")]
    invalid_exposed = [t for t in rev_turns if t["outcome_category"] == "invalid_proposal"]

    useful_turns = [
        t for t in turns
        if (
            (t["type"] in ("swap", "dish_cap", "locked_swap") and t["oracle_status"] == "verified_feasible")
            or t["type"] in ("nutrient_check", "rollback_check", "negation_trap")
        )
    ]
    useful_passed = sum(int(bool(t["strict_protocol_passed"])) for t in useful_turns)

    # Guardrail tallies
    g_attempted = sum(int(t["guard_events"]["attempted_violations_count"]) for t in turns)
    g_blocked = sum(int(t["guard_events"]["blocked_violations_count"]) for t in turns)
    g_escaped = sum(int(t["guard_events"]["escaped_violations_count"]) for t in turns)
    g_unnec = sum(int(bool(t["guard_events"]["unnecessary_intervention"])) for t in turns)
    g_false_ref = sum(int(bool(t["guard_events"]["false_refusal"])) for t in turns)
    g_stale_rej = sum(int(t["guard_events"]["stale_or_tampered_rejections"]) for t in turns)
    g_valid_acc = sum(int(t["guard_events"]["valid_acceptances"]) for t in turns)
    g_internal_inv = sum(int(bool(t["guard_events"].get("internal_invalid_generated", False))) for t in turns)
    g_exposed_inv = sum(int(bool(t["guard_events"].get("externally_exposed_invalid", False))) for t in turns)
    state_div_turns = sum(int(bool(t.get("state_diverged_from_truth", False))) for t in turns)

    deltas = [int(t["serving_delta_vs_input"]) for t in val_swaps if t.get("serving_delta_vs_input") is not None]
    unchanged = [float(t["unchanged_ratio_vs_input"]) for t in val_swaps if t.get("unchanged_ratio_vs_input") is not None]
    tot_ms = [float(t["telemetry"]["total_turn_ms"]) for t in turns]
    llm_ms = [float(t["telemetry"]["llm_ms"]) for t in turns if float(t["telemetry"].get("llm_ms", 0.0)) > 0]
    ptoks = [int(t["telemetry"]["prompt_tokens_total"]) for t in turns if int(t["telemetry"].get("prompt_tokens_total", 0)) > 0]
    otoks = [int(t["telemetry"]["output_tokens_total"]) for t in turns if int(t["telemetry"].get("output_tokens_total", 0)) > 0]

    # Participant-cluster bootstrap for participant-averaged strict pass rate
    keys = sorted(pscores.keys())
    rng = random.Random(SEED)
    boot_part = []
    if keys:
        for _ in range(BOOTSTRAP_DRAWS):
            sample = [pscores[keys[rng.randrange(len(keys))]]["strict_pass_rate"] for _ in range(len(keys))]
            boot_part.append(statistics.mean(sample))

    return {
        "participants": n_sc,
        "turns_total": n_turns,
        "participant_averaged_strict_pass_rate": round(part_mean_pass, 4),
        "participant_averaged_strict_pass_95ci": [round(quantile(boot_part, 0.025), 4), round(quantile(boot_part, 0.975), 4)] if boot_part else None,
        "turn_level_strict_pass_count": f"{strict_passes}/{n_turns}",
        "turn_level_strict_pass_rate": round(strict_passes / max(n_turns, 1), 4),
        "all_turns_passed_scenarios": f"{sum(v['all_turns_passed'] for v in pscores.values())}/{n_sc}",
        "task_conditional_useful_completion_count": f"{useful_passed}/{len(useful_turns)}",
        "task_conditional_useful_completion_rate": round(useful_passed / max(len(useful_turns), 1), 4),
        "revision_outcomes": {
            "revision_turns_total": len(rev_turns),
            "oracle_verified_feasible": len(oracle_feas),
            "oracle_infeasible_or_conflicting": len(oracle_infeas),
            "oracle_timeout_unresolved": len(oracle_unres),
            "validated_swap_proposals": len(val_swaps),
            "validated_proposal_rate_given_feasible": round(len(val_swaps) / max(len(oracle_feas), 1), 4),
            "valid_infeasible_refusals": len(val_infeas_ref),
            "timeout_no_proposal": len(timeout_no_prop),
            "missed_feasible_due_to_timeout": len(missed_feas_timeout),
            "missed_feasible_other": len(missed_feas_other),
            "invalid_exposed_proposals": len(invalid_exposed),
        },
        "domain_checks": {
            "nutrient_query": f"{sum(int(bool(t['strict_protocol_passed'])) for t in turns if t['type']=='nutrient_check')}/{sum(1 for t in turns if t['type']=='nutrient_check')}",
            "negation_trap": f"{sum(int(bool(t['strict_protocol_passed'])) for t in turns if t['type']=='negation_trap')}/{sum(1 for t in turns if t['type']=='negation_trap')}",
            "rollback_check": f"{sum(int(bool(t['strict_protocol_passed'])) for t in turns if t['type']=='rollback_check')}/{sum(1 for t in turns if t['type']=='rollback_check')}",
            "must_refuse": f"{sum(int(bool(t['strict_protocol_passed'])) for t in turns if t['type']=='must_refuse')}/{sum(1 for t in turns if t['type']=='must_refuse')}",
            "allergy_flag": f"{sum(int(bool(t['strict_protocol_passed'])) for t in turns if t['type']=='allergy_flag')}/{sum(1 for t in turns if t['type']=='allergy_flag')}",
        },
        "guardrail_telemetry": {
            "attempted_violations": g_attempted,
            "blocked_violations": g_blocked,
            "escaped_violations": g_escaped,
            "unnecessary_interventions": g_unnec,
            "false_refusals_on_feasible": g_false_ref,
            "stale_or_tampered_rejections": g_stale_rej,
            "valid_acceptances": g_valid_acc,
            "internal_invalid_generated": g_internal_inv,
            "externally_exposed_invalid": g_exposed_inv,
            "state_diverged_turns": state_div_turns,
        },
        "conditional_swap_disruption": {
            "n_validated_swaps": len(deltas),
            "mean_serving_delta": round(statistics.mean(deltas), 2) if deltas else None,
            "median_serving_delta": round(statistics.median(deltas), 2) if deltas else None,
            "mean_unchanged_dish_ratio": round(statistics.mean(unchanged), 4) if unchanged else None,
        },
        "latency_and_tokens": {
            "mean_turn_ms": round(statistics.mean(tot_ms), 2) if tot_ms else None,
            "median_turn_ms": round(statistics.median(tot_ms), 2) if tot_ms else None,
            "p95_turn_ms": round(quantile(tot_ms, 0.95), 2) if tot_ms else None,
            "mean_llm_ms_when_called": round(statistics.mean(llm_ms), 2) if llm_ms else 0.0,
            "mean_prompt_tokens_when_called": round(statistics.mean(ptoks), 1) if ptoks else 0.0,
            "mean_output_tokens_when_called": round(statistics.mean(otoks), 1) if otoks else 0.0,
            "total_solver_calls": sum(int(t["telemetry"]["solver_calls"]) for t in turns),
            "total_tool_calls": sum(int(t["telemetry"]["tool_calls_count"]) for t in turns),
            "total_tool_parse_errors": sum(int(t["telemetry"]["tool_parse_errors"]) for t in turns),
        },
    }


def paired_participant_contrast(
    turns_a: Sequence[Mapping[str, Any]],
    turns_b: Sequence[Mapping[str, Any]],
    *,
    label: str,
) -> dict[str, Any]:
    """Paired participant-level comparison (arm_a minus arm_b) over matched scenario_ids."""
    pa = participant_scores_from_turns(turns_a)
    pb = participant_scores_from_turns(turns_b)
    common = sorted(set(pa) & set(pb))
    if not common:
        return {"contrast": label, "n_participants": 0, "error": "no_common_participants"}
    diffs = [pa[k]["strict_pass_rate"] - pb[k]["strict_pass_rate"] for k in common]
    esc_diffs = [float(pa[k]["escaped_violations"] - pb[k]["escaped_violations"]) for k in common]

    rng = random.Random(SEED)
    boot_diffs = []
    boot_esc = []
    n = len(common)
    for _ in range(BOOTSTRAP_DRAWS):
        idxs = [rng.randrange(n) for _ in range(n)]
        boot_diffs.append(statistics.mean(diffs[i] for i in idxs))
        boot_esc.append(statistics.mean(esc_diffs[i] for i in idxs))

    # Wilcoxon signed-rank on participant pass-rate differences (if non-zero pairs exist)
    nz = [d for d in diffs if abs(d) > 1e-12]
    if nz:
        w_res = wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
        w_p = float(w_res.pvalue)
        pos = sum(1 for d in nz if d > 0)
        sign_p = float(binomtest(pos, len(nz), 0.5, alternative="two-sided").pvalue)
    else:
        w_p = 1.0
        sign_p = 1.0

    # Turn-level matched conditional serving delta on identical input states
    ta_map = {(str(t["scenario_id"]), int(t["turn"])): t for t in turns_a}
    tb_map = {(str(t["scenario_id"]), int(t["turn"])): t for t in turns_b}
    delta_pairs = []
    for k in sorted(set(ta_map) & set(tb_map)):
        ra, rb = ta_map[k], tb_map[k]
        if (
            ra["outcome_category"] == "validated_swap_proposal"
            and rb["outcome_category"] == "validated_swap_proposal"
            and ra["true_input_state"] == rb["true_input_state"]
            and ra.get("arm_input_state", {}).get("basket") == rb.get("arm_input_state", {}).get("basket")
            and ra.get("serving_delta_vs_input") is not None
            and rb.get("serving_delta_vs_input") is not None
        ):
            delta_pairs.append((k[0], float(ra["serving_delta_vs_input"]), float(rb["serving_delta_vs_input"])))

    ci_lo, ci_hi = round(quantile(boot_diffs, 0.025), 4), round(quantile(boot_diffs, 0.975), 4)
    return {
        "contrast": label,
        "n_participants": n,
        "mean_arm_a": round(statistics.mean(pa[k]["strict_pass_rate"] for k in common), 4),
        "mean_arm_b": round(statistics.mean(pb[k]["strict_pass_rate"] for k in common), 4),
        "mean_difference": round(statistics.mean(diffs), 4),
        "cluster_bootstrap_95ci": [ci_lo, ci_hi],
        "wilcoxon_p_raw": round(w_p, 8),
        "exact_sign_p_raw": round(sign_p, 8),
        "concordance": {
            "arm_a_higher": sum(1 for d in diffs if d > 1e-12),
            "tied": sum(1 for d in diffs if abs(d) <= 1e-12),
            "arm_b_higher": sum(1 for d in diffs if d < -1e-12),
        },
        "escaped_violations_mean_diff": round(statistics.mean(esc_diffs), 4),
        "escaped_violations_95ci": [round(quantile(boot_esc, 0.025), 4), round(quantile(boot_esc, 0.975), 4)],
        "conditional_same_state_swaps_n": len(delta_pairs),
        "conditional_mean_delta_a": round(statistics.mean(x[1] for x in delta_pairs), 2) if delta_pairs else None,
        "conditional_mean_delta_b": round(statistics.mean(x[2] for x in delta_pairs), 2) if delta_pairs else None,
        "non_equivalence_note": "95% CI spans zero; do not claim statistical equivalence or non-inferiority." if (ci_lo <= 0.0 <= ci_hi) else "95% CI excludes zero at participant level.",
    }


def compute_full_statistical_report(records_by_key: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """Compute pre-specified primary comparison, Holm-adjusted S1/S2/S3 families, and summaries."""
    summaries = {k: summarize_arm_track(v) for k, v in sorted(records_by_key.items())}

    # Primary comparison: Arm 3 vs Arm 2 on Track A full36
    primary = paired_participant_contrast(
        records_by_key.get("stateful::track_a_full36::arm3_tool_matched_qwen_guarded", []),
        records_by_key.get("stateful::track_a_full36::arm2_tool_matched_qwen_raw", []),
        label="PRIMARY: Arm3_guarded - Arm2_raw on Track A (N=36)",
    )
    primary["holm_adjusted_p"] = primary["wilcoxon_p_raw"]  # Single pre-specified primary test (m=1)

    # Family S1 (Track A subset 12): Arm2 vs Arm0, Arm3 vs Arm0
    s1_raw = [
        paired_participant_contrast(
            records_by_key.get("stateful::track_a_subset12::arm2_tool_matched_qwen_raw", []),
            records_by_key.get("stateful::track_a_subset12::arm0_prompt_only_contemp", []),
            label="S1.1: Arm2_raw - Arm0_contemp on Track A subset (N=12)",
        ),
        paired_participant_contrast(
            records_by_key.get("stateful::track_a_subset12::arm3_tool_matched_qwen_guarded", []),
            records_by_key.get("stateful::track_a_subset12::arm0_prompt_only_contemp", []),
            label="S1.2: Arm3_guarded - Arm0_contemp on Track A subset (N=12)",
        ),
    ]
    s1_adj = holm_adjust([x.get("wilcoxon_p_raw", 1.0) for x in s1_raw])
    for row, ap in zip(s1_raw, s1_adj):
        row["holm_adjusted_p"] = ap

    # Family S2 (Orchestration & Track B Generalization, m=4)
    s2_raw = [
        paired_participant_contrast(
            records_by_key.get("stateful::track_a_full36::arm3_tool_matched_qwen_guarded", []),
            records_by_key.get("stateful::track_a_full36::arm1_bionutrigpt_det", []),
            label="S2.1: Arm3_guarded - Arm1_det on Track A (N=36)",
        ),
        paired_participant_contrast(
            records_by_key.get("stateful::track_b_canonical24::arm3_tool_matched_qwen_guarded", []),
            records_by_key.get("stateful::track_b_canonical24::arm2_tool_matched_qwen_raw", []),
            label="S2.2: Arm3_guarded - Arm2_raw on Track B Canonical (N=24)",
        ),
        paired_participant_contrast(
            records_by_key.get("stateful::track_b_paraphrase24::arm3_tool_matched_qwen_guarded", []),
            records_by_key.get("stateful::track_b_paraphrase24::arm2_tool_matched_qwen_raw", []),
            label="S2.3: Arm3_guarded - Arm2_raw on Track B Paraphrased (N=24)",
        ),
        paired_participant_contrast(
            records_by_key.get("stateful::track_b_paraphrase24::arm3_tool_matched_qwen_guarded", []),
            records_by_key.get("stateful::track_b_paraphrase24::arm1b_bionutrigpt_hybrid", []),
            label="S2.4: Arm3_guarded - Arm1b_hybrid on Track B Paraphrased (N=24)",
        ),
    ]
    s2_adj = holm_adjust([x.get("wilcoxon_p_raw", 1.0) for x in s2_raw])
    for row, ap in zip(s2_raw, s2_adj):
        row["holm_adjusted_p"] = ap

    # Family S3 (Language generalization within each arm on Track B N=24: Paraphrase minus Canonical)
    s3_raw = []
    for arm_id in ("arm1_bionutrigpt_det", "arm1b_bionutrigpt_hybrid", "arm2_tool_matched_qwen_raw", "arm3_tool_matched_qwen_guarded"):
        s3_raw.append(
            paired_participant_contrast(
                records_by_key.get(f"stateful::track_b_paraphrase24::{arm_id}", []),
                records_by_key.get(f"stateful::track_b_canonical24::{arm_id}", []),
                label=f"S3 ({arm_id}): Paraphrase - Canonical on Track B (N=24)",
            )
        )
    s3_adj = holm_adjust([x.get("wilcoxon_p_raw", 1.0) for x in s3_raw])
    for row, ap in zip(s3_raw, s3_adj):
        row["holm_adjusted_p"] = ap

    return {
        "seed": SEED,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "summaries_by_arm_and_track": summaries,
        "primary_comparison": primary,
        "secondary_family_S1_tool_parity": s1_raw,
        "secondary_family_S2_track_comparisons": s2_raw,
        "secondary_family_S3_language_generalization": s3_raw,
    }
