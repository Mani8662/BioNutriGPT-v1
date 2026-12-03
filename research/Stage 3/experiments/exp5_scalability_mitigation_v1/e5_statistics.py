"""Failure-inclusive E5 aggregation and adult-cluster inference; no experiment runs."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from e5_orchestration import CATALOGS, EVALUATION_ARMS, MODES, RequestKey, RequestMatrix


@dataclass(frozen=True)
class CaseOutcome:
    key: RequestKey
    status: str
    nominal_valid: bool
    u2_survival: float
    total_seconds: float
    dish_count: int
    source_count: int
    draw_digest: str
    solver_calls: int

    def __post_init__(self) -> None:
        if not 0.<=self.u2_survival<=1. or self.total_seconds<0 or self.solver_calls<0:
            raise ValueError("invalid outcome values")
        if self.status!="accepted" and (self.nominal_valid or self.u2_survival!=0.):
            raise ValueError("failed/late plans must contribute zero unconditional survival")
        if self.status=="accepted" and not self.nominal_valid:
            raise ValueError("accepted plan lacks nominal verification")


def validate_complete_records(matrix: RequestMatrix, records: Sequence[CaseOutcome],
                              phase: str) -> dict[RequestKey,CaseOutcome]:
    expected=set(matrix.calibration if phase=="calibration" else matrix.evaluation)
    out={r.key:r for r in records}
    if len(out)!=len(records) or set(out)!=expected:
        raise ValueError("missing, duplicate or unexpected E5 request records")
    if sum(r.solver_calls for r in records)> (600 if phase=="calibration" else 5400):
        raise ValueError("maximum solver-call budget exceeded")
    if phase=="evaluation":
        blocks={}
        for r in records:
            block=(r.key.participant_id,r.key.dietary_mode,r.key.catalog)
            blocks.setdefault(block,[]).append(r)
        for block,group in blocks.items():
            if {r.key.configuration for r in group}!=set(EVALUATION_ARMS) or len({r.draw_digest for r in group})!=1:
                raise ValueError(f"unmatched arm/draw block:{block}")
    return out


def paired_adult_differences(records: Sequence[CaseOutcome], *, catalog: str = "Cmax_670",
                             arm_a: str = "full_C", arm_b: str = "adaptive_C",
                             expected_adults: int | None = 100) -> np.ndarray:
    by={(r.key.participant_id,r.key.dietary_mode,r.key.catalog,r.key.configuration):r
        for r in records if r.key.phase=="evaluation"}
    adults=sorted({pid for pid,mode,cat,arm in by if cat==catalog})
    if expected_adults is not None and len(adults)!=expected_adults:
        raise ValueError("unexpected adult count")
    diffs=[]
    for pid in adults:
        mode_diffs=[]
        for mode in MODES:
            a=by[(pid,mode,catalog,arm_a)]
            b=by[(pid,mode,catalog,arm_b)]
            if a.draw_digest!=b.draw_digest:
                raise ValueError("unpaired U2 draws")
            mode_diffs.append(b.u2_survival-a.u2_survival)
        diffs.append(float(np.mean(mode_diffs)))
    return np.asarray(diffs,dtype=float)


def primary_inference(adult_differences: Sequence[float], *, seed: int,
                      bootstrap_replicates: int = 10000,
                      signflip_replicates: int = 10000) -> dict[str,float | tuple[float,float]]:
    """Adults, not modes or draws, are independent resampling/sign-flip units."""
    d=np.asarray(adult_differences,dtype=float)
    if d.ndim!=1 or len(d)<2 or not np.isfinite(d).all():
        raise ValueError("invalid adult-level paired differences")
    rng=np.random.default_rng(seed);observed=float(d.mean())
    bootstrap=np.empty(bootstrap_replicates)
    for j in range(bootstrap_replicates):
        bootstrap[j]=d[rng.integers(0,len(d),size=len(d))].mean()
    lo,hi=np.quantile(bootstrap,[.025,.975],method="linear")
    extreme=0
    for _ in range(signflip_replicates):
        signed=float((d*rng.choice((-1.,1.),size=len(d))).mean())
        extreme+=abs(signed)>=abs(observed)-1e-15
    return {"mean_difference":observed,"percentile_95ci":(float(lo),float(hi)),
            "signflip_two_sided_p":(extreme+1)/(signflip_replicates+1)}


def holm_adjust(p_values: Mapping[str,float]) -> dict[str,float]:
    ordered=sorted(p_values.items(),key=lambda item:(item[1],item[0]))
    if any(not 0<=p<=1 for _,p in ordered):raise ValueError("invalid p-value")
    adjusted={};running=0.
    for i,(name,p) in enumerate(ordered):
        running=max(running,min(1.,(len(ordered)-i)*p))
        adjusted[name]=running
    return adjusted


def select_calibration(metrics: Mapping[str,tuple[float,float,float,float,float]]) -> tuple[str,str]:
    """(survival, nominal validity, p95 time, food diversity, source diversity)."""
    fixed={k:v for k,v in metrics.items() if k in {"fixed_80","fixed_160"}}
    adaptive={k:v for k,v in metrics.items() if k in {"adaptive_80_160_full","adaptive_160_320_full"}}
    if len(fixed)!=2 or len(adaptive)!=2:raise ValueError("incomplete calibration candidates")
    def winner(group: Mapping[str,tuple[float,float,float,float,float]]) -> str:
        if any(len(v)!=5 or not np.isfinite(v).all() for v in group.values()):
            raise ValueError("invalid calibration metrics")
        best=max(v[0] for v in group.values())
        tied=[k for k,v in group.items() if best-v[0]<=1e-12]
        return min(tied,key=lambda k:(-group[k][1],group[k][2],
                                      -group[k][3],-group[k][4],k))
    return winner(fixed),winner(adaptive)


DIVERSITY_ENDPOINT_DEFINITION = (
    "failure_inclusive_distinct_dish_count: number of distinct dishes in the accepted, "
    "independently verified basket (0 for failed, invalid, unverifiable, or late plans); "
    "source_count (distinct food sources) is reported descriptively alongside."
)


def _outcome_metric(o: CaseOutcome, metric: str) -> float:
    if metric == "u2_survival":
        return float(o.u2_survival)
    if metric == "nominal_valid":
        return 1.0 if o.nominal_valid else 0.0
    if metric == "total_seconds":
        return float(o.total_seconds)
    if metric == "dish_count":
        return float(o.dish_count)
    if metric == "source_count":
        return float(o.source_count)
    raise ValueError(f"unsupported metric: {metric}")


def paired_adult_metric_differences(
    records: Sequence[CaseOutcome],
    *,
    metric: str,
    catalog: str = "Cmax_670",
    arm_a: str = "full_C",
    arm_b: str = "adaptive_C",
    expected_adults: int | None = 100,
) -> np.ndarray:
    by = {
        (r.key.participant_id, r.key.dietary_mode, r.key.catalog, r.key.configuration): r
        for r in records
        if r.key.phase == "evaluation"
    }
    adults = sorted({pid for pid, mode, cat, arm in by if cat == catalog})
    if expected_adults is not None and len(adults) != expected_adults:
        raise ValueError("unexpected adult count")
    diffs = []
    for pid in adults:
        mode_diffs = []
        for mode in MODES:
            a = by[(pid, mode, catalog, arm_a)]
            b = by[(pid, mode, catalog, arm_b)]
            if a.draw_digest != b.draw_digest:
                raise ValueError("unpaired U2 draws")
            mode_diffs.append(_outcome_metric(b, metric) - _outcome_metric(a, metric))
        diffs.append(float(np.mean(mode_diffs)))
    return np.asarray(diffs, dtype=float)


def compute_draw_mc_uncertainty(
    records: Sequence[CaseOutcome],
    *,
    catalog: str = "Cmax_670",
    arm_a: str = "full_C",
    arm_b: str = "adaptive_C",
    draws: int = 200,
    draw_masks_by_key: Mapping[RequestKey, str] | None = None,
) -> dict[str, Any]:
    """Quantify Monte Carlo uncertainty from the fixed 200-draw U2 tensor separately from adult sampling."""
    by = {
        (r.key.participant_id, r.key.dietary_mode, r.key.catalog, r.key.configuration): r
        for r in records
        if r.key.phase == "evaluation"
    }
    adults = sorted({pid for pid, mode, cat, arm in by if cat == catalog})
    # Independent-arm binomial MC variance upper bound per adult-averaged difference
    adult_vars = []
    for pid in adults:
        mode_vars = []
        for mode in MODES:
            pa = float(by[(pid, mode, catalog, arm_a)].u2_survival)
            pb = float(by[(pid, mode, catalog, arm_b)].u2_survival)
            mode_vars.append((pa * (1.0 - pa) + pb * (1.0 - pb)) / float(draws))
        adult_vars.append(float(np.sum(mode_vars)) / float(len(MODES) ** 2))
    indep_mc_se = float(np.sqrt(np.sum(adult_vars) / float(len(adults) ** 2))) if adults else 0.0

    exact_paired_mc_se: float | None = None
    if draw_masks_by_key is not None and adults:
        per_draw_means = np.zeros(draws, dtype=float)
        all_present = True
        for pid in adults:
            for mode in MODES:
                ra = by[(pid, mode, catalog, arm_a)]
                rb = by[(pid, mode, catalog, arm_b)]
                ma = draw_masks_by_key.get(ra.key, "")
                mb = draw_masks_by_key.get(rb.key, "")
                va = np.fromiter((1.0 if ch == "1" else 0.0 for ch in ma), dtype=float, count=draws) if len(ma) == draws else (np.zeros(draws) if not ra.nominal_valid else None)
                vb = np.fromiter((1.0 if ch == "1" else 0.0 for ch in mb), dtype=float, count=draws) if len(mb) == draws else (np.zeros(draws) if not rb.nominal_valid else None)
                if va is None or vb is None:
                    all_present = False
                    break
                per_draw_means += (vb - va) / float(len(adults) * len(MODES))
            if not all_present:
                break
        if all_present and draws > 1:
            exact_paired_mc_se = float(np.std(per_draw_means, ddof=1) / np.sqrt(draws))

    return {
        "draws": draws,
        "exact_paired_draw_mc_se": round(exact_paired_mc_se, 8) if exact_paired_mc_se is not None else None,
        "independent_arm_binomial_mc_se": round(indep_mc_se, 8),
        "interpretation": (
            "Reported confidence intervals are conditional on the fixed 200-draw U2 tensor and 100-adult "
            "evaluation cohort; draw_mc_se quantifies additional Monte Carlo variability from finite U2 draws."
        ),
    }


def summarize_by_catalog_and_arm(
    records: Sequence[CaseOutcome],
    *,
    budget_seconds: float = 5.0,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Complete descriptive aggregation for every catalog and arm (failure-inclusive and conditional-valid)."""
    by_ca: dict[tuple[str, str], list[CaseOutcome]] = {
        (cat, arm): [] for cat in CATALOGS for arm in EVALUATION_ARMS
    }
    for r in records:
        if r.key.phase == "evaluation":
            by_ca[(r.key.catalog, r.key.configuration)].append(r)

    out: dict[str, dict[str, dict[str, Any]]] = {cat: {} for cat in CATALOGS}
    for cat in CATALOGS:
        for arm in EVALUATION_ARMS:
            rows = by_ca[(cat, arm)]
            n = len(rows)
            if n == 0:
                continue
            acc_rows = [r for r in rows if r.status == "accepted"]
            valid_rows = [r for r in rows if r.nominal_valid]
            times = [r.total_seconds for r in rows]
            overruns = sum(1 for r in rows if r.total_seconds > budget_seconds or r.status == "deadline_exceeded")
            out[cat][arm] = {
                "requests": n,
                "accepted_count": len(acc_rows),
                "accepted_rate": round(len(acc_rows) / n, 6),
                "nominal_validity_rate": round(len(valid_rows) / n, 6),
                "failure_inclusive_u2_survival": round(float(np.mean([r.u2_survival for r in rows])), 6),
                "conditional_valid_count": len(valid_rows),
                "conditional_valid_u2_survival": round(float(np.mean([r.u2_survival for r in valid_rows])), 6) if valid_rows else None,
                "status_counts": dict(Counter(r.status for r in rows)),
                "p50_seconds": round(float(np.quantile(times, 0.50, method="linear")), 6),
                "p95_seconds": round(float(np.quantile(times, 0.95, method="linear")), 6),
                "p99_seconds": round(float(np.quantile(times, 0.99, method="linear")), 6),
                "max_seconds": round(float(np.max(times)), 6),
                "overrun_count": overruns,
                "overrun_rate": round(overruns / n, 6),
                "mean_dish_count": round(float(np.mean([r.dish_count for r in rows])), 6),
                "mean_source_count": round(float(np.mean([r.source_count for r in rows])), 6),
                "conditional_valid_mean_dish_count": round(float(np.mean([r.dish_count for r in valid_rows])), 6) if valid_rows else None,
                "conditional_valid_mean_source_count": round(float(np.mean([r.source_count for r in valid_rows])), 6) if valid_rows else None,
                "participant_solver_calls": sum(r.solver_calls for r in rows),
            }
    return out


def build_evaluation_statistical_report(
    records: Sequence[CaseOutcome],
    *,
    seed: int,
    draw_masks_by_key: Mapping[RequestKey, str] | None = None,
    budget_seconds: float = 5.0,
) -> dict[str, Any]:
    """Implement Statistical_Analysis_Plan.md for locked 100-adult E5 evaluation."""
    eval_records = [r for r in records if r.key.phase == "evaluation"]
    n_adults = len({r.key.participant_id for r in eval_records})

    prim_diffs = paired_adult_metric_differences(
        eval_records, metric="u2_survival", catalog="Cmax_670", arm_a="full_C", arm_b="adaptive_C", expected_adults=n_adults
    )
    prim_inf = primary_inference(prim_diffs, seed=seed, bootstrap_replicates=10000, signflip_replicates=10000)
    mc_unc = compute_draw_mc_uncertainty(
        eval_records, catalog="Cmax_670", arm_a="full_C", arm_b="adaptive_C", draws=200, draw_masks_by_key=draw_masks_by_key
    )

    sec_specs = [
        ("adaptive_vs_full_C_nominal_validity", "full_C", "adaptive_C", "nominal_valid"),
        ("adaptive_vs_full_C_total_seconds", "full_C", "adaptive_C", "total_seconds"),
        ("adaptive_vs_full_C_diversity_dishes", "full_C", "adaptive_C", "dish_count"),
        ("reduced_vs_full_C_u2_survival", "full_C", "reduced_C", "u2_survival"),
    ]
    sec_raw: dict[str, dict[str, Any]] = {}
    sec_pvals: dict[str, float] = {}
    for name, a_arm, b_arm, metric in sec_specs:
        d = paired_adult_metric_differences(
            eval_records, metric=metric, catalog="Cmax_670", arm_a=a_arm, arm_b=b_arm, expected_adults=n_adults
        )
        inf = primary_inference(d, seed=seed, bootstrap_replicates=10000, signflip_replicates=10000)
        sec_raw[name] = {
            "arm_a": a_arm,
            "arm_b": b_arm,
            "metric": metric,
            "catalog": "Cmax_670",
            **inf,
        }
        sec_pvals[name] = float(inf["signflip_two_sided_p"])
    holm_p = holm_adjust(sec_pvals)
    for name in sec_raw:
        sec_raw[name]["holm_adjusted_p"] = holm_p[name]

    src_diffs = paired_adult_metric_differences(
        eval_records, metric="source_count", catalog="Cmax_670", arm_a="full_C", arm_b="adaptive_C", expected_adults=n_adults
    )
    src_inf = primary_inference(src_diffs, seed=seed, bootstrap_replicates=10000, signflip_replicates=10000)

    return {
        "experiment_id": "exp5_scalability_mitigation_v1",
        "phase": "evaluation",
        "n_adults": n_adults,
        "bootstrap_seed": seed,
        "bootstrap_replicates": 10000,
        "signflip_replicates": 10000,
        "diversity_endpoint_definition": DIVERSITY_ENDPOINT_DEFINITION,
        "primary_comparison": {
            "hypothesis": "adaptive_C minus full_C failure-inclusive U2 +/-10% survival at Cmax_670",
            "catalog": "Cmax_670",
            "arm_a": "full_C",
            "arm_b": "adaptive_C",
            **prim_inf,
            "signflip_assumptions": (
                "Paired two-sided sign-flip test flips each adult's three-mode mean difference jointly; "
                "relies on a sharp symmetric/exchangeable zero-effect null across independent adults. "
                "If symmetry is questionable, treat the sign-flip p-value as exploratory and retain the "
                "10,000-resample participant-cluster bootstrap 95% CI as primary uncertainty."
            ),
            "draw_monte_carlo_uncertainty": mc_unc,
        },
        "holm_secondary_family": sec_raw,
        "descriptive_source_diversity_adaptive_vs_full_C_at_670": {
            "metric": "source_count",
            "catalog": "Cmax_670",
            **src_inf,
        },
        "descriptive_by_catalog_and_arm": summarize_by_catalog_and_arm(eval_records, budget_seconds=budget_seconds),
    }
