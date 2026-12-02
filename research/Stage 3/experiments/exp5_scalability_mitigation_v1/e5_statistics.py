"""Failure-inclusive E5 aggregation and adult-cluster inference; no experiment runs."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from e5_orchestration import EVALUATION_ARMS, MODES, RequestKey, RequestMatrix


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
