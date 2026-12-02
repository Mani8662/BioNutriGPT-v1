"""Pure frozen Arm C objective reconstruction; no solver or production imports."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Mapping, Sequence

from e5_core import CanonicalRow, Food

LAMBDA_BASE = 100.0
ETA = 0.25
TIER_WEIGHTS = (0.50, 0.35, 0.15)
ENERGY_TIERS = (0.025, 0.045)
OTHER_TIERS = (0.025, 0.050, 0.080)


@dataclass(frozen=True)
class ObjectiveBreakdown:
    total: float
    selection: float
    energy_deviation: float
    tier_bottlenecks: tuple[float, float, float]
    tier_shortfall_sums: tuple[float, float, float]


def reconstruct_arm_c(basket: Mapping[str, int], full_foods: Mapping[str, Food],
                      rows: Sequence[CanonicalRow], target_kcal: float) -> ObjectiveBreakdown:
    if not isfinite(target_kcal) or target_kcal <= 0 or not rows:
        raise ValueError("target and canonical rows required")
    if not basket or any(fid not in full_foods or type(q) is not int or not 1 <= q <= 3
                         for fid,q in basket.items()):
        raise ValueError("invalid basket")
    energy = 0.0
    selection = 0.0
    for fid,q in basket.items():
        f = full_foods[fid]
        e = f.nutrients.get("DR1TKCAL")
        if e is None or not isfinite(float(e)) or float(e) < 0:
            raise ValueError("unknown/invalid energy")
        energy += q*float(e)
        selection += 0.10*float(f.selection_cost)
    deviation = 150.0/max(target_kcal,1.0)*abs(energy-target_kcal)
    maxes: list[float] = []
    sums: list[float] = []
    for tier in range(3):
        shortfalls = []
        for row in rows:
            if row.is_energy and tier >= len(ENERGY_TIERS):
                continue
            rho = ENERGY_TIERS[tier] if row.is_energy else OTHER_TIERS[tier]
            if any(fid not in row.a or fid not in row.d2 for fid in basket):
                raise ValueError("row missing selected food coefficient")
            if any(not isfinite(row.a[fid]) or not isfinite(row.d2[fid]) or row.d2[fid] < 0
                   for fid in basket):
                raise ValueError("invalid canonical coefficient")
            lhs = sum((row.a[fid]+rho*row.d2[fid])*q for fid,q in basket.items())
            s = max(0.0,(lhs-row.rhs)/row.scale)
            if not isfinite(s):
                raise ValueError("non-finite shortfall")
            shortfalls.append(s)
        maxes.append(max(shortfalls,default=0.0))
        sums.append(sum(shortfalls))
    total = selection+deviation+LAMBDA_BASE*sum(
        TIER_WEIGHTS[j]*(maxes[j]+ETA*sums[j]) for j in range(3))
    return ObjectiveBreakdown(total,selection,deviation,tuple(maxes),tuple(sums))
