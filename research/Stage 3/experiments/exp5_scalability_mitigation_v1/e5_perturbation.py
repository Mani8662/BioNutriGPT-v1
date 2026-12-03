"""Frozen, shared U2 +/-10% independent-cell draw replay; no solver calls."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from json import dumps
from typing import Mapping, Sequence

import numpy as np

from e5_verifier import FullVerifier, MACROS


@dataclass(frozen=True)
class SharedU2Tensor:
    food_ids: tuple[str,...]
    nutrient_codes: tuple[str,...]
    factors: np.ndarray  # [draw, master food, nutrient], uniform in [0.9,1.1]
    frozen_seed: int
    digest: str


@dataclass(frozen=True)
class ReplayResult:
    survival: float
    passed_draws: int
    total_draws: int
    tensor_digest: str
    passed_mask: tuple[bool, ...] = ()


def make_u2_tensor(food_ids: Sequence[str], nutrient_codes: Sequence[str], *,
                   frozen_seed: int, draws: int = 200) -> SharedU2Tensor:
    """Create only from a prespecified development/evaluation seed and master IDs."""
    ids=tuple(food_ids);codes=tuple(nutrient_codes)
    if draws<=0 or not ids or not codes or len(set(ids))!=len(ids) or len(set(codes))!=len(codes):
        raise ValueError("invalid master tensor dimensions")
    factors=np.random.default_rng(frozen_seed).uniform(.9,1.1,size=(draws,len(ids),len(codes)))
    identity=dumps({"food_ids":ids,"nutrient_codes":codes,"seed":frozen_seed},
                   sort_keys=True,separators=(",",":")).encode()
    digest=sha256(identity+factors.tobytes(order="C")).hexdigest()
    factors.setflags(write=False)
    return SharedU2Tensor(ids,codes,factors,frozen_seed,digest)


def slice_u2_tensor(master: SharedU2Tensor, sub_food_ids: Sequence[str]) -> SharedU2Tensor:
    """Slice a sub-catalog tensor from the master U2 tensor so shared foods have identical factors."""
    ids = tuple(sub_food_ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("invalid sub-catalog food IDs")
    by_food = {fid: i for i, fid in enumerate(master.food_ids)}
    missing = [fid for fid in ids if fid not in by_food]
    if missing:
        raise ValueError(f"sub-catalog foods missing from master tensor: {missing[:5]}")
    idx = [by_food[fid] for fid in ids]
    sliced = np.array(master.factors[:, idx, :], copy=True, order="C")
    identity = dumps({"food_ids": ids, "nutrient_codes": master.nutrient_codes, "seed": master.frozen_seed},
                     sort_keys=True, separators=(",", ":")).encode()
    digest = sha256(identity + sliced.tobytes(order="C")).hexdigest()
    sliced.setflags(write=False)
    return SharedU2Tensor(ids, master.nutrient_codes, sliced, master.frozen_seed, digest)


def replay_u2(verifier: FullVerifier, basket: Mapping[str,int], tensor: SharedU2Tensor, *,
              require_200: bool = True) -> ReplayResult:
    """Failure-inclusive replay under the same tensor for a matched four-arm block."""
    arr=tensor.factors
    if (arr.ndim!=3 or arr.shape[1:]!=(len(tensor.food_ids),len(tensor.nutrient_codes))
        or (require_200 and arr.shape[0]!=200)
        or not np.isfinite(arr).all() or np.any(arr<.9-1e-12) or np.any(arr>1.1+1e-12)):
        raise ValueError("invalid U2 tensor")
    identity=dumps({"food_ids":tensor.food_ids,"nutrient_codes":tensor.nutrient_codes,
        "seed":tensor.frozen_seed},sort_keys=True,separators=(",",":")).encode()
    if sha256(identity+arr.tobytes(order="C")).hexdigest()!=tensor.digest:
        raise ValueError("U2 tensor digest mismatch")
    if len(set(tensor.food_ids))!=len(tensor.food_ids) or len(set(tensor.nutrient_codes))!=len(tensor.nutrient_codes):
        raise ValueError("duplicate tensor axes")
    specs=verifier._specs()
    if set(specs)!=set(tensor.nutrient_codes) or not set(basket)<=set(tensor.food_ids):
        raise ValueError("tensor/catalog nutrient or food mismatch")
    if not verifier.verify(basket).accepted:
        return ReplayResult(0.,0,arr.shape[0],tensor.digest,())
    by_food={fid:i for i,fid in enumerate(tensor.food_ids)}
    by_code={code:i for i,code in enumerate(tensor.nutrient_codes)}
    ids=tuple(basket)
    nominal=np.asarray([[float(verifier.foods[fid].nutrients[code])
                         if verifier.foods[fid].nutrients.get(code) is not None else np.nan
                         for code in tensor.nutrient_codes]
                        for fid in ids],dtype=float)
    perturbed=nominal[None,:,:]*arr[:,[by_food[fid] for fid in ids],:]
    totals=np.einsum("dmc,m->dc",perturbed,np.asarray([basket[fid] for fid in ids],dtype=float),optimize=True)
    valid=np.ones(arr.shape[0],dtype=bool)
    T=verifier._target();kcal=totals[:,by_code["DR1TKCAL"]]
    valid&=np.isfinite(kcal)&(kcal>0)&(kcal>=.95*T-max(1e-4,1e-6*T))&(kcal<=1.05*T+max(1e-4,1e-6*T))
    for code,spec in specs.items():
        if (spec.get("rule_provenance") or {}).get("planning_role") in {"report_only","exposure_reporting"}:
            continue
        col=totals[:,by_code[code]]
        valid&=np.isfinite(col)&(col>=float(spec["min_bound"])-1e-4)&(col<=float(spec["max_bound"])+1e-4)
    for code,factor,lo,hi,_ in MACROS:
        share=factor*totals[:,by_code[code]]/np.maximum(kcal,1e-9)
        valid&=(share>=lo-1e-6)&(share<=hi+1e-6)
    valid&=totals[:,by_code["DR1TFIBE"]]>=.014*kcal-1e-4
    ratio=float(specs["DR1TSODI"]["baseline"])/(float(specs["DR1TPOTA"]["baseline"])+1.)
    valid&=totals[:,by_code["DR1TSODI"]]/(totals[:,by_code["DR1TPOTA"]]+1.)<=ratio+1e-4
    passed=int(valid.sum())
    mask=tuple(bool(x) for x in valid.tolist())
    return ReplayResult(passed/len(valid),passed,len(valid),tensor.digest,mask)
