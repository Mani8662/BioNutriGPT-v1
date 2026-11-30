"""Build strictly disjoint N_dev=20, N_eval=100, and nested N_sub=20 NHANES 2017-2020
profiles (excluding all 565 historical Stage 1-3 + Exp 2 SEQNs) and frozen K=200
master-catalog perturbation suites (U1, U2, U3 at +/-5% and +/-10%).

Stores cohort extracts and .npz perturbation tensors in LOCAL_OUT_DIR:
C:/Users/MANI KUMAR/CURRENT/BioNutriGPT_LASI_Restricted_Data/Saved Model/exp3_catalog_scalability_v1_LOCAL/
Stores sanitized audit manifests in research/Stage 3/experiments/exp3_catalog_scalability_v1/.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
LESS_DATA_ROOT = EXP_DIR.parents[3]
EXP2_DIR = LESS_DATA_ROOT / "research" / "Stage 3" / "experiments" / "exp2_robust_margin_milp_v1"
LOCAL_OUT_DIR = Path(
    r"C:\Users\MANI KUMAR\CURRENT\BioNutriGPT_LASI_Restricted_Data\Saved Model\exp3_catalog_scalability_v1_LOCAL"
)

for sub in ("Stage 1", "Stage 1/Data", "Stage 2", "Stage 3", "research/Stage 1/scripts"):
    p = str(LESS_DATA_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)
if str(EXP2_DIR) not in sys.path:
    sys.path.insert(0, str(EXP2_DIR))
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import stage1_deployment as dep  # noqa: E402
import stage2_counterfactual_engine as s2  # noqa: E402
from prepare_stage1_repair_v2 import load  # noqa: E402
from exp2_cohort_and_perturbations import (  # noqa: E402
    _build_case_envelope,
    _build_feature_matrix,
    collect_all_historical_seqns,
)
from exp3_independent_verifier import ALL_NUTRIENT_CODES, NUT_IDX  # noqa: E402

DEV_COHORT_SEED = 202611304
EVAL_COHORT_SEED = 202611305
SUBCOHORT_SEED = 202611306
DEV_PERT_SEED = 202611306
EVAL_PERT_SEED = 202611307
N_DRAWS = 200
SEVERITIES = (0.05, 0.10)
MODELS = ("U1_food_scale_mc", "U2_independent_cell_mc", "U3_atwater_coherent_mc")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_all_565_excluded_seqns() -> tuple[set[int], dict[str, int]]:
    base_used, study_counts = collect_all_historical_seqns()
    exp2_seqns: set[int] = set()
    for fname in ("calib_cases_LOCAL.json", "eval_cases_LOCAL.json"):
        p = EXP2_DIR / fname
        if p.exists():
            rows = json.loads(p.read_text(encoding="utf-8"))
            exp2_seqns.update(int(r["SEQN"]) for r in rows)
    if not exp2_seqns:
        raise FileNotFoundError(f"Expected Exp 2 cohort files in {EXP2_DIR} to enforce 565-SEQN disjointness.")
    study_counts["Stage 3/exp2_robust_margin_milp_v1"] = len(exp2_seqns)
    return base_used | exp2_seqns, study_counts


def build_disjoint_cohorts(force: bool = False) -> dict[str, Any]:
    LOCAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev_path = LOCAL_OUT_DIR / "dev_cases_LOCAL.json"
    eval_path = LOCAL_OUT_DIR / "eval_cases_LOCAL.json"
    audit_path = EXP_DIR / "cohort_disjointness_audit.json"

    if not force and dev_path.exists() and eval_path.exists() and audit_path.exists():
        return json.loads(audit_path.read_text(encoding="utf-8"))

    pp = load("exp3_pp", str(LESS_DATA_ROOT / "Stage 1" / "Data" / "preprocess_for_training.py"))
    clean = pd.read_csv(LESS_DATA_ROOT / "Stage 1" / "Data" / "stage1_repaired_v2" / "temporal_clean.csv")
    raw = pd.read_csv(
        LESS_DATA_ROOT / "Stage 1" / "Data" / "NHANES_2017_2020_PrePandemic_Raw.csv",
        usecols=["SEQN", "BMXWT", "BMXHT", "RIDAGEYR", "RIAGENDR"],
    ).set_index("SEQN")

    feature_cols = [c for c in clean.columns if c not in set(pp.META_COLS + pp.TARGET_COLS) and c not in pp.MODEL_EXCLUDED_RAW_FEATURES]
    flags = pp.compute_missingness_indicators(clean, feature_cols)
    joined = clean[["SEQN"]].join(raw, on="SEQN", validate="one_to_one")
    eligible = (
        (flags.sum(axis=1) == 0)
        & joined["BMXWT"].between(30, 180)
        & joined["BMXHT"].between(120, 210)
        & (joined["RIDAGEYR"] >= 20)
        & joined["RIAGENDR"].isin([1, 2])
    )

    used_565, study_counts = collect_all_565_excluded_seqns()
    pool = clean[eligible & ~clean["SEQN"].isin(used_565)].sort_values("SEQN")
    assert len(pool) >= 120, f"Insufficient clean disjoint pool: {len(pool)}"

    dev_df = pool.sample(n=20, random_state=DEV_COHORT_SEED).sort_values("SEQN")
    dev_ids = set(dev_df["SEQN"].astype(int).tolist())

    eval_pool = pool[~pool["SEQN"].isin(dev_ids)].sort_values("SEQN")
    eval_df = eval_pool.sample(n=100, random_state=EVAL_COHORT_SEED).sort_values("SEQN")
    eval_ids = set(eval_df["SEQN"].astype(int).tolist())

    sub_df = eval_df.sample(n=20, random_state=SUBCOHORT_SEED).sort_values("SEQN")
    sub_ids = sorted(sub_df["SEQN"].astype(int).tolist())

    assert len(dev_ids) == 20 and len(eval_ids) == 100 and len(sub_ids) == 20
    assert not (dev_ids & used_565)
    assert not (eval_ids & used_565)
    assert not (dev_ids & eval_ids)
    assert set(sub_ids) < eval_ids

    artifacts = s2._load_preprocessing_artifacts(dep.PREPROCESSOR)
    pp_state = pp.PreprocessorState(**{f.name: artifacts[f.name] for f in fields(pp.PreprocessorState)})

    dev_vec_df = _build_feature_matrix(dev_df, pp, pp_state, flags)
    eval_vec_df = _build_feature_matrix(eval_df, pp, pp_state, flags)

    dev_cases = [
        _build_case_envelope(dev_vec_df.loc[idx].tolist(), raw.loc[int(row["SEQN"])], int(row["SEQN"]))
        for idx, row in dev_df.iterrows()
    ]
    eval_cases = [
        _build_case_envelope(eval_vec_df.loc[idx].tolist(), raw.loc[int(row["SEQN"])], int(row["SEQN"]))
        for idx, row in eval_df.iterrows()
    ]
    tmp_out = EXP2_DIR / "_tmp_stage2_dossier.json"
    if tmp_out.exists():
        tmp_out.unlink()

    dev_path.write_text(json.dumps(dev_cases, indent=2), encoding="utf-8")
    eval_path.write_text(json.dumps(eval_cases, indent=2), encoding="utf-8")

    audit = {
        "cohort_characterization": "previously_unused_nhanes_2017_2020_optimization_profiles",
        "temporal_clean_rows": int(len(clean)),
        "eligible_clean_adults": int(eligible.sum()),
        "historical_plus_exp2_excluded_seqns": int(len(used_565)),
        "excluded_seqn_breakdown_by_study": study_counts,
        "remaining_disjoint_eligible_pool": int(len(pool)),
        "n_dev": len(dev_cases),
        "n_eval": len(eval_cases),
        "n_sub_nested_in_n_eval": len(sub_ids),
        "dev_seqns": sorted(dev_ids),
        "eval_seqns": sorted(eval_ids),
        "sub_seqns": sub_ids,
        "overlap_dev_vs_excluded": len(dev_ids & used_565),
        "overlap_eval_vs_excluded": len(eval_ids & used_565),
        "overlap_dev_vs_eval": len(dev_ids & eval_ids),
        "dev_cohort_seed": DEV_COHORT_SEED,
        "eval_cohort_seed": EVAL_COHORT_SEED,
        "subcohort_seed": SUBCOHORT_SEED,
        "dev_cases_sha256": sha256_file(dev_path),
        "eval_cases_sha256": sha256_file(eval_path),
        "dev_cases_local_path": str(dev_path),
        "eval_cases_local_path": str(eval_path),
    }
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def _master_catalog_arrays() -> tuple[list[str], np.ndarray, np.ndarray]:
    """Build F_nom [M_max, 39] and unknown_mask from frozen C_max local JSON (preserving NaN)."""
    c_max_path = LOCAL_OUT_DIR / "catalogs" / "C_max.json"
    if not c_max_path.exists():
        raise FileNotFoundError(f"Build catalogs first before perturbations: missing {c_max_path}")
    rows = sorted(json.loads(c_max_path.read_text(encoding="utf-8")), key=lambda r: str(r["food_id"]))
    m = len(rows)
    k = len(ALL_NUTRIENT_CODES)
    F = np.zeros((m, k), dtype=np.float64)
    unk = np.zeros((m, k), dtype=bool)
    fids: list[str] = []
    for i, r in enumerate(rows):
        fids.append(str(r["food_id"]))
        u = set(r.get("unknown_nutrients", []))
        nps = r["nutrients_per_serving"]
        for j, code in enumerate(ALL_NUTRIENT_CODES):
            v = nps.get(code)
            if code in u or v is None:
                unk[i, j] = True
                F[i, j] = np.nan
            else:
                F[i, j] = float(v)
    return fids, F, unk


def generate_master_perturbation_suite(seed: int, n_draws: int = N_DRAWS) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    fids, F_nom, unk = _master_catalog_arrays()
    m, k = F_nom.shape
    rng = np.random.default_rng(seed)

    arrays: dict[str, np.ndarray] = {
        "food_ids": np.asarray(fids),
        "nutrient_codes": np.asarray(ALL_NUTRIENT_CODES),
        "F_nom": F_nom,
        "unknown_mask": unk,
    }
    audit: dict[str, Any] = {"seed": seed, "n_draws": n_draws, "master_food_count": m, "nutrient_count": k, "suites": {}}

    kcal_idx = NUT_IDX["DR1TKCAL"]
    p_idx, c_idx, f_idx = NUT_IDX["DR1TPROT"], NUT_IDX["DR1TCARB"], NUT_IDX["DR1TTFAT"]

    for model in MODELS:
        for sev in SEVERITIES:
            sev_tag = f"{int(round(sev * 100))}pct"
            key = f"{model}__{sev_tag}"
            if model == "U1_food_scale_mc":
                u = rng.uniform(-1.0, 1.0, size=(n_draws, m, 1))
                F_pert = F_nom[None, :, :] * (1.0 + sev * np.broadcast_to(u, (n_draws, m, k)))
            elif model == "U2_independent_cell_mc":
                u = rng.uniform(-1.0, 1.0, size=(n_draws, m, k))
                F_pert = F_nom[None, :, :] * (1.0 + sev * u)
            elif model == "U3_atwater_coherent_mc":
                u = rng.uniform(-1.0, 1.0, size=(n_draws, m, k))
                F_pert = F_nom[None, :, :] * (1.0 + sev * u)
                dp = F_pert[:, :, p_idx] - F_nom[None, :, p_idx]
                dc = F_pert[:, :, c_idx] - F_nom[None, :, c_idx]
                df = F_pert[:, :, f_idx] - F_nom[None, :, f_idx]
                F_pert[:, :, kcal_idx] = np.maximum(0.0, F_nom[None, :, kcal_idx] + 4.0 * dp + 4.0 * dc + 9.0 * df)
            else:
                raise ValueError(model)

            F_pert = np.where(unk[None, :, :], np.nan, np.maximum(0.0, F_pert))
            known_vals = F_pert[:, ~unk]
            assert np.isfinite(known_vals).all() and np.all(known_vals >= 0.0)
            assert np.all(np.isnan(F_pert[:, unk]))

            nom_e = F_nom[None, :, kcal_idx]
            rel_e = np.where(nom_e > 0, (F_pert[:, :, kcal_idx] - nom_e) / nom_e, 0.0)
            arrays[key] = F_pert.astype(np.float64)
            audit["suites"][key] = {
                "shape": list(F_pert.shape),
                "min_nonnegative_verified": True,
                "missingness_preserved_count": int(unk.sum()),
                "achieved_rel_energy_shift": {
                    "min": round(float(np.min(rel_e)), 6),
                    "p05": round(float(np.percentile(rel_e, 5)), 6),
                    "median": round(float(np.median(rel_e)), 6),
                    "p95": round(float(np.percentile(rel_e, 95)), 6),
                    "max": round(float(np.max(rel_e)), 6),
                },
            }
    return arrays, audit


def build_and_freeze_perturbations(force: bool = False) -> dict[str, Any]:
    LOCAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    eval_npz = LOCAL_OUT_DIR / "perturbations_eval_LOCAL.npz"
    dev_npz = LOCAL_OUT_DIR / "perturbations_dev_LOCAL.npz"
    audit_path = EXP_DIR / "perturbation_audit.json"

    if not force and eval_npz.exists() and dev_npz.exists() and audit_path.exists():
        return json.loads(audit_path.read_text(encoding="utf-8"))

    eval_arrs, eval_aud = generate_master_perturbation_suite(EVAL_PERT_SEED, n_draws=N_DRAWS)
    dev_arrs, dev_aud = generate_master_perturbation_suite(DEV_PERT_SEED, n_draws=N_DRAWS)

    np.savez_compressed(eval_npz, **eval_arrs)
    np.savez_compressed(dev_npz, **dev_arrs)

    combined = {
        "eval_perturbations_local": str(eval_npz),
        "eval_perturbations_sha256": sha256_file(eval_npz),
        "eval_suite": eval_aud,
        "dev_perturbations_local": str(dev_npz),
        "dev_perturbations_sha256": sha256_file(dev_npz),
        "dev_suite": dev_aud,
    }
    audit_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    return combined


if __name__ == "__main__":
    c_audit = build_disjoint_cohorts()
    print("Cohort audit written! Total excluded prior:", c_audit["historical_plus_exp2_excluded_seqns"], "| pool:", c_audit["remaining_disjoint_eligible_pool"])
    p_audit = build_and_freeze_perturbations()
    print("Perturbation audit written! Eval sha256:", p_audit["eval_perturbations_sha256"])
