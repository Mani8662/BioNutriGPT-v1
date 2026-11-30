"""Build disjoint N_calib=25 and N_eval=100 cohorts (excluding all 440 historical SEQNs)
and frozen K=200 vectorized uncertainty sensitivity suites (U1, U2, U3 at +/-5% and +/-10%).

Strictly separates calibration perturbation seed (202611303) from evaluation seed (202611302),
verifies nonnegative nutrient coefficients, preserves missingness (NaN), and logs realized
U3 energy shift distributions.
"""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[3]

for sub in ("Stage 1", "Stage 1/Data", "Stage 2", "Stage 3", "research/Stage 1/scripts"):
    p = str(REPO_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import os  # noqa: E402
import stage1_deployment as dep  # noqa: E402
import stage2_counterfactual_engine as s2  # noqa: E402
from prepare_stage1_repair_v2 import load  # noqa: E402

CALIB_COHORT_SEED = 202611300
EVAL_COHORT_SEED = 202611301
EVAL_PERT_SEED = 202611302
CALIB_PERT_SEED = 202611303
N_DRAWS = 200
SEVERITIES = (0.05, 0.10)
MODELS = ("U1_food_scale_mc", "U2_independent_cell_mc", "U3_atwater_coherent_mc")

ALL_NUTRIENT_CODES = [
    "DR1TKCAL", "DR1TPROT", "DR1TCARB", "DR1TSUGR", "DR1TFIBE",
    "DR1TTFAT", "DR1TSFAT", "DR1TMFAT", "DR1TPFAT", "DR1TCHOL",
    "DR1TATOC", "DR1TRET", "DR1TVARA", "DR1TACAR", "DR1TBCAR",
    "DR1TLYCO", "DR1TLZ", "DR1TVB1", "DR1TVB2", "DR1TNIAC",
    "DR1TVB6", "DR1TFOLA", "DR1TFA", "DR1TFF", "DR1TFDFE",
    "DR1TVB12", "DR1TVC", "DR1TVK", "DR1TCALC", "DR1TPHOS",
    "DR1TMAGN", "DR1TIRON", "DR1TZINC", "DR1TCOPP", "DR1TSODI",
    "DR1TPOTA", "DR1TSELE", "DR1TCAFF", "DR1TALCO",
]
IDX = {c: i for i, c in enumerate(ALL_NUTRIENT_CODES)}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_all_historical_seqns() -> tuple[set[int], dict[str, int]]:
    """Recursively collect every SEQN used in Stage 1 downstream and Stage 2/3 cohorts."""
    by_study: dict[str, set[int]] = {}
    for stage_dir in ("Stage 2", "Stage 3"):
        base = REPO_ROOT / "research" / stage_dir
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if not p.is_file() or "original_document" in str(p).lower() or "exp2_robust_margin_milp_v1" in str(p):
                continue
            rel = p.relative_to(REPO_ROOT / "research")
            study = "/".join(rel.parts[:3]) if len(rel.parts) >= 3 else "/".join(rel.parts)
            found: set[int] = set()
            if p.suffix.lower() == ".csv":
                try:
                    df = pd.read_csv(p, usecols=lambda c: c == "SEQN")
                    if "SEQN" in df.columns:
                        found = set(pd.to_numeric(df["SEQN"], errors="coerce").dropna().astype(int))
                except Exception:
                    pass
            elif p.suffix.lower() == ".json" and p.stat().st_size < 50_000_000:
                try:
                    txt = p.read_text(encoding="utf-8-sig")
                    if "SEQN" in txt:
                        obj = json.loads(txt)

                        def walk(o: Any) -> None:
                            if isinstance(o, dict):
                                if "SEQN" in o and isinstance(o["SEQN"], (int, float)):
                                    found.add(int(o["SEQN"]))
                                for v in o.values():
                                    walk(v)
                            elif isinstance(o, list):
                                for v in o:
                                    walk(v)

                        walk(obj)
                except Exception:
                    pass
            if found:
                by_study.setdefault(study, set()).update(found)

    ds_csv = REPO_ROOT / "research" / "Stage 1" / "checkpoints_and_reports" / "stage1_downstream_study_v1" / "selected_participants_LOCAL.csv"
    if ds_csv.exists():
        by_study["Stage 1/downstream_study_v1"] = set(pd.read_csv(ds_csv).SEQN.astype(int))

    union_ids: set[int] = set()
    counts: dict[str, int] = {}
    for k, s in sorted(by_study.items()):
        counts[k] = len(s)
        union_ids |= s
    return union_ids, counts


def _build_feature_matrix(df: pd.DataFrame, pp: Any, state: Any, flags: pd.DataFrame) -> pd.DataFrame:
    cont = df[state.base_continuous_cols].astype(float)
    return pd.concat([
        cont,
        pp.add_clinical_features(cont),
        pp.encode_binary_and_nominal(df, state.binary_modes, state.nominal_modes),
        flags.loc[df.index],
    ], axis=1)[list(s2.FEATURE_COLS)]


def _build_case_envelope(vec: list[float], raw_row: pd.Series, seqn: int) -> dict[str, Any]:
    weight = float(raw_row["BMXWT"])
    height = float(raw_row["BMXHT"])
    age = float(raw_row["RIDAGEYR"])
    sex = int(raw_row["RIAGENDR"])
    meta = {
        "weight_kg": weight,
        "height_cm": height,
        "age_years": age,
        "is_female": bool(sex == 2),
        "activity_level": "sedentary",
        "renal_disease": None,
        "pregnant": None,
        "lactating": None,
    }
    tmp_out = EXP_DIR / "_tmp_stage2_dossier.json"
    os.environ["BIONUTRIGPT_STAGE2_JSON"] = str(tmp_out)
    dossier = s2.generate_counterfactual_prescription(vec, meta)
    dossier.setdefault("patient_metadata", meta)
    return {
        "SEQN": int(seqn),
        "age_years": age,
        "sex_code": sex,
        "weight_kg": weight,
        "height_cm": height,
        "stage2_input": dossier,
    }


def build_disjoint_cohorts(force: bool = False) -> dict[str, Any]:
    calib_path = EXP_DIR / "calib_cases_LOCAL.json"
    eval_path = EXP_DIR / "eval_cases_LOCAL.json"
    audit_path = EXP_DIR / "cohort_disjointness_audit.json"

    if not force and calib_path.exists() and eval_path.exists() and audit_path.exists():
        return json.loads(audit_path.read_text(encoding="utf-8"))

    pp = load("exp2_pp", str(REPO_ROOT / "Stage 1" / "Data" / "preprocess_for_training.py"))
    clean = pd.read_csv(REPO_ROOT / "Stage 1" / "Data" / "stage1_repaired_v2" / "temporal_clean.csv")
    raw = pd.read_csv(
        REPO_ROOT / "Stage 1" / "Data" / "NHANES_2017_2020_PrePandemic_Raw.csv",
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

    used_ids, study_counts = collect_all_historical_seqns()
    pool = clean[eligible & ~clean["SEQN"].isin(used_ids)].sort_values("SEQN")
    assert len(pool) >= 125, f"Insufficient clean disjoint pool: {len(pool)}"

    calib_df = pool.sample(n=25, random_state=CALIB_COHORT_SEED).sort_values("SEQN")
    calib_ids = set(calib_df["SEQN"].astype(int).tolist())

    eval_pool = pool[~pool["SEQN"].isin(calib_ids)].sort_values("SEQN")
    eval_df = eval_pool.sample(n=100, random_state=EVAL_COHORT_SEED).sort_values("SEQN")
    eval_ids = set(eval_df["SEQN"].astype(int).tolist())

    assert len(calib_ids) == 25 and len(eval_ids) == 100
    assert not (calib_ids & used_ids)
    assert not (eval_ids & used_ids)
    assert not (calib_ids & eval_ids)

    artifacts = s2._load_preprocessing_artifacts(dep.PREPROCESSOR)
    pp_state = pp.PreprocessorState(**{f.name: artifacts[f.name] for f in fields(pp.PreprocessorState)})

    calib_vec_df = _build_feature_matrix(calib_df, pp, pp_state, flags)
    eval_vec_df = _build_feature_matrix(eval_df, pp, pp_state, flags)

    calib_cases = [
        _build_case_envelope(calib_vec_df.loc[idx].tolist(), raw.loc[int(row["SEQN"])], int(row["SEQN"]))
        for idx, row in calib_df.iterrows()
    ]
    eval_cases = [
        _build_case_envelope(eval_vec_df.loc[idx].tolist(), raw.loc[int(row["SEQN"])], int(row["SEQN"]))
        for idx, row in eval_df.iterrows()
    ]
    tmp_out = EXP_DIR / "_tmp_stage2_dossier.json"
    if tmp_out.exists():
        tmp_out.unlink()

    calib_path.write_text(json.dumps(calib_cases, indent=2), encoding="utf-8")
    eval_path.write_text(json.dumps(eval_cases, indent=2), encoding="utf-8")

    audit = {
        "temporal_clean_rows": int(len(clean)),
        "eligible_clean_adults": int(eligible.sum()),
        "historical_union_excluded_seqns": int(len(used_ids)),
        "historical_seqn_breakdown_by_study": study_counts,
        "remaining_disjoint_eligible_pool": int(len(pool)),
        "n_calib": len(calib_cases),
        "n_eval": len(eval_cases),
        "overlap_calib_vs_historical": len(calib_ids & used_ids),
        "overlap_eval_vs_historical": len(eval_ids & used_ids),
        "overlap_calib_vs_eval": len(calib_ids & eval_ids),
        "calib_cohort_seed": CALIB_COHORT_SEED,
        "eval_cohort_seed": EVAL_COHORT_SEED,
        "calib_cases_sha256": sha256_file(calib_path),
        "eval_cases_sha256": sha256_file(eval_path),
    }
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def _catalog_base_arrays() -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return (food_ids, F_nom [49, 39] with NaN where unknown, unknown_mask [49, 39] bool)."""
    rows = json.loads((REPO_ROOT / "Stage 3" / "food_composition_cooked_sourced.json").read_text(encoding="utf-8"))
    rows = sorted(rows, key=lambda r: str(r["food_id"]))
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


def generate_perturbation_suite(
    seed: int,
    n_draws: int = N_DRAWS,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Generate frozen perturbation tensors [n_draws, 49, 39] for U1, U2, U3 across 5% and 10%."""
    fids, F_nom, unk = _catalog_base_arrays()
    m, k = F_nom.shape
    rng = np.random.default_rng(seed)

    arrays: dict[str, np.ndarray] = {
        "food_ids": np.asarray(fids),
        "nutrient_codes": np.asarray(ALL_NUTRIENT_CODES),
        "F_nom": F_nom,
        "unknown_mask": unk,
    }
    audit: dict[str, Any] = {
        "seed": seed,
        "n_draws": n_draws,
        "food_count": m,
        "nutrient_count": k,
        "suites": {},
    }

    kcal_idx = IDX["DR1TKCAL"]
    p_idx, c_idx, f_idx = IDX["DR1TPROT"], IDX["DR1TCARB"], IDX["DR1TTFAT"]

    # Sample nested unit uniform shocks u in [-1, 1] per severity/model independently
    for model in MODELS:
        for sev in SEVERITIES:
            sev_tag = f"{int(round(sev * 100))}pct"
            key = f"{model}__{sev_tag}"
            if model == "U1_food_scale_mc":
                u = rng.uniform(-1.0, 1.0, size=(n_draws, m, 1))
                mult = 1.0 + sev * np.broadcast_to(u, (n_draws, m, k))
                F_pert = F_nom[None, :, :] * mult
            elif model == "U2_independent_cell_mc":
                u = rng.uniform(-1.0, 1.0, size=(n_draws, m, k))
                F_pert = F_nom[None, :, :] * (1.0 + sev * u)
            elif model == "U3_atwater_coherent_mc":
                u = rng.uniform(-1.0, 1.0, size=(n_draws, m, k))
                F_pert = F_nom[None, :, :] * (1.0 + sev * u)
                # Replace energy coherently using Atwater macro deltas from nominal
                dp = F_pert[:, :, p_idx] - F_nom[None, :, p_idx]
                dc = F_pert[:, :, c_idx] - F_nom[None, :, c_idx]
                df = F_pert[:, :, f_idx] - F_nom[None, :, f_idx]
                e_new = F_nom[None, :, kcal_idx] + 4.0 * dp + 4.0 * dc + 9.0 * df
                F_pert[:, :, kcal_idx] = np.maximum(0.0, e_new)
            else:
                raise ValueError(model)

            # Enforce nonnegativity and exact missingness preservation
            F_pert = np.where(unk[None, :, :], np.nan, np.maximum(0.0, F_pert))

            # Verify invariants strictly
            known_vals = F_pert[:, ~unk]
            assert np.isfinite(known_vals).all(), f"Non-finite value in {key}"
            assert np.all(known_vals >= 0.0), f"Negative nutrient coefficient in {key}"
            assert np.all(np.isnan(F_pert[:, unk])), f"Missingness altered in {key}"

            # Compute achieved relative energy shift statistics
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
    eval_npz = EXP_DIR / "eval_perturbations.npz"
    calib_npz = EXP_DIR / "calib_perturbations.npz"
    audit_path = EXP_DIR / "perturbation_audit.json"

    if not force and eval_npz.exists() and calib_npz.exists() and audit_path.exists():
        return json.loads(audit_path.read_text(encoding="utf-8"))

    eval_arrs, eval_aud = generate_perturbation_suite(EVAL_PERT_SEED, n_draws=N_DRAWS)
    calib_arrs, calib_aud = generate_perturbation_suite(CALIB_PERT_SEED, n_draws=N_DRAWS)

    np.savez_compressed(eval_npz, **eval_arrs)
    np.savez_compressed(calib_npz, **calib_arrs)

    combined = {
        "eval_perturbations_npz": eval_npz.name,
        "eval_perturbations_sha256": sha256_file(eval_npz),
        "eval_suite": eval_aud,
        "calib_perturbations_npz": calib_npz.name,
        "calib_perturbations_sha256": sha256_file(calib_npz),
        "calib_suite": calib_aud,
    }
    audit_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    return combined


if __name__ == "__main__":
    print("Cohort audit:", json.dumps(build_disjoint_cohorts(), indent=2))
    print("Perturbation audit:", json.dumps(build_and_freeze_perturbations(), indent=2))
