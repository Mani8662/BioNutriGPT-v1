"""Historical overlap audit and disjoint E4 NHANES cohort + perturbation freezing.

Stores participant-bearing JSON/JSONL/NPZ caches strictly outside the Git repository under
EXP4_LOCAL_DIR so no individual participant records enter tracked repository space.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
EXP2 = ROOT / "research/Stage 3/experiments/exp2_robust_margin_milp_v1"
EXP3_LOCAL = Path(
    r"C:\Users\MANI KUMAR\CURRENT\BioNutriGPT_LASI_Restricted_Data\Saved Model\exp3_catalog_scalability_v1_LOCAL"
)
EXP4_LOCAL = Path(
    r"C:\Users\MANI KUMAR\CURRENT\BioNutriGPT_LASI_Restricted_Data\Saved Model\exp4_mathematical_novelty_v1_LOCAL"
)
EXP4_DIR = Path(__file__).resolve().parent

for sub in ("Stage 1", "Stage 1/Data", "Stage 2", "Stage 3", "research/Stage 1/scripts"):
    p = str(ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

# Dedicated E4 seeds strictly separate from E2 (202611300-3) and E3 (202611304-7)
E4_CALIB_COHORT_SEED = 202612020
E4_EVAL_COHORT_SEED = 202612021
E4_CALIB_PERT_SEED = 202612022
E4_EVAL_PERT_SEED = 202612023
E4_BOOT_SEED = 20261202
N_DRAWS = 200
SEVERITIES = (0.05, 0.10)
PERT_MODELS = ("U1_food_scale_mc", "U2_independent_cell_mc", "U3_atwater_coherent_mc")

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


def ids_from_cases(path: Path) -> set[int]:
    if not path.exists():
        raise FileNotFoundError(path)
    rows = json.loads(path.read_text(encoding="utf-8"))
    ids = [int(row["SEQN"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate participant within historical case file: {path}")
    return set(ids)


def historical_union() -> tuple[set[int], dict[str, int]]:
    """Reconstruct complete historical NHANES optimization participant union from actual records."""
    prior: set[int] = set()
    counts: dict[str, int] = {}
    for branch in (ROOT / "research/Stage 2/results", ROOT / "research/Stage 3/results"):
        if not branch.exists():
            continue
        for path in sorted(branch.rglob("*")):
            if "exp4_mathematical_novelty_v1" in str(path) or "original_document" in str(path).lower():
                continue
            if not path.is_file() or not (
                path.name.endswith("participants_LOCAL.json")
                or path.name
                in {
                    "cases_LOCAL.json",
                    "verification_cases_LOCAL.json",
                    "selected_participants_LOCAL.csv",
                    "envelopes_LOCAL.json",
                }
            ):
                continue
            if path.suffix == ".csv":
                with path.open(newline="", encoding="utf-8-sig") as fh:
                    ids = {int(r["SEQN"]) for r in csv.DictReader(fh) if r.get("SEQN")}
            else:
                data = json.loads(path.read_text(encoding="utf-8-sig"))
                ids = set()

                def walk(obj: Any) -> None:
                    if isinstance(obj, dict):
                        if "SEQN" in obj and obj["SEQN"] is not None:
                            ids.add(int(obj["SEQN"]))
                        for v in obj.values():
                            walk(v)
                    elif isinstance(obj, list):
                        for v in obj:
                            walk(v)

                walk(data)
                if path.name == "selected_participants_LOCAL.json" and isinstance(data, list):
                    ids.update(int(v) for v in data if isinstance(v, (int, float)))
            prior.update(ids)
            counts[str(path.relative_to(ROOT)).replace("\\", "/")] = len(ids)

    downstream = (
        ROOT
        / "research/Stage 1/checkpoints_and_reports/stage1_downstream_study_v1/selected_participants_LOCAL.csv"
    )
    if downstream.exists():
        with downstream.open(newline="", encoding="utf-8-sig") as fh:
            ids = {int(r["SEQN"]) for r in csv.DictReader(fh) if r.get("SEQN")}
        prior.update(ids)
        counts[str(downstream.relative_to(ROOT)).replace("\\", "/")] = len(ids)

    e2_cal = ids_from_cases(EXP2 / "calib_cases_LOCAL.json")
    e2_eval = ids_from_cases(EXP2 / "eval_cases_LOCAL.json")
    e3_dev = ids_from_cases(EXP3_LOCAL / "dev_cases_LOCAL.json")
    e3_eval = ids_from_cases(EXP3_LOCAL / "eval_cases_LOCAL.json")
    if (e2_cal & e2_eval) or (e3_dev & e3_eval):
        raise ValueError("historical E2/E3 internal split overlap")
    counts.update(
        {
            "e2_calibration": len(e2_cal),
            "e2_evaluation": len(e2_eval),
            "e3_development": len(e3_dev),
            "e3_evaluation": len(e3_eval),
        }
    )
    return prior | e2_cal | e2_eval | e3_dev | e3_eval, counts


def assert_new_disjoint(calibration: set[int], evaluation: set[int]) -> None:
    used, _ = historical_union()
    if not calibration or not evaluation or (calibration & evaluation) or (calibration & used) or (evaluation & used):
        raise ValueError("E4 calibration/evaluation overlap with each other or historical participants")


def _catalog_base_arrays() -> tuple[list[str], np.ndarray, np.ndarray, str]:
    cat_path = ROOT / "Stage 3" / "food_composition_cooked_sourced.json"
    rows = json.loads(cat_path.read_text(encoding="utf-8"))
    rows = sorted(rows, key=lambda r: str(r["food_id"]))
    m, k = len(rows), len(ALL_NUTRIENT_CODES)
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
    return fids, F, unk, sha256_file(cat_path)


def generate_perturbation_suite(seed: int, n_draws: int = N_DRAWS) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    fids, F_nom, unk, cat_sha = _catalog_base_arrays()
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
        "catalog_sha256": cat_sha,
        "suites": {},
    }
    kcal_idx = IDX["DR1TKCAL"]
    p_idx, c_idx, f_idx = IDX["DR1TPROT"], IDX["DR1TCARB"], IDX["DR1TTFAT"]

    for model in PERT_MODELS:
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
            assert np.isfinite(known_vals).all(), f"Non-finite in {key}"
            assert np.all(known_vals >= 0.0), f"Negative coefficient in {key}"
            assert np.all(np.isnan(F_pert[:, unk])), f"Missingness altered in {key}"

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


def freeze_e4_cohorts_and_perturbations(force: bool = False) -> dict[str, Any]:
    """Select and freeze 25 disjoint calib + 100 disjoint eval profiles plus shared perturbation suites."""
    EXP4_LOCAL.mkdir(parents=True, exist_ok=True)
    calib_cases_path = EXP4_LOCAL / "calib_cases_LOCAL.json"
    eval_cases_path = EXP4_LOCAL / "eval_cases_LOCAL.json"
    ids_path = EXP4_LOCAL / "frozen_cohort_ids_LOCAL.json"
    calib_npz_path = EXP4_LOCAL / "calib_perturbations_LOCAL.npz"
    eval_npz_path = EXP4_LOCAL / "eval_perturbations_LOCAL.npz"
    report_path = EXP4_DIR / "Cohort_Freeze_Report.json"

    if (
        not force
        and calib_cases_path.exists()
        and eval_cases_path.exists()
        and ids_path.exists()
        and calib_npz_path.exists()
        and eval_npz_path.exists()
        and report_path.exists()
    ):
        return json.loads(report_path.read_text(encoding="utf-8"))

    import stage1_deployment as dep  # noqa: E402
    import stage2_counterfactual_engine as s2  # noqa: E402
    from prepare_stage1_repair_v2 import load  # noqa: E402

    pp = load("e4_pp", str(ROOT / "Stage 1/Data/preprocess_for_training.py"))
    clean_path = ROOT / "Stage 1/Data/stage1_repaired_v2/temporal_clean.csv"
    raw_path = ROOT / "Stage 1/Data/NHANES_2017_2020_PrePandemic_Raw.csv"
    cat_path = ROOT / "Stage 3/food_composition_cooked_sourced.json"

    clean = pd.read_csv(clean_path)
    raw = pd.read_csv(raw_path, usecols=["SEQN", "BMXWT", "BMXHT", "RIDAGEYR", "RIAGENDR"]).set_index("SEQN")
    feature_cols = [
        c for c in clean.columns
        if c not in set(pp.META_COLS + pp.TARGET_COLS) and c not in pp.MODEL_EXCLUDED_RAW_FEATURES
    ]
    flags = pp.compute_missingness_indicators(clean, feature_cols)
    joined = clean[["SEQN"]].join(raw, on="SEQN", validate="one_to_one")
    eligible = (
        (flags.sum(axis=1) == 0)
        & joined["BMXWT"].between(30, 180)
        & joined["BMXHT"].between(120, 210)
        & (joined["RIDAGEYR"] >= 20)
        & joined["RIAGENDR"].isin([1, 2])
    )

    used_ids, study_counts = historical_union()
    pool = clean[eligible & ~clean["SEQN"].isin(used_ids)].sort_values("SEQN")
    assert len(pool) >= 125, f"Insufficient disjoint eligible pool: {len(pool)}"

    calib_df = pool.sample(n=25, random_state=E4_CALIB_COHORT_SEED).sort_values("SEQN")
    calib_ids = set(calib_df["SEQN"].astype(int).tolist())

    eval_pool = pool[~pool["SEQN"].isin(calib_ids)].sort_values("SEQN")
    eval_df = eval_pool.sample(n=100, random_state=E4_EVAL_COHORT_SEED).sort_values("SEQN")
    eval_ids = set(eval_df["SEQN"].astype(int).tolist())

    assert_new_disjoint(calib_ids, eval_ids)
    assert len(calib_ids) == 25 and len(eval_ids) == 100

    artifacts = s2._load_preprocessing_artifacts(dep.PREPROCESSOR)
    pp_state = pp.PreprocessorState(**{f.name: artifacts[f.name] for f in fields(pp.PreprocessorState)})

    def _build_mat(df: pd.DataFrame) -> pd.DataFrame:
        cont = df[state_cols := pp_state.base_continuous_cols].astype(float)
        return pd.concat(
            [
                cont,
                pp.add_clinical_features(cont),
                pp.encode_binary_and_nominal(df, pp_state.binary_modes, pp_state.nominal_modes),
                flags.loc[df.index],
            ],
            axis=1,
        )[list(s2.FEATURE_COLS)]

    calib_mat = _build_mat(calib_df)
    eval_mat = _build_mat(eval_df)
    tmp_out = EXP4_LOCAL / "_tmp_stage2_dossier.json"
    os.environ["BIONUTRIGPT_STAGE2_JSON"] = str(tmp_out)

    def _build_cases(df: pd.DataFrame, mat: pd.DataFrame) -> list[dict[str, Any]]:
        out_list = []
        for idx, row in df.iterrows():
            seqn = int(row["SEQN"])
            rr = raw.loc[seqn]
            meta = {
                "weight_kg": float(rr["BMXWT"]),
                "height_cm": float(rr["BMXHT"]),
                "age_years": float(rr["RIDAGEYR"]),
                "is_female": bool(int(rr["RIAGENDR"]) == 2),
                "activity_level": "sedentary",
                "renal_disease": None,
                "pregnant": None,
                "lactating": None,
            }
            dossier = s2.generate_counterfactual_prescription(mat.loc[idx].tolist(), meta)
            dossier.setdefault("patient_metadata", meta)
            out_list.append(
                {
                    "SEQN": seqn,
                    "age_years": meta["age_years"],
                    "sex_code": int(rr["RIAGENDR"]),
                    "weight_kg": meta["weight_kg"],
                    "height_cm": meta["height_cm"],
                    "stage2_input": dossier,
                }
            )
        return out_list

    calib_cases = _build_cases(calib_df, calib_mat)
    eval_cases = _build_cases(eval_df, eval_mat)
    if tmp_out.exists():
        tmp_out.unlink()

    calib_cases_path.write_text(json.dumps(calib_cases, indent=2), encoding="utf-8")
    eval_cases_path.write_text(json.dumps(eval_cases, indent=2), encoding="utf-8")

    ids_payload = {
        "historical_excluded_seqns_sorted": sorted(used_ids),
        "calib_seqns_sorted": sorted(calib_ids),
        "eval_seqns_sorted": sorted(eval_ids),
    }
    ids_path.write_text(json.dumps(ids_payload, indent=2), encoding="utf-8")

    calib_arrs, calib_aud = generate_perturbation_suite(E4_CALIB_PERT_SEED, n_draws=N_DRAWS)
    eval_arrs, eval_aud = generate_perturbation_suite(E4_EVAL_PERT_SEED, n_draws=N_DRAWS)
    np.savez_compressed(calib_npz_path, **calib_arrs)
    np.savez_compressed(eval_npz_path, **eval_arrs)

    report = {
        "experiment_id": "exp4_mathematical_novelty_v1",
        "cohort_characterization": "previously_unused_nhanes_2017_2020_optimization_profiles_not_untouched_external_validation",
        "eligibility_and_missing_data_rules": {
            "missingness_indicators_sum": 0,
            "BMXWT_kg_range": [30, 180],
            "BMXHT_cm_range": [120, 210],
            "RIDAGEYR_min": 20,
            "RIAGENDR_allowed": [1, 2],
            "stage2_activity_assumption": "sedentary",
            "special_populations_excluded": ["renal_disease", "pregnant", "lactating"],
        },
        "temporal_clean_rows": int(len(clean)),
        "eligible_clean_adults": int(eligible.sum()),
        "historical_union_excluded_seqns": int(len(used_ids)),
        "historical_breakdown_by_manifest": study_counts,
        "remaining_disjoint_eligible_pool": int(len(pool)),
        "n_calib": len(calib_cases),
        "n_eval": len(eval_cases),
        "dietary_modes": ["pure_vegetarian", "veg_nonveg_combo", "pure_non_vegetarian"],
        "calib_instances": len(calib_cases) * 3,
        "eval_instances": len(eval_cases) * 3,
        "overlap_calib_vs_historical": len(calib_ids & used_ids),
        "overlap_eval_vs_historical": len(eval_ids & used_ids),
        "overlap_calib_vs_eval": len(calib_ids & eval_ids),
        "seeds": {
            "calib_cohort_seed": E4_CALIB_COHORT_SEED,
            "eval_cohort_seed": E4_EVAL_COHORT_SEED,
            "calib_perturbation_seed": E4_CALIB_PERT_SEED,
            "eval_perturbation_seed": E4_EVAL_PERT_SEED,
            "bootstrap_and_perm_seed": E4_BOOT_SEED,
        },
        "solver_configuration": {
            "backend": "scipy.optimize.milp / HiGHS",
            "mip_rel_gap": 0.01,
            "presolve": True,
            "allow_zero_dairy": False,
            "zero_active_nutrient_slack": True,
            "time_limit_equal_per_solve_sec": 5.0,
            "time_limit_matched_total_arm_g_sec": {"ref": 2.0, "robust": 3.0, "total": 5.0},
        },
        "food_catalog_sha256": sha256_file(cat_path),
        "temporal_clean_sha256": sha256_file(clean_path),
        "restricted_local_storage_dir": str(EXP4_LOCAL),
        "restricted_local_sha256": {
            "frozen_cohort_ids_LOCAL.json": sha256_file(ids_path),
            "calib_cases_LOCAL.json": sha256_file(calib_cases_path),
            "eval_cases_LOCAL.json": sha256_file(eval_cases_path),
            "calib_perturbations_LOCAL.npz": sha256_file(calib_npz_path),
            "eval_perturbations_LOCAL.npz": sha256_file(eval_npz_path),
        },
        "calib_perturbation_audit": calib_aud,
        "eval_perturbation_audit": eval_aud,
        "evaluation_outcomes_inspected": False,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(freeze_e4_cohorts_and_perturbations(), indent=2))
