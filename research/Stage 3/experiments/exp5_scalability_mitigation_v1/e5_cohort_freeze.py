"""E5 Cohort Reservation Verification & Gated 20-Calib / 100-Eval / 5-Pilot Freeze Procedure.

Strictly verifies E4 cohort reservations (calib=25, eval=100) from frozen_cohort_ids_LOCAL.json
WITHOUT accessing any E4 evaluation outcomes or participant records.
Cohort selection/freezing is strictly gated by authorized=True.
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

import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[3]
EXP4_LOCAL = Path(
    r"C:\Users\MANI KUMAR\CURRENT\BioNutriGPT_LASI_Restricted_Data\Saved Model\exp4_mathematical_novelty_v1_LOCAL"
)
EXP3_LOCAL = Path(
    r"C:\Users\MANI KUMAR\CURRENT\BioNutriGPT_LASI_Restricted_Data\Saved Model\exp3_catalog_scalability_v1_LOCAL"
)
EXP5_LOCAL = Path(
    r"C:\Users\MANI KUMAR\CURRENT\BioNutriGPT_LASI_Restricted_Data\Saved Model\exp5_scalability_mitigation_v1_LOCAL"
)

E5_COHORT_SEED = 202612030
E5_PILOT_N = 5
E5_CALIB_N = 20
E5_EVAL_N = 100

if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from e5_cohort_plan import CohortGate, check_cohort_gate  # noqa: E402


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_historical_union(root: Path = WORKTREE_ROOT) -> tuple[set[int], dict[str, int]]:
    """Reconstruct historical Stage 1-3 + E2 + E3 participant union."""
    prior: set[int] = set()
    counts: dict[str, int] = {}
    for branch in (root / "research/Stage 2/results", root / "research/Stage 3/results"):
        if not branch.exists():
            continue
        for path in sorted(branch.rglob("*")):
            if "exp4_" in str(path) or "exp5_" in str(path) or "original_document" in str(path).lower():
                continue
            if not path.is_file() or not (
                path.name.endswith("participants_LOCAL.json")
                or path.name in {"cases_LOCAL.json", "verification_cases_LOCAL.json", "selected_participants_LOCAL.csv", "envelopes_LOCAL.json"}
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
            counts[str(path.relative_to(root)).replace("\\", "/")] = len(ids)

    downstream = root / "research/Stage 1/checkpoints_and_reports/stage1_downstream_study_v1/selected_participants_LOCAL.csv"
    if downstream.exists():
        with downstream.open(newline="", encoding="utf-8-sig") as fh:
            ids = {int(r["SEQN"]) for r in csv.DictReader(fh) if r.get("SEQN")}
        prior.update(ids)
        counts[str(downstream.relative_to(root)).replace("\\", "/")] = len(ids)

    exp2_dir = root / "research/Stage 3/experiments/exp2_robust_margin_milp_v1"
    for label, p in (
        ("e2_calibration", exp2_dir / "calib_cases_LOCAL.json"),
        ("e2_evaluation", exp2_dir / "eval_cases_LOCAL.json"),
        ("e3_development", EXP3_LOCAL / "dev_cases_LOCAL.json"),
        ("e3_evaluation", EXP3_LOCAL / "eval_cases_LOCAL.json"),
    ):
        rows = json.loads(p.read_text(encoding="utf-8"))
        ids = {int(r["SEQN"]) for r in rows}
        prior.update(ids)
        counts[label] = len(ids)

    return prior, counts


def _load_eligible_adult_pool(root: Path = WORKTREE_ROOT) -> tuple[pd.DataFrame, pd.DataFrame, Any, Any, pd.DataFrame]:
    """Load eligible temporal_clean adult SEQNs matching Stage 1-3/E4 inclusion criteria."""
    for sub in ("Stage 1", "Stage 1/Data", "Stage 2", "research/Stage 1/scripts"):
        p = str(root / sub)
        if p not in sys.path:
            sys.path.insert(0, p)
    from prepare_stage1_repair_v2 import load  # noqa: E402

    pp = load("e5_pp", str(root / "Stage 1/Data/preprocess_for_training.py"))
    clean_path = root / "Stage 1/Data/stage1_repaired_v2/temporal_clean.csv"
    raw_path = root / "Stage 1/Data/NHANES_2017_2020_PrePandemic_Raw.csv"

    clean = pd.read_csv(clean_path)
    raw = pd.read_csv(raw_path, usecols=["SEQN", "BMXWT", "BMXHT", "RIDAGEYR", "RIAGENDR"]).set_index("SEQN")
    feature_cols = [c for c in clean.columns if c not in set(pp.META_COLS + pp.TARGET_COLS) and c not in pp.MODEL_EXCLUDED_RAW_FEATURES]
    flags = pp.compute_missingness_indicators(clean, feature_cols)
    joined = clean[["SEQN"]].join(raw, on="SEQN", validate="one_to_one")
    eligible_mask = (
        (flags.sum(axis=1) == 0)
        & joined["BMXWT"].between(30, 180)
        & joined["BMXHT"].between(120, 210)
        & (joined["RIDAGEYR"] >= 20)
        & joined["RIAGENDR"].isin([1, 2])
    )
    return clean[eligible_mask].copy(), raw, pp, flags, clean


def verify_e4_reservations_and_pool(
    *,
    root: Path = WORKTREE_ROOT,
    e4_ids_path: Path | None = None,
) -> dict[str, Any]:
    """Read-only verification of E4 reservations & historical exclusions without accessing E4 outcomes."""
    ids_p = e4_ids_path or (EXP4_LOCAL / "frozen_cohort_ids_LOCAL.json")
    if not ids_p.exists():
        return {"gate_ready": False, "reason": f"Missing E4 reservation file: {ids_p}", "e4_outcomes_accessed": False}

    e4_obj = json.loads(ids_p.read_text(encoding="utf-8"))
    e4_hist = {int(x) for x in e4_obj["historical_excluded_seqns_sorted"]}
    e4_calib = {int(x) for x in e4_obj["calib_seqns_sorted"]}
    e4_eval = {int(x) for x in e4_obj["eval_seqns_sorted"]}
    e4_reserved = e4_calib | e4_eval

    live_hist, hist_counts = _load_historical_union(root)
    if live_hist != e4_hist:
        return {
            "gate_ready": False,
            "reason": f"Live historical union ({len(live_hist)}) != E4 frozen historical ({len(e4_hist)})",
            "e4_outcomes_accessed": False,
        }
    if (e4_calib & e4_eval) or (e4_reserved & live_hist):
        return {"gate_ready": False, "reason": "E4 internal or historical overlap detected", "e4_outcomes_accessed": False}

    elig_df, _, _, _, clean_df = _load_eligible_adult_pool(root)
    elig_ids = set(elig_df["SEQN"].astype(int).tolist())
    gate: CohortGate = check_cohort_gate(
        elig_ids,
        live_hist,
        e4_reserved,
        calibration_n=E5_PILOT_N + E5_CALIB_N,
        evaluation_n=E5_EVAL_N,
    )
    return {
        "gate_ready": bool(gate.ready),
        "reason": gate.reason,
        "temporal_clean_rows": int(len(clean_df)),
        "eligible_clean_adults": len(elig_ids),
        "historical_excluded_count": len(live_hist),
        "e4_reserved_calib_count": len(e4_calib),
        "e4_reserved_eval_count": len(e4_eval),
        "e4_reserved_total_count": len(e4_reserved),
        "eligible_unused_disjoint_count": int(gate.eligible_unused_count),
        "required_pilot_calib_eval": E5_PILOT_N + E5_CALIB_N + E5_EVAL_N,
        "e4_ids_sha256": _sha256_file(ids_p),
        "e4_outcomes_accessed": False,
        "e5_ids_frozen": False,
        "seqn_identifiers_exposed": False,
        "historical_breakdown_counts": hist_counts,
    }


def deterministic_hash_order(seqns: set[int], seed: int = E5_COHORT_SEED) -> list[int]:
    """Order unused IDs deterministically by sha256(f'{seed}:{seqn}') independent of outcomes."""
    return sorted(
        (int(s) for s in seqns),
        key=lambda s: (hashlib.sha256(f"{seed}:{s}".encode("utf-8")).hexdigest(), s),
    )


def align_features_and_flags(
    elig_df: pd.DataFrame,
    flags: pd.DataFrame,
    target_ids: list[int],
    pp_state: Any,
    pp: Any,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align features and missingness flags strictly by exact SEQN order."""
    ordered_ids = [int(s) for s in target_ids]
    elig_by_seqn = elig_df.copy()
    elig_by_seqn["SEQN"] = elig_by_seqn["SEQN"].astype(int)
    elig_by_seqn = elig_by_seqn.set_index("SEQN", drop=False)

    flags_by_seqn = flags.loc[elig_df.index].copy()
    flags_by_seqn.index = elig_df["SEQN"].astype(int).values

    sub_df = elig_by_seqn.loc[ordered_ids].reset_index(drop=True)
    flags_aligned = flags_by_seqn.loc[ordered_ids].reset_index(drop=True)
    assert list(sub_df["SEQN"].astype(int)) == ordered_ids
    assert list(flags_by_seqn.loc[ordered_ids].index.astype(int)) == ordered_ids

    cont = sub_df[pp_state.base_continuous_cols].astype(float)
    mat = pd.concat(
        [
            cont,
            pp.add_clinical_features(cont),
            pp.encode_binary_and_nominal(sub_df, pp_state.binary_modes, pp_state.nominal_modes),
            flags_aligned,
        ],
        axis=1,
    )[feature_cols]
    return sub_df, mat


def freeze_e5_cohorts(
    *,
    authorized: bool = False,
    seed: int = E5_COHORT_SEED,
    root: Path = WORKTREE_ROOT,
    e4_ids_path: Path | None = None,
    local_dir: Path | None = None,
    manifest_dir: Path | None = None,
) -> dict[str, Any]:
    """Immutable, fingerprint-bound freeze of 5 pilot + 20 dev + 100 eval adults into EXP5_LOCAL."""
    if not authorized:
        raise PermissionError("E5 cohort freezing requires explicit authorized=True")

    ld = local_dir or EXP5_LOCAL
    md = manifest_dir or EXP_DIR
    p_ids_file = ld / "e5_frozen_cohort_ids_LOCAL.json"
    p_pilot = ld / "e5_pilot_cases_LOCAL.json"
    p_calib = ld / "e5_calib_cases_LOCAL.json"
    p_eval = ld / "e5_eval_cases_LOCAL.json"
    p_manifest = md / "E5_Cohort_Freeze_Manifest.json"

    for existing in (p_ids_file, p_pilot, p_calib, p_eval, p_manifest):
        if existing.exists():
            raise FileExistsError(f"Immutable E5 cohort artifact already exists: {existing}")

    pre = verify_e4_reservations_and_pool(root=root, e4_ids_path=e4_ids_path)
    if not pre["gate_ready"]:
        raise RuntimeError(f"E5 cohort gate closed: {pre['reason']}")

    ld.mkdir(parents=True, exist_ok=True)
    ids_p = e4_ids_path or (EXP4_LOCAL / "frozen_cohort_ids_LOCAL.json")
    e4_obj = json.loads(ids_p.read_text(encoding="utf-8"))
    hist_ids = {int(x) for x in e4_obj["historical_excluded_seqns_sorted"]}
    e4_reserved = {int(x) for x in e4_obj["calib_seqns_sorted"]} | {int(x) for x in e4_obj["eval_seqns_sorted"]}

    elig_df, raw, pp, flags, _ = _load_eligible_adult_pool(root)
    elig_ids = set(elig_df["SEQN"].astype(int).tolist())
    unused = elig_ids - hist_ids - e4_reserved
    ordered = deterministic_hash_order(unused, seed=seed)

    pilot_ids = ordered[:E5_PILOT_N]
    calib_ids = ordered[E5_PILOT_N : E5_PILOT_N + E5_CALIB_N]
    eval_ids = ordered[E5_PILOT_N + E5_CALIB_N : E5_PILOT_N + E5_CALIB_N + E5_EVAL_N]
    assert len(set(pilot_ids) | set(calib_ids) | set(eval_ids)) == E5_PILOT_N + E5_CALIB_N + E5_EVAL_N

    import stage1_deployment as dep  # noqa: E402
    import stage2_counterfactual_engine as s2  # noqa: E402

    artifacts = s2._load_preprocessing_artifacts(dep.PREPROCESSOR)
    pp_state = pp.PreprocessorState(**{f.name: artifacts[f.name] for f in fields(pp.PreprocessorState)})

    def _build_cases(target_ids: list[int]) -> list[dict[str, Any]]:
        sub_df, mat = align_features_and_flags(elig_df, flags, target_ids, pp_state, pp, list(s2.FEATURE_COLS))
        tmp_out = ld / "_tmp_stage2_dossier.json"
        os.environ["BIONUTRIGPT_STAGE2_JSON"] = str(tmp_out)
        cases = []
        for idx, row in sub_df.iterrows():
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
            cases.append({"SEQN": seqn, "stage2_input": dossier})
        if tmp_out.exists():
            tmp_out.unlink()
        return cases

    pilot_cases = _build_cases(pilot_ids)
    calib_cases = _build_cases(calib_ids)
    eval_cases = _build_cases(eval_ids)

    p_ids_file.write_text(
        json.dumps(
            {
                "seed": seed,
                "pilot_seqns_sorted": sorted(pilot_ids),
                "calib_seqns_sorted": sorted(calib_ids),
                "eval_seqns_sorted": sorted(eval_ids),
                "historical_and_e4_excluded_count": len(hist_ids | e4_reserved),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    p_pilot.write_text(json.dumps(pilot_cases, indent=2), encoding="utf-8")
    p_calib.write_text(json.dumps(calib_cases, indent=2), encoding="utf-8")
    p_eval.write_text(json.dumps(eval_cases, indent=2), encoding="utf-8")

    manifest = {
        "experiment_id": "exp5_scalability_mitigation_v1",
        "immutable": True,
        "seed": seed,
        "pilot_adults": len(pilot_cases),
        "calib_adults": len(calib_cases),
        "eval_adults": len(eval_cases),
        "overlap_pilot_calib_eval_vs_hist_e4": 0,
        "e4_outcomes_accessed": False,
        "temporal_clean_sha256": _sha256_file(root / "Stage 1/Data/stage1_repaired_v2/temporal_clean.csv"),
        "e4_ids_sha256": _sha256_file(ids_p),
        "restricted_local_sha256": {
            "e5_frozen_cohort_ids_LOCAL.json": _sha256_file(p_ids_file),
            "e5_pilot_cases_LOCAL.json": _sha256_file(p_pilot),
            "e5_calib_cases_LOCAL.json": _sha256_file(p_calib),
            "e5_eval_cases_LOCAL.json": _sha256_file(p_eval),
        },
    }
    p_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(verify_e4_reservations_and_pool(), indent=2))
