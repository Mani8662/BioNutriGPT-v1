# Experiment 4 Locked Evaluation Handover (Restricted-Data-Safe)

- **Handover Date:** `2026-12-03`
- **Status:** **`EXECUTION_INFRASTRUCTURE_READY_AWAITING_AUTHORIZATION`**
- **Privacy Guarantee:** Contains zero individual NHANES participant identifiers (`SEQN`), covariates, or baskets. Zero evaluation outcomes have been inspected or generated.

---

## 1. Exact Execution Commands (Run Only After Explicit Authorization)

### A. Restricted-Data-Safe Preflight Verification (Safe Any Time)
```powershell
python "Less Data/research/Stage 3/experiments/exp4_mathematical_novelty_v1/run_e4_evaluation.py" --preflight-only
```
*(Equivalent solver-free verifier command: `python "Less Data/research/Stage 3/experiments/exp4_mathematical_novelty_v1/verify_e4_evaluation.py" --preflight-only`)*

### B. Primary Locked Evaluation Execution (`3,000` Unique MILP Calls; Approved Symmetric Reuse)
```powershell
python "Less Data/research/Stage 3/experiments/exp4_mathematical_novelty_v1/run_e4_evaluation.py" --authorize-locked-evaluation
```

### C. Optional Uncached Control Execution (`3,300` Unique MILP Calls)
```powershell
python "Less Data/research/Stage 3/experiments/exp4_mathematical_novelty_v1/run_e4_evaluation.py" --authorize-locked-evaluation --no-reference-reuse
```

### D. Interruption Recovery (Only for Unfinalized Runs Lacking `RUN_COMPLETED_IMMUTABLE.json`)
```powershell
python "Less Data/research/Stage 3/experiments/exp4_mathematical_novelty_v1/run_e4_evaluation.py" --authorize-locked-evaluation --resume <eval_YYYYMMDDTHHMMSSZ>
```

### E. Standalone Zero-Solver Verification & Statistical Analysis
```powershell
python "Less Data/research/Stage 3/experiments/exp4_mathematical_novelty_v1/verify_e4_evaluation.py" --run-id <eval_YYYYMMDDTHHMMSSZ>
python "Less Data/research/Stage 3/experiments/exp4_mathematical_novelty_v1/e4_statistics.py" --run-id <eval_YYYYMMDDTHHMMSSZ>
```

---

## 2. Expected Output Files (Immutable Run Directory `<run_id> = eval_YYYYMMDDTHHMMSSZ`)

| Scope | Path | Contents |
|---|---|---|
| **Nonrestricted Repo** (`Less Data/research/Stage 3/experiments/exp4_mathematical_novelty_v1/runs/<run_id>/`) | `Evaluation_Independent_Verification_Report.json` | Zero-solver-import audit of `2,700` records, vectorized survival parity, reuse provenance |
| **Nonrestricted Repo** | `Evaluation_Statistics.json` | `N=100` cluster estimates, primary `C vs E`, `7` Holm secondary tests, exploratory metrics |
| **Nonrestricted Repo** | `Evaluation_Results.md` | Aggregate Markdown summary tables & interpretive guards (zero `SEQN`s) |
| **Nonrestricted Repo** | `RUN_COMPLETED_IMMUTABLE.json` | Final completion lock & SHA-256 hashes of all output files (prevents overwrite/re-resume) |
| **Restricted Local** (`EXP4_LOCAL/evaluation_runs/<run_id>/`, outside Git) | `run_manifest_LOCAL.json` | Locked schedule hash, manifest SHA-256, frozen environment, reuse policy flag |
| **Restricted Local** | `checkpoint_state_LOCAL.json` | Atomic unit-level progress (`0..900`), `actual_attempted_milp_calls`, `superseded_records_count` |
| **Restricted Local** | `attempted_calls_LOCAL.jsonl` | Append-only ledger of all attempted MILP calls across initial & resumed sessions |
| **Restricted Local** | `superseded_records_LOCAL.jsonl` | Preserved partial/interrupted/duplicate records and truncated crash fragments |
| **Restricted Local** | `ref_cache_5s_LOCAL.json` | Fingerprint-bound 5.0 s nominal cache shared cleanly between `{Arm A, Arm G_per5s}` |
| **Restricted Local** | `evaluation_records_LOCAL.jsonl` | Complete `2,700` failure-inclusive solver & survival records (`~9.5 MB` est.) |
| **Restricted Local** | `RUN_COMPLETED_IMMUTABLE.json` | Local completion lock & JSONL SHA-256 seal |

---

## 3. Reconciled Evaluation Workload Counts
- **Cohort & Design:** `100` disjoint NHANES adults × `3` dietary modes = `300` instances/configuration × `9` frozen configurations = **`2,700`** evaluation records (`N = 100` participant clusters for all hypothesis tests).
- **Nine Frozen Configurations:**
  1. `arm_a_nominal_current` (`5.0 s`)
  2. `arm_b_nominal_target_aware` (`target_weight=1.0`, `5.0 s`)
  3. `arm_c_margin_aware_robust_frozen` (`lambda=100.0, eta=0.25`, `5.0 s`)
  4. `arm_d_hard_box_4p5kcal_5pctnutr` (`5.0 s`)
  5. `arm_e_single_tier_u2_calibrated_4p5_8p0_lb100_eta0p1` (`4.5% / 8.0%, lambda=100.0, eta=0.10`, `5.0 s`)
  6. `arm_f_hard_u2` (`5.0 s`)
  7. `arm_g_per_solve_5s_delta0p20` (`delta=0.20`, `5.0 s ref + 5.0 s rob`)
  8. `arm_g_matched_total_5s_split_1p5_3p5_delta0p20` (`delta=0.20`, `1.5 s ref + 3.5 s rob`)
  9. `arm_h_multitier_without_bottleneck` (`lambda=100.0, eta=0.25`, `5.0 s`)
- **MILP Call Reconciliation:**
  - **Approved Symmetric Reference Reuse (`default`):** **`3,000`** unique MILP calls (`2,100` across `A/B/C/D/E/F/H`, `600` for `G_matched5s`, `300` `G_per5s` robust solves; whichever of `{Arm A, G_per5s}` appears first in participant $i$'s random permutation executes the single 5.0 s nominal solve and the second reuses it only after exact `catalog_and_case_fingerprint` match).
  - **Uncached Control (`--no-reference-reuse`):** **`3,300`** unique MILP calls (`0` reuse events).
- **Configured Aggregate Solver Ceilings vs Wall Time:**
  - Configured cumulative HiGHS time-limit allowances: **`13,500.0 s`** (`with_arm_a_reuse`) and **`15,000.0 s`** (`without_reuse`).
  - These are **configured upper time-limit ceilings**, distinct from estimated (`~3.4 hours` sequential based on dev calibration rate) and measured elapsed wall time (`measured_wall_seconds` recorded at completion).
- **Perturbation Checks:** `9 × 300 × 6 suites × 200 draws` = **`3,240,000`** vectorized evaluations (`eval_perturbations_LOCAL.npz`, `seed = 202612023`).

---

## 4. Preflight Gates Verified Prior to Authorization
1. Full SHA-256 verification of all entries in `Frozen_Artifact_Manifest.json` (`e4_artifacts_sha256`, `external_source_and_catalog_bindings_sha256`, `restricted_local_artifacts_sha256`).
2. Live `685`-participant historical union verification + zero overlap across `(calib=25, eval=100, historical=685)`.
3. Validation of `eval_perturbations_LOCAL.npz` shapes `(200, 49, 39)`, nonnegativity, and preserved missingness (`162` NaN cells/draw).
4. Strict parameter verification against `Frozen_Parameters.json` and allowance reconciliation (`13,500.0 s` / `15,000.0 s`).

---

## 5. Remaining Blockers & Preserved Methodological Boundaries
1. **Explicit Execution Authorization Blocker:** Locked evaluation (`N_eval = 100`) must NOT run until explicitly authorized by the user.
2. **Runtime Requirement:** Sequential execution requires approximately **~`3.4 hours`** of uninterrupted workstation compute (mitigated cleanly by unit-level atomic checkpoints and `--resume`).
3. **Preserved Scope & Statistical Disclosures:**
   - `Arm G` remains a linear dietary adaptation of Lusby et al. (2018) EJOR Section 2 Eq. `(2)–(4)` due to `dei.unipd.it` timeout / LNCS 5868 paywall.
   - `C vs E` tests frozen `Arm C` against one development-calibrated single-tier alternative (not proof eliminating every possible single-tier configuration).
   - Paired sign-flip p-values assume symmetry/exchangeability of paired differences under $H_0$, complement Wilcoxon/sign tests, reflect participant variability conditional on shared `K = 200` draws, and non-significance is never equivalence.
