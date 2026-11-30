# Ethics, Data Governance & Repository Privacy Audit

- **Audit Date:** `2026-11-30`
- **Scope:** Secondary human-subject datasets (`NHANES`, `LASI Wave 1`), food-composition licensing (`INDB`, `IFCT 2017`, `USDA SR Legacy`, `UK CoFID`), AI/clinical safety disclaimers, and Git/file-level privacy leak inspection (metadata/headers ONLY; zero participant rows exposed).

---

## 1. Secondary Human-Subject Dataset Governance

### 1.1 NHANES (2007–2016 Development & 2017–March 2020 Temporal Holdout)
- **Source & Governance:** Publicly accessible de-identified survey data distributed by the U.S. CDC National Center for Health Statistics (NCHS) under NCHS Ethics Review Board (ERB) protocols (`NCHS Data Use Agreement`: no re-identification attempts, aggregate/anonymous scientific reporting only).
- **Finding in Git Repo:** `Less Data/Stage 1/data/BioNutriGPT_merged_raw_2005_2020.csv` (`45,980` rows, `93.26 MB`, containing public `SEQN` identifiers and lab/dietary columns) and `5,321` tracked `*_LOCAL.*` artifacts (e.g., `split_membership_LOCAL.csv`, `summary_LOCAL.json` with `4,800` records, `recomputed_LOCAL.json`) are **currently tracked inside Git (`git ls-files`)**.
- **Privacy / Hygiene Assessment:** While NHANES files are public-use CDC data (no DUA violation), shipping a `93 MB` raw merged CSV and `5,321` participant-level `*_LOCAL.*` checkpoints in a public GitHub/submission bundle bloats the archive and contradicts `Manuscript.md` line 254 (*"Participant-level records... are not redistributed with this manuscript"*).

### 1.2 LASI Wave 1 (Longitudinal Ageing Study in India) — **STRICT ACCESS CONTROL**
- **Source & Governance:** Access-controlled human-subject survey coordinated by IIPS Mumbai, Harvard T.H. Chan School of Public Health, and USC under IIPS Institutional Ethics Committee approvals and signed **LASI Data Use Agreement (DUA)** prohibiting redistribution of individual-level records or prompts embedding individual profiles.
- **Verification of Restricted Isolation:**
  - Raw SPSS files (`1_LASI_W1_HH_roster.sav`..`6_LASI_W1_CV_deathmemberfile.sav`), `Data/lasi_w1_indian_cohort_100.json`, `stage4_lasi_v4_frozen_scenarios.json`, and `exp1`/`exp2`/`exp3` raw JSONL journals are **isolated outside the tracked repository** or explicitly ignored in `Less Data/.gitignore` (`*.sav`, `*.dta`, 11 named LASI paths).
  - Tracked files matching `*lasi*` inside `Less Data/` (`lasi_metadata.json`, `lasi_cohort_extraction_summary.json`, `stage4_lasi_v4_verified_summary.json`, evaluation scripts/reports) were inspected at header/top-key level: they contain **archive hashes, feature lists, extraction counts (`66,859` merged / `65,368` eligible), and aggregate benchmark summaries**, NOT raw `.sav` respondent microdata.
- **CRITICAL `.gitignore` GAP DISCOVERED:**
  - `Less Data/.gitignore` **does NOT contain `*_LOCAL.*`, `*calib_cases_LOCAL*`, or `*eval_cases_LOCAL*`**! Consequently:
    1. `5,321` historical `*_LOCAL.*` files are already tracked in Git history.
    2. Four newly generated Experiment 2 files (`calib_cases_LOCAL.json`, `calibration_records_LOCAL.jsonl`, `eval_cases_LOCAL.json`, `eval_records_LOCAL.jsonl`) currently appear as **`untracked` and UNIGNORED** in Git (`git ls-files --others --exclude-standard *LOCAL*`), posing an accidental-commit risk during future commits!
  - Experiment 3 avoided this cleanly by storing all `*_LOCAL.*` artifacts completely outside `Models/` under `C:\Users\MANI KUMAR\CURRENT\BioNutriGPT_LASI_Restricted_Data\Saved Model\exp3_catalog_scalability_v1_LOCAL\`.

---

## 2. Clinical & Algorithmic Ethics Compliance

1. **Non-Diagnostic & Scope Exclusion:**
   - System is strictly an **exploratory research decision-support prototype**, **not** an approved medical device (`CDSCO` / `FDA` Software as a Medical Device).
   - Explicitly excludes renal disease, pregnancy, lactation, pediatrics (`age < 18` rejected in `stage2_counterfactual_engine.py:214–221`), and medication/insulin dosing.
2. **Allergen & Dietary-Safety Boundaries:**
   - Stage 3 & Stage 4 enforce declared exclusions and ghee/dairy tagging in newly added INDB dishes (`ASC107/108/111/112`), **but** food composition tables omit trace spice/manufacturer/cross-contact metadata; manuscript must **never** claim commercial allergen-free medical certification.
3. **External Validity Equity & Geographic Gap:**
   - Screening weights were trained exclusively on US NHANES adults (`N=24,136`) and tested on NHANES (`N=7,004`). LASI evaluations feed **anthropometry + reported diagnoses + rule-derived defaults (`2800/2600 mg` Na/K, sedentary)** into Stage 3/4, so algorithmic performance on native Indian cardiometabolic cohorts remains unvalidated.

---

## 3. Mandatory Publication Remediation Actions
1. **Before Any Public Code Release (Release Blocker):** Add `*_LOCAL.*`, `*_LOCAL/`, and `BioNutriGPT_merged_raw_2005_2020.csv` to `.gitignore`, and prepare a sanitized clean release tag/branch excluding tracked `*_LOCAL.*` JSON/CSV files and raw NHANES merges (matching Data Availability statement L254). *(Audit policy: do NOT alter `.gitignore` during this read-only audit phase.)*
2. **Inside `IJIES_Final` Manuscript:** Add formal **Ethics Approval / Secondary Data Governance** declaration citing NCHS ERB (NHANES) and IIPS/HSPH/USC LASI DUA compliance with zero individual-level redistribution, plus complete **Author Contributions**, **Funding**, **Conflicts of Interest**, and **INASS-compliant AI Responsibility Statement**.
