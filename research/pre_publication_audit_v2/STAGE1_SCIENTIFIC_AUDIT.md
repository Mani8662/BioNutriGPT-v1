# Stage 1 Scientific & Methodological Audit — Cardiometabolic Screening

- **Audit Date:** `2026-11-30`
- **Role:** Supporting Component Only (**Not** an independent primary contribution; see `NOVELTY_AND_RELATED_WORK_AUDIT.md`)
- **Primary Sources Examined:**
  - `Less Data/Stage 1/train_bionutrigpt_stage1.py`, `Less Data/research/Stage 1/checkpoints_and_reports/stage1_comparison_v2/*/completed.json`, `temporal_predictions_LOCAL.csv`
  - `Less Data/research/Stage 1/docs/Stage1_Ablation_v2_Results.md`
  - `Less Data/research/Stage 1/docs/Stage1_Calibration_DCA_v1_Results.md`
  - `Less Data/research/Stage 1/docs/Stage1_Downstream_Added_Value_Results_v1.md`
  - `Less Data/Stage 1/data/stage1_repaired_v2/temporal_clean.csv`

---

## 1. Scientific & Mathematical Specification

### 1.1 Input Schema & Correct Domain Terminology
The Stage 1 predictor (`s2.FEATURE_COLS`) consumes an **87-dimensional** structured vector per adult (age $\ge 20$ in NHANES):
- **5 lipid measurements & derived indices:** `LBDHDD`, `LBXTC`, `NON_HDL_CHOL`, `CHOL_HDL_RATIO`, `NON_HDL_TO_HDL_RATIO`
- **39 raw 24-hour dietary intake nutrients:** `DR1TKCAL`, `DR1TPROT`, `DR1TCARB`, `DR1TSUGR`, `DR1TFIBE`, `DR1TTFAT`, `DR1TSFAT`, `DR1TMFAT`, `DR1TPFAT`, `DR1TCHOL`, `DR1TATOC`, `DR1TRET`, `DR1TVARA`, `DR1TACAR`, `DR1TBCAR`, `DR1TLYCO`, `DR1TLZ`, `DR1TVB1`, `DR1TVB2`, `DR1TNIAC`, `DR1TVB6`, `DR1TFOLA`, `DR1TFA`, `DR1TFF`, `DR1TFDFE`, `DR1TVB12`, `DR1TVC`, `DR1TVK`, `DR1TCALC`, `DR1TPHOS`, `DR1TMAGN`, `DR1TIRON`, `DR1TZINC`, `DR1TCOPP`, `DR1TSODI`, `DR1TPOTA`, `DR1TSELE`, `DR1TCAFF`, `DR1TALCO`
- **7 derived dietary ratios:** `PROT_PCT_KCAL`, `CARB_PCT_KCAL`, `FAT_PCT_KCAL`, `FIBER_PER_1000_KCAL`, `SUGAR_TO_FIBER_RATIO`, `SODIUM_POTASSIUM_RATIO`, `SAT_TO_UNSAT_FAT_RATIO`
- **19 lifestyle features** and **17 demographic/missingness features**
- **Mandatory Exclusion Verification:** Zero HbA1c or fasting-glucose predictors enter the feature set. Because serum HDL (`LBDHDD`) and total cholesterol (`LBXTC`) require blood assays, Stage 1 must be described strictly as **non-glycemic laboratory-assisted screening**, never "non-invasive" screening.

### 1.2 Partitions & Outcome Definitions (Verified)
- **NHANES 2007–2016 Development Cohorts (`24,136` total):** Train `16,894` (`2,616` Diabetes, `6,427` Obesity, `1,773` CVD), Validation `3,621` (`562`, `1,377`, `380`), Calibration `3,621` (`561`, `1,377`, `379`).
- **NHANES 2017–March 2020 Temporal Holdout (`7,004` rows):** `1,301` Diabetes (`18.58%`), `3,057` Obesity (`43.65%`), `845` CVD (`12.06%`).
- **Critical Label Boundary:** These are **cross-sectional prevalent clinical states** (including already diagnosed diabetes and prevalent self-reported CVD), **not** incident longitudinal disease events. Therefore, Stage 1 cannot claim prospective disease prevention or diagnostic screening of exclusively undiagnosed populations.

---

## 2. Temporal Predictive Comparison & Architecture Ablation

All six families received 4 predefined hyperparameter configurations, trained with shared preprocessing, and underwent unpenalized logistic recalibration strictly on the `3,621`-person calibration split.

| Model Architecture | Diabetes AUROC | Diabetes Cal. Brier | Obesity AUROC | Obesity Cal. Brier | CVD AUROC | CVD Cal. Brier |
|---|---:|---:|---:|---:|---:|---:|
| **CatBoost** | **0.8138** | **0.120133** | **0.7578** | **0.200574** | 0.8288 | 0.087991 |
| **HistGradientBoosting** | 0.8124 | 0.120650 | 0.7557 | 0.201099 | 0.8252 | 0.088704 |
| **FT-Transformer** | 0.8109 | 0.120729 | 0.7539 | 0.201285 | **0.8350** | **0.086778** |
| **BioNutriGPT** (`lr=0.0003, wd=0.001`) | 0.8107 | 0.120914 | 0.7467 | 0.204624 | 0.8288 | 0.087353 |
| **MLP** | 0.7996 | 0.123189 | 0.7519 | 0.203210 | 0.8275 | 0.087865 |
| **Logistic Regression** | 0.7965 | 0.123871 | 0.7445 | 0.205941 | 0.8291 | 0.087806 |

### Architecture Ablation Verdict (5 Seeds × 5 Variants, `Stage1_Ablation_v2_Results.md`)
- **Zero Statistically Significant Component Gain:** Across 16 paired two-axis bootstrap contrasts (`FULL minus Ablation` on Diabetes/CVD raw AUROC and calibrated Brier over `20,000` replicates), **0/16 pointwise or Bonferroni-adjusted 95% CIs exclude zero**:
  - `NO_MOE` cuts trainable parameters by **45.9%** (`1,295,623 -> 700,675`) with mean Diabetes AUROC diff `+0.0004` (`[-0.0032, +0.0039]`), CVD AUROC diff `+0.0002` (`[-0.0030, +0.0032]`), Obesity AUROC even slightly higher unadjusted (`0.7521 ± 0.0030` vs `0.7501 ± 0.0027`).
  - `MEAN_POOLING`, `NO_MODALITY_EMBEDDINGS`, and `NO_HEAD_SHORTCUTS` all span zero across all 16 contrasts and reduce training wall time from `308.9s` (`FULL`) to `138.7s–186.1s`.
- **Scientific Verdict:** **Do NOT frame Stage 1 or its Transformer+MoE architecture as a novel or superior predictive model.** Standard GBDTs (`CatBoost`) and `FT-Transformer` match or beat `BioNutriGPT` across every endpoint. Stage 1 is strictly an **empirical screening utility / clinical conditioning module** whose differentiable end-to-end graph is later used as a research testbed for Stage 2 gradient search.

---

## 3. Survey-Weighted Calibration & Decision Curve Analysis (DCA)

Verified independently (`Stage1_Calibration_DCA`: `PASS`, all 108 calibration estimates, 360 bin rows, 736 DCA estimates, and 644 contrasts passed; R survey JKn `mse=TRUE`, `WTDRD1PP`, 24 strata / 49 masked PSUs, `df=25`):
- **Diabetes:** Offset intercept `+0.0512 [-0.0230, +0.1255]` (covers `0`), joint slope `1.0873 [0.9740, 1.2005]` (covers `1`). Net benefit at threshold `0.20`: `0.05269` (paired diff vs `CatBoost`/`FT-Transformer` covers zero).
- **CVD:** Offset intercept `+0.0273 [-0.1454, +0.2000]` (covers `0`), slope `0.9602 [0.8813, 1.0391]` (covers `1`). Net benefit at threshold `0.20`: `0.03133` (paired diff vs comparators covers zero; at threshold `0.50`, model-vs-none CI covers zero).
- **Obesity Calibration Deficit:** Positive offset intercept **`+0.2447 [+0.1265, +0.3628]`** excludes zero, proving systematic average **underprediction** on the weighted temporal NHANES cohort (`unweighted calibration_intercept = +0.2569`). Survey-weighted AUROCs (`0.8402` Diabetes, `0.7330` Obesity, `0.8468` CVD) answer a distinct population estimand and must never be conflated with Table 3 unweighted metrics.

---

## 4. Robustness & Downstream Added-Value Audit

1. **Modality Missingness & Perturbation Sensitivity (`stage1_robustness_v3`, 324 rows verified):**
   - Serum lipid ablation degrades BioNutriGPT Diabetes AUROC from `0.8107` to `0.7607` (`loss = 0.0500 [0.0419, 0.0578]`), and removing both dietary and lipid modalities drops AUROC to `0.7441` (`loss = 0.0666 [0.0577, 0.0754]`).
   - Across `32` robustness contrasts, BioNutriGPT shows no general superiority over CatBoost or FT-Transformer; missing dietary inputs flip `12.78%` of BioNutriGPT obesity threshold decisions (`p >= 0.5`).
2. **Downstream Added-Value Study (`Stage1_Downstream_V3`: `PASS`, `4,800` solves over `100` NHANES adults × `3` modes × `16` arms):**
   - **Rule branching tightens Stage 3 bounds and lowers nominal feasibility vs rules-only:** Rules-only `296/300` (`98.67%`), vs BioNutriGPT `1437/1500` (`95.80%`, `-2.87 pp [-4.33, -1.60]`), CatBoost `1441/1500` (`96.07%`, `-2.60 pp [-4.00, -1.33]`), FT-Transformer `1440/1500` (`96.00%`, `-2.67 pp [-4.20, -1.40]`).
   - **Zero pairwise advantage between Stage 1 architectures:** `0/45` cell-level pairwise feasibility intervals between `BioNutriGPT`, `CatBoost`, and `FT-Transformer` exclude zero (`-0.27 pp`, `-0.20 pp`, `+0.07 pp` overall). Note `182/186` failures were `status=2` vegetarian infeasibilities (`4` rules-only, `178` tightened; no IIS computed) and `4/186` were `3.0 s` `veg_nonveg_combo` timeouts (`status=1`).
3. **External Validity Gap (India / LASI):**
   - **Zero Indian cardiometabolic prediction validation exists.** LASI Wave 1 supplies anthropometry and self-reported diagnoses, *not* the 39 NHANES 24-hour dietary fields or lipid assays required by Stage 1's 87-feature vector. Any manuscript text must explicitly state that US-trained NHANES risk probabilities are **not clinically validated on Indian populations**.
