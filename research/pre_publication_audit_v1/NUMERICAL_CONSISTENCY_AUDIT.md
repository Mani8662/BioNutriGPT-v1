# Numerical & Scientific Consistency Audit — `IJIES_Final/Manuscript.md`

- **Audited Manuscript:** `Less Data/research/paper_and_archive/Research Paper/IJIES_Final/Manuscript.md` (296 lines)
- **Audit Policy:** No manuscript edits were performed. Every claim is classified as `VERIFIED`, `OUTDATED`, `CONTRADICTORY`, `UNSUPPORTED`, or `REQUIRES_HIGH_REASONING_REVIEW`.

## 1. Core Architectural & Dataset Claims

| Manuscript Location | Claim | Classification | Verified Evidence / Discrepancy Note |
|---|---|---|---|
| L42–53, Table 2 | Development data 2007–2016 (`24,136` total: `16,894` Train / `3,621` Val / `3,621` Calib); temporal evaluation 2017–March 2020 (`7,004` participants, `1,301` Diabetes, `3,057` Obesity, `845` CVD) | `VERIFIED` | Matches `Stage 1/Data/stage1_repaired_v2/` (`temporal_clean.csv` = `7,004` rows; `6,033` complete adults). |
| L55 | LASI Wave 1 extraction (`66,859` merged, `65,368` eligible, `100` balanced profiles: `25` each Diabetes/Obesity/CVD/Multimorbid; `52M/48F`, `29` states/UTs) | `VERIFIED` | Matches Stage 4 LASI benchmark metadata (`100` profiles x `3` modes = `300` solves). |
| L57 | Food catalog: `49` records (`20` INDB + `29` USDA), `6` missing active fields (`43` complete before filtering) | `VERIFIED` (for `C0`, `OUTDATED` wrt Exp 3) | Matches `Stage 3/food_composition_cooked_sourced.json` (`49` total / `43` active-30 complete). Manuscript does not yet include Exp 3's `670` (`664` ready) or `C_indian` (`74` / `68`) catalogs. |
| L67 | `87`-dimensional Stage 1 input vector (`5` lipid measurements/derived, `39` dietary nutrients, `7` dietary ratios, `19` lifestyle, `17` demographic/missingness; HbA1c and fasting glucose excluded) | `VERIFIED` | Matches `stage1_repaired_v2` non-glycemic laboratory-assisted predictor specification. |
| L125, Table 3 | Six-model temporal AUROC on `7,004` participants; BioNutriGPT (`0.8107` Diabetes, `0.7467` Obesity, `0.8288` CVD; calibrated Brier `0.120914`, `0.204624`, `0.087353`); parameter reduction `1,295,623 -> 700,675` | `VERIFIED` | Consistent with Stage 1 comparison v2 & ablation v2 reports. |
| L156, Table 5 | Stage 2 ablations (`6` conditions x `100` = `600` optimizations): removing joint projection drops numerical pass `100/100 -> 8/100` and overall acceptance `62/100 -> 7/100` (`Holm p = 2.78e-16`) | `VERIFIED` | Consistent with Stage 2 ablation v2. |
| L181 | Stage 2 stability (`800` records): `1%` dietary scaling shifts B2 `2.7169 -> 1.2920 mg` and B12 `5.3191 -> 2.8101 ug` | `VERIFIED` | Consistent with Stage 2 stability v1. |
| L187–200, Table 7 | Stage 3 robustness v3 (`4,200` records = `3,000` solves + `1,200` replays; `299/300` nominal; `236/300` vs `215/300` at 5%, `192/300` vs `159/300` at 10%) | `VERIFIED` (for historical v3, `OUTDATED` wrt Exp 2 & Exp 3) | Manuscript does not yet incorporate Exp 2's soft margin-aware Arm C (`90.07%` `U2 ±10%` survival vs `45.32%` Arm A, `N_eval = 100`) or Exp 3's scalability breakdown at `C_max`. |
| L226–236, Table 9 | Stage 4 v4: `76/78` (`97.44%`) guarded passes; `24/24` vs `2/24` solver-free Qwen | `VERIFIED` (for v4, `OUTDATED` wrt Exp 1) | Manuscript compares guarded assistant against *solver-free* Qwen (`2/24`), which is **outdated** by Exp 1's tool-matched Qwen evaluation (`1,344` final turn rows). |

## 2. Critical Gaps & Items Requiring High-Reasoning Review
1. **`OUTDATED` Scope (Missing Experiments 1, 2, and 3):** `IJIES_Final/Manuscript.md` predates Experiments 1, 2, and 3 and must be updated to integrate all three (including Exp 3's negative scalability finding at `C_max` under `5.0 s`).
2. **`REQUIRES_HIGH_REASONING_REVIEW` — Historical Verifier Execution Paths:** `12` historical Stage 1–4 verifiers failed when invoked from repo root without `PYTHONPATH` or CLI flags (`VERIFICATION_EXECUTION_LOG.txt`), whereas Exp 1, Exp 2, and Exp 3 verifiers passed `6/6` standalone.
3. **`REQUIRES_HIGH_REASONING_REVIEW` — Nominal Feasibility vs. Robustness & Timeout Distinction:** Ensure manuscript integration of Exp 2 and Exp 3 explicitly distinguishes simulated `K=200` compliance (`90.07%`), certified worst-case box radius (`rho_min_U2 = 4.70%`), and HiGHS `status=1` incumbent-search timeouts (`640` regressions at `C_max`) from mathematical infeasibility (`status=2`).
