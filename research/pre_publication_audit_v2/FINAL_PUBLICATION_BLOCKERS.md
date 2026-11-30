# Final Publication Blockers (`Less Data/research/paper_and_archive/Research Paper/IJIES_Final/Manuscript.md`)

- **Audit Date:** `2026-11-30`
- **Hard Rule:** Until Items `B1`–`B5` below are executed on the manuscript and public-release packaging, the submission is **`BLOCKED`** as an IJIES submission. Zero mathematical, statistical, or experimental re-runs are required (`B6` advisory items strengthen provenance & clarity).

---

## Critical Must-Fix Blockers (`BLOCKING` Submission)

1. **`B1 — Outdated Manuscript Scope (Missing Experiments 1, 2, and 3):**
   - `IJIES_Final/Manuscript.md` (currently 296 lines) still centers Stage 4 evaluation on the solver-free Qwen comparison (`24/24 vs 2/24`, Table 9) and stops at Stage 3 v3 without Experiment 2 (`Arm C` soft multi-tier margin MILP, `90.07%` `U2 ±10%` survival vs `45.53%`), Experiment 3 (`670/664`-food `-65.25 pp` `5.0 s` scalability cliff + `C_indian` `74/68`), or Experiment 1 (`1,344`-turn tool-matched `Arm 2` vs `Arm 3` + Track B paraphrase retention `79.17%` vs `45.83%`).
   - *Fix:* Apply [`MANUSCRIPT_RESTRUCTURING_PLAN.md`](./MANUSCRIPT_RESTRUCTURING_PLAN.md).

2. **`B2 — Official IJIES 2027 Single-Column `.docx` Template & Compulsory Front/End Declarations:**
   - IJIES transitions starting **Vol. 20, No. 1 (2027)** to a **single-column Microsoft Word template (`IJIES_Format.docx`)**.
   - Current draft lacks Author Roster, Affiliations/Emails, **Author Contributions**, **Funding**, **Conflicts of Interest**, and **Ethics / Secondary Data Governance (NHANES + LASI DUA)** sections, and needs INASS-compliant **AI Responsibility** language.
   - *Fix:* Download fresh `IJIES_Format.docx` from `inass.org`, format manuscript cleanly (`>=8` pages, `>=300 DPI` figures), and populate all declarations.

3. **`B3 — Reference Corrections (`[6]`, `[8]`) & Missing OR / Diet / Agent Literature (`[19]`–`[25]`):**
   - Append `pp. 6639–6649` to `[6]` (Prokhorenkova et al.) and DOI `10.1145/3351095.3372850` to `[8]` (Mothilal et al.), plus access dates on `[12, 15–18]` and explicit **SciPy 1.18.1 / Python 3.14.7** version.
   - Add the `7` verified citations covering `Bertsimas & Sim (2004)`, `Fischetti & Monaci (2009)`, `van Dooren (2018)`, `Gazan et al. (2018)`, `Longvah et al. (IFCT 2017)`, `Yao et al. (2023)`, and `Schick et al. (2023)`.

4. **`B4 — Required Provenance & Methodology Disclosures in Manuscript Text:**
   - **Exp 1 selective overwrite:** Disclose `GroundTruthLedger` `dish_cap_with_lock` fix and in-place overwrite of `240` Phase 1 turn rows (`24` oracle entries) across `6` Track B scenarios cleanly alongside `1,104` preserved rows.
   - **Exp 2 uncertainty boundary:** Explicitly separate simulated `K=200` interior compliance (`90.07%`) from analytical worst-case box radius ($\rho_{\min}^{\text{U2}} = 4.70\% \le 5\%$ energy ceiling) and disclose HiGHS internal multi-threading vs `OMP_NUM_THREADS=1`.
   - **Exp 3 causality & scope:** Separate HiGHS `status=1` anytime incumbent timeouts (`640` regressions) from `status=2` mathematical infeasibility (`0` carryover failures), and clarify `C_max` (`93.28%` USDA) does not validate Indian cultural adequacy (`C_indian` exploratory only).
   - **Stage 1/2 honesty:** Retain CatBoost (`0.8138`) / FT-Transformer (`0.8350`) lead, `NO_MOE` parameter parity (`700k` vs `1.30M`), Stage 2 CatBoost diabetes disagreement (`+0.0132`), and zero Indian external Stage 1 validation.

5. **`B5 — Repository Privacy & Artifact Hygiene Before Any Public Code Release:**
   - Currently `5,321` `*_LOCAL.*` files and `Stage 1/data/BioNutriGPT_merged_raw_2005_2020.csv` (`45,980` rows, `93.26 MB`) are tracked in `Less Data/` Git history, and `4` Exp 2 `*_LOCAL.*` files sit untracked and unignored because `.gitignore` lacks `*_LOCAL.*`.
   - *Fix:* Before pushing or linking a public code repository, add `*_LOCAL.*` / `*_LOCAL/` / raw merged NHANES CSVs to `.gitignore` and export a sanitized public release archive containing zero participant-level files.

---

## Advisory / Non-Blocking Recommendations (`ADVISORY`)
- **`A1:`** Document the `12` post-reorganization historical verifier path assumptions & post-run CRLF/protocol SHA-256 updates in a public reproducibility README (`HISTORICAL_VERIFICATION_RESOLUTION.md`).
- **`A2:`** Add Figure 5 (`Exp 1` Track A vs Track B Canonical/Paraphrased multi-arm comparison) alongside `exp2_robustness_comparison.png` and `exp3_scalability_and_robustness.png`.
