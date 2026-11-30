# Repository Hygiene & Privacy Audit

- **Policy:** Read-only audit; zero files deleted, moved, or modified.

## Findings
1. **`LOCAL`-Tagged Files Inside Repo (`5,324` files):** Includes `Stage 1/data/stage1_repaired_v2/split_membership_LOCAL.csv` (`0.8 MB`), `research/Stage 3/results/stage3_budget_audit_v2/recomputed_LOCAL.json` (`11.8 MB`), `research/Stage 3/results/stage3_budget_audit_v3/recomputed_LOCAL.json` (`11.8 MB`), `research/Stage 1/checkpoints_and_reports/stage1_downstream_study_v1/summary_LOCAL.json` (`15.68 MB`), and `exp2_robust_margin_milp_v1/calib_cases_LOCAL.json` + `eval_cases_LOCAL.json`. **Recommendation:** Verify `.gitignore` excludes all `*_LOCAL.*` files before any public GitHub push.
2. **Large Files > 10 MB (`14` files):** Includes `Stage 1/data/BioNutriGPT_merged_raw_2005_2020.csv` (`93.26 MB`), `food_nutrient.csv` (`34.68 MB`), `.git/lfs/objects/` (`105.68 MB`, `133.59 MB`), and `.git/objects/pack/` (`495.87 MB`).
3. **Build / Cache / Log Artifacts:** `15` `__pycache__` directories, `7` `node_modules` directories, and `6` `.log` files (`stage4_real_llm_50_case_run.log`, etc.).
4. **Experiment 3 Governance:** All Exp 3 derived multi-source catalogs, cohorts, `.npz` perturbations, and raw JSONL journals are cleanly isolated outside the repo in `C:\Users\MANI KUMAR\CURRENT\BioNutriGPT_LASI_Restricted_Data\Saved Model\exp3_catalog_scalability_v1_LOCAL\`.
