# Experiment 3 Report: Larger Food Catalog & Computational Scalability (`exp3_catalog_scalability_v1`)

## 1. Summary & Confirmatory Conclusions
- **Verification Status:** `verified = True` (`zero_solver_imports_in_verifier = True`; `5860` unique records + `4442` nominal-valid baskets + `5,330,400` plan-draw checks + `250` scalar cell spot cross-checks).
- **Cohorts:** `N_dev = 20` and `N_eval = 100` (`300` pairs) sampled strictly disjoint from all `565` historical Stage 1–3 and Experiment 2 SEQNs (`5479` remaining eligible adults); `N_sub = 20` (`60` pairs) deterministically nested inside `N_eval`. Cohorts represent previously unused NHANES 2017–2020 optimization profiles.
- **Non-Double-Counted Execution (`experiment_matrix.json`):** `5540` unique MILP solves (`+320` pre-MILP structural category skips = `5860` logged unique records; exact worst-case budget sum `27700 s`); actual sequential wall time `28230.8 s` (`7.84 h`).
- **Primary Confirmatory Contrast (`Arm C @ C_max vs C0`, `U2 +/-10%` survival, `N_eval=100`, `5.0 s`):** 89.62% (`C0`, 43 ready) -> 24.37% (`C_max`, 664 ready), paired difference **`-0.6525`**, 95% cluster bootstrap CI `[-0.7045, -0.6002]` (conditional on frozen 200-draw perturbation suite), permutation `p = 9.9990e-05` (Wilcoxon `p = 4.0143e-18`, exact sign `p = 1.5935e-28`).
- **Crucial Negative Scalability Finding (`Arm C vs Arm A` at `C_max`, `5.0 s`):** While `Arm C` dominates `Arm A` on `C0` (89.62% vs 46.06% `U2 +/-10%` survival at 99.0% nominal validity), scaling up to `C_max` (`664` solver-ready foods) reverses the ranking under a fixed `5.0 s` budget: `Arm C` nominal validity collapses to **`38.00%`** vs **`79.33%`** for `Arm A` (`diff = -0.4133`, Holm `p = 5.9994e-04`), dragging `Arm C` unconditional `U2 +/-10%` survival down to `24.37%` vs `30.92%` for `Arm A` (`diff = -0.0654`, Holm `p = 0.0103`).
- **Monotonic Nested Feasibility Carryover:** `2863` nested plan checks across `C0 < C1_rep1 < C2_rep1 < C3 < C_max` confirmed **`0` mathematical failures** and **`640` solver timeout/gap regressions**, proving that `C_max` failures reflect HiGHS LP-MILP incumbent-search timeouts rather than mathematical infeasibility.

## 2. Visual Summary
![Experiment 3 Scalability and Robustness](./exp3_scalability_and_robustness.png)

## 3. Food Catalog, Indian Expansion & Governance Summary
- `C0` (`49` total / `43` solver-ready, including the three disclosed legacy nut/seed entries mapped to `fruit`) was preserved untouched.
- Newly added USDA foods excluded `Nut and Seed Products` from `fruit`, separated cooked eggs into `non_veg_protein`, excluded smoked/imitation/raw-nonproduce/sauce/condiment items, deduplicated near-duplicates cleanly, and yielded `596` deduplicated `USDA SR Legacy` foods (`direct_source_table`).
- Independent INDB audit included `25` active-complete cooked Indian household recipes (`ingredient_calculated_estimated_without_retention_adjustment`, tagging ghee dairy allergens on `ASC107/108/111/112` and excluding `BFP062 White stock` at `765 g > 400 g` and `ASC385 Peanut chutney` condiment).
- **Exploratory Indian-Oriented Block 4 (`C_indian` `74/68` vs `C0` `49/43`, `N_sub=20`, `5.0s`):** Kept strictly separate from USDA-dominated scalability (`C_max` is `93.28%` USDA by count and does not establish Indian cultural appropriateness). At `68` solver-ready foods, `Arm C` maintained `98.33%` nominal validity (identical to `C0`) and `84.77%` vs `85.34%` `U2 +/-10%` survival (`diff = -0.0057`, 95% CI `[-0.0172, +0.0056]`, `p = 0.3517`; exploratory, no equivalence claimed).

## 4. Full Statistical & Scalability Tables
See [`tables_publication.md`](./tables_publication.md) for full catalog composition, Block 1 scalability/timeout/memory telemetry, Holm-adjusted `S1 (m=6)` and `S2 (m=2)` contrasts, Block 2a/2b budget and replicate curves, Block 3 restriction rescue, and Block 4 exploratory results. All derived catalogs and raw MILP solve JSONL records remain locally archived under `C:\Users\MANI KUMAR\CURRENT\BioNutriGPT_LASI_Restricted_Data\Saved Model\exp3_catalog_scalability_v1_LOCAL\`.
