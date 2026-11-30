# Research Protocol: Experiment 3 — Larger Food Catalog and Computational Scalability Evaluation (`exp3_catalog_scalability_v1`)

- **Protocol Status:** Conditionally Approved & Authorized for Implementation, Verification, and Execution (Incorporating All 12 Mandatory Corrections)
- **Date:** 2026-11-30
- **Versioned Repo Directory:** `Less Data/research/Stage 3/experiments/exp3_catalog_scalability_v1/`
- **Local Restricted Storage Directory:** `C:\Users\MANI KUMAR\CURRENT\BioNutriGPT_LASI_Restricted_Data\Saved Model\exp3_catalog_scalability_v1_LOCAL\`
- **Preservation Commitment:** `Stage 3/food_composition_cooked_sourced.json`, `Stage 1–4/`, `backend/`, trained checkpoints, historical Experiment 1 & Experiment 2 frozen artifacts (`exp2_robust_margin_milp_v1/freeze_manifest.json`), and `IJIES_Final/Manuscript.md` remain completely untouched.

---

## 1. Governance & Data-Storage Separation

To respect upstream source licensing (specifically the absence of an explicit OSI license file in the bundled `INDB` workbook directory) and keep NHANES research cohorts local:
- **GitHub / Repo Directory (`research/Stage 3/experiments/exp3_catalog_scalability_v1/`):** Contains only builder/solver/verifier/analysis scripts, tests, machine-readable `experiment_matrix.json`, sanitized `catalog_metadata_summary.json` (IDs, categories, source types, estimation basis, dietary tags, hashes only), `Protocol.md`, `protocol.json`, `verification_report.json`, `tables_publication.md`, `Report.md`, publication figures, and `freeze_manifest.json`. Zero full derived food composition tables or raw solve journals are placed here.
- **Local Artifact Store (`exp3_catalog_scalability_v1_LOCAL\`):** Stores derived full multi-source food catalog JSONs (`C0` copy, `C_indian`, `C1_rep1`, `C1_rep2`, `C2_rep1`, `C2_rep2`, `C3`, `C_max`), NHANES cohort profile extracts (`dev_cases_LOCAL.json`, `eval_cases_LOCAL.json`), frozen perturbation `.npz` suites, and atomic append-only MILP solve JSONL records.

---

## 2. Food Database Audit, Recipe Enrichment Verification & Quality Rules

All four source datasets were audited without fabricating nutrients or zero-filling unknown fields across the `30` active Stage 2 constraints (`+ 9` report-only fields = `39` schema fields):

1. **Untouched Baseline `C0` (`Stage 3/food_composition_cooked_sourced.json`):** `49` records (`43` solver-ready active-30 complete + `6` legacy-incomplete retained cleanly with explicit `unknown_nutrients` flags). Legacy `C0` records—including the three existing `C0` nut/seed entries (`recipe_almonds_raw`, `recipe_sunflower_seeds`, `recipe_pumpkin_seeds` assigned `category="fruit"`)—are preserved **verbatim** for exact comparability and explicitly disclosed here.
2. **INDB Enrichment & Quality Audit (`INDB.xlsx`, `recipes.xlsx`, commit `fbdb62bec519c6e2468582a799fb47e194b42558`, `PMC11277795`):**
   - `1,014/1,014` INDB dishes natively cover `24` active fields (`sfa_mg/mufa_mg/pufa_mg * 0.001` verified) and natively omit `6` active fields (`DR1TFDFE, DR1TFA, DR1TVB12, DR1TRET, DR1TVARA, DR1TATOC`).
   - `41` recipes achieve `30/30` active completion strictly through `100%`-mapped ingredients in `IngredientGapResolver` (`USDA SR Legacy` + `ICMR-NIN IFCT 2017` + `UK CoFID 2021`) AND `<= 2%` `INDB.do` batch-mass reconciliation (`14` already in `C0` + `27` candidate additions).
   - **Independent Enrichment & Suitability Screen on the 27 Candidates:**
     - `nutrient_estimation_basis`: Explicitly labeled **`ingredient_calculated_estimated_without_retention_adjustment`** (`sum(ingredient_per_100g * grams_per_standardized_portion / 100); no cooking-retention or evaporation adjustment`), distinguished from `USDA` **`direct_source_table`**.
     - `portion definition`: Uses published INDB per-unit mass `unit_serving_energy_kcal / energy_kcal * 100` verified against `[15.0, 400.0] g` without ad-hoc clamping. Two candidates fail strict quality/suitability parity and are **excluded cleanly**:
       1. `BFP062` (`White stock`): INDB unit mass is `765.0 g > 400.0 g` (`720 g` water stock, `7.0 kcal/100g`) — fails portion bound and cooking-stock exclusion.
       2. `ASC385` (`Peanut chutney`): `1 tablespoon` (`21.0 g`) nut condiment — fails condiment/chutney exclusion and non-fruit nut/seed rule.
     - Remaining **`25` verified INDB Indian meal dishes** are vegetarian (`pure_vegetarian`), with **`4` ghee-containing dishes (`ASC107 Poori`, `ASC108 Palak poori`, `ASC111 Aloo poori`, `ASC112 Tandoori parantha`) explicitly tagged `allergen_info: ["dairy", "milk"]`** (and `ASC124 Lemon rice` tagged `peanuts`/`mustard`, `BFP437` tagged `coconut`, etc.) and `BFP556` (`Spinach khichri`, `150.25 g`) explicitly noted as having `servings_unit = NaN` in `INDB.xlsx`. Deep-fried INDB items retain published INDB un-drained recipe values without ad-hoc editing.
3. **Strict `USDA SR Legacy (2018-04)` Rules (`CC0`, `fdc_id`, `source_row_id`, `derivation_id`, `gram_weight` retained):**
   - Strictly `30/30` native active complete (`0` unknown active fields).
   - **No `Nut and Seed Products -> fruit` for ANY new addition** (`Food Category 12` excluded from `fruit` for all added items).
   - **Strict Egg vs. Dairy Separation (`Food Category 1`):** Cooked egg dishes (`omelet, poached, scrambled, fried, hard-boiled`) map strictly to `non_veg_protein`, `dietary_type="non_vegetarian"`, allergen `"egg"`—never `dairy` or `pure_vegetarian`. Dairy items exclude cream substitutes, coffee whiteners, and eggnog.
   - **Prepared/Edible Meal Suitability & Canonical Stem Deduplication (`stem2`):** Excludes baby food, sweets/candy/desserts, fast-food chains, condiments/gravies/pickles, oils/fats/butter, alcohol/sweetened beverages/juices, commercial branded RTE items, cured/smoked/breaded/fried meats, and raw uncooked meats/grains/dry legumes; collapses fat-trim, quality-grade, and salt duplicates.
   - **Documented Deterministic Portion Selection:** Selects single documented `food_portion.csv` serving in `[15.0, 400.0] g` preferring standard whole/household unit descriptors (`cup, serving, piece, slice, fillet, breast, drumstick, thigh, patty, bowl, fruit, whole, medium, small, large`, closest to `100–150 g`), falling back to median `[15, 400] g` documented portion — zero fabricated or clamped weights.
4. **IFCT 2017 & UK CoFID 2021:** Restricted strictly to `IngredientGapResolver` (`INDB` ingredient gap fills); never inserted standalone due to missing NHANES DFE/FA/B12/RAE definitions.

---

## 3. Catalog Hierarchy (`C0`, Exploratory `C_indian`, Nested `C1..C3`, and `C_max`)

- **`C0` (Untouched Baseline):** `49` total / **`43` solver-ready** (`20` INDB, `29` USDA).
- **`C_indian` (Exploratory Indian-Oriented Expansion):** `C0` (`49`) + `25` verified INDB meal dishes = **`74` total / `68` solver-ready**. Evaluated separately in Block 4 (`N_sub = 20`, `Arms A & C`, `5.0 s`). Does **not** imply `C_max` is culturally Indian-oriented.
- **`C_max` (Maximum Audited Quality Catalog):** `C0` (`49`) + `25` INDB + all strict deduplicated USDA additions (`596`) = **`670` total / `664` solver-ready**. (`C4 ~1,000` intentionally omitted rather than relaxing duplicate/quality rules.)
- **Nested Hierarchy & Dual Replicates (`rep1` vs `rep2`):**
  - `C1_rep1` (`100` total / `94` solver-ready) and `C1_rep2` (`100` total / `94` solver-ready): zero overlap outside `C0`, matched category & INDB/USDA strata.
  - `C2_rep1` (`250` / `244`) strictly nests `C1_rep1`; `C2_rep2` (`250` / `244`) strictly nests `C1_rep2`.
  - `C3` (`500` / `494`) strictly nests `C2_rep1` and is strictly nested inside `C_max` (`670` / `664`).

Every catalog reports full source composition, 6-category counts, dietary compatibility (`pure_vegetarian`, `non_vegetarian`, `dairy_containing`, `egg_containing`, `fish_containing`), preparation-state counts, and estimated vs. direct-source nutrient provenance counts.

---

## 4. Cohort Design (Strictly Disjoint Previously Unused NHANES Profiles)

- Prior excluded `SEQN` union: `440` historical Stage 1–3 + `125` Experiment 2 = **`565` unique excluded `SEQN`s**, leaving **`5,479` untouched eligible adult profiles** in NHANES 2017–2020 (`Stage 1/Data/stage1_repaired_v2/temporal_clean.csv`).
- Cohorts are explicitly termed **previously unused optimization profiles from NHANES 2017–2020** (not an external clinical out-of-sample cohort):
  1. **`N_dev = 20`** adults (`60` pairs, `seed = 202611304`): pipeline/memory/monotonicity smoke checks only; strictly disjoint from `N_eval`.
  2. **`N_eval = 100`** adults (`300` pairs, `seed = 202611305`): confirmatory Block 1 evaluation (`565 | dev` excluded).
  3. **`N_sub = 20`** adults (`60` pairs, `seed = 202611306`): deterministically nested subset inside `N_eval` used for exploratory multi-budget (`2s, 5s, 10s`), composition-replicate (`rep1 vs rep2`), restriction (`Block 3`), and Indian-expansion (`Block 4`) evaluations.

---

## 5. Comparison Arms, Frozen Weights & Full Scalability Telemetry

Identical constraints across all arms (`30` active nutrients, AMDR, `Na/K`, `Fiber >= 14g/1000kcal`, diversity `[4, 8]`, integer servings `{1,2,3}`, dietary category rules):
- **`Arm A` (`arm_a_nominal_current`):** Stage 3 bounds-based objective ($\gamma=0.10$, `150/T` kcal).
- **`Arm B` (`arm_b_nominal_target_aware`):** Stage 2 L1 target-aware objective (`target_weight = 1.0`).
- **`Arm C` (`arm_c_exp2_margin_robust`):** Experiment 2 frozen soft multi-tier margin objective (**`lambda_base = 100.0`, `eta = 0.25`, tier ratios `[0.50, 0.35, 0.15]`**, zero re-tuning).

Every MILP solve runs sequentially (single worker, randomized per-patient arm order, `mip_rel_gap = 0.01`, `presolve = True`) and records:
- Total MILP variables, **binary food-selection variables**, continuous auxiliary variables, linear constraint count, presolve support note (`scipy.optimize.milp` HiGHS wrapper does not expose post-presolve reduced dimensions cleanly; `presolve=True` enabled cleanly and logged explicitly as `presolve_reduced_dims_exposed=False`).
- `solve_wall_ms`, `solve_cpu_ms`, **`time_to_verified_solution_ms`** (matrix build + MILP solve + independent constraint verification), peak Python heap allocation (`tracemalloc` peak MB), peak OS process working set (`GetProcessMemoryInfo` PeakWorkingSetSize MB), `solver_status`, `mip_gap`, explicit **`hit_budget_timeout`** (`status == 1`) and **`timeout_without_incumbent`**, nominal validity, conditional `L1` error, analytical bottleneck radii ($\rho^{\min}_{\text{U1}}, \rho^{\min}_{\text{U2}}$), and simulated sensitivity compliance (`U1/U2/U3`, `±5%/±10%`).

---

## 6. Exact Machine-Enumerated Matrix (`experiment_matrix.json`) — Zero Double-Counting

Generated prior to execution in `experiment_matrix.json`:
- **Block 1 (Primary Confirmatory Scaling & Robustness, `N_eval=100`, `300` pairs):** `C0, C2_rep1, C_max` × `3 arms` @ `5.0 s` = **`2,700` unique MILP calls** (`13,500 s` worst-case budget cap).
- **Block 2a (Exploratory Budget & Size Curve, `N_sub=20`, `60` pairs):** `5.0s`: `C1_rep1, C3` (anchors `C0, C2_rep1, C_max @ 5.0s` **reused by reference from Block 1 — zero double-counting**); `2.0s`: `C0, C1_rep1, C2_rep1, C3, C_max`; `10.0s`: `C0, C2_rep1, C_max` × `3 arms` = `(2 + 5 + 3) × 60 × 3 =` **`1,800` unique MILP calls** (`1,800 + 1,800 + 5,400 = 9,000 s` worst-case budget cap).
- **Block 2b (Exploratory Composition Replicates, `N_sub=20`, `60` pairs):** `C1_rep2, C2_rep2` × `3 arms` @ `5.0 s` (`C1_rep1` reused from Block 2a, `C2_rep1` from Block 1) = **`360` unique MILP calls** (`1,800 s` cap).
- **Block 3 (Dietary Restriction Rescue, `N_sub=20`, `60` pairs):** `C0` vs `C_max`, `Arms A & C` @ `5.0 s` across: (i) `dairy_excl (allow_zero_dairy=False)` [`80` MILP calls on PNV + `160` pre-MILP `category_rule_infeasible` structural logs on PV/Combo], (ii) `dairy_excl (allow_zero_dairy=True)` [`240` MILP calls], (iii) `legume_excl` [`80` MILP calls on PNV + `160` structural logs], (iv) `fish_excl` [`160` MILP calls on Combo/PNV] = **`560` unique MILP calls** (`+ 320` structural logs; `2,800 s` cap).
- **Block 4 (Exploratory Indian-Oriented Expansion, `N_sub=20`, `60` pairs):** `C0` (reused from Block 1) vs **`C_indian` (`74` / `68`)**, `Arms A & C` @ `5.0 s` = **`120` unique MILP calls** (`600 s` cap).
- **Grand Total:** **`5,540` unique MILP calls** (`+ 320` structural pre-MILP logs), exact per-call `sum(time_budget_sec) =` **`27,700 s`** (`~7.69 h` worst-case timeout cap; typical runtime far lower when HiGHS closes `<=1%` gap in `< 0.5 s`).

---

## 7. Shared `K = 200` Perturbation Suite, Statistical Plan & Confirmatory/Exploratory Boundaries

- **Shared Perturbations:** `K = 200` vectorized draws per `(model, severity)` over all `C_max` items (`dev_seed = 202611306`, `eval_seed = 202611307`, models `U1_food_scale_mc`, `U2_independent_cell_mc`, `U3_atwater_coherent_mc` at `±5%, ±10%`). Subcatalogs slice exact item rows from the frozen master tensor.
- **Primary Confirmatory Endpoint ($\alpha=0.05$, two-sided):** `Arm C @ C_max - Arm C @ C0` on participant-averaged `U2 ±10%` survival (`Block 1`, `N_eval=100`, `budget=5.0 s`). Reported with `10,000`-draw participant-cluster percentile bootstrap 95% CI (conditional on frozen 200-draw suite), `10,000`-draw paired sign-flip mean permutation test, and full-precision Wilcoxon & exact sign p-values.
- **Confirmatory Secondary Families (Holm-Bonferroni Adjusted):** `S1` (`N_eval=100`, $m=6$: Arm C vs A @ `C_max`, Arm C `C_max vs C0` nominal, Arm A `C_max vs C0` survival & nominal, Arm B `C_max vs C0` survival) and `S2` (`N_sub=20`, $m=2$: Arm C `C_max vs C0` under `dairy_excl (allow_zero_dairy=True)` and `fish_excl`).
- **Strictly Exploratory:** Runtime/gap/memory scaling, `2s/5s/10s` budget curves, `rep1 vs rep2`, monotonic feasibility invariance checks across nested catalogs, and Block 4 `C_indian` vs `C0`. CIs overlapping zero never claim equivalence.

---

## 8. Monotonic Feasibility Audit, Independent Verification & 9 Adversarial Tests

- **Monotonic Feasibility Invariance Check:** Across `C0 ⊂ C1_rep1 ⊂ C2_rep1 ⊂ C3 ⊂ C_max`, any nominal plan valid at a smaller catalog MUST remain strictly constraint-valid under all larger nested catalogs; any larger-catalog nominal miss where the smaller catalog succeeded MUST be explicitly flagged as **`solver_timeout_or_gap_suboptimality`**, never mislabeled mathematically infeasible!
- **Independent Verification (`verify_exp3_results.py`):** Zero solver imports; verifies SHA-256 bindings, disjointness, every catalog's nutrient math, all MILP plan constraints, `K=200` vectorized + scalar spot cross-checks, and exact statistical JSON match.
- **9 Mandatory Adversarial Rejection Checks (`tests/test_exp3_catalog_and_adversarial.py`):** Unit conversion corruption, duplicate foods, unknown-to-zero coercion, raw preparation leak, invalid portion bounds, altered source IDs, missing constraints, wrong robustness scoring/monotonicity, and altered statistics/SHA manifests.
