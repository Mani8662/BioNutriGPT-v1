# Experiment 3 Computational Scalability & Multi-Catalog Audit (`exp3_catalog_scalability_v1`)

- **Audit Date:** `2026-11-30`
- **Verification Status:** **VERIFIED (`rc=0`)** across `5,860` logged unique records (`5,540` unique MILP solves + `320` pre-MILP structural category skips = `5,860`; wall `28,230.8 s` / `7.84 h`), `4,442` nominal-valid baskets, `5,330,400` perturbation checks, `250` scalar spot cross-checks, and `9/9` unit/adversarial tests (`test_exp3_catalog_and_adversarial.py`).
- **Cohort Disjointness:** Excluded all `565` prior Stage 1–3 and Exp 2 SEQNs (`5,479` untouched adults remaining); sampled `N_dev = 20`, `N_eval = 100` (`300` pairs), and nested `N_sub = 20` (`60` pairs) cleanly.

---

## 1. Multi-Source Catalog Construction & Provenance Audit (`catalog_metadata_summary.json`)

| Catalog ID | Total Rows | Solver-Ready (`30/30` Active) | Composition (`C0-INDB / C0-USDA / New-INDB / New-USDA`) | Calculation Basis (`Estimated-NoRet / Direct`) | Role |
|---|---:|---:|---|---:|---|
| `C0` | 49 | 43 | 20 / 29 / 0 / 0 | 20 / 29 | Frozen Legacy Baseline |
| `C_indian` | 74 | 68 | 20 / 29 / 25 / 0 | 45 / 29 | Exploratory Indian Expansion (Block 4) |
| `C1_rep1` / `C1_rep2` | 100 | 94 | 20 / 29 / 3 / 48 & 20 / 29 / 0 / 51 | 23 / 77 & 20 / 80 | Nested Scaling Replicates |
| `C2_rep1` / `C2_rep2` | 250 | 244 | 20 / 29 / 8 / 193 & 20 / 29 / 6 / 195 | 28 / 222 & 26 / 224 | Mid-Scale Replicates |
| `C3` | 500 | 494 | 20 / 29 / 20 / 431 | 40 / 460 | Large Catalog |
| `C_max` | **670** | **664** | 20 / 29 / 25 / **596** | 45 / 625 | Maximum Verified Catalog |

### Data Integrity Safeguards Verified
- **Zero nutrient fabrication / zero unknown-to-zero conversion.** Unknown active values exclude the dish when required rather than imputing `0`.
- **Honest Provenance Separation:** All `596` newly added USDA SR Legacy items are `direct_source_table` (with `Nut and Seed Products` excluded from `fruit`, cooked eggs placed in `non_veg_protein`, condiments/sauces/raw non-produce excluded, near-duplicates removed). All `25` newly added INDB dishes are transparently tagged **`ingredient_calculated_estimated_without_retention_adjustment`**, ghee allergens are tagged (`ASC107/108/111/112`), and non-meal outliers (`>400 g` beverages/stocks, e.g. `BFP062`, or condiments like `ASC385 Peanut chutney`) are excluded.
- **Cultural Appropriateness Boundary:** Because `C_max` is `93.28%` USDA by item count (`625/670`), `C_max` evaluates **computational MILP scalability**, never Indian cultural suitability.

---

## 2. Critical Negative Finding: Anytime Incumbent Collapse at Scale (`5.0 s`)

### 2.1 Confirmatory Block 1 (`N_eval = 100`, `300` pairs/cell, Budget = `5.0 s`)
- **`Arm C` (`arm_c_exp2_margin_robust`):**
  - `C0` (`43` ready, `166 -> 356` vars): `99.00%` (`297/300`) nominal valid, `89.62%` `U2 ±10%` survival (`89.36%` `U1`, `94.00%` `U3`).
  - `C2_rep1` (`244` ready, `758` vars): `97.00%` (`291/300`) nominal valid, `83.48%` `U2 ±10%` survival (`100%` hit `5.0 s` budget).
  - `C_max` (`664` ready, `1,598` vars: `664` binary / `664` int / `270` cont): nominal valid collapses to **`38.00%` (`114/300`)** and `U2 ±10%` survival drops to **`24.37%` (`-65.25 pp`, 95% CI `[-0.7045, -0.6002]`, perm `p = 9.9990e-05`, Wilcoxon `4.0143e-18`)**.
- **Ranking Reversal vs `Arm A` at `C_max` (`5.0 s`):**
  - `Arm A` (`1,408` vars: `664/664/80`) achieves `79.33%` (`238/300`) nominal valid vs `38.00%` for `Arm C` (`diff = -0.4133 [-0.4733, -0.3500]`, Holm `p = 5.9994e-04`).
  - Consequently, `Arm A` achieves **`30.92%` vs `24.37%`** unconditional `U2 ±10%` survival (`diff = -0.0654 [-0.1133, -0.0171]`, Holm `p = 0.0103`), reversing Exp 2's small-catalog dominance. `Arm B` similarly drops to `36.33%` nominal valid (`15.94%` `U2 ±10%`).
- **Root-Cause Proof (Timeout vs Mathematical Infeasibility):**
  - Nested monotonic carryover checks across `2,863` valid plans (`C0 -> C1 -> C2 -> C3 -> C_max`) found **`0` mathematical carryover failures** and **`640` timeout/incumbent regressions** (`status=1`, wall `p95 = 6,736 ms`, `Mean Verified Time = 6,224 ms`, tracemalloc peak `8.51 MB`, RSS `972.1 MB`).
  - Why does `Arm C` degrade much more sharply than `Arm A`? While binary/integer counts match (`664/664`), `Arm C`'s dense robust margin rows ($a_r + \rho_\ell d_r^{\text{U2}}$ across ~187 rule-tier pairs) slow down LP root/node relaxation inside HiGHS under `5.0 s`, preventing the branch-and-bound search from finding a first verified integer incumbent in `62.0%` of `C_max` solves!

---

## 3. Budget Recovery, Replicate Stability, Restriction Rescue & Exploratory `C_indian`

1. **Exploratory Budget Sweep (`Block 2a`, `N_sub = 20`, `60` pairs):**
   - At `2.0 s` (`C_max`): `Arm A` `43.33%`, `Arm B` `5.00%`, `Arm C` `8.33%` nominal valid (`55/60` no-incumbent timeouts).
   - At `5.0 s` (`C_max` slice): `Arm A` `81.67%`, `Arm B` `23.33%`, `Arm C` `35.00%` (`21.28%` `U2 ±10%`).
   - At **`10.0 s` (`C_max`)**: `Arm C` recovers sharply to **`96.67%` (`58/60`) nominal valid** (`2` no-incumbent timeouts) and **`72.30%` `U2 ±10%` survival** (`Arm A`: `98.33%` valid, `32.36%` survival; `Arm B`: `78.33%` valid, `32.57%` survival). **Note:** Exploratory `10.0 s` supports algorithmic timeout attribution, not blanket clinical equivalence.
2. **Exploratory Restriction Rescue (`Block 3`, `N_sub = 20`):**
   - `C_max` expansion **did not rescue structural category conflicts** (`40/60` structural skips remain under strict `dairy` or `legume` exclusions where `low >= 1` required category cannot be populated). Even under fish exclusion (`Arm C` `36/40` vs `38/40`, `S2_2` Holm `p = 1.00`) and zero-dairy-allowed (`S2_1` Holm `p = 1.00`), no acceptance expansion occurred.
3. **Exploratory Indian Expansion (`Block 4`, `C_indian`: `74` total / `68` solver-ready, `N_sub = 20`, `5.0 s`):**
   - At `68` foods, `Arm C` retains **`98.33%` (`59/60`) nominal valid** (identical to `C0`) and **`84.77%` vs `85.34%`** `U2 ±10%` survival (`diff = -0.0057 [-0.0172, +0.0056]`, perm `p = 0.3517`; exploratory—no statistical equivalence claimed). Shows Indian recipe enrichment (`+25` dishes) remains comfortably below the MILP scalability cliff at `5.0 s`.
