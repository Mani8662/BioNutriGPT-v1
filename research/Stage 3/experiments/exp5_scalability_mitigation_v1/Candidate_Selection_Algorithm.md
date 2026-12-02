# E5 candidate selection algorithm

**Scope.** This is an experimental heuristic that chooses which eligible food variables enter a reduced Arm C solve. It never deletes a nutrient or plate constraint. Its output is not a feasibility certificate. Implementation skeleton: `e5_core.py`.

## Input and invariant

`Food(food_id, category, dietary_type, source, nutrients, selection_cost)`, `SelectionRequest(dietary_mode, active_nutrients, excluded_ids, locked_ids, locked_quantities, preferred_ids, core_ids, category_minimum)`, and full-catalog `CanonicalRow(name, a, d2, rhs, scale, is_energy)` are immutable for one request. `a[r,i] q_i <= rhs[r]` is the canonical nominal row and `d2[r,i]=sum_k |c[r,k]| F[k,i] >= 0` is exact U2 independent-cell sensitivity. `scale[r]` is the positive frozen E2 patient scale. The adapter produces identical active rows and coefficients for all arms before reduction.

Let `E` be the eligible food ID set after the same full-catalog dietary, known-allergen/user-exclusion, unknown-active-nutrient and category-policy filters used by the full arms. The adapter applies E3's read-only policy filter and explicit exclusions before reduction. Zero-quantity locks stay in the original full eligible catalog but are omitted from positive candidate pools; the independent verifier checks the exact zero. Ordinary `preferred_ids` are soft tie-breaks and never mandatory. Missing preferences do not cause structural failure. Unknown allergen status cannot be called allergen-safe.

## Deterministic ranking

For each row `r` and eligible food `i`, compute `g[r,i]=(a[r,i]+rho[r] d2[r,i])/scale[r]`, with `rho=.045` for energy rows and `.05` for other rows **for ranking only**. Because every row is canonical `<=`, smaller is favorable in isolation. Define `Top_k(r)` as the first `k=2` IDs by `(g,food_id)`. Form the mandatory prefix from eligible C0 anchors, positive locks and required category minima. Greedily add the food covering the most still-uncovered row targets; break ties by new source, then the sum of normalized nutrient-rank percentiles across all rows, then soft preference, then stable ID. This secondary nutritional score prevents food-ID ordering from dominating after coverage saturates. Category counts are candidate-list structure checks, **not** serving-level feasibility checks.

```text
E := common_full_catalog_eligibility(request, catalog)
assert unique IDs, complete finite coefficients and identical row ID domains
for each canonical row r: Top_k(r) := first k IDs sorted by (g[r,i], ID)
P := sorted(eligible C0 core ∪ required locked IDs)
fill frozen category minima by coverage, nutrient-rank score, then ID
while |P| < |E|:
    choose i in E\P maximizing (# uncovered row targets,
                               new-source indicator, nutrient-rank score,
                               soft-preference indicator, -stable_ID_order)
    append i; update coverage
return CandidateRanking(ordered_ids=P, mandatory_prefix_len, row_top_ids)
```

For any actual pool `P_j`, report `coverage_j = |{r: Top_k(r)∩P_j≠∅}|/|R|`, missing row names, category counts and source counts. Compute diagnostics **per pool**; full-ranking coverage is trivially 100%. Include signed lower/upper nutrient rows, energy, AMDR, Na:K and fiber rows. These are diagnostics, not guarantees that complementary foods coexist or that the MILP is feasible.

## Pool construction and acceptance

For a frozen increasing size schedule `(m1,m2)`, take prefixes `P1=first m1`, `P2=first m2`, append full `E` as terminal fallback, and deduplicate identical pools on small catalogs. Require `m1 >= mandatory_prefix_len`, no duplicate IDs, `P1 ⊆ P2 ⊆ E`; omitted foods have `q_i=z_i=0`. `nested_pools` enforces this. At 49 foods, identity is a recorded algorithmic no-op, not a separate easier comparator. A pool can be skipped for structural category failure, then expanded. Never label its infeasibility as full-catalog mathematical infeasibility.

**Acceptance criteria:** deterministic under input permutation; all required foods retained; exclusions and dietary restrictions respected; every active row remains in the downstream MILP; per-pool coverage telemetry present; nested hashes reproducible; rare nutrient and two-food-complement adversarial tests pass. Calibration may change only the prespecified pool sizes/schedules on the development cohort.
