# Experiment 1 Scientific Report: Tool-Matched Stage 4 Conversational Evaluation

- **Verification Status:** Verified (`1344` turns reconstructed from raw journals; `19` SHA-256 bindings intact; exact summary/statistics match = `True`).
- **Model & Solver Scope:** `Qwen/Qwen2.5-3B-Instruct` (`aa8e72537993ba99e69dfaafa59ed015b17504d1`, 4-bit NF4, greedy `do_sample=False`, `max_new_tokens=512`), equal 8-tool JSON schemas, `2.0 s` Stage 3 MILP budget (max 1 solver call/turn), independent `5.0 s` feasibility oracle.
- **Execution & Rerun Provenance:** Phase 1 initial full run (`task-18609`, `11764.87 s`, `1,344` turns) completed first; independent verification identified a `GroundTruthLedger.turn_target_restrictions` omission on the 6 Track B Pattern B1 `dish_cap_with_lock` scenarios where `lock_id` was not propagated when turn `type == 'dish_cap'`. Phase 2 (`task-18687`, `5996.23 s`) preserved `1,104` unaffected verified turns untouched (`24` Arm 0 + `186` Arm 1 + `108` Arm 1b + `186` Arm 2 + `186` Arm 3 + `414` `same_state_replay`; plus `66/90` oracle entries), fixed `exp1_independent_verifier.py` (`if turn.get('lock_id'):`), and re-executed `240` turns across those 6 `dish_cap_with_lock` scenarios (`1,104 + 240 = 1,344` final turns; `66 + 24 = 90` oracle entries). Explicit disclosure: the `240` superseded Phase 1 JSONL rows and `24` oracle cache entries were overwritten in place during pruning rather than separately archived (`task-18609.log` retains only terminal scenario labels). Complete file SHA-256 receipts are recorded in [`provenance_and_rerun_manifest.json`](provenance_and_rerun_manifest.json) and [`execution_log.txt`](execution_log.txt).

## 1. Track B Selection Bias Disclosure (`clean57` Non-Overlapping Pool -> `N=24` Sample)

After excluding all `36` Track A `lasi_prim_key`s and `7` remaining records matching any legacy v2 `(state, stratum)` tuple, `57` untouched LASI Wave 1 adults remained. Initial `3.0 s` (`>= 5` dishes) feasibility rates before sampling:
- `pure_vegetarian`: {'diabetes_only': 6, 'obesity_only': 16, 'cvd_only': 16, 'multimorbid': 13}
- `veg_nonveg_combo`: {'diabetes_only': 9, 'obesity_only': 16, 'cvd_only': 16, 'multimorbid': 15}
- `pure_non_vegetarian`: {'diabetes_only': 9, 'obesity_only': 16, 'cvd_only': 16, 'multimorbid': 15}

## 2. Primary Hypothesis Result (`Arm 3 Guarded vs. Arm 2 Tool-Matched Raw`, Track A `N=36`)

- **Participant-Averaged Strict Protocol Pass Rate:** Arm 3 = `75.46%` vs. Arm 2 = `51.39%`; paired difference = `+0.2407` (`95% CI [0.1157, 0.3704]`, two-sided Wilcoxon `p = 0.00079814`, exact sign `p = 0.00753784`).
- **Escaped Violations per Participant Diff (Arm 3 − Arm 2):** `-0.3889` (`95% CI [-0.5833, -0.1944]`).
- **Concordance (Arm 3 > Arm 2 / Tied / Arm 2 > Arm 3):** `15 / 18 / 3`.

See [`tables_publication.md`](tables_publication.md) for full Track A, Track B Canonical vs. Paraphrased, Same-State Replay, Guardrail/Domain Breakdown, Token/Latency, and Holm-adjusted secondary tables.

## 3. Methodological Limitations & Careful Interpretation
1. **Base Model Scope:** Results isolate tools vs. invariant guardrails on quantized `Qwen/Qwen2.5-3B-Instruct` (NF4) and should not be generalized to frontier models without separate testing.
2. **Contemporaneous vs. Historical Replication:** `Arm 0` contemporaneous rerun (`track_a_subset12`: `2/24` turns, `6.94%` participant-averaged) matches historical `v4` (`2/24`) in unweighted turn pass rate while exposing equal/controlled execution conditions; prompt token formats differ intentionally between prompt-only arithmetic (`~16.2k` tokens/call) and tool schemas (`~9.4k–11.0k` cumulative loop tokens/turn).
3. **Oracle Unresolved Cases:** Track A (`track_a_full36`) contains `1` Turn-level `oracle_timeout_unresolved` (`5.0 s` budget exhausted with no incumbent or infeasibility proof), explicitly retained in failure denominators and never misclassified as proven infeasible.
4. **Selection & Adaptation Boundaries:** Requiring initially feasible v1 baskets disproportionately excludes lower-calorie `pure_vegetarian` diabetes/multimorbid LASI adults (`6/9` vs `9/9`); LASI nutrition targets use adapted baselines (`2800/2600 mg Na/K`) rather than observed dietary recalls.
5. **Non-Equivalence Discipline:** Any contrast whose 95% CI spans zero (including Arm 2 and Arm 3 Canonical-vs-Paraphrase diffs) reflects insufficient evidence of difference in this finite sample, not proof of statistical equivalence.

## 4. Recommendations for Manuscript Integration (`IJIES_Final/Manuscript.md` — Not Yet Modified)
1. Replace or supplement Table 9 (`24/24` vs. `2/24` solver-free Qwen) with the tool-parity progression (`Arm 0` -> `Arm 2` tool-matched raw -> `Arm 3` tool-matched guarded -> `Arm 1` / `Arm 1b`) in Section 4.4.
2. Explicitly distinguish *tool capability uplift* (`Arm 2` vs. `Arm 0`) from *invariant guardrail uplift* (`Arm 3` vs. `Arm 2`, reporting attempted/blocked/escaped violations, internal-vs-exposed invalid rates, and state-divergence propagation).
3. Report Track B Canonical vs. Paraphrased separately as *language generalization* (`N=24` untouched LASI adults), disclosing vegetarian selection rates and keeping clinical effectiveness claims out of scope.
