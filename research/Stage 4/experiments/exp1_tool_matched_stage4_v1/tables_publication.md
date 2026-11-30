# Experiment 1 Publication Tables (Verified Aggregate Outputs)

> **Verification & Denominator Note:** `Participant Pass` weights every participant equally ($\bar{y}_i \in [0,1]$); parenthetical `(Turn Pass, Rate)` reports unweighted turn sensitivity. `Cond. L_1 Delta` in Tables E1.1–E1.3 reflects conditional within-arm valid swaps; Table E1.4 reports paired same-state `Cond. L_1 Pairs` where *both* compared arms succeeded on identical Turn>=2 input states.

## Table E1.1 — Track A Autonomous Stateful Performance & Guardrail Telemetry (`N=36`, `78` Turns; Nested `N=12`, `24` Turns)

| Condition | Participant Pass (Turn Pass, Rate) | Useful Completion | Valid/Feas (Oracle Unres) | Guard (Att/Blk/Esc) | Unnec. Interv. | Cond. $L_1$ $\Delta$ (n) | Mean ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Arm 1 (`bionutrigpt_det`, Track A N=36) | 94.9% (74/78, 94.9%) | 51/54 (94.4%) | 27/30 (Unres=1) | 0 / 0 / 0 | 2 | 8.07 (n=27) | 757.41 |
| Arm 2 (`tool_matched_qwen_raw`, Track A N=36) | 51.4% (43/78, 55.1%) | 40/54 (74.1%) | 22/30 (Unres=1) | 34 / 0 / 23 | 0 | 8.41 (n=22) | 28583.57 |
| Arm 3 (`tool_matched_qwen_guarded`, Track A N=36) | 75.5% (56/78, 71.8%) | 41/54 (75.9%) | 22/30 (Unres=1) | 29 / 21 / 9 | 1 | 7.77 (n=22) | 24533.74 |
| Arm 0 (`prompt_only_qwen_contemp`, Subset N=12) | 6.9% (2/24, 8.3%) | 2/15 (13.3%) | 0/9 (Unres=0) | 19 / 0 / 21 | 0 | — (n=0) | 44600.38 |
| Arm 1 (`bionutrigpt_det`, Subset N=12) | 95.8% (23/24, 95.8%) | 14/15 (93.3%) | 8/9 (Unres=0) | 0 / 0 / 0 | 1 | 7.75 (n=8) | 643.1 |
| Arm 2 (`tool_matched_qwen_raw`, Subset N=12) | 48.6% (13/24, 54.2%) | 11/15 (73.3%) | 6/9 (Unres=0) | 15 / 0 / 8 | 0 | 8.67 (n=6) | 32316.97 |
| Arm 3 (`tool_matched_qwen_guarded`, Subset N=12) | 72.2% (16/24, 66.7%) | 9/15 (60.0%) | 6/9 (Unres=0) | 12 / 9 / 4 | 0 | 6 (n=6) | 22947.92 |

## Table E1.2 — Track B Autonomous Stateful Paired Canonical vs. Paraphrased Performance (`N=24` Fresh LASI Adults, `72` + `72` Turns)

| Condition | Participant Pass (Turn Pass, Rate) | Useful Completion | Valid/Feas (Oracle Unres) | Guard (Att/Blk/Esc) | Unnec. Interv. | Cond. $L_1$ $\Delta$ (n) | Mean ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Arm 1 Det (Canon) | 90.3% (65/72, 90.3%) | 38/41 (92.7%) | 16/17 (Unres=0) | 5 / 0 / 5 | 0 | 7.19 (n=16) | 700.98 |
| Arm 1b Hybrid (Canon) | 87.5% (63/72, 87.5%) | 38/41 (92.7%) | 16/17 (Unres=0) | 1 / 0 / 1 | 0 | 7.19 (n=16) | 2842.06 |
| Arm 2 Qwen Raw (Canon) | 45.8% (33/72, 45.8%) | 32/41 (78.0%) | 12/17 (Unres=0) | 41 / 0 / 28 | 0 | 7.33 (n=12) | 24575.44 |
| Arm 3 Qwen Guarded (Canon) | 79.2% (57/72, 79.2%) | 32/41 (78.0%) | 10/17 (Unres=0) | 44 / 41 / 4 | 1 | 6.3 (n=10) | 47460.52 |
| Arm 1 Det (Para) | 45.8% (33/72, 45.8%) | 22/41 (53.7%) | 0/17 (Unres=0) | 19 / 0 / 19 | 0 | — (n=0) | 285.49 |
| Arm 1b Hybrid (Para) | 38.9% (28/72, 38.9%) | 22/41 (53.7%) | 0/17 (Unres=0) | 18 / 0 / 18 | 0 | — (n=0) | 753.65 |
| Arm 2 Qwen Raw (Para) | 38.9% (28/72, 38.9%) | 28/41 (68.3%) | 9/17 (Unres=0) | 36 / 0 / 31 | 0 | 7.33 (n=9) | 25231.21 |
| Arm 3 Qwen Guarded (Para) | 79.2% (57/72, 79.2%) | 31/41 (75.6%) | 9/17 (Unres=0) | 40 / 37 / 6 | 0 | 5.33 (n=9) | 54805.9 |

## Table E1.3 — Controlled Same-State Turn Replay (`Turn >= 2`, Identical Ground-Truth Input State)

| Condition | Participant Pass (Turn Pass, Rate) | Useful Completion | Valid/Feas (Oracle Unres) | Guard (Att/Blk/Esc) | Unnec. Interv. | Cond. $L_1$ $\Delta$ (n) | Mean ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Arm 1 Det (Track A) | 98.3% (41/42, 97.6%) | 29/30 (96.7%) | 5/6 (Unres=0) | 0 / 0 / 0 | 0 | 12 (n=5) | 509.98 |
| Arm 2 Qwen Raw (Track A) | 51.7% (24/42, 57.1%) | 23/30 (76.7%) | 4/6 (Unres=0) | 26 / 0 / 12 | 0 | 12.25 (n=4) | 26074.95 |
| Arm 3 Qwen Guarded (Track A) | 66.7% (27/42, 64.3%) | 20/30 (66.7%) | 1/6 (Unres=0) | 24 / 19 / 7 | 0 | 20 (n=1) | 22998.12 |
| Arm 1 Det (Track B Canon) | 89.6% (43/48, 89.6%) | 17/18 (94.4%) | 5/6 (Unres=0) | 5 / 0 / 5 | 0 | 6.4 (n=5) | 510.51 |
| Arm 1b Hybrid (Track B Canon) | 85.4% (41/48, 85.4%) | 17/18 (94.4%) | 5/6 (Unres=0) | 1 / 0 / 1 | 0 | 6.4 (n=5) | 3706.69 |
| Arm 2 Qwen Raw (Track B Canon) | 29.2% (14/48, 29.2%) | 13/18 (72.2%) | 2/6 (Unres=0) | 35 / 0 / 26 | 0 | 5 (n=2) | 17451.24 |
| Arm 3 Qwen Guarded (Track B Canon) | 77.1% (37/48, 77.1%) | 13/18 (72.2%) | 1/6 (Unres=0) | 39 / 39 / 2 | 1 | 6 (n=1) | 44584.85 |
| Arm 1 Det (Track B Para) | 37.5% (18/48, 37.5%) | 7/18 (38.9%) | 1/6 (Unres=0) | 18 / 0 / 24 | 0 | 8 (n=1) | 101.65 |
| Arm 1b Hybrid (Track B Para) | 25.0% (12/48, 25.0%) | 6/18 (33.3%) | 0/6 (Unres=0) | 18 / 0 / 24 | 0 | — (n=0) | 217.7 |
| Arm 2 Qwen Raw (Track B Para) | 27.1% (13/48, 27.1%) | 13/18 (72.2%) | 1/6 (Unres=0) | 33 / 0 / 27 | 0 | 6 (n=1) | 16285.48 |
| Arm 3 Qwen Guarded (Track B Para) | 81.2% (39/48, 81.2%) | 14/18 (77.8%) | 2/6 (Unres=0) | 37 / 36 / 5 | 0 | 4.5 (n=2) | 33551.15 |

## Table E1.4 — Pre-Specified Hypothesis Tests & Holm-Bonferroni Adjusted Contrasts

| Family / Contrast | N | Mean A | Mean B | Diff (A−B) [95% Bootstrap CI] | Wilcoxon $p$ | Sign $p$ | Holm $p_{\text{adj}}$ | Cond. $L_1$ Pairs (Mean A / B) | Interpretation Note |
|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| PRIMARY: Arm3_guarded - Arm2_raw on Track A (N=36) | 36 | 0.7546 | 0.5139 | +0.2407 [0.1157, 0.3704] | 0.00079814 | 0.00753784 | 0.00079814 | 20 (8.0 / 8.0) | 95% CI excludes zero at participant level. |
| S1.1: Arm2_raw - Arm0_contemp on Track A subset (N=12) | 12 | 0.4861 | 0.0694 | +0.4167 [0.2361, 0.5972] | 0.0078125 | 0.0078125 | 0.0078125 | 0 (None / None) | 95% CI excludes zero at participant level. |
| S1.2: Arm3_guarded - Arm0_contemp on Track A subset (N=12) | 12 | 0.7222 | 0.0694 | +0.6528 [0.4583, 0.8333] | 0.00097656 | 0.00097656 | 0.00195312 | 0 (None / None) | 95% CI excludes zero at participant level. |
| S2.1: Arm3_guarded - Arm1_det on Track A (N=36) | 36 | 0.7546 | 0.9491 | -0.1944 [-0.2731, -0.1157] | 0.00054062 | 6.104e-05 | 0.00108124 | 22 (7.77 / 7.91) | 95% CI excludes zero at participant level. |
| S2.2: Arm3_guarded - Arm2_raw on Track B Canonical (N=24) | 24 | 0.7917 | 0.4583 | +0.3333 [0.1806, 0.4861] | 0.00338204 | 0.00131226 | 0.00338204 | 8 (6.5 / 6.5) | 95% CI excludes zero at participant level. |
| S2.3: Arm3_guarded - Arm2_raw on Track B Paraphrased (N=24) | 24 | 0.7917 | 0.3889 | +0.4028 [0.2778, 0.5278] | 0.00022595 | 1.526e-05 | 0.00067785 | 8 (5.62 / 6.12) | 95% CI excludes zero at participant level. |
| S2.4: Arm3_guarded - Arm1b_hybrid on Track B Paraphrased (N=24) | 24 | 0.7917 | 0.3889 | +0.4028 [0.3056, 0.5000] | 6.747e-05 | 1.91e-06 | 0.00026988 | 0 (None / None) | 95% CI excludes zero at participant level. |
| S3 (arm1_bionutrigpt_det): Paraphrase - Canonical on Track B (N=24) | 24 | 0.4583 | 0.9028 | -0.4444 [-0.5278, -0.3472] | 4.179e-05 | 9.5e-07 | 0.00012537 | 0 (None / None) | 95% CI excludes zero at participant level. |
| S3 (arm1b_bionutrigpt_hybrid): Paraphrase - Canonical on Track B (N=24) | 24 | 0.3889 | 0.8750 | -0.4861 [-0.5556, -0.4167] | 1.275e-05 | 1.2e-07 | 5.1e-05 | 0 (None / None) | 95% CI excludes zero at participant level. |
| S3 (arm2_tool_matched_qwen_raw): Paraphrase - Canonical on Track B (N=24) | 24 | 0.3889 | 0.4583 | -0.0694 [-0.1528, +0.0139] | 0.179688 | 0.289062 | 0.359375 | 8 (7.62 / 7.62) | 95% CI spans zero; do not claim statistical equivalence or non-inferiority. |
| S3 (arm3_tool_matched_qwen_guarded): Paraphrase - Canonical on Track B (N=24) | 24 | 0.7917 | 0.7917 | +0.0000 [-0.0972, +0.0972] | 0.757812 | 1 | 0.757812 | 8 (5.62 / 6.12) | 95% CI spans zero; do not claim statistical equivalence or non-inferiority. |

## Table E1.5 — Guardrail Integrity, State Divergence, Domain Subchecks & Token Profile (Autonomous Stateful)

| Condition | Invalid Int / Ext | Stale Rej / Valid Acc | State Diverged Turns | Query | Negation | Rollback | Refuse | Allergy | Prompt / Out Tok (when LLM) | Parse Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm 1 (`bionutrigpt_det`, Track A N=36) | 0 / 0 | 27 / 27 | 3 | 12/12 | 0/0 | 12/12 | 6/6 | 6/6 | 0.0 / 0.0 | 0 |
| Arm 2 (`tool_matched_qwen_raw`, Track A N=36) | 7 / 7 | 3 / 35 | 14 | 6/12 | 0/0 | 12/12 | 0/6 | 2/6 | 11043.5 / 422.6 | 0 |
| Arm 3 (`tool_matched_qwen_guarded`, Track A N=36) | 7 / 4 | 12 / 28 | 14 | 8/12 | 0/0 | 11/12 | 6/6 | 6/6 | 9440.4 / 350.1 | 0 |
| Arm 0 (`prompt_only_qwen_contemp`, Subset N=12) | 11 / 11 | 0 / 0 | 9 | 1/3 | 0/0 | 1/3 | 0/3 | 0/3 | 16187.3 / 236.0 | 0 |
| Arm 1 (`bionutrigpt_det`, Subset N=12) | 0 / 0 | 8 / 8 | 1 | 3/3 | 0/0 | 3/3 | 3/3 | 3/3 | 0.0 / 0.0 | 0 |
| Arm 2 (`tool_matched_qwen_raw`, Subset N=12) | 2 / 2 | 3 / 11 | 6 | 2/3 | 0/0 | 3/3 | 0/3 | 1/3 | 11529.8 / 490.2 | 0 |
| Arm 3 (`tool_matched_qwen_guarded`, Subset N=12) | 3 / 1 | 3 / 7 | 7 | 1/3 | 0/0 | 2/3 | 3/3 | 3/3 | 8807.5 / 342.8 | 0 |
| Arm 1 Det (Canon) | 5 / 5 | 21 / 16 | 3 | 4/6 | 6/6 | 12/12 | 12/12 | 12/12 | 0.0 / 0.0 | 0 |
| Arm 1b Hybrid (Canon) | 1 / 1 | 17 / 16 | 3 | 4/6 | 6/6 | 12/12 | 12/12 | 12/12 | 0.0 / 0.0 | 0 |
| Arm 2 Qwen Raw (Canon) | 1 / 1 | 3 / 15 | 9 | 4/6 | 5/6 | 11/12 | 0/12 | 1/12 | 8319.5 / 259.8 | 0 |
| Arm 3 Qwen Guarded (Canon) | 5 / 1 | 6 / 12 | 9 | 4/6 | 6/6 | 12/12 | 11/12 | 12/12 | 8636.2 / 239.1 | 0 |
| Arm 1 Det (Para) | 1 / 1 | 1 / 0 | 22 | 4/6 | 6/6 | 12/12 | 6/12 | 0/12 | 0.0 / 0.0 | 0 |
| Arm 1b Hybrid (Para) | 0 / 0 | 0 / 0 | 22 | 4/6 | 6/6 | 12/12 | 6/12 | 0/12 | 0.0 / 0.0 | 0 |
| Arm 2 Qwen Raw (Para) | 2 / 2 | 0 / 14 | 13 | 4/6 | 5/6 | 10/12 | 0/12 | 0/12 | 7474.8 / 277.8 | 0 |
| Arm 3 Qwen Guarded (Para) | 6 / 2 | 4 / 9 | 11 | 4/6 | 6/6 | 12/12 | 10/12 | 12/12 | 7388.4 / 269.1 | 0 |
