# Mock IJIES Journal Peer Review Simulation (Three Independent Reviewer Personas)

- **Audit Date:** `2026-11-30`
- **Target:** BioNutriGPT + Experiments 1, 2, and 3 (evaluated as intended post-restructuring IJIES submission)

---

## 1. Reviewer 1 — Machine Learning & Clinical Informatics Specialist
- **Recommendation (on existing draft before integration):** **Major Revision**
- **Recommendation (assuming full integration per `MANUSCRIPT_RESTRUCTURING_PLAN.md`):** **Minor Revision / Conditional Accept**

### Technical Critique & Questions Authors Must Preempt
1. **Why retain the 1.30M-parameter Transformer+MoE if `CatBoost` (`0.8138`), `FT-Transformer` (`0.8350`), and `NO_MOE` (`700k` params) perform as well or better?**
   - *Required Manuscript Defense:* State explicitly in Section 1 & 4.1 that BioNutriGPT is NOT proposed as a superior classifier over GBDTs; its unified PyTorch graph serves solely as a continuously differentiable surrogate testbed for Stage 2 gradient search, and ablation proves the MoE module is empirically redundant on NHANES.
2. **Cross-Model Disagreement (`Stage 2`):** If `CatBoost` assigns **`+0.0132`** higher diabetes probability to BioNutriGPT's Stage 2 proposals (`62/100` increases), doesn't that invalidate Stage 2 guidance?
   - *Required Manuscript Defense:* Frame this honestly as **empirical evidence of surrogate-specific surface traversal (partial Goodhart/self-referential risk)** — motivating why hard clinical rules, convex projection, and Stage 3 MILP feasibility bounds (NOT unconstrained Stage 1 gradients alone) anchor the diet plan.
3. **Zero External Indian Validation (`NHANES -> LASI`):**
   - *Required Manuscript Defense:* Never extrapolate NHANES risk weights to Indian adults. Clarify LASI (`N=100` & `N=36`/`N=24`) uses **self-reported clinical diagnoses + rule-derived assumptions (`2800/2600 mg` Na/K)** purely to stress-test Stage 3/4 meal planning & dialogue, not predictive Stage 1 screening.

---

## 2. Reviewer 2 — Operations Research & Mathematical Optimization Specialist
- **Recommendation:** **Minor Revision** (high technical rigor observed in Exp 2 & Exp 3)

### Technical Critique & Questions Authors Must Preempt
1. **Novelty of `Arm C` (`exp2_solvers.py`) vs. Fischetti–Monaci *Light Robustness* & Multi-Objective Goal Programming:**
   - *Required Manuscript Defense:* Explicitly cite Bertsimas & Sim (2004) and Fischetti & Monaci (2009), positioning `Arm C` cleanly as a **domain-adapted soft multi-tier scale-free margin formulation** (pairing dual $L_\infty$ cell sensitivities $d_r^{\text{U2}} = |a_r|$ across asymmetric energy/non-energy tiers with bottleneck+sum slack $\omega_\ell + \eta\sum\sigma_{r,\ell}$), rather than claiming foundational OR theory invention.
2. **High `status=1` Rates & Suboptimal Incumbent Gaps (`mean gap 0.283` in Exp 2 `Arm C`; `38%` nominal valid at `C_max` in Exp 3):**
   - Does `Exp 3`'s `664`-food collapse mean dense margin constraints should never be deployed in real-world catalogs > 250 items without reformulation?
   - *Required Manuscript Defense:* Yes — highlight this **as a core strength and honest negative scalability discovery**! Explain root-cause (`187` tier-rule slack rows slowing continuous LP root/node relaxation under `5.0 s`), show exploratory `10.0 s` recovery (`96.67%`), and recommend practical mitigations (pre-filtering / category pre-pruning / cutting-plane / lazy margin row generation) for future production catalogs.
3. **`Arm C` Normalization Differences Between `L1` Unconditional vs. Participant-Averaged Table Numbers:**
   - Ensure manuscript tables consistently state whether `rho_min_U2` (`0.0472` vs `0.0470`) and `L1` error (`0.9816` vs `0.9822`) reflect unweighted `n=299` cell means (`Table E2.1`) or participant-cluster `N=100` means (`Table E2.3`).

---

## 3. Reviewer 3 — NLP / LLM Agents & Journal Editorial Compliance Reviewer
- **Recommendation (on current `IJIES_Final/Manuscript.md`):** **Reject & Resubmit / Major Revision** *(due to outdated `v4` solver-free Qwen comparison, missing `IJIES_Format.docx` compliance, missing end declarations, and `*_LOCAL.*` repo exposure risk).*
- **Recommendation (assuming full integration + template/ethics fixes):** **Minor Revision / Accept**

### Technical Critique & Questions Authors Must Preempt
1. **Fairness of `v4` Table 9 vs Exp 1:**
   - *Required Response:* Replace the primary `24/24 vs 2/24` claim with **Exp 1 (`1,344` turns)** where `Arm 2` & `Arm 3` share exact tools, schemas, and solver budgets (`51.39% -> 75.46%`), keeping `Arm 0` (`6.94%`) transparently as the solver-free reference point.
2. **Explainability of Residual `Arm 3` Failures & Latency (`24.5–54.8 s`, `9` Track A escapes):**
   - *Required Response:* Report breakdown honestly (`nutrient_query` `8/12`, `rollback` `11/12` in Track A; `must_refuse` `10/12` in Track B Para; state-diverged turns) so readers see that external guardrails stop **invalid meal commits** (`invalid_exposed` cuts sharply) without curing every LLM factual/conversational slip or latency bottleneck (`~9,000` prompt tokens/turn on 3B NF4 GPU).
3. **Selective In-Place Overwrite Disclosure (`Exp 1` `240` rows):**
   - Mention the `GroundTruthLedger` `dish_cap_with_lock` audit bug and targeted 6-scenario rerun explicitly in Section 3.5/3.6 and Ethics/Reproducibility note — reviewers respect radical transparency far more than silent curation.
4. **Editorial & Template Compliance:**
   - Must submit in **single-column `IJIES_Format.docx`**, verify Author Contributions / Funding / COI / LASI Ethics DUA / AI Responsibility statements, and ensure any public code link omits raw NHANES merges & `*_LOCAL.*` checkpoints.
