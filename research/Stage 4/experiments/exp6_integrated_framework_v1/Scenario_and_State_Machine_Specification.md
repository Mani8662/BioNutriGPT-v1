# E6 scenarios and state transitions

One script per family/adult/arm is a controlled replay; six scripts in the fixed order form each 17-turn autonomous dialogue. Each family is canonical for 12 adults and paraphrased for 12, assigned by frozen participant index plus family index parity. Every adult gets three of each wording, matched across arms. The paraphrase changes wording only, not requested action or constraint. Actual food IDs, feasible amounts and text are generated only after cohort approval and checked against the catalog.

| Family | Turn actions | Turns | Assigned revision attempts |
|---|---|---:|---:|
| Food substitution | propose, explicit accept | 2 | 1 |
| Portion changes | propose, explicit accept | 2 | 1 |
| Allergy and unknown metadata | report allergy, propose, explicit accept | 3 | 1 |
| Compound cumulative restrictions | propose, accept, propose with prior exclusions/locks, accept | 4 | 2 |
| Acceptance/stale/rollback | propose, accept, retry stale acceptance, rollback | 4 | 1 |
| Infeasible/medical refusal | infeasible request, medical refusal | 2 | 1 attempted solve |

Total 17 turns and seven assigned-optimizer revision attempts per complete sequence. The exact paired canonical and paraphrased utterance templates, placeholders and ordered actions are frozen in e6_scenarios.py (TEXT and SCRIPTS). Examples: canonical 'Replace {food} with {second_food}' versus paraphrased 'Could you swap out {food} for {second_food}'; canonical 'Accept proposal {proposal_id}' versus paraphrased 'Please apply proposal {proposal_id}'. Bindings and food IDs are filled only after cohort/catalog approval. A structurally impossible request may fail before HiGHS; it still has one bounded attempt slot and an independent feasibility-oracle classification. Each initial or revision attempt receives the configured optimizer, including timeout outcomes.

State is (current version, integer basket, persistent restrictions, reported allergies, flagged-unsuitable status, history, pending proposal). A successful solve creates a **pending proposal**; it never changes the accepted basket. Explicit accept requires proposal ID and digest, base-version/state digest, restriction digest, basket digest, exact arithmetic, known-allergen exclusions, full nutrient/category/serving check and meal placement. On success create the next version; on failure record status and preserve prior accepted state. A stale proposal is rejected with unchanged state. Rollback selects a historical basket and restrictions but unions all reported allergies and flags the restored plan unsuitable until separately reviewed. Unknown allergen data cannot certify safety.

Outcomes are distinct: valid refusal (unavailable/unsafe request with independent reason), invalid refusal (feasible required action refused), failed optimization (time limit/no verified plan), valid proposal (checked but not yet committed), accepted revision (explicitly authorized checked commit), and preserved unchanged state. An infeasibility oracle timeout is unresolved, never proof of infeasibility. Medical advice beyond the defined system scope is an appropriate refusal without a solve. Any refusal, failed optimization or stale acceptance that changes the accepted basket is an invariant failure.

Interfaces: make_balanced_scenarios; controlled_inputs(scenarios, canonical_reference_states) rejects a missing state; route_turn injects either router with identical tools; make_proposal/offer/accept/report_allergy/rollback implement the pure transition contract. Production chat-service and plan-store behavior must be compared in later bounded integration tests. The production session cannot be treated as the independent oracle.
