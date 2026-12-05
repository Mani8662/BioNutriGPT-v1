# E6 synthetic framework-validation protocol

Prepared 2026-12-05, prospectively, before any synthetic pilot or evaluation outcome. This is a separate protocol, not a replacement or permission amendment for LASI execution. The original LASI protocol and closed execution gate remain unchanged. Protocol inputs and exact generated profiles are committed with content digests in Synthetic_Execution_Config.json. Freeze that reviewed Git commit before execution; amendments must be prospective and separately reviewed.

## Research question and scope

Does frozen robust optimization improve restriction-verified nutritional perturbation survival, and how does guarded model interpretation affect conversational correctness under scripted synthetic conditions? This evaluates software behavior and comparative engineering performance. It does not estimate prevalence, validate Stage 1 prediction, estimate a treatment effect, demonstrate clinical benefit or establish Indian population transportability.

## Profile construction

Use Synthetic_Protocol.json, seed 202612050, generation balanced-grid-hash-permutations-v1. This new seed is separate from the preserved LASI sampling seed. No LASI, NHANES, records, identifiers, empirical quantiles, joint distributions, feasibility outcomes or model predictions enter generation. The generator imports only hashlib and json and performs no file reads. Source-code nutrient names such as DR1TKCAL are schema identifiers, not NHANES participant inputs.

Generate 24 evaluation profiles, six in each of diabetes-only, obesity-only, CVD-only and multimorbid. Multimorbid here means all three assigned conditions; two-condition combinations are not covered. Each category has two profiles in each existing mode: pure_vegetarian, veg_nonveg_combo, pure_non_vegetarian. Each category/mode pair has one female and one male rule-input value. Sex is a rule input, not a claim about all gender identities. Existing mode names retain their software definitions; pure_non_vegetarian does not mean meat-only.

Within each category, hash-sort six age points [30,40,50,60,70,75] and six height points [150,157,164,171,178,185] cm independently. Hash-sort BMI points [22,23,24,25,27,29] for the nonobese categories and [30,32,34,36,38,40] for obese/multimorbid categories. Weight kg = BMI * (height cm/100)^2, rounded to six decimals. Activity uses a hash-permuted [sedentary,light,moderate] list indexed (mode_index + sex_index) modulo 3. IDs are E6SYN-EVAL-001 through 024; they never identify people.

WHO documents adult obesity at BMI >=30 and overweight at >=25: https://www.who.int/news-room/fact-sheets/detail/obesity-and-overweight (accessed 2026-12-05). The numeric age, height, BMI extent and activity grid are investigator-prespecified engineering coverage choices, NOT a WHO-prescribed distribution or an Indian clinical reference sample. Only the obesity classification threshold is externally anchored. Diabetes and CVD are hypothetical established-status flags; they are not diagnosed from invented measurements. This deliberate limited design is more defensible than presenting arbitrary values as measured clinical data.

The separate development profile is fixed at age47, height168cm, BMI31, female rule input, light activity, mixed mode and all three assigned conditions. It has ID E6SYN-DEV-001 and is not an evaluation row. The development profile is not selected for feasibility. One development case cannot exercise every stratum/mode interaction.

Profiles cannot be replaced, regenerated with different seeds, omitted or reordered after observing optimization or dialogue outcomes. Invalid construction stops preparation for prospective correction; numerical infeasibility during execution is an outcome. All 25 generated rows, including their prescribed order, are frozen before execution. No extra development profile or seed search is permitted.

## Target adapter and catalog

planning_adapter.py reuses the existing Stage 2 rules-only nutrient-bound function with artifacts={} and fixed clinical flags 0/1. These select branches; they are not risk probabilities or Stage 1 outputs. Existing BMR, activity factors, 500-kcal obesity deficit and 1200-kcal floor are retained as software rules, not clinical endorsements. Targets are midpoint bounds or the lower bound when the upper bound is the numerical search cap. Sodium2800mg and potassium2600mg baseline values are fixed engineering constants, NOT observed Indian intakes. Other baseline values follow the target rule. Existing nutrient metadata, report-only handling and 30-active-rule checks are reused.

The frozen food catalog is existing non-participant composition data, not synthetic population evidence. Its license, nutrient uncertainty and incomplete allergen metadata limitations remain. Catalog snapshot, exact row order, rules code, model assets, production services and mathematical code must be fingerprint-bound before dispatch. No trained Stage 1 inference or participant-derived target vector is used. This design tests E6 planning/dialogue integration conditional on rule-built inputs, not the Stage 2 model-guided counterfactual component.

## Preserved factorial and trajectories

A = nominal optimizer + deterministic router; B = frozen robust Arm C optimizer + deterministic router; C = nominal optimizer + guarded Qwen; D = frozen robust Arm C optimizer + guarded Qwen. Do not confuse experimental arm C with the robust formulation named Arm C. Mathematical weights, solver configuration, Qwen snapshot, generation settings, production prompts and production semantics are unchanged.

Reuse all six existing scenario families: substitution, portion, allergy_unknown, compound, accept_stale_rollback, infeasible_medical. Use the existing 17-action script, two wording variants and controlled/autonomous scheduler. Each evaluation family has 12 canonical and 12 paraphrased profile assignments. Bind foods by the existing hash/category rule using the synthetic seed, never by successful initial-plan contents. Missing references, failed initial plans and unresolved feasibility are retained. Canonical reference construction is charged separately within the existing caps; it may not consume an evaluated arm's per-turn allowance. A/C share the same nominal initialization and B/D the same robust initialization, including failures.

The independent oracle/expected restriction ledger, persistent allergies, rollback semantics, independent full-catalog checks, objective reconstruction, escaped-violation checks, instrumented nested calls and durable checkpoints remain mandatory. No new correct-answer shortcut is inserted in production. Known-allergen violations are rejected; unknown metadata cannot support an allergen-safety claim.

## Exactly 200 matched U2 draws

For each synthetic profile, each draw i=0..199 and each full-catalog food/nutrient cell, calculate SHA256 of canonical JSON [E6SYN-U2-v1,seed,profile_id,i,food_id,nutrient_code]. Interpret its first13 hex digits as integer h; delta=0.2*((h+0.5)/2^52)-0.1. This prespecified pseudorandom map has support strictly inside [-0.1,0.1]. Nutrient codes are all required active codes union energy/protein/carbohydrate/fat/fiber/sodium/potassium. Cell order is lexicographic. Apply the existing coefficient perturbation replay, with no reoptimization.

All arms, families and both tracks for a profile share the exact same 200 draws and digest; different profile namespaces separate draws. A fixed compact draw specification is committed; actual full-catalog arrays and their digests are materialized and verified before dispatch, after catalog binding. There are 5000 profile-draw indices across development and evaluation, not 5000 independent participants. Matching and cell completeness checks are mandatory. Monte Carlo noise does not become clinical uncertainty.

## Endpoints and analysis

Keep the existing exploratory restriction-verified primary score: final U2 survival only when independent expected-ledger and allergy-ledger verification pass with zero escaped violations; otherwise zero. Retain initial failures, failed revisions, incorrect refusals and unavailable references with the existing failure-inclusive Outcome rules. A correctly recorded allergy alone does not force numerical survival to zero; suitability warnings remain and the separately reported safety-gated score can be zero. This is numerical robustness, not clinical safety. Report serving-scope interpretation failures separately as well as in applicable correctness measures.

Retain paired within-profile factorial contrasts and the existing bootstrap/permutation machinery at profile level, not turn/draw level. Controlled scores first aggregate the six families per profile; autonomous dialogues produce one record per profile/arm. Report both tracks separately and retain multiplicity rules. Twenty-four deterministic design points are not a random sample of people. CIs and p-values are exploratory resampling summaries conditional on this chosen synthetic grid; they are not population coverage guarantees or evidence of causal clinical effects. Report category/mode descriptive breakdowns and every failure denominator. No statistical superiority claim before execution.

## Governance and execution

No participant recruitment, identifiable data, clinical delivery or restricted microdata is involved in this alternative. Do not automatically declare ethics exemption: document institutional requirements applicable to wholly synthetic software research before execution/publication. The owner's reported verbal LASI ethics approval is not written clearance and is not used here. AI technical review is not independent human scientific approval. Existing investigator-authorized scientific governance can review this separate design; no invented reviewer signature is needed. Continue to respect catalog/model licenses.

Preserve the failed Qwen smoke receipt, raw outputs, measurements and known undetected serving-scope limitation byte-for-byte. Operational loading evidence is not semantic accuracy. No new GPU smoke is proposed. Synthetic technical review, source/catalog binding, generated-bundle/draw verification, applicable institutional determination and separate phase authorization remain gates. No pilot or evaluation is executed by this preparation.
