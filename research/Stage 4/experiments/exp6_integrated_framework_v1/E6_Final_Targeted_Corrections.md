# E6 targeted final pilot corrections

Scope: changes confined to E6; no production or E4/E5 changes, new mathematical study, MILP solve, GPU inference, participant selection or pilot execution.

## Independent oracle connected to production
ProductionDriver now projects complete pending proposal identities, validates server proposal ID/base version/fingerprint, retains accepted history and retired proposal IDs, and calls classify_turn with captured actual tools and merged solver arguments. The independent oracle rejects unexpected or duplicate mutations, incorrect arguments, changed history, stale identities, and broken allergy persistence. Proposal optimizer identity is checked against the assigned arm. Scalar nutrient/allergy validation remains mandatory. Exceptions escaping the driver are classified as verification failures and cannot silently earn a clean primary score.

Production warnings are mutable overlays; immutable accepted basket/restriction history is projected from the accepted plan body. Current dietary mode comes from the saved plan, not a vegetarian default when preferences omit it. Initialization explicitly stores the intended mode; revision and rollback preserve it.

Unchanged state alone is not a refusal. Actual unsupported responses may be valid medical refusals; unresolved ordinary revision refusal stays oracle_unresolved. Generic plan/clarification responses are failed_routing. Missing references and unavailable proposals retain their own classifications; unexpected mutations are violations.

## Semantic parity and reference accounting
Replacement preferences for the requested replacement food are explicitly expected. Known-allergen exclusions are deterministically expanded from full-catalog metadata plus the independent patient allergy ledger. References submit only new user exclusions to production, avoiding mislabeling already-expanded known-allergen exclusions as new requests. Production still enforces these known exclusions. Unknown metadata continues to warn; no allergen-safety claim.

Reference tools use reference_tool counters and do not consume Arm A's five evaluated tool calls per turn. At most 85 reference tool operations per development adult (17 x 5), or 2040 for evaluation, are separately visible. They count WITHIN the unchanged total ceilings of 680 development and 16320 evaluation tool calls. If all 85 reference operations are used, at most 595 evaluated operations remain. Budget exhaustion is a recorded failure; no silent extension. No extra MILP/model calls introduced. 69/1656 MILP and 340/8160 model ceilings remain.

## Preflight receipts
Pilot execution requires a fingerprint-bound successful two-call Qwen smoke receipt matching model files, model revision, generation configuration and complete source inventory. It also requires an independent cohort verification receipt bound to the exact cohort bundle, approved source/history/E4 reservation fingerprints and reviewer. Verify disjointness, exact profile identities and exactly 200 complete matched U2 draws (no duplicate or missing cells, bounded finite perturbations, correct digest). Smoke preflight uses a separate purpose so it does not circularly require its own success receipt or any participant data.

## E1 versus E6
Read-only evidence: E1 protocol.json and exp1_tool_harness.py. E1 uses Qwen2.5-3B-Instruct revision aa8e72537993ba99e69dfaafa59ed015b17504d1, 4-bit NF4/double-quant FP16, do_sample=False, repetition_penalty=1.03, but max_new_tokens=512 and a 100% Qwen native tool-calling loop with eight tools and a five-step ceiling. E6 uses the same pinned model family/revision and historical production loader, but max_new_tokens=220, a restricted interpretation JSON schema, deterministic-first routing and a shared explicit UI acceptance bridge. Prompts and routing interfaces differ. E6 is NOT an exact E1 replication, and E1's empirical routing results cannot be transferred to E6.

## Verification and smoke disposition
A complete synthetic ProductionDriver regression runs both controlled and autonomous paths with mocked optimization and language inference, real production proposal storage/acceptance/rollback, independent oracle, scalar validation and statistics. It checks all 136 turns and 28 outcome records, verifies nonzero primary scores and zero escaped violations for a deliberately feasible fixture, and checks reference/evaluated budgets. This is plumbing verification, not measured router quality.

The latest user selected option 2: GPU smoke remains paused. Nine local pinned model/tokenizer/index files, totaling 6,183,451,098 bytes, were SHA256 hashed without loading the model. E6_Local_Qwen_Snapshot_Verification.json records nonrestricted hashes and model architecture. This is not a successful inference receipt. Actual inference latency, GPU memory and raw interpretation validity are unmeasured. Exact calls in this assignment: zero Qwen, zero MILP, zero participant records. The prepared smoke now records raw output, validity, runtime model identity, wall/reported inference latency, peak allocated/reserved GPU memory and exact counters even on failure; maximum two calls, 220 generated tokens per call, four tools, zero MILP, no retries.

Pilot readiness remains blocked by the paused smoke and missing independently verified real cohort receipts. No pilot authorization is implied by these code tests.

Final verification: **48 passed, zero failed, five skipped** in 25.06 seconds. Four skips are the already completed bounded real-solver/production integration suite; the fifth is the explicitly paused GPU smoke. The successful new production-driver regression used mocked solver/router calls only. No restricted session artifacts were added to Git.
