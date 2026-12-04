Latest verification: 48 passed, 5 intentionally skipped; see E6_Final_Targeted_Corrections.md. Earlier counts below describe prior checkpoints.

Current targeted corrections: see E6_Final_Targeted_Corrections.md. GPU smoke is PAUSED by the latest user instruction. Pilot preflight additionally requires matching successful smoke and independent cohort-verification receipts.

# E6 development-pilot execution handover

Status: executable preparation; no participant selected, model loaded, inference, MILP, pilot or evaluation performed in this assignment. Four bounded integration tests remain deliberately skipped; their prior results are retained. Real-adapter pilot behavior is unmeasured.

## Commands
Run from the isolated codex/e6-engineering worktree:

```powershell
python -B 'research/Stage 4/experiments/exp6_integrated_framework_v1/run_e6_pilot.py' --preflight-only
python -B 'research/Stage 4/experiments/exp6_integrated_framework_v1/run_e6_pilot.py' --config C:/restricted/e6/pilot_config.json --preflight-only
```

Missing reviewed inputs produce exit code 2 and a blocker list. Default invocation is preflight only. No production imports, solver or model loading occur in preflight. Future development execution requires separate authorization and:

```powershell
python -B 'research/Stage 4/experiments/exp6_integrated_framework_v1/run_e6_pilot.py' --config C:/restricted/e6/pilot_config.json --authorize-development-pilot
```

No evaluation CLI is enabled. The runner supports 24-adult scheduling but evaluation needs a separate authorization entry point after development review.

## Frozen workloads and mathematical bindings
One disjoint development adult; 24 controlled replays, four autonomous dialogues, 136 turns; ceilings 69 MILP, 340 Qwen and 680 tool calls. Five seconds maximum per MILP. Evaluation remains 24 adults, 576 replays, 96 dialogues, 3264 turns, 1656 MILP ceiling. Reference solves are charged as reference operations, not free; diagnostic solves are disabled. Nominal/robust initial results are computed once each and deep-copied into A/C and B/D respectively, including failures.

Arm C lambda 100, eta .25, weights (.5,.35,.15), energy radii (.025,.045), other radii (.025,.05,.08), revision penalty .35 unchanged. The actual scipy.optimize.milp call receives the reserved time budget. Traces bind callable source hashes, SciPy version, matrix/objective digest, food order, input digest, raw vector/status, options and objective. Whole-vector feasibility and integrality are checked before constructing a basket.

Historical Qwen: Qwen/Qwen2.5-3B-Instruct; local cached snapshot aa8e72537993ba99e69dfaafa59ed015b17504d1 found read-only. This identifies the available snapshot, not retrospective proof that every historical run used it. Require independent approval of this pin before execution. max_new_tokens=220, do_sample=False, repetition_penalty=1.03; existing historical loader/quantization retained. Preflight requires config, tokenizer and all indexed weight-shard hashes. Runtime checks loaded model name/path and any available commit hash. No inference was run to verify these checks.

## Config and restricted artifacts
Config fields: model_snapshot; model_file_hashes (relative filename to SHA256); source_hashes (preflight prints required source-file hashes); historical_exclusions_verified, e4_reservations_verified, cohort_manifests_verified, reference_contexts_verified (all true only after independent audit); cohort_bundle and planning_bundle each containing path and sha256; output_dir (fresh empty directory).

Cohort bundle: development_ids (one), evaluation_ids (24), source_receipt, exclusion_receipt, historical_ids, e4_reserved_ids, strata. Never publish these identifiers. Planning bundle: catalog (Stage3 FoodItem constructor records), profiles keyed by the exact development identity. Each profile has stage2, verification_envelope (E6 Envelope fields with complete category/active inventories), bindings per family (catalog IDs, serving quantities, limits, allergen, rollback version), u2_draws (200 lists of [food_id,nutrient_code,delta]), u2_digest. These inputs must be independently frozen; do not choose bindings by solved outcomes. All arms use identical catalog, verification envelope and perturbations.

Artifacts: checkpoint.jsonl with durable operation attempts/results, callable identities, nested tool/model events, failures, turn traces and derived Outcome records; temporary production-compatible sessions; no raw artifacts are committed. Current entry point requires a fresh output directory. Interrupted journals remain charged and require audited recovery, not automatic retries.

## Actual backend and state handling
LiveBackends connects the frozen revision matrix to SciPy and historical conversation_service.answer to deterministic/guarded routing. NestedCallGuard intercepts tools, model generation, and plan mutations. It replaces revision solves with the assigned optimizer and blocks legacy diagnostic solves. Scoped patches are restored after each turn; only an isolated single-process runner is supported. Python wrappers are not a malicious-code sandbox.

Canonical references are built through explicit scripted tool calls, bypassing evaluated routing. ExpectedLedger tracks accepted restrictions independently and retains allergies across rollback. Production driver compares proposed baskets against this ledger, retains failed proposals and unresolved cases, and derives scoring from final_evidence and actual traces. Explicit accept/apply messages use the shared UI acceptance bridge. Clarifications do not receive automatic extra turns. No lost proposal is automatically accepted. Initial failures produce all assigned records with zero score.

## Authorized cohort preparation procedure (not executed)
Use existing LASI Wave 1 source/metadata and reviewed extraction logic, not a new survey or synthetic replacement. Historical extractor is research/Stage 3/scripts/extract_lasi_indian_cohort.py; its archive path is relative to its own directory and must be resolved against the actual archived source before reuse. Do not blindly execute its historical 100-person sampler. Verify archive SHA256 and approved access; collect E1/prior Stage4/E4 reservations; deduplicate participant keys; apply the accepted adult/biomarker/stratum rules; subtract all historical/reserved keys; deterministically reserve development separately from evaluation using a prespecified seed and accepted stratum allocation. Persist full selection/exclusion receipts locally. verify_manifests checks sizes, identities, overlap and strata but cannot prove external receipts are truthful. No actual IDs were read or selected here.

## Bounded Qwen smoke specification (prepared only)
Two synthetic ambiguous prompts, same frozen local snapshot and historical interpreter; maximum two model calls total, 220 generated tokens each, at most four tool calls total, zero solver calls. Use read-only nutrient/description prompts on synthetic foods. Any unexpected mutation/solve must fail the smoke. Record raw interpretation, loaded model identity, file hashes, elapsed time and exact counters. No retries. Independent authorization is required before running this specification; this assignment does not execute it.

## Remaining limitations and gates
Independent audit of the new complete driver is required before pilot execution. The mocked/static tests do not establish actual Qwen behavior, full production-state serialization correctness, or scientific validity of externally supplied verification envelopes and reference bindings. Review strict equality of production-added soft preferences versus scripted requirements; mismatches are failures, not silently accepted. Review reference failure handling and controlled acceptance semantics. Confirm E4 compute availability, exact source/model pins and lawful manifests, then authorize the two-call Qwen smoke before the development pilot. No clinical/allergen-safety or empirical efficacy claims follow from preparation.


Prepared smoke command (NOT run):

```powershell
$env:E6_AUTHORIZE_QWEN_SMOKE='1'
$env:E6_SMOKE_CONFIG='C:/restricted/e6/smoke_config.json'
python -B -m pytest 'research/Stage 4/experiments/exp6_integrated_framework_v1/tests/test_e6_qwen_smoke.py' -q
Remove-Item Env:E6_AUTHORIZE_QWEN_SMOKE
Remove-Item Env:E6_SMOKE_CONFIG
```

Smoke config needs reviewed source/model hashes and pinned model path only; no real cohort files. Synthetic journal stays in pytest temporary storage. Failure on the first interpretation stops without retries. The maximum remains two model calls, four tool calls and zero solves.

Final preparation verification: 43 lightweight/mocked tests passed, five tests skipped (four previously completed bounded integration cases and the newly prepared GPU smoke). Default preflight was exercised with missing inputs and correctly returned blockers without execution. No actual backend inference/optimization was executed during preparation.


New config receipt fields: qwen_smoke_receipt and cohort_verification_receipt, each {path, sha256}. Cohort verification receipt: status=verified, reviewer, cohort_bundle_sha256, source_sha256, historical_exclusions_sha256, e4_reservations_sha256. Smoke receipt must match the complete source inventory printed by current preflight; all model/tokenizer files and indexed weight shards must be fingerprinted. The exact number of U2 draws is 200 per profile.

For a later separately authorized smoke, set E6_SMOKE_RECEIPT to a nonrestricted result JSON path before the prepared command. The test emits failed/passed status and measured telemetry in finally; no failed receipt opens pilot preflight. Do not run it while the latest pause remains in force. Historical E1 used 512 tokens and native tool routing; E6 production interpretation uses 220 tokens and different prompts/interfaces.


## Current checkpoint: 2026-12-04
The separately authorized bounded smoke has now run and FAILED on interpretation 2 (invalid meal and incorrect per-serving scope). No retries. See E6_Bounded_Smoke_and_Provenance_Report.md and the fingerprint-bound E6_Bounded_Qwen_Smoke_Receipt.json. The historical preparation statements above describe earlier checkpoints. Current counts: 2 model calls, 0 tools, 0 solves, no participants. Pilot remains blocked. Independent cohort verification tooling is prepared and synthetic-tested only.


## Prospective readiness amendment (2026-12-04)
See E6_Prospective_Pilot_Readiness_Amendment.md and E6_Revised_Pilot_Readiness_Report.md. The original failed smoke is preserved. Optional operational-v1 gate is implemented but closed pending independent approval and complete cohort receipts. Schema-valid wrong per-serving scope remains an observed production limitation. Real 1+24 cohort preparation is blocked by missing source/access/exclusion evidence and unresolved sampling policy. No further GPU, optimization, pilot or evaluation was executed.
