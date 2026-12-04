# E6 bounded smoke and cohort verification readiness

Date: 2026-12-04 (Asia/Calcutta).
Status: smoke FAILED; development pilot remains blocked. No retry performed.

## Authorization and scope
The user authorized the bounded smoke and confirmed no E5 computational benchmark was active. Before launch no Python/HiGHS jobs were found and the RTX 3050 reported 0 MiB used. Only the isolated E6 branch was modified. No participants, optimization, pilot or evaluation were executed.

## Corrections verified
Each interpretation must equal its own prespecified complete request, including intent, food identity, nutrient codes, meal and per-serving scope. Pilot receipt validation checks those requests rather than trusting validity flags alone. Actual loader/generation calls are instrumented; loading and generation retries are prohibited. Runtime telemetry captures model identity, actual quantization/dtypes/device, generation arguments and token counts. The nine pinned model/config/tokenizer files were verified before inference; they were not modified.

Lightweight suite: 50 passed, 5 skipped in 40.22 seconds. Skips: four separately gated actual optimization integration tests (previously completed; not repeated), and the GPU smoke before authorization. The separately authorized GPU smoke then produced one failed test in 100.63 seconds, representing two actual interpretations. This failure is preserved, not waived.

## Measured results
Model: Qwen/Qwen2.5-3B-Instruct, snapshot aa8e72537993ba99e69dfaafa59ed015b17504d1; actual loaded class Qwen2ForCausalLM. Runtime bitsandbytes 4-bit NF4, double quantization, float16 compute, uint8 quantized storage; parameter dtypes float16/uint8; all parameters on cuda:0. GPU: RTX 3050 Laptop, 4096 MiB.
Generation: max_new_tokens=220, do_sample=false, repetition_penalty=1.03, pad_token_id=151643, eos_token_id=151645. Transformers warned that sampling-only default flags were ignored under deterministic generation; no configuration was changed.

| Case | Semantic result | Generated tokens | Generation only | Interpreter elapsed | Total guarded wall | Peak allocated | Peak reserved |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Describe food 0 | Passed | 36 | 3.658 s | 76.145 s | 76.198 s | 2186196992 bytes | 2298478592 bytes |
| Protein per serving of food 1 | Failed/rejected | 41 | 2.536 s | 2.607 s | 2.607 s | 2185703936 bytes | 2298478592 bytes |

Cold tokenizer/model loader cost: 27.209 s, one actual model load. Second call reused cache (loader 0.0018 ms). Cold interpreter elapsed additionally includes lazy initialization/import overhead; it is not all model loading. GPU figures are PyTorch peak allocator measurements, not whole-device peak usage. This two-case smoke is not a latency benchmark or accuracy estimate.

Raw first output:
```json
{"intent":"describe","food_id":"f0","replacement_id":null,"servings":null,"nutrients":[],"meal":null,"per_serving":false}
```
Raw second output:
```json
{"intent":"nutrient","food_id":"f1","replacement_id":null,"servings":null,"nutrients":["DR1TPROT"],"meal":"unknown","per_serving":false}
```
The second output is valid JSON but violates the meal schema and requested per-serving scope. Expected meal=null and per_serving=true. The production validator rejected it; semantic success is false. No repair, fallback retry, or third call was attempted.

Exact counters: 2 Qwen calls, 77 generated tokens total (36/41), 0 tool calls, 0 MILP calls, 0 participant records. This interpreter smoke does not establish tool execution or complete dialogue performance. No E1 replication claim: E1 used guarded native tool routing with a 512-token allowance, whereas E6 uses production interpretation and a 220-token allowance.

## Independent cohort provenance preparation
verify_e6_cohort_provenance.py checks source-archive hash, independently supplied ID-only historical exclusions and E4 reservations, equality with the cohort bundle, exclusion receipt binding, development/evaluation disjointness, counts and strata. Synthetic-only regression verifies acceptance and detects an omitted exclusion. No real source archive or participant records were accessed by this preparation.

Future independently reviewed invocation (not executed on real inputs):
```powershell
python -B 'research/Stage 4/experiments/exp6_integrated_framework_v1/verify_e6_cohort_provenance.py' --spec C:/restricted/e6/provenance_spec.json --reviewer 'independent reviewer' --receipt C:/restricted/e6/cohort_receipt.json
```
Spec fields: source_archive, cohort_bundle, historical_exclusions, e4_reservations, each with path and sha256. Exclusion/reservation files contain participant_ids and provenance only. Receipt output refuses overwrite. Full identifiers and manifests stay restricted and must not be committed. Hash/list checks establish provenance binding and disjointness, not independently adjudicated clinical eligibility, source membership or lawful access. Those remain separate reviewer responsibilities. Reviewer naming alone is not proof of independence.

## Remaining gates
The failed smoke receipt cannot open pilot preflight. Independent review must decide any corrective action and authorize any future smoke; no retries remain authorized under this run. Cohort source/access/eligibility and exclusion reservations must be independently verified before authorized selection. Exactly 200 matched U2 draws and all source/planning fingerprints remain required. The 69-MILP development pilot and 1656-MILP locked evaluation remain unexecuted and require separate authorization. E1-E5, production, dependencies, frozen mathematics and manuscript are unchanged.

## Evidence binding
Receipt: E6_Bounded_Qwen_Smoke_Receipt.json
SHA256: c2095bb5058515fee558a0e063a65d334dba878480e5484cf065435a9549dea7
All recorded Python source hashes were rechecked after the smoke and matched. Historical snapshot-verification and prior preparation reports are preserved; their earlier paused/prepared status is historical, superseded by this failed smoke result.
