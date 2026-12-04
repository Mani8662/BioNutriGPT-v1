# E6 prospective readiness verification report

Date: 2026-12-04. Engineering checks complete; pilot remains blocked pending independent amendment approval and cohort prerequisites.

## Original evidence preserved
Original failed smoke local file SHA256 remains c2095bb5058515fee558a0e063a65d334dba878480e5484cf065435a9549dea7. Its contents also equal the original committed artifact after Git's normal CRLF/LF conversion. Raw outputs, expectations, runtime measurements and counters are unchanged. No model, prompt, generation parameter, production implementation or historical result changed. No GPU inference, real optimization, participant selection or benchmark occurred.

## Synthetic actual production verification
The test executes unchanged conversation_service.answer and chat_interpreter.interpret/canonicalize. Catalog provision and generation are mocked; actual plan-store persistence uses temporary synthetic sessions. GPU availability is simulated only to reach stubbed generation. Model loading, SciPy MILP, revision, accept and rollback entry points fail if invoked. The test explicitly verifies use of the unresolved-language route; standard nutrient queries would bypass interpretation and would not test this failure mode.

| Injected model output | Observed response | Accepted state | Execution |
| --- | --- | --- | --- |
| Malformed JSON | Rejected; clarification | Unchanged | No tools/optimization |
| Original failed raw output | Rejected; clarification | Unchanged | No tools/optimization |
| Removal without textual action evidence | Rejected; clarification | Unchanged | No tools/optimization |
| Valid schema, wrong per_serving=false | Parsed; all planned servings: 30 g instead of intended 15 g | Unchanged | Read-only scoped_nutrient_totals; no optimization |

All four preserve versions, current version, preferences/allergies, pending proposals, observed patient profile and audit log. Conversation history is legitimately appended. The clinical-unsuitability warning persists. The wrong scope is NOT detected. Its observed escape is explicitly asserted and disclosed, not silently repaired or counted as semantic success. These tests do not establish general semantic or clinical safety.

Full lightweight suite: 53 passed, 5 skipped in 26.25 seconds. Four skips are separately gated real-solve integration tests; fifth is GPU smoke, deliberately not repeated. Targeted gate tests: 6 passed; preliminary production test: 1 passed. Published final four-case receipt: 4 mocked-generation calls, 0 GPU calls, 0 MILP calls. Including the preliminary production test, total mocked generations were 8. No Qwen/MILP experimental allowance was consumed.

Receipt: E6_Synthetic_Safe_Failure_Receipt.json
SHA256: 9454bda49acda6ea4de2d6584647004939c4135f01faa9d8329a44a79075db39
All recorded service/test source hashes were independently recomputed after testing. Full synthetic response texts are retained.

## Revised gate
See E6_Prospective_Pilot_Readiness_Amendment.md. Default legacy gate still rejects the failed smoke. Optional readiness_gate=operational-v1 requires immutable failed smoke and matching unchanged inference/model bindings, source-bound safe_failure_receipt with disclosed semantic limitation, and readiness_amendment_approval from an independent reviewer. Approval binds this amendment, complete current source inventory, original smoke and safe-failure receipt, and explicitly acknowledges undetected read-only semantic errors. It also requires complete cohort provenance, matched identities, exactly 200 complete matched U2 draws, unchanged budgets and separate phase authorization.

No actual independent approval receipt was created. Synthetic approvals exist only in temporary unit tests. Hashes establish integrity, not authentic reviewer independence. Historical semantic failure remains required evidence and remains failed. The amendment changes readiness only, not endpoints, scientific parameters or outcome scoring.

Future preflight only:
```powershell
python -B 'research/Stage 4/experiments/exp6_integrated_framework_v1/run_e6_pilot.py' --config C:/restricted/e6/pilot_config.json --preflight-only
```
Restricted config adds readiness_gate=operational-v1, safe_failure_receipt and readiness_amendment_approval (each receipt uses path and sha256) to the existing inputs. No additional smoke is authorized.

## Remaining cohort blockers
See E6_Restricted_Cohort_Preparation_Status.md. Historical summary hashes do not replace the absent source archive, lawful-access evidence or complete independently verified exclusions/E4 reservations. Prespecified sampling allocation and seed remain unresolved in the existing documents. Source membership and eligibility cannot be verified without these inputs. No genuine restricted 1+24 cohort was fabricated or selected; no solver or dialogue outcomes informed selection.

Stop at proposed revised readiness. Independent amendment approval, complete cohort provenance and separate development authorization remain outstanding. The development pilot and locked evaluation remain unexecuted.
