# E6 final scientific corrections

Base: 499560e1411086234a5c976a08375346c1a269d3; all changes confined to this E6 directory.

| Problem | Correction and justification | Files | Verification / limitation |
|---|---|---|---|
| Warning made primary degenerate | Separate numerical, restriction-verified and safety-gated endpoints; preserve warning | e6_statistics.py, e6_executor.py | Synthetic factorial and omitted-allergy tests; no clinical validation |
| Two old tests encoded obsolete scoring | Replace mandatory warned-zero assertion with positive primary and zero safety-gated assertion; explicitly mark synthetic ledgers verified in factorial fixture | tests/test_e6_audit_adversarial.py, tests/test_e6_pure.py | Failed initial-plan assertion retained |
| Ordinary revision presumed feasible | Default unresolved; independent witness/certificate classification; structural zero-dish proof distinct | e6_scenarios.py, e6_turn_oracle.py | Evidence-classification tests; certificate provenance must be audited before use |
| Substitution quantity omitted; compound overlap | Explicit quantity in both wordings; distinct excluded and locked foods | e6_scenarios.py | Forty deterministic seeds; no outcome-based resampling |
| Extra arguments/restrictions could pass subset checks | Exact tool arguments and cumulative expected restriction comparison | e6_turn_oracle.py | Existing state tests plus full suite; production parity deferred |
| Missing durable execution accounting | Phase gate, quota checks before callbacks, fsynced hash-chain attempt/results journal, identity binding and independent transition verifier | e6_executor.py | Success, timeout, identity mismatch, recovery, corruption, caps tested |
| Revision verifier ignored dish/diet override | Apply expected restriction cap and mode to envelope | e6_math.py | Full lightweight suite |
| Real integration only checked production validator | Add scalar full-catalog checks, objective reconstruction, auxiliary feasibility and actual service acceptance/stale/rollback test | tests/test_e6_deferred_parity.py | Prepared, deliberately not executed |

Frozen Arm C unchanged: lambda 100, eta .25, weights (.50,.35,.15), energy (.025,.045), other (.025,.05,.08), revision L1 .35.

Executor limitations: single writer only; after an OS kill a stale lock requires independent process-liveness confirmation before manual removal. A torn journal fails closed and requires preservation and audited repair, not automatic truncation. Interrupted attempts retain budget charges and cannot be silently retried. Callback adapters must instrument every nested solver/model/tool operation through execute; unauthorized direct calls cannot be policed inside arbitrary Python callbacks. Real adapter parity and trace review are execution gates. Local journals may contain restricted data and are gitignored. No participant IDs selected.
