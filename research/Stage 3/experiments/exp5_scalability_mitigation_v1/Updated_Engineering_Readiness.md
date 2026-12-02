# E5 engineering readiness after independent audit resolution

Date: 2026-12-02. Isolated branch: `codex/e5-engineering`. The E5-only adapter, verifier and process watchdog are implemented as experimental modules. The frozen Arm C constants, 360 calibration requests, 3,600 evaluation requests and 6,000 maximum combined solver calls are unchanged. No participant selection, calibration, benchmark or manuscript change occurred.

## Verified for independent review

- Historical E3 Arm A and Arm B were identified correctly; Arm A receives its own objective, while C/R/D share frozen Arm C.
- Synthetic canonical U2 row reconstruction matches read-only E3 coefficients/scales; synthetic base matrix zero-extension and pool restriction checks pass.
- Full-catalog scalar verification covers pool membership, exact locks, eligibility, active nutrient bounds, category variety/servings, energy, AMDR, Na:K, fiber and U2 radius.
- Parent-held incumbent survives late second/third solve; the common experimental process wrapper rejects expired/late worker output.
- The lightweight suite reports **36 passing tests and 5 skipped future integration cases**. No real MILP solve was invoked. The runner fails closed without explicitly supplied measured worker-result and finalization reserves. Exact E3 A/C full matrix capture parity, identity-pool timing, success/failure serialization and pure orchestration checks were added.

For the current execution gates and remaining integration work, see Final_Integration_Review.md and Precalibration_Readiness_Checklist.md. The bounded real-solve suite is prepared but has not been executed.

## Remaining blockers before any development calibration

1. Verify exact full E3 A/C matrix and solved-output parity with tightly bounded tiny real-solve integration cases, including status/auxiliary objective handling. This task explicitly prohibited those solves.
2. Measure the common watchdog's spawn, termination, IPC, independent verification and serialization tails on matched hardware; freeze a defensible finalization reserve and decide strict versus best-effort endpoint before evaluation. Python process control alone is not a hard real-time guarantee.
3. Review unknown-allergen policy semantics and ensure the actual catalog's full eligibility, stage2 dossier, food hashes and soft preference handling match the frozen comparison contract.
4. Obtain and verify E4 reservation manifests plus historical exclusions. Only then deterministically select disjoint 20-adult calibration and 100-adult evaluation cohorts; no IDs are finalized now.
5. Freeze comparator hashes, arm order, shared perturbation tensor, calibration tie-breaks, solver version/options and all acceptance/failure telemetry before development calibration. Evaluation outcomes must not influence these choices.

**Assessment:** ready for an independent scientific and code audit of the corrected engineering implementation; **not ready** for calibration, full evaluation, a strict five-second claim or publication outcome claims. The statistical estimand and workload remain prospective.
