# E5 final integration review

## Scope and verified findings

This review covers the isolated `codex/e5-engineering` experimental implementation. Frozen Arm C weights and historical results were not changed. No real MILP, calibration, evaluation or GPU run was performed for this review.

- The common E5 adapter constructs exact E3 Arm A and Arm C full-catalog matrices. Pure capture tests replace `milp` with a recorder and compare objective coefficients, integrality, variable bounds, sparse constraint matrix and row bounds. These tests establish construction parity for the synthetic fixture, not solved-result parity across real cases.
- Reduced pools preserve canonical row coefficients under zero extension; full-catalog independent verification screens all returned incumbents. A parent-held verified incumbent survives a later timed-out worker.
- A worker now subtracts an explicit result-extraction/IPC reserve before giving HiGHS its time limit. The parent reserves independent verification and response serialization time. Every result, including a failure, is serialized and its elapsed time and overrun are recorded. A second serialization can itself overrun; the system then reports `deadline_exceeded`. This is a measured best-effort deadline, not a hard real-time guarantee.
- Deduplicated adaptive pools use one-stage 100%, two-stage 40%/60%, or three-stage 20%/30%/50% weights. Allocation uses remaining time and remaining weights, so an early finish returns unused time to later stages. Identity/full pools use the original full-catalog variable order.
- E5-only request matrix, gated runners, shared U2 draw replay and failure-inclusive statistics modules are present. They have pure synthetic tests. They are framework components, not proof that the future study is wired to a finalized participant/data manifest or has run.
- Default lightweight suite: **36 passed, 5 skipped**. The skipped tests include four real-HiGHS cases and one bounded process-interruption case. No publication outcome follows from these tests.

## Eligibility and comparator semantics

The common `prepare_full_context` filters the food catalog once before any arm or candidate selection. Exclusions, mode, active nutrient coverage, exact positive and zero locks, category rules and Stage 2 dossier are shared. Positive locks must be eligible; zero locks are excluded from ranking and fixed to zero in a full solve. Preferred foods are a deterministic **soft ranking preference only**, never a feasibility constraint. A requested mandatory inclusion requires an exact positive lock; a soft preference must not be reported as guaranteed. Unknown-allergen metadata cannot establish absence of an allergen; known exclusions can be honored, but clinical/allergen safety is not established from incomplete data. Before execution, the actual catalog's allergen-policy behavior and provenance must be independently checked and frozen for all four arms.

## Unresolved gates

1. After E4 computational work ends and separate authorization is given, execute the bounded real-HiGHS cases in `Tiny_Real_Solve_Test_Plan.md`, including watchdog survival. Pure matrix parity alone does not prove real solver integration.
2. Run the development-only timing pilot, freeze measured worker and finalization reserves on the target hardware, and report all overrun frequencies. No five-second hard guarantee is claimed.
3. Independently verify E4 reservations and historical exclusions, then freeze disjoint 20-adult calibration and 100-adult evaluation manifests. No real IDs are selected here.
4. Freeze catalog/dossier hashes, eligibility and allergen policy, calibration selection/tie-breaks, perturbation seed and 200-draw tensor, solver settings and software versions before calibration.
5. Wire the gated runners to actual data loading, durable checkpoint storage and four-arm matched-context assertions; review a dry-run manifest. The current injected runner interfaces alone are insufficient for full execution readiness.

The implementation is ready for an independent pre-calibration code audit, **not yet ready for calibration or evaluation**.
