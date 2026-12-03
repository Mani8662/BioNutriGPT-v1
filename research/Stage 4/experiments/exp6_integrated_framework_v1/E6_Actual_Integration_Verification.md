# E6 bounded actual integration verification

Scope: synthetic nonrestricted fixtures only. User instruction to proceed without further confirmations supplied execution authorization; no Python/HiGHS process was visible in the pre-run process snapshot. This snapshot is not documentary proof of E4 completion. No E4 worktree was modified.

Results: full E6 suite with E6_ALLOW_BOUNDED_PARITY=1: **42 passed, zero failures, zero skips**, 7.20 seconds pytest wall time. No GPU/model inference, real participants, development pilot or evaluation.

Actual solve accounting across this assignment:
- First bounded run: one nominal HiGHS call, infeasible; test stopped before robust solve. Two tests passed, two failed.
- Corrected bounded run: two calls, nominal and frozen robust C; all four tests passed.
- Final complete suite: two calls through AccountedAdapter/Executor; ledger count asserted equal to actual backend invocation count (2). All 42 passed.
- Total actual HiGHS calls: **5**, each with a two-second time limit; nominal aggregate solve-budget ceiling 10 seconds. These synthetic integration calls are separate from the 69-call pilot and 1656-call evaluation ceilings. Earlier three calls preceded instrumentation; they are explicitly counted here, not retroactively represented as journaled.

Failure diagnosis: fixture locked the sole cereal to two servings but unchanged historical rules require at least three. Actual chat acceptance independently rejected the same invalid basket. Corrected synthetic cereal lock to three and basket to [3,2,1,1,1,0], maintaining eight total servings/2000 kcal. No frozen parameter or production change. Exact nominal matrix parity, solver auxiliary bounds and all matrix rows, c*x versus fun, full scalar reconstruction of nominal/robust objective (including excluded-food constant), and independent nutrient verification now pass. Real service acceptance, stale rejection, rollback and patient allergy persistence pass using synthetic catalog injection and temporary session storage.

Additional corrections:
- Executor requires exact CohortManifest, phase, receipts, cohort size and participant membership; optional other-phase and reserved IDs are checked for overlap. Manifest digest binds recovery. Real reservations remain external inputs requiring independent verification; omitted exclusions cannot be inferred by software.
- final_evidence delegates primary scoring to Outcome and includes escaped violations, final acceptance, nominal validity, initial failure and prespecified recovery.
- ExpectedLedger constructs restriction state independently of router output, snapshots accepted versions and restores version restrictions on rollback while retaining patient allergies.
- AccountedAdapter dispatches registered solver/model/tool calls through the executor before backend invocation. Tests prove unregistered participants, duplicate operations and mismatched operation kinds cannot invoke that adapter's backend. This is not a security sandbox: arbitrary Python code retaining a raw callable can bypass wrappers. Actual model invocation is not tested or claimed, and every future real adapter must be registered and its nested calls audited before pilot clearance.
- Complete synthetic 17-turn trajectories in all four arms include a timeout, unavailable acceptance, allergy, compound revisions, stale acceptance, rollback and medical refusal; all tool attempts remain counted, and aggregation retains partial task failure.

Readiness: bounded synthetic solver and service integration verified. Remaining pilot gates: independently verified E4/historical reservations, exact lawful disjoint manifests, complete real-adapter registration and nested-call audit, common frozen reference contexts/draws, independent scientific review, and separate development authorization. No clinical-safety or measured efficacy claim follows.
