# E5 audit-resolution lightweight test results

Date: 2026-12-02. Command: `python -B -m pytest 'research/Stage 3/experiments/exp5_scalability_mitigation_v1/tests' -q` from the isolated E5 worktree. Latest result: **36 passed, 5 skipped**. Tests used pure functions, mocked solvers, simulated monotonic clocks, synthetic catalog/Stage 2 records and short spawned-process fixtures. They did **not** call the real `scipy.optimize.milp`, run calibration/evaluation, load private participant records or use a GPU. Four real-HiGHS cases and one process-interruption case are environment-gated and were skipped.

| Area | Evidence |
| --- | --- |
| Deterministic selection | Input-order invariance, rare nutrient, complementary foods, category prefix/nested expansion, dietary eligibility, lock and soft-preference behavior, nutritional secondary tie-break |
| Complete verification | Independent E5 canonical rows equal E3 U2 extractor on a synthetic six-food catalog; missing/changed row rejected; candidate outside attempted pool rejected; exact zero lock, category, energy, AMDR, Na:K, fiber and vegetarian checks reject injected faults |
| Matrix interface | Exact E3 full A/C matrix parity established by replacing E3's solver with a capture function and comparing objective, integrality, bounds and sparse rows; canonical coefficient restriction and base global-row/objective zero extension checked on a synthetic basket |
| Objective handling | Frozen C decomposition, historical A score, above-minimum auxiliary report accepted with warning, below-minimum/corrupted report rejected, worse incumbent not retained |
| Deadline and failure accounting | Expired-before-launch, quick and slow worker fixtures; second/third solve overruns preserve earlier parent incumbent; late final verification fails; structural skips do not count as solver invocations; reduced versus full infeasibility distinguished |
| Fairness/cohort | Matched four-arm signatures, ordered eligible-ID hash sensitivity, deterministic arm order and E4 reservation gate |
| Execution gate | Runner rejects a request without explicitly supplied measured worker-result and finalization reserves before data preparation or solve; 360/3,600 request matrices, shared draw replay and failure-inclusive aggregation have synthetic tests |

The current deadline regression tests also cover deduplicated one-pool/full-window and two-pool redistribution, preserved full variable order, worker result reserve subtraction, and success/failure response serialization.

The tests establish these properties only on synthetic/mocked cases. In particular, they do not establish production catalog feasibility, real HiGHS output parity, a five-second hard service guarantee, clinical safety or improved E5 outcomes.
