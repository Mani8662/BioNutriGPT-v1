# E5 audit-resolution lightweight test results

Date: 2026-12-02. Command: `python -B -m pytest 'research/Stage 3/experiments/exp5_scalability_mitigation_v1/tests' -q` from the isolated E5 worktree. Latest result: **26 passed**. Tests used pure functions, mocked solvers, simulated monotonic clocks, synthetic catalog/Stage 2 records and short spawned-process fixtures. They did **not** call `scipy.optimize.milp`, run calibration/evaluation, load private participant records or use a GPU.

| Area | Evidence |
| --- | --- |
| Deterministic selection | Input-order invariance, rare nutrient, complementary foods, category prefix/nested expansion, dietary eligibility, lock and soft-preference behavior, nutritional secondary tie-break |
| Complete verification | Independent E5 canonical rows equal E3 U2 extractor on a synthetic six-food catalog; missing/changed row rejected; candidate outside attempted pool rejected; exact zero lock, category, energy, AMDR, Na:K, fiber and vegetarian checks reject injected faults |
| Matrix interface | E3-compatible full A and reduced C matrices constructed without solving; canonical coefficient restriction and base global-row/objective zero extension checked on a synthetic basket |
| Objective handling | Frozen C decomposition, historical A score, above-minimum auxiliary report accepted with warning, below-minimum/corrupted report rejected, worse incumbent not retained |
| Deadline and failure accounting | Expired-before-launch, quick and slow worker fixtures; second/third solve overruns preserve earlier parent incumbent; late final verification fails; structural skips do not count as solver invocations; reduced versus full infeasibility distinguished |
| Fairness/cohort | Matched four-arm signatures, ordered eligible-ID hash sensitivity, deterministic arm order and E4 reservation gate |
| Execution gate | Runner rejects a request without an explicitly supplied measured finalization reserve before any data preparation or solve |

The tests establish these properties only on synthetic/mocked cases. In particular, they do not establish production catalog feasibility, real HiGHS output parity, a five-second hard service guarantee, clinical safety or improved E5 outcomes.
