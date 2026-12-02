# E5 adversarial test design

These cases are **required future gates**, not claimed completed results. The current pure subset in `tests/test_e5_pure.py` covers deterministic ordering, dietary/lock eligibility, nesting, late-result rejection, objective mismatch, incumbent retention, structural skips and cohort gating. Tests below requiring a real MILP, process watchdog or E4 manifests are deferred.

| Case | Injection | Expected result |
| --- | --- | --- |
| Rare nutrient | One food outside global top score supplies the only limiting micronutrient | Per-row coverage flags it; expansion reaches it; small-pool failure is not full infeasibility |
| Complement pair | Protein/iron or Na:K needs two individually unimpressive foods | Smaller pool may fail; larger pool can recover; no monotonic success claim |
| Forbidden food | Excluded/allergen/nonvegetarian ID appears in candidate or solver basket | Reject before solve or at independent verification |
| Unknown composition | Active nutrient is missing, NaN or negative | Same full eligibility filter for all arms; explicit structural telemetry |
| Locked food | Required ID filtered by policy or absent from reduced pool | Explicit policy conflict or mandatory retention; never silently drop lock |
| False feasibility | Fractional servings, 9 dishes, category violation, missing AMDR/Na:K/fiber row or modified Stage 2 target | Full independent verifier rejects |
| Incumbent corruption | Claimed objective below reconstruction or later basket worse | Reject mismatch; preserve earlier better verified basket |
| Deadline | Slow eligibility, ranking, matrix build, solver overrun, late verification/serialization | No late primary success; record overshoot; watchdog kills worker without losing parent incumbent |
| Failure class | Reduced pool status 2 versus full catalog status 2 | Only full attempt may be called mathematical infeasibility |
| Fairness | Alter food order, row hash, solver option or U2 draw ID in one arm | Abort matched block before comparison |
| Cohort | Overlap calibration, evaluation, E4 reservation or historical ID | No selection/freeze; explicit intersection report |
| Accounting | One structural skip and two solver invocations | Request count 1, solver calls 2, structural skips 1 |

For every test, save input seed, catalog/request hashes, expected status and measured status. Pure tests use mocked solver callbacks and simulated monotonic clocks; real solver/worker cases are future integration tests only. Acceptance requires all pure tests passing now, then all integration/adversarial gates passing before the locked evaluation, with no silent fallback or late plan counted.
