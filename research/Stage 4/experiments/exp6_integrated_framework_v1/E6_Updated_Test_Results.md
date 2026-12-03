# E6 audit-resolution lightweight verification

Command from isolated worktree: python -B -m pytest 'research/Stage 4/experiments/exp6_integrated_framework_v1/tests' -q

Latest result: **28 passed, 3 skipped**. The three skipped cases are future nominal-production matrix capture, bounded synthetic real-HiGHS revision solving, and production plan-store parity. No real MILP, GPU inference, LASI evaluation or calibration was run. All executed cases use synthetic records, pure functions, mocked solvers or small sparse matrix construction.

Verified in executed tests: explicit acceptance and atomic proposed-restriction persistence; exact basket/ID/digest binding; no ID reuse after rollback; allergy persistence; wrong requested intent and premature commit rejection; valid/invalid/unresolved refusal separation; complete matched controlled snapshots including failed reference; U1/U2 coefficient/radius reconstruction; independent synthetic E3 coefficient parity; ingredient and meal-placement checks; malformed metadata and negative-cell rejection; U2 draw digest replay; deterministic scenario targets and wording; zero extra diagnostic calls; per-turn and global call caps; disjoint development/evaluation gate; failure-inclusive outcome semantics.

Limits: the tests do not demonstrate real revision-matrix parity, actual optimizer success, live Qwen routing, production chat-service equivalence, authorized cohort availability, clinical/allergen safety or E6 benefit. These remain explicit pre-pilot gates.
