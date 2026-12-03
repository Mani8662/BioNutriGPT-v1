Current integration status: see E6_Actual_Integration_Verification.md. The earlier skipped-test counts below describe the preceding engineering checkpoint; latest authorized full suite is 42 passed, zero skipped. Pilot remains unauthorized.

# E6 final pre-pilot engineering readiness

Engineering prepared for independent audit. Pilot and evaluation are NOT authorized.

Lightweight suite: 35 passed, 0 failed, 4 skipped. All four skips belong to the explicitly environment-gated integration module: historical nominal capture; two real HiGHS solves/objective checks; production plan store; actual chat service. They are skipped because this assignment forbids real optimization and defers production integration. No other skip is accepted.

Evaluation retained: 24 adults; 576 controlled replays; 96 autonomous dialogues; 3264 turns; 672+672 assigned MILP attempts, 48 initial, 144 reference, 120 reserved oracle = 1656 maximum, 8280 nominal solver seconds. Ordinary unresolved requests cause no extra oracle solves. Structural zero-dish cases need no solve; reserved oracle calls are not automatically spent or reallocated.

Separate prospective development pilot: one disjoint adult, all four arms, six controlled families and four autonomous dialogues: 24 replays, four dialogues, 136 turns; 28+28 assigned attempts, two initial, six reference, five reserved oracle = 69 maximum, 345 nominal solver seconds. Qwen 340 and tool 680 maximum. No adult selected. Combined pilot plus evaluation ceilings: 1725 MILP calls and 8625 nominal solver seconds. These are budget sums, not measured wall time. Development and evaluation use separate phase-bound journals and gates.

Remaining gates:
1. Independent GPT-6.2 review of this commit, endpoint amendment and runner contracts.
2. Authorize and pass the four bounded integration tests; inspect real service semantics and solver objective parity.
3. Independently verify E4 reservations and historical exclusions; obtain lawful source access and freeze disjoint restricted development/evaluation manifests. No selection has occurred.
4. Bind actual adapters, expected cumulative script ledger, reference snapshots, full catalog/Stage 2 envelopes, matched U2 draws, router/optimizer identities and versions; audit that all nested work uses accounting and journal dispatch. Resolve missing food references as unavailable, never replace them using solver outcomes.
5. Explicit development phase authorization, then separately review development traces and freeze prompts/scenarios before evaluation authorization.

No clinical/allergen safety, computational speedup or empirical performance is claimed. No real solver/inference, calibration, evaluation, dependency or production changes occurred during this engineering assignment.
