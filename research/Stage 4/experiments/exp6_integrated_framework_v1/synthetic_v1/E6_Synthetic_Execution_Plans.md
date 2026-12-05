# Synthetic development and locked evaluation execution plans

Status: preparation only; neither phase authorized or executed. Run commands from the E6 directory research/Stage 4/experiments/exp6_integrated_framework_v1 in codex/e6-engineering.

Read-only validation:

    python -m synthetic_v1.preflight --preflight-only
    python -m pytest tests/test_e6_synthetic_profiles.py -q

The preflight returns preparation_valid independently from execution_ready. A zero process exit means preparation checks passed, not permission to run. There is deliberately no execute flag in this preparation command. Do not use run_e6_pilot.py with synthetic records: it implements the preserved LASI gate. Do not set LASI provenance booleans to true to bypass it.

## Before a future development launch

1. Review/freeze the synthetic protocol, seed, exact manifest and this commit; record the responsible investigator's decision without inventing human independent review. Resolve the institution's requirements for this wholly synthetic scope. No written LASI ethics approval or DUA is inferred.
2. Bind exact food catalog and ordering, production/backend source hashes, solver settings, historical Qwen model hashes/revision/settings and the two preserved negative-evidence receipts. Existing safe-failure evidence remains scope-limited. No prompt changes or new smoke attempts.
3. Build the development-only bundle using planning_adapter.planning_bundle(policy,manifest,'development',catalog,s2,nutrient_policy,independent_E3_verifier). Dependencies are existing verified rule/category interfaces; no cohort loader. Check all30 active rules, all catalog cells and exactly200 draws/digest. Fingerprint the resulting artifact. Bundle creation invokes no optimizer/inference. Preserve any construction failure; do not substitute profiles.
4. Complete the separate synthetic execution adapter/gate review: verify these bindings and explicit phase authorization, construct the legacy CohortManifest using only E6SYN IDs and synthetic generation/no-human-records receipt digests (those dataclass field names are legacy, not claims of LASI checks). Reuse Executor, ProductionDriver and PilotRunner without modifying them. Bind the other-phase IDs as reserved. Never use real historical identity lists in this path.
5. Use a fresh dedicated synthetic development output directory, retain full instrumented/failure-inclusive journal and results. The receipt must state synthetic validation prominently. No automatic retry/resume after interrupted attempted calls. Account for canonical references and oracle work. A/C and B/D must retain identical initial state/failure as implemented.

The future dispatch adapter and phase-specific operational receipt are execution gates, not claimed completed execution here. Synthetic_Input_Verification_Receipt.json already binds all25 dossiers, all49 catalog foods and200 complete U2 draws per profile (1470 cells/draw), without testing feasibility. It also binds all relevant source files. The later materialized phase bundle must reproduce these digests exactly. This preparation supplies generator, dossier/bundle adapter, exact manifests, configuration and read-only gate; it does not authorize the existing runtime through fabricated receipts.

## Locked evaluation

After development review, freeze scenario/prompt/input/source/model fingerprints and a separate evaluation authorization. Pilot-driven changes must be disclosed prospectively; no evaluation outcome is inspected to choose parameters or profiles. Generate the evaluation-only bundle from the exact24 rows. Do not regenerate, add/drop rows, rank by feasibility or select among multiple seeds. Reuse the existing scheduler, independent verifier and failure-inclusive statistical aggregation. Preserve all initial/routing/optimization/verification failures. Store full traces separately from published aggregate results.

Resource planning: expanded U2 arrays contain 200 * catalog_size * active_cell_count triples per profile and can consume substantial RAM for24 profiles. Materialize and hash in a controlled preparation step, measure memory without solving, and fail closed if resources are insufficient. Do not silently reduce draw counts or sample fewer foods. Draw replay/verification/serialization CPU costs and elapsed times are logged separately from MILP/model/tool caps.

## Frozen workload ceilings

| Quantity | Development | Evaluation | Combined |
|---|---:|---:|---:|
| Synthetic profiles |1|24|25|
| Controlled replays |24|576|600|
| Autonomous dialogues |4|96|100|
| Turns |136|3264|3400|
| Assigned controlled MILP calls |28|672|700|
| Assigned autonomous MILP calls |28|672|700|
| Initial optimizer solves |2|48|50|
| Reference MILP calls |6|144|150|
| Oracle MILP calls |5|120|125|
| Total maximum MILP calls |69|1656|1725|
| Qwen maximum calls |340|8160|8500|
| Combined maximum tool calls |680|16320|17000|
| Reference tool subcap (included above) |85|2040|2125|
| Maximum requested solver seconds (5/call) |345|8280|8625|
| Outcome records (controlled + autonomous) |28|672|700|

These are upper bounds, not measurements or wall-clock estimates. Infeasible/no-op/failure outcomes do not authorize extra retries. No calibration workload is added. Reference work is included, not a hidden extra budget. Qwen max_new_tokens remains220; no new pilot parameters or GPU settings are introduced.
