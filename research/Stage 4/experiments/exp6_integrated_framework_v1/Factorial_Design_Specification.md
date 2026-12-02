# E6 2 × 2 factorial design

| Arm | Optimizer | Router |
|---|---|---|
| A | Historical nominal MILP | Deterministic |
| B | Frozen Arm C robust MILP | Deterministic |
| C | Historical nominal MILP | Guarded local Qwen |
| D | Frozen Arm C robust MILP | Guarded local Qwen |

Both routers receive the same canonical patient state, Stage 2 dossier, catalog, tool schemas, tool-call cap and invariant acceptance verifier. The router can decide intent and tool use; it cannot change arithmetic, hard rules or commit a proposal. This contrasts routing architectures under matched guards. It **does not isolate guardrail effects**.

For each adult, freeze dietary mode, catalog version and eligible order, 30 active nutrient envelope, category/serving policy, known-allergen exclusion and unknown-metadata warning policy, prior plan, exact locks, soft preferences, solver options and U2 draw tensor. Hash each input and assert equality across A/B/C/D except optimizer/router IDs and natural state trajectory after the common start. Record all intentional differences. Use one revision solve per attempted request, same five-second MILP cap; total turn latency separately includes Qwen, tools and verification.

Controlled track: six scenario-family replays per adult-arm, each turn injected from the same independently constructed canonical reference state across arms. Do not replace a failed controlled state with another arm's state. Autonomous track: one 17-turn six-family dialogue per adult-arm, initialized from that optimizer's actual basket; routers sharing an optimizer may clone its initial plan, with clone receipt logged. Later states are never synchronized. Initial plan failure is a recorded outcome and retains the adult in analysis.

Primary estimand: adult-averaged D-C difference in unconditional accepted-final-plan 200-draw U2 ±10% compliance on **autonomous** dialogues. Secondary contrasts B-A, C-A, D-B and interaction (D-C)-(B-A) are exploratory. The controlled track is analyzed separately. Robustness, nominal availability, conversational correctness, appropriate refusal and latency have distinct denominators and labels; no composite score hides failures.

Acceptance before execution: verified disjoint cohort; 24 adults × 6 families × 4 arms = 576 controlled replays; 24 × 4 = 96 autonomous dialogues; matched input hashes and exact expected turn/action manifests; no automatic proposal acceptance; zero unlogged failures. E5 adaptive candidate selection remains a separate extension.
