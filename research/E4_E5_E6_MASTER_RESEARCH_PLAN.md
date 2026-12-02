# E4–E6 research plan

Status: protocol design only. No benchmark has run under these protocols.

The controlling comparison in E4 is the frozen multi-tier soft-U2 formulation against an independently calibrated single-tier soft-U2 formulation. E5 tests whether candidate selection and verified incumbent retention improve five-second outcomes on the 670-record catalog. E6 tests the interaction between the meal optimizer and guarded conversation.

All runs require new immutable directories, disjoint calibration/evaluation profiles, frozen hashes, independent plan verification, and failure-inclusive outcomes. Historical E1–E3 outputs remain unchanged.

The implementation sequence is E4 mathematical unit checks, E5 budget pilot, E4 calibration and locked evaluation, E5 locked evaluation, then E6 controlled replays and autonomous dialogues. The precise calls and endpoints are specified within each experiment directory.

E4 minimum: 25 calibration and 100 evaluation NHANES adults, 2,400 evaluation arm solves, up to 1,125 calibration arm solves and up to 375 reference solves for G (3,900 worst-case calls without reuse). E5 minimum: 20 calibration and 100 separate evaluation NHANES adults, 3,600 evaluation external requests and at most 540 calibration requests. E6 minimum: 24 authorized LASI profiles, 576 controlled scenario replays plus 96 autonomous dialogues, at most 720 MILP calls. Each experiment directory contains the full workload arithmetic. E4/E5 evaluation cohorts must be mutually disjoint and checked against all historical experiment manifests.

Mathematical cautions: U2 coupled-rule sensitivity is sum_k |c_rk|F_ki; U1 is |sum_k c_rk F_ki|. Hard D/F shrink nominal feasibility; G also adds a nominal quality cap. The energy +/-5% band prevents global worst-case +/-10% certification. Simulated compliance and certification must be reported separately. G's reference nominal solve must be counted and its optimality status reported.

Fischetti and Monaci, *Light Robustness* (2009), LNCS 5868, pp. 61–84, DOI 10.1007/978-3-642-05465-5_3, is identified in the [University of Bologna record](https://cris.unibo.it/handle/11585/542485). The quality-cap/slack principle was checked against [author-hosted slides](https://www.dei.unipd.it/~fisch/papers/slides/2007%20Utrecht%20%5Blight_robustness%5D.pdf). Full chapter text was not accessible; obtain and review it before freezing G for execution.

Workload correction during implementation: the earlier 3,600-call figure omits up to 300 evaluation reference solves for G when Arm A's solve cannot be reused. The conservative E4 maximum is 3,900 calls. `Workload_Estimate.json` and the handover carry the corrected figure.

Scientific cautions: the temporal NHANES cohort has already been inspected in previous research, so new optimization participants are previously unused profiles, not an untouched external cohort. LASI planning evaluations do not validate Stage 1 predictions. U2 perturbations are engineering stress scenarios rather than measured food-composition error distributions. Five-second solver time limits must include Python construction and verification to support a true five-second end-to-end claim.
