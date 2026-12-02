# Implementation handover for Hydrogen

Status: design handoff only. Do not run full benchmarks yet. Read the nine files in each E4/E5/E6 experiment directory, then inspect E1–E3 implementation and reports. Do not change production, manuscript, historical outputs or frozen E2 Arm C weights.

## Source anchors

- `research/Stage 3/experiments/exp2_robust_margin_milp_v1/exp2_solvers.py`: A/B/C/D construction and tier settings.
- `research/Stage 3/experiments/exp2_robust_margin_milp_v1/exp2_independent_verifier.py`: canonical rows and exact U1/U2 sensitivities. Build an independent oracle as well.
- `research/Stage 3/experiments/exp3_catalog_scalability_v1/`: nested catalogs, negative 670-record result, historical IDs.
- `research/Stage 4/experiments/exp1_tool_matched_stage4_v1/`: local Qwen, tool parity, session state and same-state replay.

## Equations and comparator contract

Use the exact mathematical definitions in E4 `Mathematical_Specification.md`. For a canonical row a_r*q<=b_r, calculate d1_ri=abs(sum_k c_rk*F_ki) and d2_ri=sum_k abs(c_rk)*F_ki; worst-case U2 row=a_r*q+rho*d2_r*q. Keep all nominal nutrition, plate, integer and dietary rules. E is one soft-U2 tier with epigraph and sum penalties, calibrated independently; F is hard U2 matched to D severities; G adds a counted nominal-reference quality cap; H removes only C's bottleneck penalty at frozen remaining weights. G is a diet adaptation of [Fischetti–Monaci Light Robustness](https://cris.unibo.it/handle/11585/542485); obtain the full chapter before locking G. Do not call a nonoptimal reference value z*.

E5 candidate reduction fixes omitted servings to zero and is a heuristic restriction; it cannot be described as mathematically safe elimination. Include candidate selection, model build, solver calls and independent validation inside a total five-second clock. `scipy.optimize.milp` has no supported initial-solution input. If installed highspy genuinely supports a start, run a matched highspy cold-start control on the same model and deadline; otherwise omit the warm-start arm.

E6 assigns original or margin-aware MILP to both initial plan and every revision. Controlled replays restore identical canonical state. Autonomous dialogues keep divergent trajectories. Accept only a verified proposal with current version and digest; recheck all restrictions, allergy state and robustness radius after acceptance or rollback. Keep LASI data and Qwen local.

## Build and test order

1. Implement independent row/nutrient/objective verifier and tiny-box extreme-point enumeration. Inject bad Na/K and fiber rows, wrong U2 signs, fractional servings, forbidden foods and corrupted hashes; all must fail.
2. Build historical participant-ID union from actual manifests. Select disjoint calibration and evaluation profiles, freeze hashes, seeds, catalog and scenario definitions. Never condition sampling on solver success.
3. Run development-only smoke tests, record true time and storage, repair any failures in a new versioned directory. Freeze protocol before evaluation access.
4. E4: calibrate E and G on 25 adults, then evaluate all eight arms on 100 new adults ×3 modes with 200 shared U2 draws. Count up to 3,900 MILP calls without reference reuse: 1,125 calibration arms + 75 calibration references + 2,400 evaluation arms + 300 evaluation references. Reuse A only with an identical input fingerprint and report saved calls.
5. E5: calibrate candidate policy on 20 other adults, then compare four arms on 100 different adults ×3 modes ×3 catalogs. Count 3,600 evaluation requests and at most 540 calibration requests; log internal adaptive solves separately.
6. E6: use 24 locally authorized LASI profiles disjoint from E1. Run 576 controlled replays and 96 autonomous dialogues. At most 720 MILP calls; log all Qwen calls, rejected proposals and state transitions.
7. Write immutable run directories with per-case JSONL, completion manifest, input/code/catalog hashes, perturbation IDs, solver status/gap and independent verification. Reconstruct participant-level paired estimates, 10,000 cluster bootstrap CIs, paired tests and Holm secondary correction. Failed plans count zero in primary endpoints. Preserve negative findings.

Full evaluation is outside this handoff. The minimum design above resolves the stated reviewer questions; an expanded follow-up can add independent catalog replicates and more LASI dialogue profiles, clearly labeled exploratory.
