# E4 test results — 2026-12-01

`python -m pytest research/Stage\ 3/experiments/exp4_mathematical_novelty_v1/tests/test_e4_math.py -q`: **13 passed**. Coverage includes U2 extreme-point equality for coupled and single-nutrient rows, U1/U2 inequality, corrupted U2 detection, objective-ablation ordering, hash corruption, duplicate/overlapping cohort rejection, invalid servings, forbidden food, frozen Arm C constants, and missing/mismatched G reference rejection.

`check_legacy_fairness.py`: **passed** A–D variable/constraint dimension parity against frozen E2 on one historical calibration case. `run_dev_smoke.py`: all eight arms executed on one historical calibration case without exception; accepted plans were independently checked. At 0.5 s/call: A/B/C/E/H accepted, D/F/G no accepted plan. These outcomes are a development smoke only and cannot estimate comparative performance.

The first smoke attempt failed on an isolated import path before solving. The E2 verifier path was added to E4's local imports, and the rerun passed. The failed attempt produced no benchmark record.

The latest smoke independently checked all 63 canonical rows per accepted plan. Reconstructed A, C, E and H objectives matched solver incumbents within numerical tolerance. The independent row builder also matched E2 canonical coefficients and U2 sensitivities on a selected food subset.


Additional adversarial check: removing the potassium source row or corrupting a selected food's fiber value causes independent row construction to fail.


A mocked G calibration-grid test confirms three delta settings incur four MILP calls: one shared reference plus three comparator calls.

