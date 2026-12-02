# E4 implementation report — 2026-12-01

Implemented only inside this E4 directory: `e4_solvers.py` (isolated E2-derived solver with Arms A–H), `e4_independent.py` (separate arithmetic/box/basket oracle), `e4_cohort.py` (read-only historical overlap union), `run_dev_smoke.py`, `check_legacy_fairness.py`, and synthetic/adversarial pytest tests. Production, manuscript, model weights and frozen E1–E3 results were not changed.

A–D retain the E2 matrices and objectives; Arm C rejects any weights other than the frozen `(100,.25)`. E adds one U2 soft tier and bottleneck plus sum penalty. F adds hard U2 rows matching D's 4.5% energy/5% other severities. G adds a normalized single-tier U2 shortfall objective and nominal-objective cap. G's nominal reference is a separately counted A solve unless an input-fingerprint-matched verified A result is supplied. H retains the C tier shortfalls and sum penalty, removing the bottleneck variables and penalty. All new branches keep zero active nutrient slack and E2's nominal food/plate constraints.

The local one-case development smoke used an existing E2 calibration case at 0.5 seconds per call. A/B/C/E/H yielded independently checked nominally valid plans; D/F/G had no accepted plan at that short limit. G made two calls and reported ~1.03 seconds total. These outcomes only confirm code paths and must never be described as an E4 result.

Important unresolved issue: G is provisional. The author-hosted full technical-report PDF was located, but repeated network retrieval timed out. The university record and author slides establish the quality-cap/slack concept, but the original chapter has not been reviewed in full. G must not enter calibration or evaluation until that review is completed and its adaptation frozen.
