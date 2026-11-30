# Master Research Audit — BioNutriGPT (`pre_publication_audit_v1`)

- **Audit Date:** `2026-11-30`
- **Scope:** Complete repository inventory (`62` experiment directories, `57` verifiers, `29` test suites), automated verification (`18` core runs), `EVIDENCE_REGISTRY.json`, `IJIES_Final/Manuscript.md` consistency & citation audit, reproducibility, hygiene/privacy, and ethics/governance.
- **Key Verification Outcomes:**
  - **Experiments 1, 2, and 3 (`6/6 PASS`):** `verify_exp1_results.py` (`1,344` turns), `verify_exp2_results.py` (`1,200` MILP records, `1,440,000` perturbation audits), `verify_exp3_results.py` (`5,860` logged records, `5,330,400` perturbation evaluations), plus all `3` adversarial unit test suites (`6`, `7`, and `9` tests) **PASSED** with zero solver imports in verifiers.
  - **Historical Stage 1–4 Verifiers (`0/12 PASS` from repo root):** Failed due to missing `PYTHONPATH` (`Stage 1..4/`), `cwd` assumptions, or required CLI flags (`--model`, `--verify`), documented in [`VERIFICATION_EXECUTION_LOG.txt`](./VERIFICATION_EXECUTION_LOG.txt).
- **Critical Publication Blockers:**
  1. `IJIES_Final/Manuscript.md` is `OUTDATED` with respect to Experiments 1, 2, and 3.
  2. `13/18` citations require online DOI/publisher verification.
  3. Author Contributions, Funding, Conflicts of Interest, and LASI ethics/DUA wording must be finalized.
  4. `*_LOCAL.*` files inside `Less Data/` must be verified excluded from any public release.
