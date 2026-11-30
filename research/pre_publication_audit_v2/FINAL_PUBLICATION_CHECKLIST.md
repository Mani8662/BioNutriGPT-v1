# Final Pre-Submission Publication Checklist (IJIES)

- **Audit Version:** `pre_publication_audit_v2` (`2026-11-30`)

## Completed Audit & Verification Evidence
- [x] **Experiments 1, 2, and 3 Verified & Frozen (`6/6` scripts/tests):** `1,344` Exp 1 turns, `1,200` Exp 2 solves (`1.44M` audits), `5,860` Exp 3 solves/skips (`5.33M` audits), zero solver/backend imports in independent verifiers.
- [x] **All `12` Historical Stage 1–4 Verifiers Resolved:** `5` pass cleanly in path-reconstructed sandbox; `2` match all CSV/npz numerics with 1 protocol hash update; `5` retain valid frozen receipts with post-run CRLF/reorg drift documented.
- [x] **Mathematical & Statistical Rigor Audited:** Joint QP (`Stage 2`), scale-free multi-tier soft margin MILP + weak $U_2 \ge U_1$ dominance + Atwater `U3` (`Exp 2`), incumbent-search `5.0 s` scalability cliff (`Exp 3`), tool-matched guardrail separation (`Exp 1`).
- [x] **Online Bibliography Verified:** `18/18` existing citations verified (`[6]`, `[8]` precision fixes flagged) + `7` scholarly OR/nutrition/agent additions verified.
- [x] **Journal Standard Audited:** Confirmed IJIES Vol. 20 (2027) shift to single-column `.docx` (`IJIES_Format.docx`), `>= 8` pages, and mandatory INASS declarations.
- [x] **Zero Untoward Mutations:** Production code, checkpoints, weights, frozen Exp 1–3 outputs, and `IJIES_Final/Manuscript.md` untouched.

## Required Author Actions Prior to Portal Upload
- [ ] **Execute [`MANUSCRIPT_RESTRUCTURING_PLAN.md`](./MANUSCRIPT_RESTRUCTURING_PLAN.md):** Integrate Exp 1, Exp 2, and Exp 3 (including `C_max` `-65.25 pp` negative finding), downgrade Stage 1 claims cleanly, update Abstract & Conclusions.
- [ ] **Format in Single-Column `IJIES_Format.docx`:** Download latest IJIES 2027 template from `inass.org`, export Equations `(1)`–`(5)` and `>= 300 DPI` Figures `1–5`.
- [ ] **Add All Compulsory Declarations:** Author list/affiliations/emails, **Author Contributions**, **Funding**, **Conflicts of Interest**, **Ethics & Secondary Data Governance** (`NHANES` + `LASI DUA`), updated **Data Availability**, and INASS **AI Responsibility** statement.
- [ ] **Apply Citation Fixes:** Update `[6]`, `[8]`, access dates on `[12, 15–18]`, and add `[19]`–`[25]`.
- [ ] **Sanitize Public Release Repository (Outside Audit):** Update `.gitignore` with `*_LOCAL.*`, `*_LOCAL/`, and raw NHANES merges, and strip `5,321` tracked `*_LOCAL.*` + raw CSV files from any public release tag.
- [ ] **Run Plagiarism Check & Upload to INASS Mypage.**
