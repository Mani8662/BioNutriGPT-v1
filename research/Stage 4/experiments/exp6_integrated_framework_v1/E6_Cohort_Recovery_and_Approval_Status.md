# E6 cohort recovery and approval status

Date: 2026-12-04. Source recovered and hash verified; prospective policy prepared. Human approval and selection remain pending. This supersedes the earlier search-limited statement that the archive/manifests were unavailable; earlier reports are preserved.

## Recovered source
C:/Users/MANI KUMAR/CURRENT/BioNutriGPT_LASI_Restricted_Data/Data/65dc53fced0231708938236.zip
100,052,703 bytes; SHA256 2cdb47d5dc6fa617c57113082f11cb1b04d54464cda155b14b6c888ba47028f3. All 17 files in RESTRICTED_LASI_BACKUP_MANIFEST.json match their recorded hashes. The archive is already in restricted storage; no duplicate copy, extraction, download or permission bypass was needed. User-specific lawful-access evidence still requires human verification. Only archive inventory, hashes and historical identifier reconciliation were performed; full-source eligibility counts were not recomputed.

## Reconciliation findings
Original100: 100 distinct LASI keys, conservatively all excluded due to prior Stage 3/planning exposure. Stage4 v3/v4: 36 each, identical key sets. E1 Track B: 24, disjoint from v4; both Track A/B files match the independent historical E1 freeze hashes. All located explicit LASI IDs are within original100. V2 reports lack exact keys; 10 state/stratum tuples map conservatively to 16 original100 candidates (all already excluded). The earlier seven-person residual refers to exclusions after v3/v4 removal and is not the total tuple-match set. No tuple-based exclusion is extrapolated across the full LASI source.

E4 frozen reservations are NHANES SEQN (25 calibration, 100 evaluation; historical union 685). E5 reservations are NHANES SEQN (5 pilot, 20 calibration, 100 evaluation). Their source loaders use NHANES temporal_clean and NHANES_2017_2020_PrePandemic_Raw.csv. These reservations remain in a separate namespace and do not remove coincidentally numbered LASI adults. No E4/E5 outcomes were used. Existing source/manifests and E1-E5 files were not changed.

Located original files under restricted Saved Model:
- stage4_lasi_conversational_benchmark_report.json (v2 tuple evidence)
- stage4_lasi_v3_frozen_scenarios.json
- stage4_lasi_v4_frozen_scenarios.json (plus failed-export copy and v4 checkpoints)
- exp1_tool_matched_stage4_v1_LOCAL/exp1_track_b_frozen_scenarios.json
- exp4_mathematical_novelty_v1_LOCAL/frozen_cohort_ids_LOCAL.json
- exp5_scalability_mitigation_v1_LOCAL/e5_frozen_cohort_ids_LOCAL.json

New restricted reconciliation: E6_Human_Review_20261204/exposure_reconciliation_LOCAL.json; it contains historical exclusions only, not E6 selections. Public E6_Recovered_Source_Inventory.json contains counts and provenance hashes without identities. Completeness of all later exposures still needs human attestation; located records are not proof that no external runs exist.

## Exact missing evidence / pending decisions
No required source archive or located E1/v3/v4 manifest remains missing. The outstanding evidence should be supplied in C:/Users/MANI KUMAR/CURRENT/BioNutriGPT_LASI_Restricted_Data/E6_Human_Review_20261204/ (these are proposed receipt locations, not claims that historical filenames existed):
1. source_access_evidence.pdf or original grant/terms in its native format — authorized user, applicable terms and project use; reviewer must inspect the actual evidence. The existing DO_NOT_UPLOAD_TO_GITHUB.txt is not a substitute.
2. later_LASI_exposure_completeness_signed.pdf plus additional original LASI reservation/exposure manifests, if any — signed completeness/namespace reconciliation. Do not manufacture an empty reservation manifest.
3. sampling_policy_human_approval.pdf — independent human decision bound to the proposed JSON/prose hashes, eligibility and seed 202612040.
4. readiness_amendment_human_approval.pdf and its hash-bound machine receipt — independent human decision, not the AI technical review.
5. After approvals and authorized selection only: cohort_bundle.json, source_membership_evidence.json and independent_cohort_receipt.json. These are future products, not missing historical records.
An exact-key original v2 manifest was not located; existing conservative full100 exclusion covers all 16 ambiguous candidates. If human review cannot confirm v2 came from that original100 frame, STOP and obtain the original participant mapping rather than assume coverage.

## Readiness and checks
Full-source draft policy uses 6 per clinical stratum, 2 per existing mode, one separate development adult and seed 202612040. It is frozen for review, not approved for sampling. Eight targeted pure tests passed (identity namespace preservation, malformed IDs, restricted output safety, original failed receipt preservation and readiness gates). Zero selected participants, GPU calls, MILP calls or participant experiments. No change to frozen model/mathematical parameters, production, dependencies or manuscript. Formal approval receipts were not created. Stop at cohort and approval preparation.
