# E6 restricted cohort preparation and unresolved prerequisites

Date: 2026-12-04. Status: BLOCKED before selection; zero real participant records read or selected. No restricted 1+24 cohort is claimed to exist.

## Evidence actually inspected
Historical extraction summary and LASI compatibility metadata both name 65dc53fced0231708938236.zip with SHA256 2cdb47d5dc6fa617c57113082f11cb1b04d54464cda155b14b6c888ba47028f3. These are historical assertions, not verification of the absent archive. The extractor expects research/Stage 3/scripts/Data/65dc53fced0231708938236.zip; this path and root Data paths are absent. Filename searches under the BioNutriGPT project, Desktop and Downloads found summary files but not that archive, a LASI-named zip, complete reservation/exclusion manifests or a matching access approval. Files may exist elsewhere; absence in these searches is not proof of global absence.

The E1 provenance record supplies manifest hashes but not independently verified complete excluded-ID lists. No outcome records were accessed to choose candidates. Existing E6 Cohort_Selection_Plan says balance four condition strata, while Cohort_Independence_Audit documents a provisional 3/7/7/7 alternative because the old clean57 frame may have only three unused diabetes-only adults. No final approved E6 seed, source frame, development allocation or exact evaluation stratum allocation is established by these documents. Do not silently use the old 100-adult sampler or invent an allocation.

## Restricted verification package to assemble once supplied
Keep outside all repositories in user-controlled restricted storage. Do not commit IDs, source microdata, access correspondence or membership extracts.
- Source archive plus expected digest, official metadata/value labels and authorized access terms/approval naming the researcher and permitted use.
- Complete historical exposure manifests (E1 and previous Stage 4 including v2 conservative tuple exclusions, v3/v4, later runs), E4 reservations, and any other study reservations applicable to the approved disjointness policy. Reviewer verifies completeness against original manifests, not success-only records.
- Independently approved sampling_policy.json specifying source frame, identity normalization, exact eligibility, condition definitions, development/evaluation allocations, dietary-mode assignment, ordering/seed, sampling algorithm, treatment of missing data and insufficient strata. Freeze it before accessing outcomes or optimization.
- source_membership_evidence.json binding every selected identity to the archive-derived row and eligibility calculation, extraction code/metadata hashes and reviewer verification. Include all exclusions and selection flow locally, never use feasibility or dialogue predictions.
- cohort_bundle.json: exactly one development adult, 24 evaluation adults, no overlap or duplicates, source/exclusion receipts, independently reconstructed strata and complete historical/reserved ID lists.
- independent_cohort_receipt.json: source, membership, access, policy and exclusion evidence hashes; independently reviewed source membership, eligibility, lawful access, complete historical exclusions, disjointness and prespecified sampling checks. No placeholder true assertions.

## Source and eligibility verification procedure
Re-extract only biomarker and individual fields from the verified archive. Join prim_key with one-to-one validation; investigate duplicates instead of dropping them arbitrarily. Confirm numeric missing-value handling and official SPSS labels. The historical extractor uses age 18-100, height 120-210 cm, weight 30-180 kg, BMI 14-55, valid sex and diabetes/heart-disease/stroke yes/no codes. Its obesity stratum uses BMI>=30; Indian BMI>=25 is an additional recorded field, not interchangeable. These historical definitions must be explicitly accepted in the prespecified policy; this task does not change them. Recompute diabetes, CVD (heart disease OR stroke), BMI and mutually exclusive strata from source values, not copied labels. Reject out-of-frame identities and missing/invalid values. Review activity mapping and dietary-mode assignment separately.

Subtract the complete historical/reservation union before deterministic sampling. Reserve development separately; sample evaluation without replacement with the approved allocations. Failure to supply enough eligible records blocks selection; do not resample for optimizer success. Verify membership, all eligibility calculations, ordering, seed, allocation and dietary-mode assignment independently. Hash and freeze the restricted manifests before any participant optimization or dialogue execution.

Existing verify_e6_cohort_provenance.py checks file identity, manifest equality, counts and disjointness only. Its receipt cannot satisfy the amended complete-cohort gate without the new independent checks and membership/access/policy evidence. It must not be represented as lawful-access or source-row eligibility verification. The gate records human audit attestations; it cannot authenticate a reviewer's independence or grant data access.

## Remaining blockers
1. Actual authorized archive location and lawful-access evidence.
2. Complete independently reconciled historical exclusions and E4 reservations.
3. Approved final sampling policy resolving the documented allocation ambiguity.
4. Independent source-row membership/eligibility review and frozen restricted 1+24 manifests.
No participant optimization is necessary to resolve any of these. Current work is provenance preparation only, not completed real-cohort verification.
