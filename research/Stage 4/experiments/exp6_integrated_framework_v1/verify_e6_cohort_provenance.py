"""Independent file/manifest provenance check; no optimization or outcome access.
Prepared for separately supplied reviewed manifests; not run on real participants here.
"""
import json
from pathlib import Path
from e6_execution_bindings import file_hash, read_bound_json
from e6_cohorts import CohortManifest, verify_manifests


def verify_provenance(spec, reviewer):
    if not reviewer.strip():raise ValueError("independent reviewer identity required")
    source=spec["source_archive"]
    if file_hash(source["path"])!=source["sha256"]:raise ValueError("source archive hash mismatch")
    cohort=read_bound_json(spec["cohort_bundle"])
    historical=read_bound_json(spec["historical_exclusions"])
    reserved=read_bound_json(spec["e4_reservations"])
    for manifest in (historical,reserved):
        if set(manifest)!={"participant_ids","provenance"} or not manifest["provenance"]:
            raise ValueError("ID-only exclusion manifest with provenance required; do not supply outcomes")
        if len(set(manifest["participant_ids"]))!=len(manifest["participant_ids"]):
            raise ValueError("duplicate exclusion IDs")
    if set(cohort["historical_ids"])!=set(historical["participant_ids"]) or set(cohort["e4_reserved_ids"])!=set(reserved["participant_ids"]):
        raise ValueError("cohort exclusion lists differ from independently supplied manifests")
    if cohort["source_receipt"]!=source["sha256"]:raise ValueError("cohort source binding mismatch")
    from e6_contracts import digest
    exclusion_receipt=digest([spec["historical_exclusions"]["sha256"],spec["e4_reservations"]["sha256"]])
    if cohort["exclusion_receipt"]!=exclusion_receipt:raise ValueError("cohort exclusion receipt mismatch")
    dev=CohortManifest("development",tuple(cohort["development_ids"]),cohort["source_receipt"],exclusion_receipt)
    ev=CohortManifest("evaluation",tuple(cohort["evaluation_ids"]),cohort["source_receipt"],exclusion_receipt)
    if len(dev.participant_ids)!=1:raise ValueError("development cohort size")
    verify_manifests(dev,ev,frozenset(historical["participant_ids"])|frozenset(reserved["participant_ids"]),
        cohort["strata"],source_verified=True,exclusions_verified=True)
    return {"status":"verified","reviewer":reviewer,"cohort_bundle_sha256":spec["cohort_bundle"]["sha256"],
        "source_sha256":source["sha256"],"historical_exclusions_sha256":spec["historical_exclusions"]["sha256"],
        "e4_reservations_sha256":spec["e4_reservations"]["sha256"],
        "scope":"source-file identity, manifest equality, disjointness and cohort counts; no outcome or eligibility adjudication"}

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--spec",type=Path,required=True)
    parser.add_argument("--reviewer",required=True)
    parser.add_argument("--receipt",type=Path,required=True)
    args=parser.parse_args()
    receipt=verify_provenance(json.loads(args.spec.read_text()),args.reviewer)
    with args.receipt.open("x",encoding="utf-8") as stream:json.dump(receipt,stream,indent=2)
