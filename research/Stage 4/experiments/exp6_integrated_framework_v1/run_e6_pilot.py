"""Default is read-only preflight. Never selects participants or executes on import."""
from pathlib import Path
import argparse
import json
from e6_execution_bindings import preflight

def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path)
    parser.add_argument("--preflight-only",action="store_true")
    parser.add_argument("--authorize-development-pilot",action="store_true")
    args=parser.parse_args(argv)
    config={} if args.config is None else json.loads(args.config.read_text())
    report=preflight(config)
    print(json.dumps(report,indent=2))
    if args.preflight_only or not args.authorize_development_pilot:
        return 0 if report["ready"] else 2
    if not report["ready"]:
        raise SystemExit("Preflight failed; execution prohibited")
    from e6_cohorts import CohortManifest, PhaseGate, verify_manifests
    from e6_executor import Executor
    from e6_production_driver import ProductionDriver
    from e6_pilot_runner import PilotRunner
    from e6_execution_bindings import file_hash
    def verified_json(name):
        spec=config[name]
        if file_hash(spec["path"]) != spec["sha256"]:
            raise ValueError("input fingerprint mismatch: "+name)
        return json.loads(Path(spec["path"]).read_text())
    manifests=verified_json("cohort_bundle")
    dev=CohortManifest("development",tuple(manifests["development_ids"]),
        manifests["source_receipt"],manifests["exclusion_receipt"])
    ev=CohortManifest("evaluation",tuple(manifests["evaluation_ids"]),
        manifests["source_receipt"],manifests["exclusion_receipt"])
    reserved=frozenset(manifests["historical_ids"]) | frozenset(manifests["e4_reserved_ids"])
    verify_manifests(dev,ev,reserved,manifests["strata"],source_verified=True,exclusions_verified=True)
    bundle=verified_json("planning_bundle")
    if set(bundle["profiles"]) != set(dev.participant_ids):
        raise ValueError("planning bundle must contain exactly the development adult")
    output=Path(config["output_dir"])
    if output.exists() and any(output.iterdir()):
        raise ValueError("fresh output directory required; audit interrupted runs before resumption")
    gate=PhaseGate(True,True,True,True,"development")
    executor=Executor(output/"checkpoint.jsonl","development",gate,dev,
        other_phase_ids=frozenset(ev.participant_ids),reserved_ids=reserved)
    try:
        driver=ProductionDriver(executor,config,bundle,output/"sessions")
        PilotRunner(executor,driver).run(dev.participant_ids)
    finally:executor.close()
    return 0

if __name__=="__main__":
    raise SystemExit(main())
