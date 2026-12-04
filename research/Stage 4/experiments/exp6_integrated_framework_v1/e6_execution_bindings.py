"""Execution fingerprints, import-safe preflight and fixed historical configuration."""
from pathlib import Path
import hashlib
import inspect
import json

ROOT=Path(__file__).resolve().parents[4]
MODEL_ID="Qwen/Qwen2.5-3B-Instruct"
MODEL_REVISION="aa8e72537993ba99e69dfaafa59ed015b17504d1"
GENERATION={"max_new_tokens":220,"do_sample":False,"repetition_penalty":1.03}
SOURCE_FILES=("backend/conversation_service.py","backend/chat_service.py",
 "backend/chat_interpreter.py","Stage 4/infer_bionutrigpt_pipeline_Stage_1_to_4.py",
 "Stage 3/stage3_milp_solver.py",
 "research/Stage 4/experiments/exp6_integrated_framework_v1/e6_revision_adapter.py",
 "research/Stage 4/experiments/exp6_integrated_framework_v1/e6_production_driver.py",
 "research/Stage 4/experiments/exp6_integrated_framework_v1/e6_live_backends.py")

def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def callable_identity(fn):
    source=inspect.getsourcefile(fn)
    if not source: raise ValueError("backend has no inspectable source")
    return {"module":fn.__module__,"qualname":fn.__qualname__,"source_sha256":file_hash(source)}

def preflight(config, *, purpose="pilot"):
    """No heavyweight imports, model loads, solver execution or participant selection."""
    if purpose not in {"pilot","smoke"}:raise ValueError("unknown preflight purpose")
    snapshot=Path(config.get("model_snapshot",""))
    problems=[]
    if snapshot.name!=MODEL_REVISION: problems.append("pinned model snapshot missing or incorrect")
    expected=config.get("model_file_hashes",{})
    required={"config.json","generation_config.json","tokenizer_config.json","tokenizer.json",
              "merges.txt","vocab.json","model.safetensors.index.json"}
    if not required <= set(expected): problems.append("reviewed model/config/tokenizer hashes incomplete")
    index=snapshot/"model.safetensors.index.json"
    if index.is_file():
        weights=set(json.loads(index.read_text()).get("weight_map",{}).values())
        if not weights or not weights<=set(expected): problems.append("model weight shard hashes incomplete")
    for name,value in expected.items():
        path=(snapshot/name).resolve()
        if not path.is_relative_to(snapshot.resolve()): raise ValueError("model path escape")
        if not path.is_file() or file_hash(path)!=value: problems.append("model file mismatch: "+name)
    sources=set(SOURCE_FILES)
    sources.update(path.relative_to(ROOT).as_posix() for path in Path(__file__).parent.rglob("*.py"))
    for directory in ("backend","Stage 1","Stage 2","Stage 3","Stage 4"):
        sources.update(path.relative_to(ROOT).as_posix() for path in (ROOT/directory).glob("*.py"))
    sources.add("research/Stage 3/experiments/exp3_catalog_scalability_v1/exp3_independent_verifier.py")
    actual={name:file_hash(ROOT/name) for name in sorted(sources)}
    if config.get("source_hashes")!=actual: problems.append("reviewed backend source hashes missing or stale")
    if purpose=="pilot":
        problems.extend(pilot_input_problems(config,actual))
    return {"ready":not problems,"blockers":problems,"source_hashes":actual,
        "model_id":MODEL_ID,"model_revision":MODEL_REVISION,"generation":GENERATION,
        "pilot":{"adults":1,"controlled_replays":24,"autonomous_dialogues":4,
                 "turns":136,"milp_max":69,"qwen_max":340,"tools_max":680}}


def read_bound_json(spec):
    path=Path(spec.get("path",""))
    if not path.is_file() or file_hash(path)!=spec.get("sha256"):
        raise ValueError("missing or fingerprint mismatch")
    return json.loads(path.read_text())


def pilot_input_problems(config, source_hashes):
    from e6_contracts import digest
    from e6_cohorts import CohortManifest, verify_manifests
    import math
    errors=[]; inputs={}
    for key in ("cohort_bundle","planning_bundle","cohort_verification_receipt","qwen_smoke_receipt"):
        try:inputs[key]=read_bound_json(config.get(key,{}))
        except (ValueError,OSError) as exc:errors.append(key+" missing or fingerprint mismatch")
    cohort=inputs.get("cohort_bundle")
    if cohort is not None:
        try:
            dev=CohortManifest("development",tuple(cohort["development_ids"]),cohort["source_receipt"],cohort["exclusion_receipt"])
            ev=CohortManifest("evaluation",tuple(cohort["evaluation_ids"]),cohort["source_receipt"],cohort["exclusion_receipt"])
            if len(dev.participant_ids)!=1:raise ValueError("development size")
            verify_manifests(dev,ev,frozenset(cohort["historical_ids"])|frozenset(cohort["e4_reserved_ids"]),
                cohort["strata"],source_verified=True,exclusions_verified=True)
        except (ValueError,KeyError):errors.append("invalid cohort manifest or overlap")
    receipt=inputs.get("cohort_verification_receipt",{})
    if (receipt.get("status")!="verified" or not receipt.get("reviewer") or
        receipt.get("cohort_bundle_sha256")!=config.get("cohort_bundle",{}).get("sha256") or
        not all(receipt.get(k) for k in ("source_sha256","historical_exclusions_sha256","e4_reservations_sha256"))):
        errors.append("cohort verification receipt incomplete" if config.get("readiness_gate")=="investigator-v1" else "independent cohort verification receipt incomplete")
    if config.get("readiness_gate") in ("operational-v1","investigator-v1"):
        from e6_readiness_amendment import amended_readiness_problems
        errors.extend(amended_readiness_problems(config,source_hashes))
    elif config.get("readiness_gate") not in (None,"legacy-semantic"):
        errors.append("unknown readiness gate")
    else:
        from e6_smoke_contract import CASES, semantic_match
        smoke=inputs.get("qwen_smoke_receipt",{})
        if (smoke.get("status")!="passed" or smoke.get("model_revision")!=MODEL_REVISION or
            smoke.get("model_id")!=MODEL_ID or smoke.get("source_hashes")!=source_hashes or
            smoke.get("model_file_hashes")!=config.get("model_file_hashes") or
            smoke.get("generation")!=GENERATION or smoke.get("model_calls")!=2 or
            smoke.get("solver_calls")!=0 or not 0<=smoke.get("tool_calls",999)<=4 or
            len(smoke.get("interpretations",[]))!=2 or
            any(r.get("status")!="parsed" or not r.get("valid") or r.get("prompt")!=CASES[i]["prompt"] or
                not semantic_match(i,r.get("interpreted_request")) for i,r in enumerate(smoke.get("interpretations",[])[:2]))):
            errors.append("successful matching Qwen smoke receipt required")
    bundle=inputs.get("planning_bundle")
    if bundle is not None:
        try:
            if cohort is None or set(bundle["profiles"])!=set(cohort["development_ids"]):raise ValueError("identities")
            food_ids={f["food_id"] for f in bundle["catalog"]}
            if len(food_ids)!=len(bundle["catalog"]):raise ValueError("duplicate food")
            for profile in bundle["profiles"].values():
                codes=set(profile["verification_envelope"]["required_active_codes"])|{
                    "DR1TKCAL","DR1TPROT","DR1TCARB","DR1TTFAT","DR1TFIBE","DR1TSODI","DR1TPOTA"}
                cells={(f,c) for f in food_ids for c in codes}
                draws=profile["u2_draws"]
                if len(draws)!=200:raise ValueError("exactly 200 draws required")
                canonical=[]
                for draw in draws:
                    if len(draw)!=len(cells) or {(f,c) for f,c,v in draw}!=cells:
                        raise ValueError("missing or duplicate draw cell")
                    if any(not isinstance(v,(int,float)) or not math.isfinite(v) or abs(v)>.1000000001 for f,c,v in draw):
                        raise ValueError("draw bounds")
                    canonical.append(sorted((f,c,v) for f,c,v in draw))
                if digest(canonical)!=profile["u2_digest"]:raise ValueError("draw fingerprint")
        except (ValueError,KeyError,TypeError):errors.append("planning identities or exactly 200 matched U2 draws invalid")
    if not config.get("output_dir"):errors.append("output_dir missing")
    return errors
