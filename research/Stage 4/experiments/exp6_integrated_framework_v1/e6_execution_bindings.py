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

def preflight(config):
    """No heavyweight imports, model loads, solver execution or participant selection."""
    snapshot=Path(config.get("model_snapshot",""))
    problems=[]
    if snapshot.name!=MODEL_REVISION: problems.append("pinned model snapshot missing or incorrect")
    expected=config.get("model_file_hashes",{})
    required={"config.json","tokenizer_config.json","tokenizer.json","model.safetensors.index.json"}
    if not required <= set(expected): problems.append("reviewed model/config/tokenizer hashes incomplete")
    index=snapshot/"model.safetensors.index.json"
    if index.is_file():
        weights=set(json.loads(index.read_text()).get("weight_map",{}).values())
        if not weights or not weights<=set(expected): problems.append("model weight shard hashes incomplete")
    for name,value in expected.items():
        path=(snapshot/name).resolve()
        if not path.is_relative_to(snapshot.resolve()): raise ValueError("model path escape")
        if not path.is_file() or file_hash(path)!=value: problems.append("model file mismatch: "+name)
    actual={name:file_hash(ROOT/name) for name in SOURCE_FILES}
    if config.get("source_hashes")!=actual: problems.append("reviewed backend source hashes missing or stale")
    for gate in ("historical_exclusions_verified","e4_reservations_verified",
                 "cohort_manifests_verified","reference_contexts_verified"):
        if config.get(gate) is not True: problems.append(gate)
    for key in ("cohort_bundle","planning_bundle"):
        spec=config.get(key,{})
        path=Path(spec.get("path",""))
        if not path.is_file() or file_hash(path)!=spec.get("sha256"):
            problems.append(key+" missing or fingerprint mismatch")
    if not config.get("output_dir"): problems.append("output_dir missing")
    return {"ready":not problems,"blockers":problems,"source_hashes":actual,
        "model_id":MODEL_ID,"model_revision":MODEL_REVISION,"generation":GENERATION,
        "pilot":{"adults":1,"controlled_replays":24,"autonomous_dialogues":4,
                 "turns":136,"milp_max":69,"qwen_max":340,"tools_max":680}}
