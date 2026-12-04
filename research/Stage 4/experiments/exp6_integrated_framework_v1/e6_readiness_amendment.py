"""Prospective alternative gate. Closed without independent amendment approval."""
from pathlib import Path
from e6_execution_bindings import read_bound_json,file_hash,MODEL_ID,MODEL_REVISION,GENERATION
from e6_contracts import digest
ORIGINAL_SMOKE_SHA256='c2095bb5058515fee558a0e063a65d334dba878480e5484cf065435a9549dea7'
HERE=Path(__file__).resolve().parent


def amended_readiness_problems(config,current_sources):
    errors=[]; evidence={}
    investigator=config.get('readiness_gate')=='investigator-v1'
    keys=('qwen_smoke_receipt','safe_failure_receipt') if investigator else ('qwen_smoke_receipt','safe_failure_receipt','readiness_amendment_approval')
    for key in keys:
        try:evidence[key]=read_bound_json(config.get(key,{}))
        except (ValueError,OSError):errors.append(key+' missing or fingerprint mismatch')
    smoke=evidence.get('qwen_smoke_receipt',{})
    if config.get('qwen_smoke_receipt',{}).get('sha256')!=ORIGINAL_SMOKE_SHA256:
        errors.append('original failed semantic smoke must be preserved byte-for-byte')
    runtime_paths=('backend/chat_interpreter.py','Stage 4/infer_bionutrigpt_pipeline_Stage_1_to_4.py',
        'research/Stage 4/experiments/exp6_integrated_framework_v1/e6_live_backends.py')
    if (smoke.get('status')!='failed' or smoke.get('model_id')!=MODEL_ID or
        smoke.get('model_revision')!=MODEL_REVISION or smoke.get('generation')!=GENERATION or
        smoke.get('model_file_hashes')!=config.get('model_file_hashes') or
        smoke.get('model_calls')!=2 or smoke.get('solver_calls')!=0 or smoke.get('tool_calls')!=0 or
        any(not current_sources.get(p) or smoke.get('source_hashes',{}).get(p)!=current_sources[p] for p in runtime_paths)):
        errors.append('operational model evidence or unchanged inference implementation not verified')
    safe=evidence.get('safe_failure_receipt',{})
    expected={'malformed','historical_rejection','unsupported_action','wrong_per_serving'}
    cases=safe.get('cases',[])
    required_paths={'backend/conversation_service.py','backend/chat_interpreter.py','backend/chat_service.py','backend/plan_store.py',
        'research/Stage 4/experiments/exp6_integrated_framework_v1/tests/test_e6_safe_failure.py'}
    if (safe.get('status')!='verified' or safe.get('gpu_calls')!=0 or safe.get('milp_calls')!=0 or
        not safe.get('undetected_per_serving_error') or len(cases)!=4 or {c.get('case') for c in cases}!=expected or
        not all(c.get('accepted_state_unchanged') for c in cases) or
        set(safe.get('source_hashes',{}))!=required_paths or
        any(current_sources.get(p)!=h for p,h in safe.get('source_hashes',{}).items()) or
        any(c.get('response',{}).get('intent')!='clarification' or c.get('response',{}).get('tool_calls_used')!=[]
            for c in cases if c.get('case')!='wrong_per_serving')):
        errors.append('verified safe-failure evidence and semantic limitation disclosure required')
    if investigator:
        from e6_investigator_gate import investigator_problems
        errors.extend(investigator_problems(config,current_sources))
    else:
        approval=evidence.get('readiness_amendment_approval',{})
        if (approval.get('status')!='approved' or not approval.get('independent_reviewer') or
            not approval.get('review_reference') or
            approval.get('amendment_sha256')!=file_hash(HERE/'E6_Prospective_Pilot_Readiness_Amendment.md') or
            approval.get('source_inventory_sha256')!=digest(current_sources) or
            approval.get('original_smoke_sha256')!=ORIGINAL_SMOKE_SHA256 or
            approval.get('safe_failure_sha256')!=config.get('safe_failure_receipt',{}).get('sha256') or
            approval.get('accepts_undetected_readonly_semantic_errors') is not True):
            errors.append('independent approval of prospective amendment required')
    cohort=config.get('cohort_verification_receipt',{})
    try:
        verified=read_bound_json(cohort)
        required=('source_membership','eligibility','lawful_access','historical_exclusions','disjointness','prespecified_sampling')
        if any(verified.get('checks',{}).get(k) is not True for k in required):
            errors.append('complete cohort verification required' if investigator else 'complete independent cohort verification required')
        if not all(verified.get(k) for k in ('sampling_policy_sha256','access_evidence_sha256','membership_evidence_sha256')):
            errors.append('cohort membership/access/sampling evidence fingerprints required')
    except (ValueError,OSError):errors.append('complete cohort verification required' if investigator else 'complete independent cohort verification required')
    return errors
