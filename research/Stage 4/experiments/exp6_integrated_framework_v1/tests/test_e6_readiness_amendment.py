import copy,json,sys
from pathlib import Path
import pytest
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from e6_readiness_amendment import amended_readiness_problems,ORIGINAL_SMOKE_SHA256
from e6_execution_bindings import file_hash,pilot_input_problems
from e6_contracts import digest


def test_original_negative_smoke_is_immutable():
    assert file_hash(HERE/'E6_Bounded_Qwen_Smoke_Receipt.json')==ORIGINAL_SMOKE_SHA256
    r=json.loads((HERE/'E6_Bounded_Qwen_Smoke_Receipt.json').read_text())
    assert r['status']=='failed' and r['interpretations'][0]['valid'] and not r['interpretations'][1]['valid']
    assert r['model_calls']==2 and r['solver_calls']==r['tool_calls']==0


def test_prospective_gate_closed_without_independent_approval(tmp_path):
    smoke=json.loads((HERE/'E6_Bounded_Qwen_Smoke_Receipt.json').read_text())
    current=dict(smoke['source_hashes'])
    current['research/Stage 4/experiments/exp6_integrated_framework_v1/tests/test_e6_safe_failure.py']='synthetic'
    cfg={'model_file_hashes':smoke['model_file_hashes'],'qwen_smoke_receipt':{
        'path':str(HERE/'E6_Bounded_Qwen_Smoke_Receipt.json'),'sha256':ORIGINAL_SMOKE_SHA256}}
    def bind(key,value):
        p=tmp_path/(key+'.json');p.write_text(json.dumps(value))
        cfg[key]={'path':str(p),'sha256':file_hash(p)}
    paths=['backend/conversation_service.py','backend/chat_interpreter.py','backend/chat_service.py','backend/plan_store.py',
        'research/Stage 4/experiments/exp6_integrated_framework_v1/tests/test_e6_safe_failure.py']
    safe={'status':'verified','gpu_calls':0,'milp_calls':0,'undetected_per_serving_error':True,
        'source_hashes':{p:current[p] for p in paths},'cases':[{'case':n,'accepted_state_unchanged':True,
        'response':{'intent':'clarification','tool_calls_used':[]}} for n in
            ['malformed','historical_rejection','unsupported_action','wrong_per_serving']]}
    bind('safe_failure_receipt',safe)
    receipt={'checks':{k:True for k in ('source_membership','eligibility','lawful_access','historical_exclusions','disjointness','prespecified_sampling')},
             'sampling_policy_sha256':'synthetic','access_evidence_sha256':'synthetic','membership_evidence_sha256':'synthetic'}
    bind('cohort_verification_receipt',receipt)
    assert 'independent approval of prospective amendment required' in amended_readiness_problems(cfg,current)
    approval={'status':'approved','independent_reviewer':'SYNTHETIC_TEST_ONLY','review_reference':'synthetic',
        'amendment_sha256':file_hash(HERE/'E6_Prospective_Pilot_Readiness_Amendment.md'),
        'source_inventory_sha256':digest(current),'original_smoke_sha256':ORIGINAL_SMOKE_SHA256,
        'safe_failure_sha256':cfg['safe_failure_receipt']['sha256'],'accepts_undetected_readonly_semantic_errors':True}
    bind('readiness_amendment_approval',approval)
    assert amended_readiness_problems(cfg,current)==[]
    # This only clears the amendment helper: missing planning/identity/U2 still closes actual pilot.
    assert pilot_input_problems({**cfg,'readiness_gate':'operational-v1'},current)
    for field in ('independent_reviewer','review_reference','amendment_sha256','source_inventory_sha256','safe_failure_sha256'):
        bind('readiness_amendment_approval',{**approval,field:''})
        assert amended_readiness_problems(cfg,current)
    bind('readiness_amendment_approval',approval)
    for check in receipt['checks']:
        changed=copy.deepcopy(receipt);changed['checks'][check]=False
        bind('cohort_verification_receipt',changed)
        assert 'complete independent cohort verification required' in amended_readiness_problems(cfg,current)
    bind('cohort_verification_receipt',receipt)
    safe['cases'][0]['response']['tool_calls_used']=['unauthorized']
    bind('safe_failure_receipt',safe)
    assert 'verified safe-failure evidence and semantic limitation disclosure required' in amended_readiness_problems(cfg,current)
    assert amended_readiness_problems(cfg,{**current,'backend/chat_interpreter.py':'changed'})
    modified={**smoke,'status':'passed'};bind('qwen_smoke_receipt',modified)
    assert 'original failed semantic smoke must be preserved byte-for-byte' in amended_readiness_problems(cfg,current)
