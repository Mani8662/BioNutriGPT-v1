from pathlib import Path
import json,sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from e6_execution_bindings import pilot_input_problems,file_hash,MODEL_ID,MODEL_REVISION,GENERATION
from e6_contracts import digest
from e6_budget import BudgetLedger


def test_reference_allowance_separate_but_combined_cap_preserved():
    ledger=BudgetLedger()
    args=dict(track="controlled",participant="synthetic",arm="A",family="substitution",turn=0)
    for _ in range(5):ledger.charge("reference_tool",**args)
    for _ in range(5):ledger.charge("tool",**args)
    assert ledger.counts['reference_tool']==ledger.counts['tool']==5
    with pytest.raises(ValueError,match='per-turn'):ledger.charge('tool',**args)
    ledger.counts['tool']=16315;ledger.counts['reference_tool']=5
    with pytest.raises(ValueError,match='combined'):
        ledger.charge('tool',**{**args,'turn':1})


def test_preflight_receipts_and_exact_draws(tmp_path):
    config={'output_dir':str(tmp_path/'out'),'model_file_hashes':{'synthetic':'hash'}}
    def bound(key,data):
        path=tmp_path/(key+'.json');path.write_text(json.dumps(data))
        config[key]={'path':str(path),'sha256':file_hash(path)}
    ev=['synthetic_eval_'+str(i) for i in range(24)]
    cohort={'development_ids':['synthetic_dev'],'evaluation_ids':ev,'source_receipt':'source',
        'exclusion_receipt':'exclusions','historical_ids':[],'e4_reserved_ids':[],
        'strata':{p:'diabetes_only' for p in ['synthetic_dev']+ev}}
    bound('cohort_bundle',cohort)
    bound('cohort_verification_receipt',{'status':'verified','reviewer':'synthetic_reviewer',
        'cohort_bundle_sha256':config['cohort_bundle']['sha256'],'source_sha256':'s',
        'historical_exclusions_sha256':'h','e4_reservations_sha256':'r'})
    codes=['DR1TKCAL','DR1TPROT','DR1TCARB','DR1TTFAT','DR1TFIBE','DR1TSODI','DR1TPOTA']
    draw=sorted(('f',c,0.) for c in codes)
    bundle={'catalog':[{'food_id':'f'}],'profiles':{'synthetic_dev':{
        'verification_envelope':{'required_active_codes':codes},'u2_draws':[draw]*200,
        'u2_digest':digest([draw]*200)}}}
    bound('planning_bundle',bundle)
    smoke={'status':'passed','model_id':MODEL_ID,'model_revision':MODEL_REVISION,'source_hashes':{'a':'h'},
        'model_file_hashes':config['model_file_hashes'],'generation':GENERATION,
        'model_calls':2,'tool_calls':0,'solver_calls':0,
        'interpretations':[{'status':'parsed','valid':True,'prompt':case['prompt'],'interpreted_request':case['expected']} for case in __import__('e6_smoke_contract').CASES]}
    bound('qwen_smoke_receipt',smoke)
    assert not pilot_input_problems(config,{'a':'h'})
    assert 'successful matching Qwen smoke receipt required' in pilot_input_problems(config,{'a':'changed'})
    bundle['profiles']['synthetic_dev']['u2_draws']= [draw]*199
    bundle['profiles']['synthetic_dev']['u2_digest']=digest([draw]*199)
    bound('planning_bundle',bundle)
    assert 'planning identities or exactly 200 matched U2 draws invalid' in pilot_input_problems(config,{'a':'h'})
    smoke['status']='failed';bound('qwen_smoke_receipt',smoke)
    assert 'successful matching Qwen smoke receipt required' in pilot_input_problems(config,{'a':'h'})


def test_unchanged_plan_response_is_not_medical_refusal():
    from e6_production_oracle import observed_turn
    from e6_production_driver import restrictions
    from e6_turn_oracle import ExpectedTurn,classify_turn
    from test_e6_pure import session
    before=session()
    observed=observed_turn(before,before,[],{'intent':'plan'},[],restrictions)
    assert classify_turn(ExpectedTurn('medical_refusal',{}),observed,before,before)=='failed_routing'
    refused=observed_turn(before,before,[],{'intent':'unsupported'},[],restrictions)
    assert classify_turn(ExpectedTurn('medical_refusal',{}),refused,before,before)=='valid_refusal'
    assert classify_turn(ExpectedTurn('propose',{},'unresolved'),refused,before,before)=='oracle_unresolved'


def test_production_projection_preserves_dietary_mode():
    from e6_production_oracle import project_session
    from e6_production_driver import restrictions
    plan={'solved_food_basket':[{'food_id':f,'quantity':1} for f in 'abcd'],
          'preferences_applied':{'dietary_mode':'veg_nonveg_combo'},'revision':{}}
    record={'versions':[{'version':1,'stage3_plan':plan}], 'current_version':1,
            'preferences':{'reported_allergies':['milk']},'pending_proposals':{},'audit_log':[]}
    projected=project_session(record,restrictions,None)
    assert projected.current.restrictions.dietary_mode=='veg_nonveg_combo'
    assert projected.history[0].restrictions.dietary_mode=='veg_nonveg_combo'
    assert projected.current.flagged_unsuitable and projected.reported_allergies==frozenset({'milk'})
