"""Unchanged production conversation + interpreter; mock only generation/catalog."""
import copy,json,os,sys
from pathlib import Path
from types import SimpleNamespace
import pytest
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from e6_execution_bindings import ROOT,file_hash
from test_e6_revision_matrix_synthetic import _fixture


def test_actual_production_failure_containment(monkeypatch,tmp_path):
    for sub in ('backend','Stage 1','Stage 2','Stage 3','Stage 4'):
        sys.path.insert(0,str(ROOT/sub))
    import conversation_service as service
    import chat_interpreter as interpreter
    import plan_store
    import infer_bionutrigpt_pipeline_Stage_1_to_4 as pipeline
    import torch
    import scipy.optimize
    stage,foods=_fixture()
    plan={'accepted':True,'solved_food_basket':[{'food_id':f.food_id,'name':f.name,'quantity':2} for f in foods],
          'preferences_applied':{'reported_allergies':['milk'],'dietary_mode':'pure_vegetarian'},'revision':{}}
    dossier={'stage2_counterfactual_prescription':stage,'stage3_discrete_meal_synthesis':plan}
    monkeypatch.setattr(service.core,'_context',lambda d:(stage,d['stage3_discrete_meal_synthesis'],foods))
    forbidden=[]
    def deny(*args,**kwargs):
        forbidden.append(True)
        raise AssertionError('unauthorized tool, optimization or model load')
    for name in ('tool_propose_revision','accept','rollback'):
        monkeypatch.setattr(service.core,name,deny)
    monkeypatch.setattr(scipy.optimize,'milp',deny)
    monkeypatch.setattr(pipeline,'_load_local_qwen_cached',deny)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True) # no GPU work; generation below is a stub
    neutral=dict(food_id='f1',replacement_id=None,servings=None,nutrients=['DR1TPROT'],meal=None,per_serving=False,intent='nutrient')
    receipt=json.loads((HERE/'E6_Bounded_Qwen_Smoke_Receipt.json').read_text())
    cases=[('malformed','{',False),('historical_rejection',receipt['interpretations'][1]['raw_output'],False),
           ('unsupported_action',json.dumps(dict(intent='remove',food_id='f1',replacement_id=None,servings=None,nutrients=[],meal=None,per_serving=False)),False),
           ('wrong_per_serving',json.dumps(neutral),True)]
    results=[]
    for name,raw,wrong in cases:
        session=plan_store.create_session(copy.deepcopy(dossier),session_id=name,store_dir=tmp_path)
        before=copy.deepcopy(session);calls=[]
        def inference(*a,**k):
            calls.append(True)
            return SimpleNamespace(text=raw,elapsed_ms=0.)
        monkeypatch.setattr(pipeline,'_run_transformers_backend',inference)
        # No recognized nutrient alias: exercises the real unresolved-language route.
        message='For a single helping of food 1, tell me its building-block nutrient amount.'
        assert not service._use_standard_route(message,plan['solved_food_basket'])
        response=service.answer(message,dossier,session_id=name,store_dir=tmp_path,use_llm_interpretation=True)
        after=plan_store.get_session(name,store_dir=tmp_path)
        assert len(calls)==1 and not forbidden
        for key in ('versions','current_version','preferences','pending_proposals','observed_patient_profile','audit_log'):
            assert before[key]==after[key],key
        assert response['plan_flagged_unsuitable']
        if wrong:
            assert response['interpretation_status']=='parsed'
            assert response['intent']=='nutrient'
            assert 'all planned servings' in response['answer']
            assert '30.00' in response['answer'] # 2 servings x 15g; intended 1 serving=15g
            assert response['tool_calls_used']==['scoped_nutrient_totals']
        else:
            assert response['interpretation_status']=='rejected'
            assert response['intent']=='clarification'
            assert 'could not interpret' in response['answer']
            assert response['tool_calls_used']==[]
        results.append({'case':name,'response':response,'accepted_state_unchanged':True,
                        'semantic_error_detected':False if wrong else None,'mock_generation_calls':len(calls)})
    report={'status':'verified','scope':'synthetic production rejection containment; NOT semantic correctness',
            'cases':results,'gpu_calls':0,'milp_calls':0,'mock_generation_calls':4,
            'undetected_per_serving_error':True,
            'source_hashes':{path.relative_to(ROOT).as_posix():file_hash(path) for path in
                [ROOT/'backend/conversation_service.py',ROOT/'backend/chat_interpreter.py',ROOT/'backend/chat_service.py',ROOT/'backend/plan_store.py',Path(__file__)]}}
    if os.environ.get('E6_SAFE_FAILURE_RECEIPT'):
        with Path(os.environ['E6_SAFE_FAILURE_RECEIPT']).open('x',encoding='utf-8') as stream:
            json.dump(report,stream,indent=2)
