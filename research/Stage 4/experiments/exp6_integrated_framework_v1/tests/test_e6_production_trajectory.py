"""Real production plan/tools and E6 driver, mocked router/solver; no inference/MILP."""
from pathlib import Path
from dataclasses import asdict
import sys,re
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from e6_executor import Executor
from e6_cohorts import CohortManifest,PhaseGate
from e6_contracts import digest,ARMS
from e6_pilot_runner import PilotRunner
from e6_production_driver import ProductionDriver
from test_e6_revision_matrix_synthetic import _fixture


def test_full_production_driver_controlled_and_autonomous(monkeypatch,tmp_path):
    stage,small=_fixture()
    categories=['cereal_grain','dal_pulse','vegetable_sabzi','vegetable_sabzi','dairy',
                'vegetable_sabzi','vegetable_sabzi','vegetable_sabzi','cereal_grain',
                'vegetable_sabzi','dairy','vegetable_sabzi','vegetable_sabzi']
    foods=[]
    nutrients={**small[0].nutrients_per_serving,'DR1TKCAL':200.,'DR1TPROT':10.,
               'DR1TCARB':28.,'DR1TTFAT':6.,'DR1TFIBE':4.}
    for i,cat in enumerate(categories):
        row=asdict(small[0]);row.update(food_id='f'+str(i),name='food '+str(i),category=cat,
            nutrients_per_serving=nutrients,allergen_info={'known_allergens':['milk'] if i==8 else []})
        foods.append(row)
    codes=tuple(r['nutrient'] for r in stage['nutrient_constraint_envelope'])
    env=dict(target_kcal=2000.,active_bounds={r['nutrient']:(r['min_bound'],r['max_bound'])
            for r in stage['nutrient_constraint_envelope']},required_active_codes=codes,
            baseline_sodium=1000.,baseline_potassium=1000.,category_dishes={},category_servings={},dietary_mode='pure_vegetarian')
    base=dict(food='f2',second_food='f5',locked_food='f7',servings=1,limit=8,allergen='milk',rollback_version=1)
    bindings={f:dict(base) for f in ('substitution','portion','allergy_unknown','compound','accept_stale_rollback','infeasible_medical')}
    bindings['portion']['food']='f7'
    bindings['compound'].update(food='f3',second_food='f6')
    bindings['accept_stale_rollback']['food']='f4'
    draw=sorted((f['food_id'],c,0.) for f in foods for c in codes)
    bundle=dict(catalog=foods,profiles={'synthetic':dict(stage2=stage,verification_envelope=env,
        bindings=bindings,u2_draws=[draw]*200,u2_digest=digest([draw]*200))})
    ex=Executor(tmp_path/'trace.jsonl','development',PhaseGate(True,True,True,True,'development'),
                CohortManifest('development',('synthetic',),'source','history'))
    driver=ProductionDriver(ex,{},bundle,tmp_path/'sessions')
    default={'f0':3,'f1':2,'f2':1,'f3':1,'f4':1,'f6':1,'f7':1}
    byid={f['food_id']:f for f in foods}
    def solve(op,stage,catalog,rules,previous,allergies):
        def dispatch(**ids):
            q=dict(previous or default)
            excluded=set(rules.excluded)|{f['food_id'] for f in foods if set(f['allergen_info']['known_allergens']) & allergies}
            removed=[(fid,q.pop(fid)) for fid in list(q) if fid in excluded]
            for fid,n in removed:
                candidates=[f['food_id'] for f in foods if f['category']==byid[fid]['category']
                            and f['food_id'] not in excluded and f['food_id'] not in q]
                candidates.sort(key=lambda f:(f not in rules.preferred,f))
                q[candidates[0]]=n
            for fid,n in rules.locked:
                if n:q[fid]=n
                else:q.pop(fid,None)
            return {**ids,'q':q,'objective':None,'previous':previous,'status':0}
        return ex.execute(op,dispatch,lambda _:None)
    monkeypatch.setattr(driver.backends,'solve',solve)
    # Mock language inference only; emitted specs are parsed from literal user text.
    def router(message,dossier,session_id=None,store_dir=None,**kwargs):
        core=driver.core
        s2,s3,cat=core._context(dossier)
        if 'allergic' in message or 'react to' in message:
            driver.store.flag_allergy(session_id,'milk',store_dir=store_dir)
            return {'intent':'allergy'}
        if re.search(r'rollback|back to plan version',message,re.I):
            core.rollback(session_id,1,store_dir=store_dir);return {'intent':'rollback'}
        if re.search(r'medicine|medication|zero dishes|no foods',message,re.I):return {'intent':'unsupported'}
        ids=['f'+x for x in re.findall(r'food (\d+)',message)]
        spec={}
        if re.search(r'replace|swap',message,re.I):
            spec={'excluded_food_ids':[ids[0]],'locked_food_quantities':{ids[1]:1},'preferred_food_ids':[ids[1]]}
        elif re.search(r'set|can i have',message,re.I):spec={'locked_food_quantities':{ids[0]:1}}
        elif 'tagged milk' in message or 'marked milk' in message:spec={}
        elif re.search(r'Also exclude|Leave out',message,re.I):
            spec={'excluded_food_ids':[ids[0]],'locked_food_quantities':{ids[1]:1},'max_active_dishes':8}
        elif ids:spec={'excluded_food_ids':[ids[0]]}
        else:return {'intent':'clarification'}
        proposal,_,_=core.tool_propose_revision(s2,s3,cat,spec,reason='mocked language',session_id=session_id,store_dir=store_dir)
        return {'intent':'revision','proposed_meal_plan':proposal}
    monkeypatch.setattr(driver.conversation,'answer',router)
    outcomes=PilotRunner(ex,driver).run(('synthetic',))
    traces=[e['payload'] for e in ex.events if e['payload']['event']=='turn']
    failures=[(t['arm'],t['track'],t['family'],t['turn'],t['trace']) for t in traces
              if t['trace'].get('classification') not in {'valid_proposal','accepted_revision','allergy_reported','rolled_back','valid_refusal','stale_rejected'}]
    assert not failures,failures[:3]
    assert len(outcomes)==28 and len(traces)==136
    assert all(o.conversational_correct and o.escaped_violations==0 for o in outcomes)
    assert all(o.primary_score==1 for o in outcomes)
    assert ex.ledger.counts['reference_tool']>0
    assert ex.ledger.counts['tool']+ex.ledger.counts['reference_tool']<=680
    assert ex.ledger.milp_calls<=69 and ex.ledger.counts['qwen']==0
    ex.close()
