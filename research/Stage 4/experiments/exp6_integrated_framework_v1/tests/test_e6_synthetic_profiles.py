from pathlib import Path
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch
import ast
import json
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synthetic_v1 import generator
from synthetic_v1.generator import generate, verify, u2_draws, digest
from synthetic_v1.preflight import check, HERE
from synthetic_v1.planning_adapter import stage2_dossier, planning_bundle


def policy():
    return json.loads((HERE / 'Synthetic_Protocol.json').read_text())


def test_exact_regeneration_without_file_or_network_access():
    p = policy()
    with patch('builtins.open', side_effect=AssertionError('no participant inputs')):
        first, second = generate(p), generate(deepcopy(p))
    assert first == second
    assert verify(p, first) == {'development': 1, 'evaluation': 24, 'real_records_used': 0}
    assert first == json.loads((HERE / 'Synthetic_Profiles.json').read_text())


def test_balances_and_separation():
    rows = generate(policy())['profiles']
    dev, ev = rows[:1], rows[1:]
    assert len({r['profile_id'] for r in rows}) == 25
    assert {r['profile_id'] for r in dev}.isdisjoint(r['profile_id'] for r in ev)
    assert Counter(r['stratum'] for r in ev) == dict.fromkeys(policy()['categories'], 6)
    assert Counter(r['dietary_mode'] for r in ev) == dict.fromkeys(policy()['modes'], 8)
    for category in policy()['categories']:
        subset = [r for r in ev if r['stratum'] == category]
        assert Counter(r['dietary_mode'] for r in subset) == dict.fromkeys(policy()['modes'], 2)
        for mode in policy()['modes']:
            assert {r['is_female'] for r in subset if r['dietary_mode'] == mode} == {False, True}


def test_categories_and_anthropometry_are_consistent():
    for r in generate(policy())['profiles']:
        assert r['bmi'] == pytest.approx(r['weight_kg'] / (r['height_cm'] / 100)**2, abs=1e-5)
        assert r['has_obesity_who30'] == (r['bmi'] >= 30)
        assert sum(r[k] for k in ('has_diabetes', 'has_obesity_who30', 'has_cvd')) == (
            3 if r['stratum'] == 'multimorbid' else 1)
        assert 18 <= r['age_years'] <= 85


def test_seed_domain_changes_design_but_not_balances():
    p = policy(); q = deepcopy(p); q['seed'] += 1
    assert generate(p) != generate(q)
    assert len(generate(q)['profiles']) == 25


@pytest.mark.parametrize('mutation', ['id', 'value', 'extra', 'drop'])
def test_foreign_or_selected_profiles_rejected(mutation):
    p = policy(); m = generate(p)
    if mutation == 'id': m['profiles'][1]['profile_id'] = 'LASI:123'
    if mutation == 'value': m['profiles'][1]['weight_kg'] = 55
    if mutation == 'extra': m['profiles'][1]['restricted_source_id'] = '123'
    if mutation == 'drop': m['profiles'].pop()
    with pytest.raises(ValueError): verify(p, m)


def test_generator_dependency_allowlist():
    tree = ast.parse(Path(generator.__file__).read_text())
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert imported == {'hashlib', 'json'}
    assert not any(isinstance(n, ast.ImportFrom) for n in ast.walk(tree))
    assert not any(isinstance(n, ast.Name) and n.id in {'open','eval','exec','__import__'} for n in ast.walk(tree))


def test_exact_200_matched_u2_draws():
    p = policy(); pid = generate(p)['profiles'][1]['profile_id']
    draws = list(u2_draws(p, pid, ['b','a'], ['K','Na']))
    assert len(draws) == 200
    assert all(len(d) == 4 for d in draws)
    assert all(-.1 < v < .1 for d in draws for _,_,v in d)
    assert draws == list(u2_draws(p, pid, ['a','b'], ['Na','K']))
    assert draws != list(u2_draws(p, 'E6SYN-DEV-001', ['a','b'], ['Na','K']))
    assert len({digest(d) for d in draws}) == 200
    with pytest.raises(ValueError): list(u2_draws(p, 'LASI:123', ['a'], ['K']))
    with pytest.raises(ValueError): list(u2_draws(p, pid, ['a','a'], ['K']))
    p['u2']['draws'] = 199
    with pytest.raises(ValueError): list(u2_draws(p, pid, ['a'], ['K']))


def test_preflight_is_separate_and_cannot_authorize_execution():
    p = policy(); m = generate(p)
    config = json.loads((HERE / 'Synthetic_Execution_Config.json').read_text())
    report = check(p,m,config)
    assert report['preparation_valid'], report
    assert not report['execution_ready'] and report['LASI_execution_gate'] == 'closed'
    assert report['solver_calls'] == report['model_calls'] == 0
    config['gate'] = 'investigator-v1'
    assert not check(p,m,config)['preparation_valid']


def test_negative_evidence_remains_mandatory():
    config = json.loads((HERE / 'Synthetic_Execution_Config.json').read_text())
    config['preserved_evidence'] = {}
    assert 'required_negative_evidence_missing' in check(policy(),generate(policy()),config)['errors']


def test_no_model_or_optimization_in_dossier_adapter():
    p = policy(); r = generate(p)['profiles'][0]; calls=[]
    def bounds(**kwargs):
        calls.append(kwargs)
        return [1200.,500.,2600.], [2200.,2300.,4700.]
    s2 = SimpleNamespace(PAL_FACTORS={'light':1.375}, _build_nutrient_bounds=bounds,
                         DIET_RAW_COLS=['DR1TKCAL','DR1TSODI','DR1TPOTA'])
    nr = SimpleNamespace(NUMERICAL_SEARCH_CAP=1e9, RULESET_VERSION='mock',
                          reviewed_rule_metadata=lambda *args: {'planning_role':'active'})
    stage = stage2_dossier(r,p,s2,nr)
    assert len(calls) == 1 and calls[0]['artifacts'] == {}
    assert calls[0]['p_diab_0'] == calls[0]['p_obes_0'] == calls[0]['p_cvd_0'] == 1.
    assert stage['patient_metadata']['profile_id'] == 'E6SYN-DEV-001'
    assert [v['baseline'] for v in stage['nutrient_constraint_envelope']][1:] == [2800,2600]


def test_workload_is_unchanged():
    from e6_budget import CAPS
    from e6_executor import PILOT_CAPS
    from e6_scenarios import count_workload
    w = count_workload()
    assert w['controlled_replays'] == 576 and w['autonomous_dialogues'] == 96
    assert w['controlled_turns'] + w['autonomous_turns'] == 3264
    keys=('assigned_controlled','assigned_autonomous','initial','reference','oracle','diagnostic')
    assert sum(CAPS[k] for k in keys) == 1656
    assert sum(PILOT_CAPS[k] for k in keys) == 69
    assert CAPS['qwen'] == 8160 and CAPS['tool'] == 16320


def test_all_profiles_use_actual_rule_construction_without_loading_models(monkeypatch):
    from e6_execution_bindings import ROOT
    import scipy.optimize
    import torch
    def prohibited(*args, **kwargs):
        raise AssertionError('optimization or model loading prohibited')
    monkeypatch.setattr(scipy.optimize, 'milp', prohibited)
    monkeypatch.setattr(torch, 'load', prohibited)
    for directory in ('Stage 1', 'Stage 2'):
        monkeypatch.syspath_prepend(str(ROOT / directory))
    import stage2_counterfactual_engine as s2
    import nutrient_rule_policy as nr
    from e6_math import rule_specs_from_dossier
    from e6_revision_adapter import _historical_modules
    _, verifier = _historical_modules()
    for r in generate(policy())['profiles']:
        stage = stage2_dossier(r, policy(), s2, nr)
        codes = tuple(sorted(verifier.active_nutrient_specs(stage)))
        assert len(codes) == 30
        # Canonical rows include retained nutrient bounds, energy, macro
        # fractions, sodium/potassium and fiber density; not one row per code.
        assert len(rule_specs_from_dossier(stage, codes)) == 63
        assert len(stage['nutrient_constraint_envelope']) == 39
        assert stage['energy_prescription']['target_calories'] >= 1200


def test_planning_bundle_phase_identity_draws_and_bindings(monkeypatch):
    import synthetic_v1.planning_adapter as adapter
    from e6_execution_bindings import ROOT
    from e6_revision_adapter import _historical_modules
    for directory in ('Stage 1', 'Stage 2'):
        monkeypatch.syspath_prepend(str(ROOT / directory))
    import stage2_counterfactual_engine as s2
    import nutrient_rule_policy as nr
    _, verifier = _historical_modules()
    @dataclass
    class MockFood:
        food_id: str
        category: str
    foods = [MockFood('synthetic_food_' + str(i), 'cereal_grain') for i in range(3)]
    p = policy(); m = generate(p)
    bundle = planning_bundle(p, m, 'development', foods, s2, nr, verifier)
    assert set(bundle['profiles']) == {'E6SYN-DEV-001'}
    profile = bundle['profiles']['E6SYN-DEV-001']
    assert len(profile['u2_draws']) == 200
    assert all(len(d) == 90 for d in profile['u2_draws'])
    assert digest(profile['u2_draws']) == profile['u2_digest']
    assert len(profile['bindings']) == 6
    assert profile['verification_envelope']['dietary_mode'] == 'veg_nonveg_combo'
    # Every evaluation identity reaches the adapter even when construction fails.
    visited=[]
    original = adapter.stage2_dossier
    def fail_at_last(r,*args):
        visited.append(r['profile_id'])
        if len(visited) == 24: raise ValueError('deliberate preparation failure')
        return original(r,*args)
    monkeypatch.setattr(adapter, 'stage2_dossier', fail_at_last)
    # Keep this a cheap phase-accounting test; 200-draw content is tested above.
    monkeypatch.setattr(adapter, 'u2_draws', lambda *a: iter([[]]*200))
    with pytest.raises(ValueError, match='deliberate preparation failure'):
        planning_bundle(p, m, 'evaluation', foods, s2, nr, verifier)
    assert visited == [r['profile_id'] for r in m['profiles'][1:]]


def test_streamed_draw_receipt_matches_materialized_digest():
    from synthetic_v1.prepare_inputs import draw_receipt
    draws = list(u2_draws(policy(),'E6SYN-DEV-001',['f0'],['K','Na']))
    receipt = draw_receipt(iter(draws))
    assert receipt == {'draw_count':200,'cells_per_draw':2,'u2_digest':digest(draws)}
    with pytest.raises(ValueError): draw_receipt(iter(draws[:199]))
    bad=deepcopy(draws);bad[-1][0][2]=.2
    with pytest.raises(ValueError): draw_receipt(iter(bad))
