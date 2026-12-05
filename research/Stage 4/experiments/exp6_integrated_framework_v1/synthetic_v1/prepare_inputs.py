"""No-solve input receipt: explicit food catalog, rule construction, streamed U2.

Does not build matrices, load models, read participant data or test feasibility.
"""
import hashlib
import json
from pathlib import Path
import sys
from .generator import digest, verify, u2_draws
from .planning_adapter import stage2_dossier
from .preflight import HERE, sha


def draw_receipt(draws):
    h = hashlib.sha256(b'[')
    count = 0
    cells = None
    for draw in draws:
        if count:
            h.update(b',')
        h.update(json.dumps(draw, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())
        keys = [(f,n) for f,n,v in draw]
        if (len(set(keys)) != len(keys) or keys != sorted(keys) or
                any(not -.1 <= v <= .1 for f,n,v in draw)):
            raise ValueError('invalid U2 cells')
        if cells is not None and keys != cells:
            raise ValueError('unmatched U2 cells')
        cells = keys
        count += 1
    h.update(b']')
    if count != 200 or not cells:
        raise ValueError('exactly 200 complete draws required')
    return {'draw_count': count, 'cells_per_draw': len(cells), 'u2_digest': h.hexdigest()}


def prepare():
    from e6_execution_bindings import ROOT, SOURCE_FILES
    from e6_revision_adapter import _historical_modules
    from e6_math import rule_specs_from_dossier
    from e6_scenarios import choose_semantic_bindings, FAMILIES
    for sub in ('Stage 1','Stage 2'):
        sys.path.insert(0, str(ROOT / sub))
    import stage2_counterfactual_engine as s2
    import nutrient_rule_policy as nr
    s3, verifier = _historical_modules()
    policy = json.loads((HERE/'Synthetic_Protocol.json').read_text())
    manifest = json.loads((HERE/'Synthetic_Profiles.json').read_text())
    verify(policy, manifest)
    catalog_path = ROOT/'Stage 3/food_composition_cooked_sourced.json'
    # No implicit fallback or alternate dataset discovery is allowed.
    foods = s3.load_food_database(str(catalog_path))
    ids = [f.food_id for f in foods]
    profiles = {}
    for row in manifest['profiles']:
        stage = stage2_dossier(row, policy, s2, nr)
        codes = tuple(sorted(verifier.active_nutrient_specs(stage)))
        rules = rule_specs_from_dossier(stage, codes)
        bindings = {family: choose_semantic_bindings(row['profile_id'],family,
            tuple((f.food_id,f.category) for f in foods),policy['seed']) for family in FAMILIES}
        cells = sorted(set(codes) | {'DR1TKCAL','DR1TPROT','DR1TCARB','DR1TTFAT','DR1TFIBE','DR1TSODI','DR1TPOTA'})
        profiles[row['profile_id']] = dict(phase=row['phase'], active_nutrients=len(codes),
            canonical_rows=len(rules), stage2_digest=digest(stage), bindings_digest=digest(bindings),
            **draw_receipt(u2_draws(policy,row['profile_id'],ids,cells)))
    sources = set(SOURCE_FILES)
    for directory in ('backend','Stage 1','Stage 2','Stage 3','Stage 4'):
        sources.update(f.relative_to(ROOT).as_posix() for f in (ROOT/directory).glob('*.py'))
    sources.update(f.relative_to(ROOT).as_posix() for f in HERE.parent.rglob('*.py'))
    sources.add('research/Stage 3/experiments/exp3_catalog_scalability_v1/exp3_independent_verifier.py')
    receipt = dict(status='input_construction_verified_NOT_feasibility', protocol_digest=digest(policy),
        manifest_digest=digest(manifest), catalog_path=catalog_path.relative_to(ROOT).as_posix(),
        catalog_sha256=sha(catalog_path), catalog_size=len(foods), food_order_digest=digest(ids),
        source_hashes={name:sha(ROOT/name) for name in sorted(sources)}, profiles=profiles,
        solver_calls=0, model_calls=0, participant_records_read=0,
        clinical_validation=False, execution_authorized=False)
    (HERE/'Synthetic_Input_Verification_Receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({'profiles_checked':len(profiles),'catalog_foods':len(foods),
          'draws_per_profile':200,'solver_calls':0,'model_calls':0}))


if __name__ == '__main__':
    prepare()
