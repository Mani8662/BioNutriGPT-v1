"""Pure synthetic design: stdlib only, no participant inputs, no filesystem IO."""
import hashlib
import json


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def _permutation(values, seed, domain):
    return sorted(values, key=lambda v: digest([seed, domain, v]))


def _finish(row):
    row = dict(row)
    category = row['stratum']
    row.update(has_diabetes=category in ('diabetes_only', 'multimorbid'),
               has_obesity_who30=category in ('obesity_only', 'multimorbid'),
               has_cvd=category in ('cvd_only', 'multimorbid'))
    row['weight_kg'] = round(row['bmi'] * (row['height_cm'] / 100.) ** 2, 6)
    row['provenance'] = 'wholly_synthetic_prespecified_grid'
    return row


def generate(policy):
    if (policy['generation'] != 'balanced-grid-hash-permutations-v1' or
        policy['profile_count'] != {'development': 1, 'evaluation': 24} or
        policy['categories'] != ['diabetes_only', 'obesity_only', 'cvd_only', 'multimorbid'] or
        policy['modes'] != ['pure_vegetarian', 'veg_nonveg_combo', 'pure_non_vegetarian'] or
        policy['profile_namespace'] != 'E6SYN' or policy['real_participant_input_allowed'] is not False):
        raise ValueError('not the synthetic E6 design')
    for key in ('ages', 'heights_cm', 'nonobese_bmi', 'obese_bmi'):
        if len(policy[key]) != 6 or len(set(policy[key])) != 6:
            raise ValueError('six distinct design points required')
    seed = policy['seed']
    result = [_finish(dict(policy['development'], profile_id='E6SYN-DEV-001', phase='development'))]
    for c, category in enumerate(policy['categories']):
        ages = _permutation(policy['ages'], seed, category + '/age')
        heights = _permutation(policy['heights_cm'], seed, category + '/height')
        bmi = _permutation(policy['obese_bmi'] if category in ('obesity_only', 'multimorbid')
                           else policy['nonobese_bmi'], seed, category + '/bmi')
        activities = _permutation(policy['activities'], seed, category + '/activity')
        for j in range(6):
            result.append(_finish(dict(profile_id=f'E6SYN-EVAL-{c * 6 + j + 1:03}',
                phase='evaluation', stratum=category, dietary_mode=policy['modes'][j // 2],
                age_years=ages[j], height_cm=heights[j], bmi=bmi[j], is_female=bool(j % 2),
                activity_level=activities[(j // 2 + j % 2) % 3])))
    for row in result:
        if (row['has_obesity_who30'] != (row['bmi'] >= 30) or
                not 18 <= row['age_years'] <= 85 or not 140 <= row['height_cm'] <= 200):
            raise ValueError('invalid synthetic category or adult design range')
    return {'protocol_digest': digest(policy), 'profiles': result}


def verify(policy, manifest):
    # Exact regeneration also rejects additional identifiers or provenance fields.
    if manifest != generate(policy):
        raise ValueError('synthetic manifest is not exact deterministic regeneration')
    ids = [r['profile_id'] for r in manifest['profiles']]
    if len(set(ids)) != 25:
        raise ValueError('duplicate identity')
    return {'development': 1, 'evaluation': 24, 'real_records_used': 0}


def u2_draws(policy, profile_id, food_ids, nutrient_codes):
    if policy['u2'] != {'draws': 200, 'relative_interval': [-0.1, 0.1],
                       'algorithm': 'sha256-cell-uniform-v1',
                       'matching_unit': 'profile; shared across arms, families and tracks'}:
        raise ValueError('frozen U2 definition changed')
    if profile_id not in {r['profile_id'] for r in generate(policy)['profiles']}:
        raise ValueError('foreign identity')
    if (not food_ids or not nutrient_codes or len(set(food_ids)) != len(food_ids) or
            len(set(nutrient_codes)) != len(nutrient_codes)):
        raise ValueError('empty or duplicate perturbation cells')
    cells = sorted((f, n) for f in food_ids for n in nutrient_codes)
    for i in range(200):
        # Domain separation prevents accidental dependence on arm or outcome.
        yield [[f, n, .2 * ((int(digest(['E6SYN-U2-v1', policy['seed'], profile_id,
                 i, f, n])[:13], 16) + .5) / 2**52) - .1] for f, n in cells]
