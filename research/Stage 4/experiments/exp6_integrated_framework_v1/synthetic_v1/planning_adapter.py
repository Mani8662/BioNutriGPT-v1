"""Synthetic dossier adapter; no solver/model invocation or participant-file reads.

Dependencies are explicit modules already present in the project. Importing this
file does not import production, torch, a data loader or a trained model.
"""
from dataclasses import asdict
import math
from .generator import verify, digest, u2_draws


def stage2_dossier(profile, policy, s2, nutrient_policy):
    w, h, age = (profile[k] for k in ('weight_kg', 'height_cm', 'age_years'))
    female = profile['is_female']
    bmr = 10 * w + 6.25 * h - 5 * age + (-161 if female else 5)
    tdee = bmr * s2.PAL_FACTORS[profile['activity_level']]
    deficit = 500. if profile['has_obesity_who30'] else 0.
    target = max(1200., tdee - deficit)
    # Flags select existing clinical rule branches; they are NOT risk predictions.
    lower, upper = s2._build_nutrient_bounds(artifacts={}, t_kcal=target,
        weight_kg=w, is_female=female, age_years=age,
        p_diab_0=float(profile['has_diabetes']),
        p_obes_0=float(profile['has_obesity_who30']), p_cvd_0=float(profile['has_cvd']))
    rows = []
    for code, lo, hi in zip(s2.DIET_RAW_COLS, lower, upper):
        lo, hi = float(lo), float(hi)
        if not (math.isfinite(lo) and math.isfinite(hi) and 0 <= lo <= hi):
            raise ValueError('invalid nutrient bounds; do not regenerate profile')
        value = target if code == 'DR1TKCAL' else (
            lo if hi >= nutrient_policy.NUMERICAL_SEARCH_CAP else (lo + hi) / 2)
        baseline = {'DR1TSODI': policy['synthetic_baseline_sodium_mg'],
                    'DR1TPOTA': policy['synthetic_baseline_potassium_mg']}.get(code, value)
        rows.append(dict(nutrient=code, baseline=round(baseline, 4), target=round(value, 4),
            min_bound=round(lo, 4), max_bound=round(hi, 4),
            rule_provenance=nutrient_policy.reviewed_rule_metadata(code, lo, hi)))
    return dict(patient_metadata=dict(profile),
        energy_prescription=dict(BMR=round(bmr, 2), TDEE=round(tdee, 2),
                                 target_calories=round(target, 2), deficit_kcal=deficit),
        nutrient_ruleset_version=nutrient_policy.RULESET_VERSION,
        constraint_spec_version=nutrient_policy.RULESET_VERSION,
        nutrient_constraint_envelope=rows)


def planning_bundle(policy, manifest, phase, catalog, s2, nutrient_policy, verifier):
    """Materialize a phase only; neither failure nor feasibility selects profiles.

    Caller fingerprints catalog and dependencies before dispatch. Preparation
    failure aborts the whole phase; it never drops a profile or retries generation.
    """
    from e6_scenarios import choose_semantic_bindings, FAMILIES
    from e6_math import rule_specs_from_dossier
    verify(policy, manifest)
    if phase not in ('development', 'evaluation'):
        raise ValueError('unknown phase')
    ids = [f.food_id for f in catalog]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('invalid frozen catalog')
    result = {'catalog': [asdict(f) for f in catalog], 'profiles': {}}
    for profile in manifest['profiles']:
        if profile['phase'] != phase:
            continue
        stage = stage2_dossier(profile, policy, s2, nutrient_policy)
        active = verifier.active_nutrient_specs(stage)
        codes = tuple(sorted(active))
        rule_specs_from_dossier(stage, codes)  # enforces frozen 30 active rules
        cats, servings = verifier.category_rules_for_mode(profile['dietary_mode'])
        # Infinite variety maxima are exactly redundant above the frozen 8 dishes.
        cats = {k: (lo, min(8, hi)) for k, (lo, hi) in cats.items()}
        envelope = dict(target_kcal=stage['energy_prescription']['target_calories'],
            active_bounds={k: (r['min_bound'], r['max_bound']) for k, r in active.items()},
            required_active_codes=codes, baseline_sodium=policy['synthetic_baseline_sodium_mg'],
            baseline_potassium=policy['synthetic_baseline_potassium_mg'], category_dishes=cats,
            category_servings=servings, dietary_mode=profile['dietary_mode'], max_dishes=8,
            required_category_dishes=tuple(sorted(cats)), required_category_servings=tuple(sorted(servings)))
        pid = profile['profile_id']
        draws = list(u2_draws(policy, pid, ids, sorted(set(codes) | {
            'DR1TKCAL','DR1TPROT','DR1TCARB','DR1TTFAT','DR1TFIBE','DR1TSODI','DR1TPOTA'})))
        result['profiles'][pid] = dict(stage2=stage, verification_envelope=envelope,
            bindings={family: choose_semantic_bindings(pid, family,
                      tuple((f.food_id, f.category) for f in catalog), policy['seed']) for family in FAMILIES},
            u2_draws=draws, u2_digest=digest(draws))
    return result
