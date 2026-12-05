"""Read-only synthetic readiness check. This CLI cannot launch experiments."""
import argparse
import hashlib
import json
from pathlib import Path
from .generator import digest, verify

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(policy, manifest, config):
    errors = []
    try:
        verify(policy, manifest)
    except (ValueError, KeyError, TypeError):
        errors.append('synthetic_manifest_invalid')
    if config.get('protocol_digest') != digest(policy) or config.get('manifest_digest') != digest(manifest):
        errors.append('protocol_or_manifest_binding_invalid')
    if config.get('gate') != 'E6-synthetic-v1':
        errors.append('wrong_execution_gate')
    for name, expected in config.get('preserved_evidence', {}).items():
        if Path(name).name != name or not (HERE.parent / name).is_file() or sha(HERE.parent / name) != expected:
            errors.append('historical_evidence_changed:' + name)
    if set(config.get('preserved_evidence', {})) != {
            'E6_Bounded_Qwen_Smoke_Receipt.json', 'E6_Synthetic_Safe_Failure_Receipt.json'}:
        errors.append('required_negative_evidence_missing')
    if config.get('source_hashes') != {
            str(p.relative_to(HERE)): sha(p) for p in sorted(HERE.rglob('*.py'))}:
        errors.append('synthetic_sources_changed')
    receipt_path = HERE / 'Synthetic_Input_Verification_Receipt.json'
    if not receipt_path.is_file() or sha(receipt_path) != config.get('input_receipt_sha256'):
        errors.append('synthetic_input_receipt_missing_or_changed')
    else:
        from e6_execution_bindings import ROOT
        receipt = json.loads(receipt_path.read_text())
        if (receipt.get('protocol_digest') != digest(policy) or
            receipt.get('manifest_digest') != digest(manifest) or
            set(receipt.get('profiles', {})) != {r['profile_id'] for r in manifest['profiles']} or
            any(r['draw_count'] != 200 or r['active_nutrients'] != 30
                for r in receipt['profiles'].values())):
            errors.append('synthetic_input_receipt_invalid')
        bindings = dict(receipt['source_hashes'])
        bindings[receipt['catalog_path']] = receipt['catalog_sha256']
        for name, expected in bindings.items():
            path = (ROOT / name).resolve()
            if not path.is_relative_to(ROOT.resolve()) or not path.is_file() or sha(path) != expected:
                errors.append('catalog_or_backend_binding_changed:' + name)
    # Review receipts cannot be supplied as unbound success booleans.
    gates = ['technical_review_of_synthetic_protocol',
             'institutional_requirements_for_wholly_synthetic_work',
             'runtime_model_hashes_and_materialized_phase_bundle_receipt',
             'synthetic_dispatch_adapter_review',
             'separate_phase_execution_authorization']
    return {'preparation_valid': not errors, 'errors': errors,
            'execution_ready': False, 'execution_blockers': gates,
            'LASI_execution_gate': 'closed', 'real_participant_records_used': 0,
            'solver_calls': 0, 'model_calls': 0,
            'note': 'Preparation-only gate; no authorization receipt is minted here.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight-only', action='store_true')
    parser.parse_args()
    read = lambda name: json.loads((HERE / name).read_text())
    report = check(read('Synthetic_Protocol.json'), read('Synthetic_Profiles.json'),
                   read('Synthetic_Execution_Config.json'))
    print(json.dumps(report, indent=2))
    return 0 if report['preparation_valid'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
