"""Owner-authorized governance, without waiving external access/ethics checks."""
from pathlib import Path
from e6_execution_bindings import file_hash,read_bound_json
from e6_contracts import digest
HERE=Path(__file__).resolve().parent

def investigator_problems(config,sources):
    errors=[]
    def load(key):
        try:return read_bound_json(config.get(key,{}))
        except (ValueError,OSError):errors.append(key+' missing or fingerprint mismatch');return {}
    owner=load('owner_attestation')
    if (config.get('owner_attestation',{}).get('sha256')!=file_hash(HERE/'E6_Project_Owner_Attestation.json') or
        owner.get('independent_human_approval') is not False or
        owner.get('statements',{}).get('no_additional_unrecorded_LASI_experiments') is not True):
        errors.append('recorded project-owner attestation required; not independent approval')
    authority=load('investigator_authorization')
    expected={'amendment_sha256':file_hash(HERE/'E6_Investigator_Authorized_Amendment.md'),
        'sampling_json_sha256':file_hash(HERE/'E6_Full_Source_Sampling_Policy.json'),
        'sampling_prose_sha256':file_hash(HERE/'E6_Full_Source_Sampling_Policy.md'),
        'owner_attestation_sha256':file_hash(HERE/'E6_Project_Owner_Attestation.json'),
        'source_inventory_sha256':digest(sources)}
    if (authority.get('authority')!='investigator_authorized_AI_assisted' or
        authority.get('status')!='authorized_conditional_on_access_and_ethics' or
        authority.get('independent_human_approval') is not False or
        any(authority.get(k)!=v for k,v in expected.items())):
        errors.append('matching investigator amendment and sampling authorization required')
    for key in ('access_verification_receipt','ethics_determination_receipt'):
        receipt=load(key)
        if (not receipt.get('responsible_verifier') or receipt.get('scope_includes_E6') is not True or
            not receipt.get('determination_reference')):
            errors.append(key+' scope/verifier/reference incomplete')
        try:read_bound_json(receipt['evidence_index'])
        except (KeyError,ValueError,OSError):errors.append(key+' evidence index missing or stale')
        for evidence in receipt.get('evidence_files',[]):
            try:
                if file_hash(Path(evidence['path']))!=evidence['sha256']:raise ValueError()
            except (KeyError,ValueError,OSError):errors.append(key+' underlying evidence missing or stale')
        if not receipt.get('evidence_files'):errors.append(key+' underlying evidence required')
        if key=='access_verification_receipt':
            if receipt.get('status')!='verified' or receipt.get('archive_sha256')!='2cdb47d5dc6fa617c57113082f11cb1b04d54464cda155b14b6c888ba47028f3' or not all(receipt.get(k) is True for k in ('approval_inspected','dataset_matches','recipient_matches','terms_reviewed','terms_compliance_confirmed')):
                errors.append('IIPS approval and applicable terms not verified')
        elif (receipt.get('status') not in ('approved','exempt','review_not_required') or
              not receipt.get('competent_institutional_authority')):
            errors.append('applicable institutional ethics determination unresolved')
    return errors
