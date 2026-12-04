import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from e6_investigator_gate import investigator_problems,HERE
from e6_execution_bindings import file_hash
from e6_contracts import digest


def test_owner_authorization_cannot_waive_access_or_ethics(tmp_path):
    sources={'synthetic':'source'};cfg={}
    def bind(key,value):
        path=tmp_path/(key+'.json');path.write_text(json.dumps(value))
        cfg[key]={'path':str(path),'sha256':file_hash(path)}
        return cfg[key]
    cfg['owner_attestation']={'path':str(HERE/'E6_Project_Owner_Attestation.json'),
                             'sha256':file_hash(HERE/'E6_Project_Owner_Attestation.json')}
    auth={'authority':'investigator_authorized_AI_assisted','status':'authorized_conditional_on_access_and_ethics',
        'independent_human_approval':False,'amendment_sha256':file_hash(HERE/'E6_Investigator_Authorized_Amendment.md'),
        'sampling_json_sha256':file_hash(HERE/'E6_Full_Source_Sampling_Policy.json'),
        'sampling_prose_sha256':file_hash(HERE/'E6_Full_Source_Sampling_Policy.md'),
        'owner_attestation_sha256':cfg['owner_attestation']['sha256'],'source_inventory_sha256':digest(sources)}
    bind('investigator_authorization',auth)
    errors=investigator_problems(cfg,sources)
    assert 'IIPS approval and applicable terms not verified' in errors
    assert 'applicable institutional ethics determination unresolved' in errors
    index=bind('synthetic_index',{'synthetic':True})
    evidence=tmp_path/'synthetic_evidence.txt';evidence.write_text('SYNTHETIC TEST ONLY; no approval')
    common={'responsible_verifier':'synthetic','scope_includes_E6':True,'determination_reference':'synthetic',
        'evidence_index':index,'evidence_files':[{'path':str(evidence),'sha256':file_hash(evidence)}]}
    access={**common,'status':'verified','archive_sha256':'2cdb47d5dc6fa617c57113082f11cb1b04d54464cda155b14b6c888ba47028f3',
        **{k:True for k in ('approval_inspected','dataset_matches','recipient_matches','terms_reviewed','terms_compliance_confirmed')}}
    ethics={**common,'status':'exempt','competent_institutional_authority':'synthetic institution'}
    bind('access_verification_receipt',access);bind('ethics_determination_receipt',ethics)
    assert investigator_problems(cfg,sources)==[]
    bind('ethics_determination_receipt',{**ethics,'status':'pending'})
    assert 'applicable institutional ethics determination unresolved' in investigator_problems(cfg,sources)
    bind('ethics_determination_receipt',ethics)
    bind('access_verification_receipt',{**access,'status':'revoked'})
    assert 'IIPS approval and applicable terms not verified' in investigator_problems(cfg,sources)
    bind('access_verification_receipt',access)
    evidence.write_text('changed')
    assert any('underlying evidence missing or stale' in e for e in investigator_problems(cfg,sources))
    assert 'matching investigator amendment and sampling authorization required' in investigator_problems(cfg,{'changed':'source'})
