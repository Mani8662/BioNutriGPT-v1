"""Read-only LASI provenance inventory. Never samples or calls models/solvers.
Identifiers are written only to a new external restricted output directory.
"""
import argparse,hashlib,json
from pathlib import Path

EXPECTED='2cdb47d5dc6fa617c57113082f11cb1b04d54464cda155b14b6c888ba47028f3'

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))

def lasi_ids(obj):
    result=set()
    if isinstance(obj,dict):
        for key,value in obj.items():
            if key=='lasi_prim_key':
                if not isinstance(value,str) or not value or value!=value.strip():
                    raise ValueError('ambiguous LASI identifier; human reconciliation required')
                result.add(value)
            elif isinstance(value,(dict,list)):result.update(lasi_ids(value))
    elif isinstance(obj,list):
        for value in obj:result.update(lasi_ids(value))
    return result

def audit(root,out):
    root=root.resolve();out=out.resolve()
    if not out.is_relative_to(root):raise ValueError('output must remain in restricted root')
    out.mkdir(parents=True,exist_ok=False)
    archive=root/'Data/65dc53fced0231708938236.zip'
    if sha(archive)!=EXPECTED:raise ValueError('archive hash differs')
    inventory=[];union=set();backup=read(root/'RESTRICTED_LASI_BACKUP_MANIFEST.json')
    for entry in backup['files']:
        path=(root/entry['relative_path']).resolve()
        if not path.is_relative_to(root):raise ValueError('manifest path escape')
        actual=sha(path) if path.is_file() else None
        inventory.append({'path':entry['relative_path'],'sha256':actual,'backup_sha256':entry['sha256'],
                          'backup_match':actual==entry['sha256']})
    paths=sorted(set([root/'Data/lasi_w1_indian_cohort_100.json']+
        list((root/'Saved Model').glob('*lasi*.json'))+
        list((root/'Saved Model/stage4_v4_failed_export_attempt').glob('*.json'))+
        list((root/'Saved Model/stage4_lasi_v4_checkpoints').glob('*.json'))+
        [root/'Saved Model/exp1_tool_matched_stage4_v1_LOCAL/exp1_track_b_frozen_scenarios.json']))
    identities={};summaries=[]
    for path in paths:
        ids=lasi_ids(read(path));union.update(ids)
        rel=path.relative_to(root).as_posix()
        identities[rel]=sorted(ids)
        summaries.append({'path':rel,'namespace':'LASI:W1:prim_key','sha256':sha(path),'explicit_ids':len(ids)})
    source100=lasi_ids(read(root/'Data/lasi_w1_indian_cohort_100.json'))
    v3=lasi_ids(read(root/'Saved Model/stage4_lasi_v3_frozen_scenarios.json'))
    v4=lasi_ids(read(root/'Saved Model/stage4_lasi_v4_frozen_scenarios.json'))
    e1=lasi_ids(read(root/'Saved Model/exp1_tool_matched_stage4_v1_LOCAL/exp1_track_b_frozen_scenarios.json'))
    # Original v2 omitted keys: conservatively resolve its state/stratum tuples against original100 ONLY.
    v2=read(root/'Saved Model/stage4_lasi_conversational_benchmark_report.json')
    pairs={(str(x['state']),str(x['stratum'])) for x in v2['full_30_scenario_systems']['guarded_stage4_full_l1']['scenarios']}
    patients=read(root/'Data/lasi_w1_indian_cohort_100.json')['patients']
    v2_candidates={p['lasi_prim_key'] for p in patients if (str(p['state']),str(p['stratum'])) in pairs}
    union.update(v2_candidates)
    namespaces={}
    for experiment,rel in [('E4','Saved Model/exp4_mathematical_novelty_v1_LOCAL/frozen_cohort_ids_LOCAL.json'),
                           ('E5','Saved Model/exp5_scalability_mitigation_v1_LOCAL/e5_frozen_cohort_ids_LOCAL.json')]:
        d=read(root/rel)
        groups={k:sorted(set(v)) for k,v in d.items() if k.endswith('seqns_sorted')}
        namespaces[experiment]={'namespace':'NHANES:2017-2020:SEQN','path':rel,'sha256':sha(root/rel),
                               'counts':{k:len(v) for k,v in groups.items()}}
        identities[experiment]={'namespace':'NHANES:2017-2020:SEQN','groups':groups}
    local={'namespace':'LASI:W1:prim_key','excluded_ids':sorted(union),'per_file_ids':identities,
           'v2_conservative_candidate_ids':sorted(v2_candidates),'no_new_participants_selected':True}
    (out/'exposure_reconciliation_LOCAL.json').write_text(json.dumps(local,indent=2))
    summary={'status':'inventory_reconciled_human_review_pending','archive_sha256':EXPECTED,
      'archive_bytes':archive.stat().st_size,'backup_integrity':inventory,'LASI_sources':summaries,
      'LASI_union_count':len(union),'original100_count':len(source100),'outside_original100_count':len(union-source100),
      'v3_count':len(v3),'v4_count':len(v4),'v3_v4_symmetric_difference':len(v3^v4),
      'E1_count':len(e1),'E1_v4_overlap':len(e1&v4),'v2_tuple_count':len(pairs),
      'v2_conservative_candidate_count':len(v2_candidates),'other_namespaces':namespaces,
      'source_membership_reverified':False,'lawful_access_formally_verified':False,
      'complete_later_exposure_attestation':False,'participants_selected':0}
    (out/'inventory_summary.json').write_text(json.dumps(summary,indent=2))
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--restricted-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();summary=audit(args.restricted_root,args.output)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('backup_integrity','LASI_sources')},indent=2))
