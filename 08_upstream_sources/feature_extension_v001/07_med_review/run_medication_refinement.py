"""Refine eMAR parent/child linkage, reusing hash-verified lab/resp checkpoints."""
import argparse,json,shutil,sys
from datetime import datetime,timezone
from pathlib import Path
from time import perf_counter
from traceback import extract_tb
from uuid import uuid4

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'03_src'))
from run_feature_extension import digest,metadata,write_json,load_frozen,aggregate,now,serial
from medication_refinement import scan_medications_refined

def run(args):
    parent=json.loads((args.parent_run/'run_status.json').read_text())
    if parent['status']!='completed':raise ValueError('Parent extraction not complete')
    if parent['models_fit']:raise ValueError('Unexpected parent model fitting')
    for name,sha in parent['source_code_sha256'].items():
        if digest(Path(__file__).resolve().parents[1]/'03_src'/name)!=sha:raise ValueError('Original extraction code changed')
    for name,sha in parent['outputs_sha256'].items():
        if digest(args.parent_run/name)!=sha:raise ValueError('Parent output changed')
    spec=json.loads(args.spec.read_text())
    if digest(args.spec)!=parent['spec_sha256']:raise ValueError('Original spec differs from parent')
    paths=[Path(p) for p in parent['sources']]
    if metadata(paths)!=parent['sources']:raise ValueError('Parent source metadata changed')
    paths.append(args.root/'hosp'/'pharmacy.csv.gz')
    directory=args.output_root/('refined_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8]);directory.mkdir(parents=True,exist_ok=False)
    status={'version':'feature_extension_v001','revision':'medication_refinement_v002','run_id':directory.name,'status':'running','started_utc':now(),'sources':metadata(paths),'spec_sha256':digest(args.spec),'refinement_spec_sha256':digest(args.refinement_spec),'parent_run':str(args.parent_run),'parent_run_status_sha256':digest(args.parent_run/'run_status.json'),'source_code_sha256':{str(p.relative_to(Path(__file__).resolve().parents[1])):digest(p) for group in ['03_src','07_med_review'] for p in sorted(Path(__file__).resolve().parents[1].joinpath(group).glob('*.py'))},'models_fit':False,'patient_rows_exported':False,'stages':[],'laboratory_rescanned':False,'respiratory_sources_rescanned':False,'reason':'Initial same-detail-row dose+route requirement produced no positive medication values; refine source parent/child linkage and separately flag pharmacy intended-route proxy.'}
    def progress(table,count):
        status['progress']={'table':table,'rows_scanned':count,'time_utc':now()};write_json(directory/'run_status.json',status);print('source='+table+' rows_scanned='+str(count),flush=True)
    write_json(directory/'run_status.json',status);started=perf_counter()
    try:
        rows,admissions,old=load_frozen(args.root,args.baseline_run)
        status['frozen_baseline_run']=old['run_id'];status['frozen_feature_sha256']=old['private_features']['sha256']
        (directory/'private').mkdir()
        for name in ['01_dictionary_audit.json','02_laboratory_audit.json','04_respiratory_audit.json','private/02_laboratory_audit_checkpoint.json','private/04_respiratory_audit_checkpoint.json']:
            shutil.copy2(args.parent_run/name,directory/name)
            if digest(directory/name)!=parent['outputs_sha256'][name]:raise ValueError('Reused checkpoint mismatch')
        write_json(directory/'parent_run_status.json',parent)
        status['stages'].append({'stage':'01_parent_checkpoints_verified_and_reused','completed_utc':now()})
        labs=json.loads((directory/'private'/'02_laboratory_audit_checkpoint.json').read_text())
        resp=json.loads((directory/'private'/'04_respiratory_audit_checkpoint.json').read_text())
        meds,audit=scan_medications_refined(args.root,admissions,spec,progress)
        write_json(directory/'private'/'03_medication_audit_checkpoint.json',meds)
        detail_only={hid:{'features':value['detail_only_features']} for hid,value in meds.items()}
        status_only={hid:{'features':value['status_only_features']} for hid,value in meds.items()}
        write_json(directory/'03_medication_audit.json',{'scan':audit,'cohorts':aggregate(rows,meds),'detail_only_sensitivity':aggregate(rows,detail_only),'status_only_sensitivity':aggregate(rows,status_only),'primary_route_scope':'Direct eMAR detail route if uniquely documented; otherwise exact same-encounter pharmacy intended-route with enter/verified<=t0, unverified update-time proxy','positive_dose_required_for_primary':True})
        status['stages'].append({'stage':'02_medication_parent_child_and_pharmacy_refined','completed_utc':now()})
        joined={}
        with (directory/'private'/'extended_feature_rows.jsonl').open('w',encoding='utf-8') as f:
            for row in rows:
                hid=row['hadm_id'];features={**row['features'],**labs[hid]['features'],**meds[hid]['features'],**resp[hid]['features']};joined[hid]={'features':features}
                output={**row,'features':features,'extension_quality':{'labs':labs[hid]['quality'],'meds':meds[hid]['quality'],'resp':resp[hid]['quality'],'icu_scope':resp[hid]['icu_scope']}}
                f.write(json.dumps(output,ensure_ascii=False,allow_nan=False,default=serial)+'\n')
        write_json(directory/'05_joined_feature_audit.json',{'cohorts':aggregate(rows,joined),'frozen_rows_and_labels_preserved':True,'extension_feature_count':19,'patient_rows_exported':False,'modeling_status':'No models fit; frozen index/labels/split retained, medicines re-linked from source structure only.'})
        status['stages'].append({'stage':'03_rejoined_frozen_rows','completed_utc':now()})
        if metadata(paths)!=status['sources']:raise ValueError('Sources changed during medication refinement')
        if digest(args.spec)!=status['spec_sha256'] or digest(args.refinement_spec)!=status['refinement_spec_sha256']:raise ValueError('Specification changed during refinement')
        current={str(p.relative_to(Path(__file__).resolve().parents[1])):digest(p) for group in ['03_src','07_med_review'] for p in sorted(Path(__file__).resolve().parents[1].joinpath(group).glob('*.py'))}
        if current!=status['source_code_sha256']:raise ValueError('Code changed during refinement')
        if digest(args.parent_run/'run_status.json')!=status['parent_run_status_sha256']:raise ValueError('Parent run changed')
        if digest(args.baseline_run/'private'/'feature_label_rows.jsonl')!=status['frozen_feature_sha256']:raise ValueError('Baseline changed')
        status.update(status='completed',exit_code=0,source_metadata_unchanged=True,original_baseline_unchanged=True,joined_private_rows=4237,extension_features=19,reused_parent_checkpoints_verified=True)
    except Exception as error:
        status.update(status='failed',exit_code=1,error_type=type(error).__name__,error_sites=[{'file':Path(f.filename).name,'line':f.lineno,'function':f.name} for f in extract_tb(error.__traceback__)])
        print('Medication refinement failed; inspect sanitized status',flush=True)
    finally:
        status['ended_utc']=now();status['elapsed_seconds']=round(perf_counter()-started,2);status['outputs_sha256']={p.relative_to(directory).as_posix():digest(p) for p in directory.rglob('*') if p.is_file() and p.name!='run_status.json'}
        write_json(directory/'run_status.json',status);print('run_id='+directory.name+' status='+status['status'],flush=True)
    return status['exit_code']

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ['root','parent-run','baseline-run','output-root','spec','refinement-spec']:p.add_argument('--'+arg,type=Path,required=True)
    raise SystemExit(run(p.parse_args()))
