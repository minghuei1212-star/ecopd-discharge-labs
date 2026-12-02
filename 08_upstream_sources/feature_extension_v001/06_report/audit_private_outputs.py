"""Independent, aggregate-only check of completed private extension outputs."""
import argparse,json,hashlib,math
from collections import Counter
from datetime import datetime,timedelta
from pathlib import Path

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def timestamp(value):return datetime.fromisoformat(value) if value else None

def verify(run,baseline):
    if not __debug__:
        raise RuntimeError("Run Python without optimization to enable all independent audit checks.")
    status=read(run/'run_status.json')
    assert status['status']=='completed' and status['exit_code']==0
    assert status['original_baseline_unchanged'] and status['source_metadata_unchanged']
    verified=0
    for name,expected in status['outputs_sha256'].items():assert sha(run/name)==expected,name;verified+=1
    old_path=baseline/'private'/'feature_label_rows.jsonl'
    assert sha(old_path)==status['frozen_feature_sha256']
    old={r['hadm_id']:r for r in map(json.loads,old_path.read_text().splitlines())}
    extended=[json.loads(x) for x in (run/'private'/'extended_feature_rows.jsonl').read_text().splitlines()]
    assert len(extended)==len(old)==4237
    assert len({r['hadm_id'] for r in extended})==4237 and {r['hadm_id'] for r in extended}==set(old)
    lab=read(run/'private'/'02_laboratory_audit_checkpoint.json')
    med=read(run/'private'/'03_medication_audit_checkpoint.json')
    resp=read(run/'private'/'04_respiratory_audit_checkpoint.json')
    assert set(lab)==set(med)==set(resp)==set(old)
    source_admissions=Path(next(p for p in status['sources'] if p.endswith('admissions.csv.gz')))
    import csv,gzip
    admissions={}
    with gzip.open(source_admissions,'rt',newline='',encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row['hadm_id'] in old:admissions[row['hadm_id']]=row
    event_checks=0;medication_checks=0;pharmacy_proxy_checks=0
    for r in extended:
        original=old[r['hadm_id']]
        for key in ['subject_id','hadm_id','cohorts','labels','split','quality']:assert r[key]==original[key],key
        for name,value in original['features'].items():assert r['features'][name]==value,name
        assert len(r['features'])-len(original['features'])==19
        for label,checkpoint in [('labs',lab),('meds',med),('resp',resp)]:
            for name,value in checkpoint[r['hadm_id']]['features'].items():assert r['features'][name]==value,name
            assert r['extension_quality'][label]==checkpoint[r['hadm_id']]['quality'],label
        assert r['extension_quality']['icu_scope']==resp[r['hadm_id']]['icu_scope']
        medication=med[r['hadm_id']]
        assert 0<=medication['source_eligible_window_rows']<=medication['source_any_encounter_rows']
        for name,q in medication['quality'].items():
            assert q['source_observed']==bool(medication['source_eligible_window_rows'])
            expected=1 if q['eligible_explicit_administrations'] else None if q['uncertain_category_records'] or not q['source_observed'] else 0
            assert medication['features']['med_'+name+'_observed48']==expected
        a=admissions[r['hadm_id']];t0=timestamp(a['dischtime']);lower=max(timestamp(a['admittime']),t0-timedelta(hours=48))
        for block in [lab[r['hadm_id']],resp[r['hadm_id']]]:
            for name,value in block['features'].items():
                if value is None or name not in block['quality']:continue
                q=block['quality'][name]
                event,stored=timestamp(q.get('charttime')),timestamp(q.get('storetime'))
                assert event and stored and lower<=event<=stored<=t0,name
                event_checks+=1
        for q in medication['quality'].values():
            evidence=q.get('selected_evidence',[])
            if status.get('revision')=='medication_refinement_v002':assert len(evidence)==q['eligible_explicit_administrations']
            for event in evidence:
                chart,stored=timestamp(event['charttime']),timestamp(event['storetime'])
                assert chart and stored and lower<=chart<=stored<=t0
                dose=event['positive_dose_rows'];assert dose
                assert all(math.isfinite(float(x['dose_given'])) and float(x['dose_given'])>0 for x in dose)
                medication_checks+=1
                if event['route_source']=='pharmacy_route_proxy':
                    p=event['pharmacy_route_evidence'];entered,verification_time=timestamp(p['entertime']),timestamp(p['verifiedtime'])
                    assert entered and verification_time and entered<=t0 and verification_time<=t0
                    assert p['independent_route_update_time_verified'] is False
                    pharmacy_proxy_checks+=1
        if not r['extension_quality']['icu_scope']['has_icu_overlap']:
            assert all(value is None for value in resp[r['hadm_id']]['features'].values())
    train={r['subject_id'] for r in extended if r['split']=='train'};test={r['subject_id'] for r in extended if r['split']=='test'}
    assert not train&test
    reports={}
    for cohort,expected in [('base_2749',2749),('main_3556',3556),('all_4237',4237)]:
        group=[r for r in extended if cohort in r['cohorts']];assert len(group)==expected
        source=Counter();reasons={}
        for r in group:
            m=med[r['hadm_id']]
            source['no_eMAR_rows_in_encounter' if not m['source_any_encounter_rows'] else 'encounter_eMAR_but_no_eligible48h' if not m['source_eligible_window_rows'] else 'eligible_eMAR48h_observed']+=1
        for name in ['systemic_steroid','inhaled_bronchodilator','inhaled_corticosteroid']:
            reasons[name]={key:sum(bool(med[r['hadm_id']]['quality'][name]['reason_counts'].get(key,0)) for r in group) for key in ['administration_status_but_detail_missing','conflicting_complete_dose_not_given','dose_or_route_insufficient','unclassified_administration_status','unverified_source_availability']}
        samples={}
        for outcome in ['readmission','mortality']:
            eligible=[r for r in group if r['labels'][outcome] is not None and r['features']['A'] is not None]
            samples[outcome]={}
            for part in ['train','test']:
                sample=[r for r in eligible if r['split']==part]
                names=[k for k in sample[0]['features'] if k not in old[sample[0]['hadm_id']]['features']] if sample else []
                samples[outcome][part]={'indexes':len(sample),'events':sum(r['labels'][outcome] for r in sample),'people':len({r['subject_id'] for r in sample}),'positive_people':len({r['subject_id'] for r in sample if r['labels'][outcome]==1}),'new_features_observed':{k:sum(r['features'][k] is not None for r in sample) for k in names}}
        reports[cohort]={'indexes':len(group),'medication_source_coverage_exclusive':dict(source),'medication_uncertainty_indexes_nonexclusive':reasons,'frozen_model_samples_new_feature_availability':samples}
    result={'status':'passed','completed_output_hashes_verified':verified,'private_rows_checked':len(extended),'unique_encounter_set_matches_frozen':True,'joined_new_values_match_checkpoints':True,'joined_quality_matches_checkpoints':True,'medication_source_and_feature_rule_recomputed':True,'new_features_per_row':19,'labels_splits_cohorts_original_features_unchanged':True,'patient_split_overlap':0,'selected_lab_resp_value_timestamp_checks':event_checks,'selected_medication_derived_evidence_timestamp_checks':medication_checks,'pharmacy_route_proxy_derived_timestamp_checks':pharmacy_proxy_checks,'no_icu_scope_all_resp_values_unknown':True,'cohorts':reports,'model_refit':False,'patient_rows_exported':False,'medication_availability':'route/dose detail has no independent timestamp; parent storetime remains an unverified proxy','history_availability':'Prior discharge/ED event times do not verify coding storetime or continuous coverage','review_scope':'Independent derived-evidence timestamp checks cover selected lab/respiratory chart and medication positive evidence; procedure source-event gates rely on audited extraction code and synthetic tests. No second full raw-table scan for independent review.'}
    (run/'06_independent_quality_review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'passed','hashes_verified':verified,'private_rows_checked':len(extended),'selected_timestamp_checks':event_checks,'main_med_source':reports['main_3556']['medication_source_coverage_exclusive']}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--baseline-run',type=Path,required=True);a=p.parse_args();verify(a.run,a.baseline_run)
