"""Audit frozen feature missingness and past-only history; no patient output."""
import argparse
from collections import Counter,defaultdict
import csv,gzip,hashlib,json
from datetime import datetime,timedelta
from pathlib import Path
import sys

BASELINE_SOURCE = Path(__file__).resolve().parents[2] / 'lace_baseline_v001' / '03_src'
sys.path.insert(0, str(BASELINE_SOURCE))
from run_lace_baseline import minus_months, patient_split


def ts(value):
    return datetime.fromisoformat(value) if value else None

def audit(root, baseline_run, output):
    if not __debug__:
        raise RuntimeError("Run Python without optimization to enable all frozen-input checks.")
    status=json.loads((baseline_run/'run_status.json').read_text())
    path=baseline_run/'private'/'feature_label_rows.jsonl'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==status['private_features']['sha256']
    rows=[json.loads(x) for x in path.read_text().splitlines() if x]
    assert len(rows)==4237
    subjects={r['subject_id'] for r in rows}
    adm_path=root/'hosp'/'admissions.csv.gz'
    before=(adm_path.stat().st_size,adm_path.stat().st_mtime_ns)
    admissions={};hist=defaultdict(list)
    with gzip.open(adm_path,'rt',encoding='utf-8-sig',newline='') as f:
        for a in csv.DictReader(f):
            if a['subject_id'] not in subjects:continue
            for k in ['admittime','dischtime','edregtime','edouttime']:a[k]=ts(a[k])
            admissions[a['hadm_id']]=a;hist[a['subject_id']].append(a)
    result={'frozen_run_id':status['run_id'],'frozen_feature_sha256':status['private_features']['sha256'],'cohorts':{},'patient_rows_exported':False,'models_refit':False,'availability_note':'Prior discharge is only a coding availability proxy; independent coding storetime absent','history_coverage_note':'Earlier observed admission is evidence of a visible span, not continuous enrollment or cross-hospital coverage'}
    for cohort,expected in [('base_2749',2749),('main_3556',3556),('all_4237',4237)]:
        group=[r for r in rows if cohort in r['cohorts']];assert len(group)==expected
        a_patterns=Counter();a_types=Counter();a_parts=defaultdict(Counter);history=Counter();visible=Counter();partitions=defaultdict(Counter);label_reasons=Counter()
        for r in group:
            a=admissions[r['hadm_id']];assert a['subject_id']==r['subject_id'];assert r['split']==patient_split(r['subject_id'])
            if r['features']['A'] is None:
                reg,out=a['edregtime'],a['edouttime'];flags=[]
                if reg is None and out is None:flags.append('both_ed_timestamps_missing')
                elif reg is None:flags.append('only_edregtime_missing')
                elif out is None:flags.append('only_edouttime_missing')
                if reg and reg>a['admittime']:flags.append('edregtime_after_admission')
                if reg and out and out<reg:flags.append('edouttime_before_edregtime')
                if out and out>a['dischtime']:flags.append('edouttime_after_discharge')
                a_patterns['+'.join(flags) or 'other_inconsistent_evidence']+=1;a_types[a['admission_type']]+=1
            a_group='A_missing' if r['features']['A'] is None else 'A_observed'
            a_parts[r['split']][a_group]+=1
            for outcome in ['readmission','mortality']:
                label=r['labels'][outcome]
                partitions[a_group+'__'+outcome][str(label)]+=1
            q=r['quality']
            if q['no_observed_completed_prior_encounter']:history['no_prior_completed_encounter']+=1
            elif q['no_observed_prior_nonempty_diagnosis_codes']:history['prior_encounter_without_nonempty_code']+=1
            elif r['features']['C']==0:history['observed_codes_but_no_quan_burden']+=1
            else:history['positive_observed_quan_burden']+=1
            past=[x for x in hist[r['subject_id']] if x['admittime'] and x['admittime']<a['admittime']]
            if not past:visible['no_earlier_admission_record']+=1
            else:
                earliest=min(x['admittime'] for x in past)
                visible['has_earlier_admission_record']+=1
                for months in [6,12]:
                    if earliest<=minus_months(a['admittime'],months):visible['earlier_record_at_or_before_'+str(months)+'m_window_start']+=1
            label_reasons[q['readmission_reason']]+=1
        result['cohorts'][cohort]={'indexes':len(group),'people':len({r['subject_id'] for r in group}),'A_missing_exclusive_reason_patterns':dict(a_patterns),'A_missing_by_administrative_type':dict(a_types),'A_availability_by_split':dict(a_parts),'A_availability_label_cross_tabs':dict(partitions),'prior_history_exclusive_categories':dict(history),'past_only_visible_admission_span':dict(visible),'readmission_reason_counts':dict(label_reasons),'positive_people':{outcome:{part:len({r['subject_id'] for r in group if r['split']==part and r['labels'][outcome]==1 and r['features']['A'] is not None}) for part in ['train','test']} for outcome in ['readmission','mortality']}}
        assert sum(history.values())==len(group)
        assert sum(a_patterns.values())==sum(r['features']['A'] is None for r in group)
    assert before==(adm_path.stat().st_size,adm_path.stat().st_mtime_ns)
    output.mkdir(parents=True,exist_ok=True)
    (output/'01_frozen_missing_history_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Frozen-input aggregate audit recorded in the private output directory.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--baseline-run', required=True, type=Path)
    parser.add_argument('--output-root', required=True, type=Path)
    args = parser.parse_args()
    audit(args.root, args.baseline_run, args.output_root)
