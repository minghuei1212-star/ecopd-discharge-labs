"""Training-only sample census and prespecified feasibility gates."""
from collections import Counter
import hashlib,json,math
from pathlib import Path

PRIMARY=('L','A','C','E')
LAB3=('lab_creatinine_last48','lab_hemoglobin_last48','lab_bicarbonate_last48')
MED='med_systemic_steroid_observed48'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def patient_fold(subject_id,n_folds=5):
    if not str(subject_id).strip() or n_folds!=5:raise ValueError('Require nonempty patient and fixed five folds')
    x=hashlib.sha256(('ECOPD_TRAIN_CV_v001|'+str(subject_id)).encode()).digest()
    return int.from_bytes(x[:8],'big')%n_folds
def finite(value):return type(value) in (int,float) and math.isfinite(value)
def expected_split(sid):
    x=hashlib.sha256(('ECOPD_LACE_v001|'+str(sid)).encode()).digest()
    return 'train' if int.from_bytes(x[:8],'big')%10000<8000 else 'test'
def read_training(source_run):
    status=json.loads((source_run/'run_status.json').read_text(encoding='utf-8'))
    if status['status']!='completed' or status.get('revision')!='medication_refinement_v002':raise ValueError('Unexpected frozen source')
    source=source_run/'private'/'extended_feature_rows.jsonl'
    if sha(source)!=status['outputs_sha256']['private/extended_feature_rows.jsonl']:raise ValueError('Frozen source changed')
    review=json.loads((source_run/'06_independent_quality_review.json').read_text(encoding='utf-8'))
    if review['status']!='passed' or not review['labels_splits_cohorts_original_features_unchanged']:raise ValueError('Unverified frozen source')
    rows=[];filtered=0
    with source.open(encoding='utf-8') as f:
        for line in f:
            row=json.loads(line)
            if row['split']!='train':filtered+=1;continue
            if expected_split(row['subject_id'])!='train':raise ValueError('Original split differs from fixed hash')
            row['fold']=patient_fold(row['subject_id']);rows.append(row)
    validate_train(rows)
    return rows,{'source_run_id':status['run_id'],'source_feature_sha256':sha(source),'source_run_status_sha256':sha(source_run/'run_status.json'),'original_reserved_rows_filtered_before_census_or_model':filtered,'train_rows':len(rows),'heldout_predictions_produced':False}
def validate_train(rows):
    keys=set();subjects={}
    for r in rows:
        if r.get('split')!='train':raise ValueError('Original reserved test row reached training-only function')
        if not r.get('subject_id') or not r.get('hadm_id') or r['hadm_id'] in keys:raise ValueError('Empty or duplicated index key')
        keys.add(r['hadm_id']);fold=patient_fold(r['subject_id'])
        if r.get('fold',fold)!=fold:raise ValueError('Patient fold differs from fixed hash')
        if subjects.setdefault(r['subject_id'],fold)!=fold:raise ValueError('Patient crosses CV folds')
def sample(rows,family,outcome):
    validate_train(rows)
    if family not in {'all_training','emar_known','icu_feasibility'}:raise ValueError('Unknown family')
    selected=[]
    for r in rows:
        if 'main_3556' not in r['cohorts'] or r['labels'][outcome] is None:continue
        if type(r['labels'][outcome]) is not int or r['labels'][outcome] not in (0,1):raise ValueError('Invalid outcome')
        if not all(finite(r['features'].get(k)) for k in PRIMARY):continue
        if family=='emar_known':
            known=type(r['features'].get(MED)) is int and r['features'][MED] in (0,1)
            if not known or not r['extension_quality']['meds']['systemic_steroid']['source_observed']:continue
        if family=='icu_feasibility' and not r['extension_quality']['icu_scope']['has_icu_overlap']:continue
        selected.append(r)
    return sorted(selected,key=lambda r:(str(r['subject_id']),str(r['hadm_id'])))
def counts(rows,outcome):
    return {'indexes':len(rows),'people':len({r['subject_id'] for r in rows}),'events':sum(r['labels'][outcome]==1 for r in rows),'non_events':sum(r['labels'][outcome]==0 for r in rows),'positive_people':len({r['subject_id'] for r in rows if r['labels'][outcome]==1}),'negative_people':len({r['subject_id'] for r in rows if r['labels'][outcome]==0})}
def feasibility(selected,outcome,spec):
    validate_train(selected);folds=[];reasons=[]
    policy=spec['gates']['conservative_positive_patient_policy']
    for held in range(5):
        dev=[r for r in selected if r['fold']!=held];val=[r for r in selected if r['fold']==held]
        if {r['subject_id'] for r in dev}&{r['subject_id'] for r in val}:raise ValueError('Patient overlap')
        dc,vc=counts(dev,outcome),counts(val,outcome);blocked=[]
        for role,c in [('development',dc),('validation',vc)]:
            if c['positive_people']<1 or c['negative_people']<1:blocked.append(role+'_requires_two_classes')
        if dc['positive_people']<policy['minimum_development_positive_people']:blocked.append('development_positive_people_below_policy')
        if vc['positive_people']<policy['minimum_validation_positive_people']:blocked.append('validation_positive_people_below_policy')
        folds.append({'fold':held,'development':dc,'validation':vc,'reasons':blocked})
        reasons.extend('fold'+str(held)+':'+x for x in blocked)
    return {'overall':counts(selected,outcome),'folds':folds,'eligible_for_modeling':not reasons,'stop_reasons':reasons,'policy_interpretation':'Study-specific conservative stopping rule, not sample-size adequacy assurance.'}
def census(rows,spec):
    validate_train(rows);main=[r for r in rows if 'main_3556' in r['cohorts']]
    features={}
    names=list(PRIMARY)+list(LAB3)+[MED]
    for name in names:
        observed=[r['features'][name] for r in main if finite(r['features'].get(name))]
        features[name]={'observed':len(observed),'missing':len(main)-len(observed),'distinct_values':len(set(observed)),'min':min(observed) if observed else None,'max':max(observed) if observed else None}
    families={}
    for family in ['all_training','emar_known','icu_feasibility']:
        families[family]={outcome:feasibility(sample(rows,family,outcome),outcome,spec) for outcome in spec['outcomes']}
    return {'main_training_candidates':len(main),'main_training_people':len({r['subject_id'] for r in main}),'main_A_missing':sum(r['features']['A'] is None for r in main),'feature_profile_training_only':features,'families':families,'original_test_used':False,'patient_rows_exported':False}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--source-run',type=Path,required=True);p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    spec=json.loads(a.spec.read_text(encoding='utf-8'));rows,provenance=read_training(a.source_run);result={'provenance':provenance,'spec_sha256':sha(a.spec),'census':census(rows,spec)}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'main_training_candidates':result['census']['main_training_candidates'],'families':{f:{o:{'indexes':x['overall']['indexes'],'events':x['overall']['events'],'positive_people':x['overall']['positive_people'],'eligible':x['eligible_for_modeling'],'min_validation_positive_people':min(z['validation']['positive_people'] for z in x['folds'])} for o,x in d.items()} for f,d in result['census']['families'].items()},'original_test_used':False}))
