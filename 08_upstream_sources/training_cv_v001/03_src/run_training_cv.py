"""Prespecified patient-group OOF development using original train rows only."""
import argparse,csv,json,math
from datetime import datetime,timezone
from pathlib import Path
from time import perf_counter
from traceback import extract_tb
from uuid import uuid4

from training_census import read_training,census,sample,sha,validate_train,patient_fold
from cv_preprocessing import build_fold_design,PreprocessingError
from portable_lr import fit_predict,auroc,average_precision,brier
from cv_evaluation import evaluate_oof,paired_cluster_bootstrap

def now():return datetime.now(timezone.utc).isoformat(timespec='seconds')
def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8');tmp.replace(path)
def membership_hash(rows):
    import hashlib
    return hashlib.sha256('\n'.join(str(r['hadm_id'])+'|'+str(r['fold']) for r in rows).encode()).hexdigest()
def feature_gate(selected,features):
    designs=[]
    for fold in range(5):designs.append(build_fold_design(selected,fold,features))
    return designs
def tail(probability,labels):
    return {'min_probability':min(probability),'max_probability':max(probability),'probability_ge_0_5_indexes':sum(p>=.5 for p in probability),'positive_indexes_with_probability_ge_0_5':sum(y==1 and p>=.5 for y,p in zip(labels,probability)),'probability_ge_0_9_indexes':sum(p>=.9 for p in probability)}
def fit_one(selected,model,family,outcome,feasible,run_dir,spec):
    validate_train(selected);name=model['name'];features=model['features']
    result={'family':family,'outcome':outcome,'model':name,'input_features':features,'sample':feasible['overall'],'sample_membership_fold_sha256':membership_hash(selected),'status':'planned','original_test_scored':False,'n_folds_requested':5}
    if not feasible['eligible_for_modeling']:
        return {**result,'status':'blocked_feasibility','reasons':feasible['stop_reasons']},None,None
    try:designs=feature_gate(selected,features)
    except PreprocessingError as error:
        if error.reason not in {'all_missing_development_feature','constant_medication_feature'}:raise
        return {**result,'status':'blocked_preprocessing','reason':error.reason,'feature':error.feature},None,None
    locations={r['hadm_id']:i for i,r in enumerate(selected)}
    probability=[None]*len(selected);null=[None]*len(selected);seen=set();private_fits=[];folds=[]
    for fold,design in enumerate(designs):
        dev,val=design['development_rows'],design['validation_rows']
        if any(r['split']!='train' for r in dev+val):raise ValueError('Original test entered model')
        y=[r['labels'][outcome] for r in dev]
        if set(y)!={0,1} or {r['labels'][outcome] for r in val}!={0,1}:raise ValueError('Class gate drift')
        settings=spec['fit']
        p,fit=fit_predict(design['x_development'],y,design['x_validation'],C=settings['C'],max_iter=settings['max_iter'],tol=settings['tol'])
        if fit['converged'] is not True:raise ArithmeticError('Requested fold fit did not converge')
        if len(p)!=len(val) or any(not math.isfinite(v) or not 0<=v<=1 for v in p):raise ArithmeticError('Invalid fold probabilities')
        prevalence=sum(y)/len(y)
        for row,value in zip(val,p):
            hid=row['hadm_id'];i=locations[hid]
            if hid in seen or row['fold']!=fold:raise ValueError('OOF row repeated or wrong fold')
            seen.add(hid);probability[i]=value;null[i]=prevalence
        ranges=[(min(c),max(c)) for c in zip(*design['x_development'])]
        out_of_range=sum(any(v<low or v>high for v,(low,high) in zip(row,ranges)) for row in design['x_validation'])
        vy=[r['labels'][outcome] for r in val]
        fold_metrics={'auroc':auroc(vy,p),'average_precision':average_precision(vy,p),'brier':brier(vy,p),'brier_null_fold_training_prevalence':brier(vy,[prevalence]*len(val))}
        fm={'fold':fold,'n_development':len(dev),'n_validation':len(val),'n_design_slopes':len(design['columns']),'iterations':fit['iterations'],'converged':fit['converged'],'patient_overlap':design['partition_audit']['patient_overlap'],'constant_value_features':design['fitted']['constant_value_features'],'constant_missing_indicator_features':design['fitted']['constant_missing_indicator_features'],'n_validation_outside_any_development_range':out_of_range,'evaluation':fold_metrics}
        folds.append(fm)
        private_fits.append({'fold':fold,'columns':design['columns'],'preprocessing':design['fitted'],'solver':fit,'fit_data_partition':'other four patient folds inside original train'})
    if seen!=set(locations) or any(p is None for p in probability+null):raise ValueError('Incomplete OOF coverage')
    prefix=family+'__'+outcome+'__'+name
    private=run_dir/'private';private.mkdir(exist_ok=True)
    write_json(private/(prefix+'_fold_models.json'),{'family':family,'outcome':outcome,'model':name,'fold_models':private_fits,'export_allowed':False})
    with (private/(prefix+'_oof_predictions.csv')).open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['subject_id','hadm_id','split','fold','observed_label','probability','fold_development_prevalence'])
        writer.writerows((r['subject_id'],r['hadm_id'],'train',r['fold'],r['labels'][outcome],p,n) for r,p,n in zip(selected,probability,null))
    result.update(status='evaluated_oof',n_folds_fitted=5,n_design_slopes=len(designs[0]['columns']),folds=folds,metrics=evaluate_oof(selected,outcome,probability,null),tail_diagnostics=tail(probability,[r['labels'][outcome] for r in selected]),private_artifacts=[{'relative_path':'private/'+prefix+suffix,'sha256':sha(private/(prefix+suffix)),'export_allowed':False} for suffix in ['_fold_models.json','_oof_predictions.csv']])
    return result,probability,null

def modeling(rows,run_dir,spec,profile,progress):
    validate_train(rows);results=[];comparisons=[]
    for family,models in spec['families'].items():
        for outcome in spec['outcomes']:
            selected=sample(rows,family,outcome);feasible=profile['families'][family][outcome];by_name={}
            for model in models:
                result,probability,null=fit_one(selected,model,family,outcome,feasible,run_dir,spec)
                results.append(result);by_name[model['name']]=(result,probability,null)
                progress(family+'__'+outcome+'__'+model['name'],result['status'])
            pairs=[('LACE','LACE_LAB3')]
            if family=='emar_known':pairs.append(('LACE_LAB3','LACE_LAB3_STEROID'))
            for a,b in pairs:
                ra,pa,na=by_name[a];rb,pb,nb=by_name[b]
                base={'family':family,'outcome':outcome,'baseline':a,'augmented':b,'same_sample_fold_sha256':membership_hash(selected)}
                if pa is None or pb is None:
                    comparisons.append({**base,'status':'not_evaluated_due_to_model_gate'});continue
                if ra['sample_membership_fold_sha256']!=rb['sample_membership_fold_sha256'] or na!=nb:raise ValueError('Paired model sample or null drift')
                ci=spec['evaluation']['paired_uncertainty']
                comparisons.append({**base,'status':'paired_oof_evaluated',**paired_cluster_bootstrap(selected,outcome,pa,pb,replicates=500,seed=ci['seed'])})
    return results,comparisons

def run(args):
    # A separate, trusted pin belongs in the restricted analysis environment.
    # Existing callers may keep their private pin beside the private specification.
    pin = getattr(args, 'input_provenance', None) or args.spec.with_name('input_provenance.json')
    if not pin.is_file():
        raise FileNotFoundError('Provide the trusted private pin with --input-provenance.')
    run_dir=args.output_root/('cv_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8]);run_dir.mkdir(parents=True,exist_ok=False)
    spec=json.loads(args.spec.read_text(encoding='utf-8'));status={'version':spec['version'],'run_id':run_dir.name,'status':'running','data_source_kind':'GO16_frozen_actual_cohort_train','started_utc':now(),'spec_sha256':sha(args.spec),'source_code_sha256':{p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},'original_test_scored':False,'patient_rows_exported':False,'stages':[]}
    write_json(run_dir/'run_status.json',status);started=perf_counter()
    def progress(name,state):
        status['stages'].append({'model':name,'status':state,'time_utc':now()});write_json(run_dir/'run_status.json',status);print(name+' '+state,flush=True)
    try:
        if spec['version']!='training_cv_v001' or spec['folds']['n_splits']!=5:raise ValueError('Unexpected fixed specification')
        rows,provenance=read_training(args.source_run)
        expected=json.loads(pin.read_text(encoding='utf-8'))
        for key in ['source_run_id','source_feature_sha256','source_run_status_sha256']:
            if provenance[key]!=expected[key]:raise ValueError('Feature source differs from exact saved input version')
        if len(rows)+provenance['original_reserved_rows_filtered_before_census_or_model']!=expected['expected_all_index_rows']:raise ValueError('Frozen total source row count changed')
        status['input_provenance_spec_sha256']=sha(pin)
        if provenance['source_run_id']!=spec['source_feature_run']:raise ValueError('Feature run differs from fixed protocol')
        status['input_provenance']=provenance;profile=census(rows,spec);write_json(run_dir/'01_training_census.json',profile)
        private=run_dir/'private';private.mkdir()
        with (private/'train_only_source_rows.jsonl').open('w',encoding='utf-8') as f:
            for row in rows:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
        status['train_only_rows_written']=len(rows)
        models,pairs=modeling(rows,run_dir,spec,profile,progress)
        write_json(run_dir/'02_oof_model_results.json',{'evaluation':'Original-training patient-group OOF development only','models':models,'paired_comparisons':pairs,'reserved_test_predictions_produced':False,'source_subgroups_not_directly_comparable':True})
        with (run_dir/'model_metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f);writer.writerow(['family','outcome','model','status','n_index','events','n_people','positive_people','n_design_slopes','auroc','average_precision','brier','brier_null_fold_training_prevalence','calibration_intercept','calibration_slope','CITL'])
            for m in models:
                d=m.get('metrics',{});cal=d.get('calibration',{});n=m['sample']
                writer.writerow([m['family'],m['outcome'],m['model'],m['status'],n['indexes'],n['events'],n['people'],n['positive_people'],m.get('n_design_slopes'),d.get('auroc'),d.get('average_precision'),d.get('brier'),d.get('brier_null_fold_training_prevalence'),cal.get('intercept'),cal.get('slope'),cal.get('calibration_in_the_large')])
        counts={state:sum(m['status']==state for m in models) for state in sorted({m['status'] for m in models})}
        if not any(m['status']=='evaluated_oof' for m in models):raise ValueError('No planned model evaluated')
        if any(m['status'] not in {'evaluated_oof','blocked_feasibility','blocked_preprocessing'} for m in models):raise ValueError('Unexpected incomplete model status')
        if sha(args.source_run/'run_status.json')!=provenance['source_run_status_sha256'] or sha(args.source_run/'private'/'extended_feature_rows.jsonl')!=provenance['source_feature_sha256']:raise ValueError('Frozen feature source changed')
        if sha(args.spec)!=status['spec_sha256']:raise ValueError('Protocol changed during fitting')
        if sha(pin)!=status['input_provenance_spec_sha256']:raise ValueError('Input version pin changed during fitting')
        if {p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}!=status['source_code_sha256']:raise ValueError('Source code changed during fitting')
        status.update(status='completed',exit_code=0,models_planned=len(models),model_status_counts=counts,models_evaluated=sum(m['status']=='evaluated_oof' for m in models),fold_models_fitted=sum(m.get('n_folds_fitted',0) for m in models),all_eligible_fits_converged=True,paired_comparisons_evaluated=sum(p['status']=='paired_oof_evaluated' for p in pairs),feature_source_unchanged=True,spec_unchanged=True)
    except Exception as error:
        status.update(status='failed',exit_code=1,error_type=type(error).__name__,error_sites=[{'file':Path(f.filename).name,'line':f.lineno,'function':f.name} for f in extract_tb(error.__traceback__)])
        print('Training CV failed; inspect sanitized run status',flush=True)
    finally:
        status['ended_utc']=now();status['elapsed_seconds']=round(perf_counter()-started,2);status['outputs_sha256']={p.relative_to(run_dir).as_posix():sha(p) for p in run_dir.rglob('*') if p.is_file() and p.name!='run_status.json'}
        write_json(run_dir/'run_status.json',status);print('run_id='+run_dir.name+' status='+status['status'],flush=True)
    return status['exit_code']

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for argument in ['source-run','spec','output-root']:parser.add_argument('--'+argument,type=Path,required=True)
    parser.add_argument('--input-provenance', type=Path, help='Trusted private JSON for the refined feature run')
    raise SystemExit(run(parser.parse_args()))
