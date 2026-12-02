"""Frozen-row feature extension with as-of audits; patient rows remain on GO16.

One streaming source scan at a time, finite chunks, no model fitting or tuning.
Each completed block is checkpointed privately and reported only in aggregate.
"""
import argparse
from collections import Counter,defaultdict
import csv,gzip,hashlib,json,math,re,sys
from datetime import datetime,timedelta,timezone
from pathlib import Path
from time import perf_counter
from traceback import extract_tb
from uuid import uuid4

from extension_rules import (asof_gate,finite_number,select_last_available,
                             interval_overlap,coverage_seconds,medication_status)

def now():return datetime.now(timezone.utc).isoformat(timespec='seconds')
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dt(value):
    try:return datetime.fromisoformat(value) if value else None
    except (ValueError,TypeError):return None
def serial(value):
    if isinstance(value,datetime):return value.isoformat()
    raise TypeError(type(value).__name__)
def write_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2,default=serial)+'\n',encoding='utf-8');tmp.replace(path)
def csv_rows(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def metadata(paths):
    return {str(p):{'size_bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in paths}
def summary(values):
    values=sorted(v for v in values if isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v))
    if not values:return {'n':0}
    def q(x):
        pos=(len(values)-1)*x;l=int(pos);h=min(l+1,len(values)-1)
        return values[l]+(values[h]-values[l])*(pos-l)
    return {'n':len(values),'min':values[0],'q25':q(.25),'median':q(.5),'q75':q(.75),'max':values[-1]}

def frame_chunks(path,columns,progress):
    import pandas as pd
    count=0;last=perf_counter()
    for part in pd.read_csv(path,usecols=columns,dtype=str,keep_default_na=False,na_filter=False,chunksize=400000):
        count+=len(part)
        if perf_counter()-last>=30:
            progress(path.stem,count);last=perf_counter()
        yield part
    progress(path.stem,count)

def load_frozen(root,baseline):
    status=json.loads((baseline/'run_status.json').read_text())
    if status['status']!='completed' or not status['all_models_fitted']:raise ValueError('Baseline is not complete')
    path=baseline/'private'/'feature_label_rows.jsonl'
    if digest(path)!=status['private_features']['sha256']:raise ValueError('Frozen features changed')
    source=root/'hosp'/'admissions.csv.gz'
    observed={'size_bytes':source.stat().st_size,'mtime_ns':source.stat().st_mtime_ns}
    if observed!=status['inputs']['admissions.csv.gz']:raise ValueError('Admissions differ from frozen baseline')
    rows=[json.loads(x) for x in path.read_text().splitlines() if x]
    if len(rows)!=4237 or len([r for r in rows if 'main_3556' in r['cohorts']])!=3556:raise ValueError('Frozen cohort differs')
    selected={r['hadm_id']:r for r in rows};admissions={}
    if len(selected)!=len(rows):raise ValueError('Duplicate frozen encounter')
    for row in csv_rows(root/'hosp'/'admissions.csv.gz'):
        hid=row['hadm_id']
        if hid not in selected:continue
        if row['subject_id']!=selected[hid]['subject_id']:raise ValueError('Frozen subject mismatch')
        row['admittime'],row['dischtime']=dt(row['admittime']),dt(row['dischtime'])
        if not row['admittime'] or not row['dischtime'] or row['dischtime']<row['admittime']:raise ValueError('Invalid frozen index times')
        row['window_start']=max(row['admittime'],row['dischtime']-timedelta(hours=48));admissions[hid]=row
    if set(admissions)!=set(selected):raise ValueError('Frozen index admission missing')
    train={r['subject_id'] for r in rows if r['split']=='train'};test={r['subject_id'] for r in rows if r['split']=='test'}
    if train&test:raise ValueError('Patient split overlap')
    return rows,admissions,status

def audit_mapping(root,spec):
    labs={r['itemid']:r for r in csv_rows(root/'hosp'/'d_labitems.csv.gz')}
    items={r['itemid']:r for r in csv_rows(root/'icu'/'d_items.csv.gz')}
    for item,m in spec['labs'].items():
        if labs[item]['label']!=m['label'] or labs[item]['fluid']!='Blood':raise ValueError('Lab dictionary mismatch')
    for item,m in spec['respiratory_chart_items'].items():
        if items[item]['label']!=m['label'] or items[item]['linksto']!='chartevents':raise ValueError('Chart dictionary mismatch')
    for item in spec['respiratory_procedure_items']:
        expected={'225792':'Invasive Ventilation','225794':'Non-invasive Ventilation'}
        if items[item]['linksto']!='procedureevents' or items[item]['label']!=expected[item]:raise ValueError('Procedure dictionary mismatch')
    return {'labs':{i:labs[i] for i in spec['labs']},'respiratory_chart':{i:items[i] for i in spec['respiratory_chart_items']},'respiratory_procedure':{i:items[i] for i in spec['respiratory_procedure_items']},'same_label_alternate_lab_items_not_merged':[r for i,r in labs.items() if r['fluid']=='Blood' and r['label'] in {m['label'] for m in spec['labs'].values()} and i not in spec['labs']]}

def scan_numeric(root,table,group,admissions,spec,progress,*,icu_stays=None):
    mapping=spec[group];path=root/('hosp' if table=='labevents' else 'icu')/(table+'.csv.gz')
    columns=['subject_id','hadm_id','itemid','charttime','storetime','value','valuenum','valueuom']
    if icu_stays is not None:columns+=['stay_id']
    subjects={a['subject_id'] for a in admissions.values()}
    events=defaultdict(lambda:defaultdict(list));audit=Counter();reasons=defaultdict(Counter);units=defaultdict(Counter)
    for part in frame_chunks(path,columns,progress):
        audit['rows_scanned']+=len(part)
        selected=part[part['itemid'].isin(mapping)]
        audit['selected_item_candidate_subject_missing_hadm_rows']+=int(((selected['hadm_id']=='')&selected['subject_id'].isin(subjects)).sum())
        selected=selected[selected['hadm_id'].isin(admissions)]
        for row in selected.to_dict('records'):
            hid=row['hadm_id'];a=admissions[hid];name=mapping[row['itemid']]['name'];audit['selected_same_hadm_rows']+=1
            if row['subject_id']!=a['subject_id']:raise ValueError('Clinical subject/encounter mismatch')
            gate=asof_gate(row['charttime'],row['storetime'],a['admittime'],a['dischtime'])
            if not gate['eligible']:reasons[name][gate['reason']]+=1;continue
            if icu_stays is not None:
                stay=icu_stays.get(row['stay_id'])
                if not stay or stay['hadm_id']!=hid or stay['subject_id']!=a['subject_id']:
                    reasons[name]['icu_stay_key_missing_or_mismatch']+=1;continue
                if not stay['intime'] or not stay['outtime'] or not (stay['intime']<=gate['charttime']<=stay['outtime']):
                    reasons[name]['event_outside_valid_icu_stay']+=1;continue
            units[name][row['valueuom']]+=1
            if mapping[row['itemid']]['unit'] not in {'category','text'} and finite_number(row['value']) is None:
                reasons[name]['raw_value_non_numeric_or_censored']+=1;continue
            if row['itemid']=='223835':
                value=finite_number(row['valuenum'])
                if str(row['valueuom']).strip().casefold() not in {'','none','%','percent'}:
                    reasons[name]['fio2_unit_unrecognized']+=1;continue
                if value is not None and .2<=value<=1:row['value']=value;reasons[name]['fio2_fraction_preserved']+=1
                elif value is not None and 20<=value<=100:row['value']=value/100;reasons[name]['fio2_percent_divided_100']+=1
                else:reasons[name]['fio2_scale_unrecognized']+=1;continue
                row['valueuom']='fraction'
            elif mapping[row['itemid']]['unit'] not in {'category','text'}:
                row['value']=row['valuenum']
                number=finite_number(row['value'])
                if number is not None and number<0:reasons[name]['negative_domain_invalid']+=1;continue
            events[hid][name].append(row);reasons[name]['passed_key_and_time_gate']+=1
    output={}
    for hid,a in admissions.items():
        features={};quality={}
        for m in mapping.values():
            name=m['name'];source=events[hid][name]
            if m['unit'] in {'category','text'}:
                valid=[r for r in source if r['value'].strip()]
                if not valid:result={'value':None,'reason':'no_asof_text_event'}
                else:
                    latest=max(r['charttime'] for r in valid);ties=[r for r in valid if r['charttime']==latest]
                    labels={r['value'].strip() for r in ties}
                    result={'value':next(iter(labels)) if len(labels)==1 else None,'reason':'observed' if len(labels)==1 else 'ambiguous_latest_text','charttime':latest,'storetime':max(r['storetime'] for r in ties)}
            else:
                result=select_last_available(source,subject_id=a['subject_id'],hadm_id=hid,admittime=a['admittime'],dischtime=a['dischtime'],expected_unit=m['unit'])
            features[name]=result['value'];quality[name]={k:v for k,v in result.items() if k!='value'}
            if result['value'] is not None and result.get('charttime'):
                quality[name]['hours_before_discharge']=(a['dischtime']-dt(result['charttime']) if isinstance(result['charttime'],str) else a['dischtime']-result['charttime']).total_seconds()/3600
        output[hid]={'features':features,'quality':quality}
    return output,{'source':str(path),'source_counts':dict(audit),'time_key_conversion_counts':dict(reasons),'units_after_asof_gate':dict(units),'missing_hadm_policy':'Counted for candidate subjects; not joined into primary features'}

def load_icu(root,admissions):
    stays={};audit=Counter()
    for row in csv_rows(root/'icu'/'icustays.csv.gz'):
        hid=row['hadm_id']
        if hid not in admissions:continue
        if row['subject_id']!=admissions[hid]['subject_id']:raise ValueError('ICU admission key mismatch')
        row['intime'],row['outtime']=dt(row['intime']),dt(row['outtime']);stays[row['stay_id']]=row
        audit['same_encounter_icu_stays']+=1
    by_hadm=defaultdict(list)
    for r in stays.values():by_hadm[r['hadm_id']].append((r['intime'],r['outtime']))
    coverage={}
    for hid,a in admissions.items():
        s=coverage_seconds(by_hadm[hid],a['window_start'],a['dischtime'])
        duration=(a['dischtime']-a['window_start']).total_seconds()
        coverage[hid]={'icu_overlap_observed_seconds':s['observed_seconds'],'window_seconds':duration,'has_icu_overlap':s['observed_seconds']>0,'entire_window_inside_observed_icu_intervals':duration>0 and s['observed_seconds']>=duration,'continuous_source_coverage_verified':False}
    return stays,coverage,dict(audit)

def scan_procedures(root,admissions,stays,coverage,spec):
    records=defaultdict(lambda:defaultdict(list));audit=Counter();uncertain=defaultdict(set)
    for row in csv_rows(root/'icu'/'procedureevents.csv.gz'):
        if row['hadm_id'] not in admissions or row['itemid'] not in spec['respiratory_procedure_items']:continue
        hid=row['hadm_id'];a=admissions[hid];name=spec['respiratory_procedure_items'][row['itemid']];audit['selected_rows']+=1
        if row['subject_id']!=a['subject_id']:raise ValueError('Procedure subject mismatch')
        stay=stays.get(row['stay_id']);start,end,stored=dt(row['starttime']),dt(row['endtime']),dt(row['storetime'])
        potential=(start is None or start<=a['dischtime']) and (end is None or end>a['window_start'])
        def unknown(reason):
            audit[reason]+=1
            if potential:uncertain[hid].add(name)
        if not stay or stay['hadm_id']!=hid:unknown('stay_key_missing_or_mismatch');continue
        if not start or not end or not stored:unknown('time_missing_or_invalid');continue
        if end<=start or stored<start:unknown('time_order_invalid');continue
        if start>a['dischtime'] or stored>a['dischtime']:audit['event_or_record_after_discharge']+=1;continue
        if end>a['dischtime']:unknown('completion_after_discharge');continue
        if stored<end:unknown('completion_time_not_independently_stored');continue
        if row['statusdescription'] not in {'FinishedRunning','Stopped'}:unknown('status_not_completed');continue
        if not stay['intime'] or not stay['outtime'] or start<stay['intime'] or end>stay['outtime']:unknown('procedure_outside_icu_stay');continue
        clipped=interval_overlap(start,end,a['window_start'],a['dischtime'])
        if clipped:records[hid][name].append(clipped);audit['eligible_positive_overlap_rows']+=1
    values={}
    for hid,a in admissions.items():
        values[hid]={name:coverage_seconds(records[hid][name],a['window_start'],a['dischtime'])['observed_seconds']/60 if coverage[hid]['has_icu_overlap'] and name not in uncertain[hid] else None for name in spec['respiratory_procedure_items'].values()}
    audit['uncertain_duration_index_feature_pairs']=sum(len(x) for x in uncertain.values())
    return values,dict(audit)

def medication_exposure(events,detail,spec,source_observed,unknown_availability=None):
    result={};quality={}
    for name,rule in spec['medications'].items():
        relevant=[r for r in events if name in r['classes']];actual=0;uncertain=(unknown_availability or {}).get(name,0);reasons=Counter()
        if uncertain:reasons['unverified_source_availability']=uncertain
        for row in relevant:
            d=detail.get(row['emar_id'],[])
            state=medication_status(row['event_txt'],detail_present=bool(d))
            if state['administration_documented'] is False:reasons['explicit_not_given']+=1;continue
            if state['administration_documented'] is None:uncertain+=1;reasons['unclassified_administration_status']+=1;continue
            if not d:uncertain+=1;reasons['administration_status_but_detail_missing']+=1;continue
            if any(str(x['complete_dose_not_given']).strip().lower() in {'yes','y','1','true'} for x in d):uncertain+=1;reasons['conflicting_complete_dose_not_given']+=1;continue
            qualified=[x for x in d if x['route'].strip().upper() in rule['routes'] and finite_number(x['dose_given']) is not None and finite_number(x['dose_given'])>0]
            if qualified:actual+=1;reasons['positive_dose_and_route_documented']+=1
            elif all(x['route'].strip() and x['route'].strip().upper() not in rule['routes'] for x in d):reasons['explicit_non_target_route']+=1
            else:uncertain+=1;reasons['dose_or_route_insufficient']+=1
        value=1 if actual else None if uncertain or not source_observed else 0
        result['med_'+name+'_observed48']=value
        quality[name]={'eligible_explicit_administrations':actual,'uncertain_category_records':uncertain,'unverified_availability_records':(unknown_availability or {}).get(name,0),'reason_counts':dict(reasons),'source_observed':source_observed,'zero_means':'No qualifying class administration documented, not verified absence of treatment','detail_asof':'Parent eMAR storetime proxy; detail has no independent update timestamp'}
    return result,quality

def scan_medications(root,admissions,spec,progress):
    patterns={n:re.compile(r['pattern'],re.I) for n,r in spec['medications'].items()}
    events=defaultdict(list);source=Counter();source_any=Counter();audit=Counter();statuses=Counter();target_ids={};names=Counter();unknown_availability=defaultdict(Counter)
    columns=['subject_id','hadm_id','emar_id','charttime','storetime','medication','event_txt']
    for part in frame_chunks(root/'hosp'/'emar.csv.gz',columns,progress):
        audit['emar_rows_scanned']+=len(part)
        for row in part[part['hadm_id'].isin(admissions)].to_dict('records'):
            hid=row['hadm_id'];a=admissions[hid]
            if row['subject_id']!=a['subject_id']:raise ValueError('eMAR key mismatch')
            source_any[hid]+=1
            gate=asof_gate(row['charttime'],row['storetime'],a['admittime'],a['dischtime'])
            classes=[n for n,p in patterns.items() if p.search(row['medication'])]
            if not gate['eligible']:
                audit['emar_'+gate['reason']]+=1
                if classes:audit['target_category_'+gate['reason']]+=1
                chart=dt(row['charttime'])
                potential_window=chart is None or a['window_start']<=chart<=a['dischtime']
                if potential_window and gate['reason'] in {'event_time_missing_or_invalid','availability_time_missing_or_invalid','stored_before_event','incompatible_time_zones'}:
                    unknown_availability[hid].update(classes)
                continue
            source[hid]+=1
            if not classes:continue
            if row['emar_id'] in target_ids:raise ValueError('Duplicate selected eMAR ID')
            row['classes']=classes;events[hid].append(row);target_ids[row['emar_id']]=row['subject_id'];statuses[row['event_txt']]+=1;names[row['medication']]+=1
    detail=defaultdict(list);routes=Counter()
    columns=['subject_id','emar_id','route','dose_given','dose_given_unit','complete_dose_not_given']
    for part in frame_chunks(root/'hosp'/'emar_detail.csv.gz',columns,progress):
        audit['detail_rows_scanned']+=len(part)
        for row in part[part['emar_id'].isin(target_ids)].to_dict('records'):
            if row['subject_id']!=target_ids[row['emar_id']]:raise ValueError('eMAR detail subject mismatch')
            detail[row['emar_id']].append(row);routes[row['route']]+=1
    output={}
    for hid in admissions:
        values,quality=medication_exposure(events[hid],detail,spec,bool(source[hid]),unknown_availability[hid])
        output[hid]={'features':values,'quality':quality,'source_any_encounter_rows':source_any[hid],'source_eligible_window_rows':source[hid]}
    audit['selected_category_emar_events']=len(target_ids);audit['selected_category_events_without_detail']=sum(not detail[k] for k in target_ids)
    return output,{'counts':dict(audit),'event_status_counts_after_asof':dict(statuses),'route_counts_in_selected_detail':dict(routes),'medication_mapping_names_after_asof':dict(names),'no_independent_detail_storetime':True}

def aggregate(rows,values):
    report={}
    names=sorted(next(iter(values.values()))['features'])
    for cohort in ['base_2749','main_3556','all_4237']:
        group=[r for r in rows if cohort in r['cohorts']];features={}
        for name in names:
            data=[values[r['hadm_id']]['features'][name] for r in group]
            numeric=summary(data);observed=sum(v is not None for v in data)
            features[name]={'observed':observed,'missing':len(data)-observed,'zero_observed':sum(v==0 for v in data if v is not None),'numeric_summary':numeric,'by_split':{part:{'observed':sum(values[r['hadm_id']]['features'][name] is not None for r in group if r['split']==part),'total':sum(r['split']==part for r in group)} for part in ['train','test']}}
        report[cohort]={'indexes':len(group),'features':features}
    return report

def run(args):
    root=args.root;spec=json.loads(args.spec.read_text());run_dir=args.output_root/('extension_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8]);run_dir.mkdir(parents=True,exist_ok=False)
    source_names=[('hosp',x) for x in ['admissions','d_labitems','labevents','emar','emar_detail']]+[('icu',x) for x in ['d_items','icustays','procedureevents','chartevents']]
    paths=[root/group/(name+'.csv.gz') for group,name in source_names]
    status={'version':spec['version'],'run_id':run_dir.name,'status':'running','started_utc':now(),'spec_sha256':digest(args.spec),'sources':metadata(paths),'source_code_sha256':{p.name:digest(p) for p in Path(__file__).parent.glob('*.py')},'stages':[],'models_fit':False,'patient_rows_exported':False}
    def progress(table,count):
        status['progress']={'table':table,'rows_scanned':count,'time_utc':now()};write_json(run_dir/'run_status.json',status);print('source='+table+' rows_scanned='+str(count),flush=True)
    def stage(name,payload,checkpoint=None):
        write_json(run_dir/(name+'.json'),payload)
        if checkpoint is not None:write_json(run_dir/'private'/(name+'_checkpoint.json'),checkpoint)
        status['stages'].append({'stage':name,'completed_utc':now()});write_json(run_dir/'run_status.json',status);print(name+' completed',flush=True)
    write_json(run_dir/'run_status.json',status)
    started=perf_counter()
    try:
        rows,admissions,legacy=load_frozen(root,args.baseline_run)
        status['frozen_baseline_run']=legacy['run_id'];status['frozen_feature_sha256']=legacy['private_features']['sha256']
        stage('01_dictionary_audit',audit_mapping(root,spec))
        labs,lab_audit=scan_numeric(root,'labevents','labs',admissions,spec,progress)
        stage('02_laboratory_audit',{'scan':lab_audit,'cohorts':aggregate(rows,labs)},labs)
        meds,med_audit=scan_medications(root,admissions,spec,progress)
        stage('03_medication_audit',{'scan':med_audit,'cohorts':aggregate(rows,meds)},meds)
        stays,coverage,icu_audit=load_icu(root,admissions)
        resp,resp_audit=scan_numeric(root,'chartevents','respiratory_chart_items',admissions,spec,progress,icu_stays=stays)
        procedures,proc_audit=scan_procedures(root,admissions,stays,coverage,spec)
        for hid in resp:
            if not coverage[hid]['has_icu_overlap']:
                resp[hid]['features']={k:None for k in resp[hid]['features']}
            resp[hid]['features'].update(procedures[hid]);resp[hid]['icu_scope']=coverage[hid]
        scope={c:{'no_icu_window_overlap':sum(not coverage[r['hadm_id']]['has_icu_overlap'] for r in rows if c in r['cohorts']),'any_icu_window_overlap':sum(coverage[r['hadm_id']]['has_icu_overlap'] for r in rows if c in r['cohorts']),'entire_window_inside_observed_icu_intervals':sum(coverage[r['hadm_id']]['entire_window_inside_observed_icu_intervals'] for r in rows if c in r['cohorts'])} for c in ['base_2749','main_3556','all_4237']}
        stage('04_respiratory_audit',{'scan':resp_audit,'procedures':proc_audit,'icu':icu_audit,'scope':scope,'cohorts':aggregate(rows,resp)},resp)
        joined={};private=run_dir/'private'/'extended_feature_rows.jsonl'
        with private.open('w',encoding='utf-8') as f:
            for row in rows:
                hid=row['hadm_id'];features={**row['features'],**labs[hid]['features'],**meds[hid]['features'],**resp[hid]['features']}
                joined[hid]={'features':features}
                output={**row,'features':features,'extension_quality':{'labs':labs[hid]['quality'],'meds':meds[hid]['quality'],'resp':resp[hid]['quality'],'icu_scope':coverage[hid]}}
                assert output['labels']==row['labels'] and output['split']==row['split'] and output['cohorts']==row['cohorts']
                f.write(json.dumps(output,ensure_ascii=False,allow_nan=False,default=serial)+'\n')
        stage('05_joined_feature_audit',{'cohorts':aggregate(rows,joined),'frozen_rows_and_labels_preserved':True,'patient_rows_exported':False,'extension_feature_count':len(next(iter(joined.values()))['features'])-len(rows[0]['features']),'modeling_status':'Not refit. Quality and source availability are reviewed before training-only model development.'})
        if metadata(paths)!=status['sources']:raise ValueError('Source metadata changed')
        if digest(args.spec)!=status['spec_sha256']:raise ValueError('Specification changed')
        if {p.name:digest(p) for p in Path(__file__).parent.glob('*.py')}!=status['source_code_sha256']:raise ValueError('Source code changed during run')
        if digest(args.baseline_run/'private'/'feature_label_rows.jsonl')!=status['frozen_feature_sha256']:raise ValueError('Frozen baseline changed')
        status.update(status='completed',exit_code=0,original_baseline_unchanged=True,source_metadata_unchanged=True,joined_private_rows=len(rows),extension_features=19)
    except Exception as error:
        status.update(status='failed',exit_code=1,error_type=type(error).__name__,error_sites=[{'file':Path(f.filename).name,'line':f.lineno,'function':f.name} for f in extract_tb(error.__traceback__)])
        print('Feature extension failed; inspect sanitized status',flush=True)
    finally:
        status['ended_utc']=now();status['elapsed_seconds']=round(perf_counter()-started,2)
        status['outputs_sha256']={p.relative_to(run_dir).as_posix():digest(p) for p in run_dir.rglob('*') if p.is_file() and p.name!='run_status.json'}
        write_json(run_dir/'run_status.json',status);print('run_id='+run_dir.name+' status='+status['status'],flush=True)
    return status['exit_code']

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--baseline-run',type=Path,required=True);parser.add_argument('--output-root',type=Path,required=True);parser.add_argument('--spec',type=Path,required=True)
    raise SystemExit(run(parser.parse_args()))
