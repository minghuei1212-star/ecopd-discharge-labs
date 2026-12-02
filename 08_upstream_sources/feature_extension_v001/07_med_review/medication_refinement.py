"""Versioned eMAR parent/child refinement; no model fitting or patient stdout.

The primary binary feature still requires explicit administration, positive
finite dose_given and an unambiguous route. Dose and route may reside on different
rows of the SAME eMAR event. Detail-only and status-only variants are separate.
Pharmacy route is intended-route evidence with unverified update time, not a
direct observation of actual delivery route. Source rows remain on GO16.

Official schema inspected 2026-11-28:
https://mimic.mit.edu/docs/iv/modules/hosp/emar_detail.html
https://mimic.mit.edu/docs/iv/modules/hosp/emar.html
https://mimic.mit.edu/docs/iv/modules/hosp/pharmacy.html
"""
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path
import re,sys
from time import perf_counter

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'03_src'))
from extension_rules import asof_gate,finite_number

VERSION='medication_parent_child_refinement_v002'


def timestamp(value):
    if isinstance(value,datetime):return value
    try:return datetime.fromisoformat(value) if value else None
    except (ValueError,TypeError):return None


def norm(value):return ' '.join(str(value or '').strip().upper().split())
def nonempty(value):return str(value or '').strip()
def row_level(row):return 'detail_child' if nonempty(row.get('parent_field_ordinal')) else 'detail_header'


def status_class(value):
    label=norm(value)
    if label in {'ADMINISTERED','ADMINISTERED IN OTHER LOCATION','PARTIAL ADMINISTERED',
                 'APPLIED','DELAYED ADMINISTERED'}:return 'given'
    if label=='NOT GIVEN':return 'not_given'
    return 'unknown'


def resolve_administration(event,details,pharmacy_by_id,index,target_routes):
    """Resolve one event/class; return tri-state values plus private provenance.

    All nonempty pharmacy IDs from the parent and detail must agree. Conflicting
    routes are unknown; pharmacy never overrides explicit detail route. Pharmacy
    fallback requires exact ID+subject+hadm and both enter/verified timestamps
    <= prediction t0. No independent route/detail update time exists.
    """
    routes={norm(x) for x in target_routes}
    base={'value':None,'detail_only_value':None,'status_only_value':None,
          'reason':None,'route_source':None,'route':None,'dose_evidence_sources':[],
          'dose_positive_rows':0,'dose_field_present_rows':0,'dose_finite_rows':0,
          'dose_negative_rows':0,'dose_zero_rows':0,'pharmacy_proxy_used':False,
          'detail_rows':len(details),'selected_evidence':None}
    state=status_class(event.get('event_txt'))
    positives=[];present=[];negative=[];zero=[];finite=[]
    for row in details:
        if nonempty(row.get('dose_given')):present.append(row)
        number=finite_number(row.get('dose_given'))
        if number is not None:
            finite.append(row)
            if number>0:positives.append(row)
            elif number<0:negative.append(row)
            else:zero.append(row)
    base.update(dose_positive_rows=len(positives),dose_field_present_rows=len(present),
                dose_finite_rows=len(finite),dose_negative_rows=len(negative),dose_zero_rows=len(zero),
                dose_evidence_sources=sorted({row_level(row) for row in positives}))
    not_given_flag=any(norm(row.get('complete_dose_not_given')) in {'YES','Y','1','TRUE'} for row in details)
    if state=='not_given':
        if positives:
            base['reason']='not_given_status_but_positive_dose_conflict'
        else:
            base.update(value=0,detail_only_value=0,status_only_value=0,reason='explicit_not_given')
        return base
    if state!='given':
        base['reason']='unclassified_administration_status';return base
    if not_given_flag:
        base['reason']='conflicting_complete_dose_not_given';return base
    if negative:
        base['reason']='negative_dose_given_conflict';return base
    pharmacy_ids={nonempty(event.get('pharmacy_id'))}|{nonempty(row.get('pharmacy_id')) for row in details}
    pharmacy_ids.discard('')
    if len(pharmacy_ids)>1:
        base['reason']='multiple_or_conflicting_pharmacy_ids';return base
    detail_routes={norm(row.get('route')) for row in details if nonempty(row.get('route'))}
    pharmacy_evidence=None
    if len(detail_routes)>1:
        base['reason']='conflicting_detail_routes';return base
    if detail_routes:
        route=next(iter(detail_routes))
        source_levels={row_level(row) for row in details if nonempty(row.get('route'))}
        route_source=next(iter(source_levels)) if len(source_levels)==1 else 'detail_multiple_rows_same_route'
    else:
        if not pharmacy_ids:
            base['reason']='route_missing_and_no_unique_pharmacy_id';return base
        pid=next(iter(pharmacy_ids));records=pharmacy_by_id.get(pid,[])
        if isinstance(records,dict):records=[records]
        if not records:
            base['reason']='pharmacy_link_missing';return base
        if len(records)!=1:
            base['reason']='pharmacy_link_not_unique';return base
        record=records[0]
        if (nonempty(record.get('pharmacy_id'))!=pid or
            nonempty(record.get('subject_id'))!=nonempty(event.get('subject_id')) or
            nonempty(record.get('hadm_id'))!=nonempty(event.get('hadm_id'))):
            base['reason']='pharmacy_subject_encounter_key_mismatch';return base
        entered,verified=timestamp(record.get('entertime')),timestamp(record.get('verifiedtime'))
        t0=timestamp(index.get('dischtime'))
        if entered is None or verified is None or t0 is None:
            base['reason']='pharmacy_availability_missing';return base
        if entered.tzinfo!=t0.tzinfo or verified.tzinfo!=t0.tzinfo:
            base['reason']='pharmacy_availability_timezone_mismatch';return base
        if entered>t0 or verified>t0:
            base['reason']='pharmacy_entered_or_verified_after_discharge';return base
        route=norm(record.get('route'))
        if not route:
            base['reason']='pharmacy_route_missing';return base
        route_source='pharmacy_route_proxy'
        pharmacy_evidence={'pharmacy_id':pid,'entertime':entered,'verifiedtime':verified,
            'availability_anchor':'original dischtime; may be documented after administration',
            'route_is_intended_prescription_route':True,'independent_route_update_time_verified':False}
    base.update(route=route,route_source=route_source,
                pharmacy_proxy_used=route_source=='pharmacy_route_proxy')
    direct=route_source!='pharmacy_route_proxy'
    if route not in routes:
        base.update(value=0,detail_only_value=0 if direct else None,status_only_value=0,
                    reason='explicit_non_target_route')
        return base
    if positives:
        base.update(value=1,detail_only_value=1 if direct else None,status_only_value=1,
                    reason='positive_dose_and_unambiguous_route')
        base['selected_evidence']={
            'emar_id':event.get('emar_id'),'event_status':event.get('event_txt'),
            'charttime':timestamp(event.get('charttime')),'storetime':timestamp(event.get('storetime')),
            'dose_evidence_sources':base['dose_evidence_sources'],
            'positive_dose_rows':[{'parent_field_ordinal':row.get('parent_field_ordinal'),
                                  'dose_given':row.get('dose_given'),'dose_given_unit':row.get('dose_given_unit'),
                                  'pharmacy_id':row.get('pharmacy_id')} for row in positives],
            'route':route,'route_source':route_source,'pharmacy_route_evidence':pharmacy_evidence,
            'detail_asof':'Parent eMAR storetime proxy only; detail update time not independently recorded'}
        return base
    if present:
        base['reason']='dose_given_not_positive_exact_numeric';return base
    base.update(status_only_value=1,reason='dose_given_completely_missing_status_only_tier')
    return base


def medication_exposure_refined(events,detail,pharmacy_by_id,index,spec,source_observed,
                                unknown_availability=None):
    """Aggregate tri-state event evidence without converting uncertainty to zero."""
    values={};direct_values={};status_values={};quality={}
    for name,rule in spec['medications'].items():
        resolutions=[resolve_administration(row,detail.get(row['emar_id'],[]),pharmacy_by_id,index,rule['routes'])
                     for row in events if name in row['classes']]
        unavailable=(unknown_availability or {}).get(name,0)
        def combine(key):
            states=[r[key] for r in resolutions]
            return 1 if 1 in states else None if unavailable or None in states or not source_observed else 0
        feature='med_'+name+'_observed48'
        values[feature]=combine('value');direct_values[feature]=combine('detail_only_value')
        status_values[feature]=combine('status_only_value')
        reasons=Counter(r['reason'] for r in resolutions)
        if unavailable:reasons['unverified_source_availability']+=unavailable
        selected=[r['selected_evidence'] for r in resolutions if r['value']==1]
        quality[name]={'eligible_explicit_administrations':sum(r['value']==1 for r in resolutions),
            'uncertain_category_records':sum(r['value'] is None for r in resolutions)+unavailable,
            'unverified_availability_records':unavailable,'reason_counts':dict(reasons),
            'source_observed':bool(source_observed),'selected_evidence':selected,
            'positive_route_sources':dict(Counter(r['route_source'] for r in resolutions if r['value']==1)),
            'positive_dose_evidence_sources':dict(Counter(source for r in resolutions if r['value']==1 for source in r['dose_evidence_sources'])),
            'records_with_dose_given_field':sum(r['dose_field_present_rows']>0 for r in resolutions),
            'records_with_positive_dose_given':sum(r['dose_positive_rows']>0 for r in resolutions),
            'direct_detail_only_value':direct_values[feature],'status_only_value':status_values[feature],
            'zero_means':'No qualifying class administration documented, not verified absence of treatment',
            'detail_asof':'Parent eMAR storetime proxy; detail has no independent update timestamp',
            'pharmacy_route_asof':'Exact linked intended route; enter/verified<=t0; independent route update timestamp unverified'}
    return values,quality,direct_values,status_values


def frame_chunks(path,columns,progress):
    import pandas as pd
    count=0;last=perf_counter()
    for part in pd.read_csv(path,usecols=columns,dtype=str,keep_default_na=False,na_filter=False,chunksize=400000):
        count+=len(part)
        if perf_counter()-last>=30:progress(path.stem,count);last=perf_counter()
        yield part
    progress(path.stem,count)


def scan_medications_refined(root,admissions,spec,progress,*,frame_reader=None):
    """Read eMAR, selected detail, then exact pharmacy links, once each.

    Returns a private per-hadm checkpoint compatible with v001 scan_medications,
    and a public aggregate audit. No individual event is printed or aggregated
    into audit fields. Call only after other large source scans have finished.
    """
    reader=frame_reader or frame_chunks
    root=Path(root);patterns={name:re.compile(rule['pattern'],re.I) for name,rule in spec['medications'].items()}
    events=defaultdict(list);source=Counter();source_any=Counter();audit=Counter();statuses=Counter()
    target_ids={};medication_names=Counter();unknown_availability=defaultdict(Counter)
    columns=['subject_id','hadm_id','emar_id','pharmacy_id','charttime','storetime','medication','event_txt']
    for part in reader(root/'hosp'/'emar.csv.gz',columns,progress):
        audit['emar_rows_scanned']+=len(part)
        for row in part[part['hadm_id'].isin(admissions)].to_dict('records'):
            hid=row['hadm_id'];index=admissions[hid]
            if row['subject_id']!=index['subject_id']:raise ValueError('eMAR subject/encounter mismatch')
            source_any[hid]+=1
            gate=asof_gate(row['charttime'],row['storetime'],index['admittime'],index['dischtime'])
            classes=[name for name,pattern in patterns.items() if pattern.search(row['medication'])]
            if not gate['eligible']:
                audit['emar_'+gate['reason']]+=1
                if classes:audit['target_category_'+gate['reason']]+=1
                chart=timestamp(row['charttime'])
                potential=(chart is None or chart.tzinfo!=index['dischtime'].tzinfo
                           or index['window_start']<=chart<=index['dischtime'])
                if potential and gate['reason'] in {'event_time_missing_or_invalid','availability_time_missing_or_invalid',
                                                   'stored_before_event','incompatible_time_zones'}:
                    unknown_availability[hid].update(classes)
                continue
            source[hid]+=1
            if not classes:continue
            if row['emar_id'] in target_ids:raise ValueError('Duplicate selected eMAR ID')
            row['classes']=classes;events[hid].append(row);target_ids[row['emar_id']]=row
            statuses[row['event_txt']]+=1;medication_names[row['medication']]+=1
    details=defaultdict(list);routes=Counter();route_levels=Counter();dose_levels=defaultdict(Counter)
    ordinals=Counter();pharmacy_ids={nonempty(row.get('pharmacy_id')) for row in target_ids.values()}
    columns=['subject_id','emar_id','pharmacy_id','parent_field_ordinal','dose_given','dose_given_unit',
             'route','complete_dose_not_given']
    for part in reader(root/'hosp'/'emar_detail.csv.gz',columns,progress):
        audit['detail_rows_scanned']+=len(part)
        for row in part[part['emar_id'].isin(target_ids)].to_dict('records'):
            if row['subject_id']!=target_ids[row['emar_id']]['subject_id']:raise ValueError('eMAR detail subject mismatch')
            details[row['emar_id']].append(row);routes[row['route']]+=1;level=row_level(row)
            ordinals[nonempty(row['parent_field_ordinal']) or 'header_null']+=1
            pharmacy_ids.add(nonempty(row['pharmacy_id']))
            if nonempty(row['route']):route_levels[level]+=1
            if nonempty(row['dose_given']):dose_levels[level]['field_present']+=1
            number=finite_number(row['dose_given'])
            if number is not None:
                dose_levels[level]['finite']+=1
                if number>0:dose_levels[level]['positive']+=1
                elif number<0:dose_levels[level]['negative']+=1
                else:dose_levels[level]['zero']+=1
    pharmacy_ids.discard('');pharmacy=defaultdict(list);pharmacy_routes=Counter()
    columns=['subject_id','hadm_id','pharmacy_id','entertime','verifiedtime','route']
    for part in reader(root/'hosp'/'pharmacy.csv.gz',columns,progress):
        audit['pharmacy_rows_scanned']+=len(part)
        for row in part[part['pharmacy_id'].isin(pharmacy_ids)].to_dict('records'):
            pharmacy[row['pharmacy_id']].append(row);pharmacy_routes[row['route']]+=1
    output={};reasons=Counter();positive_routes=Counter();positive_doses=Counter()
    for hid,index in admissions.items():
        values,quality,direct,status=medication_exposure_refined(events[hid],details,pharmacy,index,spec,
                                                               bool(source[hid]),unknown_availability[hid])
        output[hid]={'features':values,'quality':quality,'detail_only_features':direct,
                     'status_only_features':status,'source_any_encounter_rows':source_any[hid],
                     'source_eligible_window_rows':source[hid]}
        for q in quality.values():
            reasons.update(q['reason_counts']);positive_routes.update(q['positive_route_sources'])
            positive_doses.update(q['positive_dose_evidence_sources'])
    audit['selected_category_emar_events']=len(target_ids)
    audit['selected_category_events_without_detail']=sum(not details[key] for key in target_ids)
    audit['selected_pharmacy_ids']=len(pharmacy_ids)
    audit['selected_pharmacy_ids_missing_rows']=sum(not pharmacy[key] for key in pharmacy_ids)
    audit['selected_events_with_positive_dose_given']=sum(any((finite_number(row['dose_given']) or 0)>0 for row in details[key]) for key in target_ids)
    audit['selected_events_with_dose_given_field']=sum(any(nonempty(row['dose_given']) for row in details[key]) for key in target_ids)
    return output,{'version':VERSION,'counts':dict(audit),'event_status_counts_after_asof':dict(statuses),
        'route_counts_in_selected_detail':dict(routes),'detail_route_header_child_counts':dict(route_levels),
        'detail_dose_header_child_counts':{key:dict(value) for key,value in dose_levels.items()},
        'detail_parent_field_ordinal_counts':dict(ordinals),'selected_pharmacy_route_counts':dict(pharmacy_routes),
        'medication_mapping_names_after_asof':dict(medication_names),'resolution_reason_counts':dict(reasons),
        'positive_administration_route_source_counts':dict(positive_routes),
        'positive_administration_dose_evidence_source_counts':dict(positive_doses),
        'positive_provenance_count_unit':'event-class pairs; one eMAR event may contribute to multiple categories',
        'no_independent_detail_storetime':True,'no_independent_pharmacy_route_update_time':True,
        'pharmacy_route_is_prescribed_intended_route_proxy':True,
        'variants':'Default strict positive-dose feature allows pharmacy route proxy; detail-only and status-only variants stored separately; never merged into main feature set silently',
        'patient_rows_exported':False,'individual_event_provenance_in_private_checkpoint_only':True}
