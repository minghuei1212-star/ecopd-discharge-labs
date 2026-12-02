"""Synthetic driver tests; sources are mocked, no clinical data or network."""
from copy import deepcopy
from datetime import datetime,timedelta
import hashlib,json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

import run_feature_extension as driver


T0=datetime(2150,5,4,12)
ADMIT=T0-timedelta(days=5)
MED_SPEC={'medications':{'steroid':{'routes':['PO','IV']}}}


def med_event(*,status='Administered',eid='e1',classes=None):
    return {'emar_id':eid,'event_txt':status,'classes':['steroid'] if classes is None else classes}


def detail(*,dose='10',route='PO',not_given=''):
    return {'dose_given':dose,'route':route,'complete_dose_not_given':not_given}


class MedicationExposureTests(unittest.TestCase):
    def exposure(self,events,details=None,observed=True):
        return driver.medication_exposure(events,details or {},MED_SPEC,observed)

    def test_absent_source_is_unknown_even_with_no_target_event(self):
        values,quality=self.exposure([],observed=False)
        self.assertIsNone(values['med_steroid_observed48'])
        self.assertFalse(quality['steroid']['source_observed'])

    def test_observed_source_without_category_is_documented_zero(self):
        values,quality=self.exposure([med_event(classes=['bronchodilator'])],observed=True)
        self.assertEqual(values['med_steroid_observed48'],0)
        self.assertIn('not verified absence',quality['steroid']['zero_means'])

    def test_positive_actual_dose_on_target_route_is_one(self):
        values,quality=self.exposure([med_event()],{'e1':[detail()]})
        self.assertEqual(values['med_steroid_observed48'],1)
        self.assertEqual(quality['steroid']['eligible_explicit_administrations'],1)

    def test_negative_or_zero_dose_is_unknown_not_positive_or_absent(self):
        for dose in ['-1','0','NaN','']:
            values,quality=self.exposure([med_event()],{'e1':[detail(dose=dose)]})
            self.assertIsNone(values['med_steroid_observed48'],dose)
            self.assertEqual(quality['steroid']['reason_counts']['dose_or_route_insufficient'],1)

    def test_explicit_not_given_is_zero_without_requiring_detail(self):
        values,quality=self.exposure([med_event(status='Not Given')])
        self.assertEqual(values['med_steroid_observed48'],0)
        self.assertEqual(quality['steroid']['reason_counts']['explicit_not_given'],1)

    def test_administration_status_with_missing_detail_is_unknown(self):
        values,quality=self.exposure([med_event()])
        self.assertIsNone(values['med_steroid_observed48'])
        self.assertEqual(quality['steroid']['reason_counts']['administration_status_but_detail_missing'],1)

    def test_explicit_non_target_route_is_zero_for_target_route_feature(self):
        values,quality=self.exposure([med_event()],{'e1':[detail(route='TOPICAL')]})
        self.assertEqual(values['med_steroid_observed48'],0)
        self.assertEqual(quality['steroid']['reason_counts']['explicit_non_target_route'],1)

    def test_complete_dose_not_given_conflict_stays_unknown(self):
        values,quality=self.exposure([med_event()],{'e1':[detail(not_given='Yes')]})
        self.assertIsNone(values['med_steroid_observed48'])
        self.assertEqual(quality['steroid']['reason_counts']['conflicting_complete_dose_not_given'],1)

    def test_one_qualified_exposure_remains_positive_despite_other_uncertain_record(self):
        values,quality=self.exposure([med_event(),med_event(eid='e2')],{'e1':[detail()]})
        self.assertEqual(values['med_steroid_observed48'],1)
        self.assertEqual(quality['steroid']['uncertain_category_records'],1)

    def test_source_present_but_class_availability_unverified_is_unknown(self):
        values,quality=driver.medication_exposure([],{},MED_SPEC,True,{'steroid':2})
        self.assertIsNone(values['med_steroid_observed48'])
        self.assertEqual(quality['steroid']['unverified_availability_records'],2)
        self.assertEqual(quality['steroid']['reason_counts']['unverified_source_availability'],2)

    def test_qualified_actual_exposure_overrides_other_unverified_availability(self):
        values,quality=driver.medication_exposure([med_event()],{'e1':[detail()]},
                                                 MED_SPEC,True,{'steroid':1})
        self.assertEqual(values['med_steroid_observed48'],1)
        self.assertEqual(quality['steroid']['unverified_availability_records'],1)


def numeric_event(value='5',*,item='l1',chart=None,store=None,unit='mg/dL',
                  subject='s1',encounter='h1',stay='st1'):
    chart=T0-timedelta(hours=1) if chart is None else chart
    store=chart+timedelta(minutes=10) if store is None else store
    return {'subject_id':subject,'hadm_id':encounter,'itemid':item,
            'charttime':chart.isoformat() if isinstance(chart,datetime) else chart,
            'storetime':store.isoformat() if isinstance(store,datetime) else store,
            'value':str(value),'valuenum':str(value),'valueuom':unit,'stay_id':stay}


class NumericScanTests(unittest.TestCase):
    def scan(self,records,*,resp=False,stays=None,mapping=None):
        group='respiratory_chart_items' if resp else 'labs'
        spec={group:mapping or ({'223835':{'name':'fio2','unit':'fraction'}} if resp
                                 else {'l1':{'name':'lab_x','unit':'mg/dL'}})}
        columns=['subject_id','hadm_id','itemid','charttime','storetime','value','valuenum','valueuom','stay_id']
        frame=pd.DataFrame(records,columns=columns)
        admissions={'h1':{'subject_id':'s1','admittime':ADMIT,'dischtime':T0,
                          'window_start':T0-timedelta(hours=48)}}
        with patch.object(driver,'frame_chunks',return_value=[frame]):
            return driver.scan_numeric(Path('/synthetic'),'chartevents' if resp else 'labevents',
                                       group,admissions,spec,lambda *_:None,icu_stays=stays)

    def test_late_store_cannot_replace_timely_older_result(self):
        records=[numeric_event('4',chart=T0-timedelta(hours=2)),
                 numeric_event('9',store=T0+timedelta(seconds=1))]
        values,audit=self.scan(records)
        self.assertEqual(values['h1']['features']['lab_x'],4)
        self.assertEqual(audit['time_key_conversion_counts']['lab_x']['stored_after_discharge'],1)

    def test_unit_mismatch_excluded_instead_of_combining_values(self):
        values,_=self.scan([numeric_event('5'),numeric_event('6',unit='mmol/L')])
        self.assertEqual(values['h1']['features']['lab_x'],5)
        self.assertEqual(values['h1']['quality']['lab_x']['audit']['unit_missing_or_mismatch'],1)

    def test_latest_value_conflict_stays_missing(self):
        values,_=self.scan([numeric_event('5'),numeric_event('6')])
        self.assertIsNone(values['h1']['features']['lab_x'])
        self.assertEqual(values['h1']['quality']['lab_x']['reason'],'ambiguous_latest_value_or_unit')

    def test_unlinked_hadm_counted_but_not_time_joined(self):
        values,audit=self.scan([numeric_event('9',encounter='')])
        self.assertIsNone(values['h1']['features']['lab_x'])
        self.assertEqual(audit['source_counts']['selected_item_candidate_subject_missing_hadm_rows'],1)

    def test_subject_mismatch_on_selected_hadm_fails(self):
        with self.assertRaisesRegex(ValueError,'Clinical subject/encounter mismatch'):
            self.scan([numeric_event(subject='s2')])

    def test_empty_source_produces_missing_not_numeric_zero(self):
        values,_=self.scan([])
        self.assertIsNone(values['h1']['features']['lab_x'])

    def test_negative_lab_value_is_domain_invalid_not_observed(self):
        values,audit=self.scan([numeric_event('-1')])
        self.assertIsNone(values['h1']['features']['lab_x'])
        self.assertEqual(audit['time_key_conversion_counts']['lab_x']['negative_domain_invalid'],1)

    def test_censored_or_range_raw_value_cannot_become_exact_valuenum(self):
        for raw in ['<0.2','>0.2','1-2']:
            row=numeric_event('0.2');row['value']=raw
            values,_=self.scan([row])
            self.assertIsNone(values['h1']['features']['lab_x'],raw)

    def test_fractional_fio2_is_preserved(self):
        values,audit=self.scan([numeric_event('.21',item='223835',unit='')],resp=True)
        self.assertEqual(values['h1']['features']['fio2'],.21)
        self.assertEqual(audit['time_key_conversion_counts']['fio2']['fio2_fraction_preserved'],1)

    def test_percent_fio2_converts_to_fraction(self):
        values,audit=self.scan([numeric_event('21',item='223835',unit='%')],resp=True)
        self.assertEqual(values['h1']['features']['fio2'],.21)
        self.assertEqual(audit['time_key_conversion_counts']['fio2']['fio2_percent_divided_100'],1)

    def test_conflicting_fio2_after_conversion_stays_missing(self):
        values,_=self.scan([numeric_event('21',item='223835',unit='%'),
                            numeric_event('.4',item='223835',unit='None')],resp=True)
        self.assertIsNone(values['h1']['features']['fio2'])

    def test_unrecognized_fio2_scale_or_unit_excluded(self):
        values,audit=self.scan([numeric_event('5',item='223835',unit='%'),
                               numeric_event('40',item='223835',unit='L/min')],resp=True)
        self.assertIsNone(values['h1']['features']['fio2'])
        self.assertEqual(audit['time_key_conversion_counts']['fio2']['fio2_scale_unrecognized'],1)
        self.assertEqual(audit['time_key_conversion_counts']['fio2']['fio2_unit_unrecognized'],1)

    def test_icu_stay_key_required_when_stay_coverage_provided(self):
        stays={'st1':{'hadm_id':'h1','subject_id':'s1','intime':ADMIT,'outtime':T0}}
        values,audit=self.scan([numeric_event('21',item='223835',unit='%',stay='bad')],
                               resp=True,stays=stays)
        self.assertIsNone(values['h1']['features']['fio2'])
        self.assertEqual(audit['time_key_conversion_counts']['fio2']['icu_stay_key_missing_or_mismatch'],1)

    def test_resp_event_outside_icu_stay_cannot_enter(self):
        stays={'st1':{'hadm_id':'h1','subject_id':'s1','intime':ADMIT,
                       'outtime':T0-timedelta(hours=2)}}
        values,audit=self.scan([numeric_event('21',item='223835',unit='%')],resp=True,stays=stays)
        self.assertIsNone(values['h1']['features']['fio2'])
        self.assertEqual(audit['time_key_conversion_counts']['fio2']['event_outside_valid_icu_stay'],1)


class FrozenBaselineTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.base=Path(self.temp.name);(self.base/'private').mkdir()
        self.rows=[{'subject_id':'s'+str(i),'hadm_id':'h'+str(i),
                    'split':'train' if i%2 else 'test',
                    'cohorts':['all_4237']+(['main_3556'] if i<3556 else []),
                    'labels':{'readmission':i%2,'mortality':None if i%7==0 else 0},
                    'features':{'L':4,'A':1,'C':0,'E':0}} for i in range(4237)]

    def persist(self):
        path=self.base/'private'/'feature_label_rows.jsonl'
        path.write_text(''.join(json.dumps(row)+'\n' for row in self.rows),encoding='utf-8')
        (self.base/'hosp').mkdir(exist_ok=True)
        source=self.base/'hosp'/'admissions.csv.gz';source.write_bytes(b'synthetic source metadata only')
        status={'status':'completed','all_models_fitted':True,'run_id':'synthetic_baseline',
                'private_features':{'sha256':hashlib.sha256(path.read_bytes()).hexdigest()},
                'inputs':{'admissions.csv.gz':{'size_bytes':source.stat().st_size,
                                               'mtime_ns':source.stat().st_mtime_ns}}}
        (self.base/'run_status.json').write_text(json.dumps(status),encoding='utf-8')
        return path

    def admission_rows(self):
        return [{'subject_id':row['subject_id'],'hadm_id':row['hadm_id'],
                 'admittime':ADMIT.isoformat(),'dischtime':T0.isoformat()} for row in self.rows]

    def test_loading_preserves_frozen_labels_features_and_splits(self):
        self.persist();original=deepcopy(self.rows)
        with patch.object(driver,'csv_rows',return_value=iter(self.admission_rows())):
            loaded,admissions,status=driver.load_frozen(self.base,self.base)
        self.assertEqual(loaded,original)
        self.assertEqual(len(admissions),4237)
        self.assertEqual(status['run_id'],'synthetic_baseline')
        self.assertEqual(admissions['h1']['window_start'],T0-timedelta(hours=48))

    def test_changed_private_frozen_file_fails_hash_guard(self):
        path=self.persist();path.write_text(path.read_text()+'\n',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'Frozen features changed'):
            driver.load_frozen(self.base,self.base)

    def test_changed_admissions_metadata_fails_frozen_source_guard(self):
        self.persist();source=self.base/'hosp'/'admissions.csv.gz'
        source.write_bytes(source.read_bytes()+b'changed')
        with self.assertRaisesRegex(ValueError,'Admissions differ from frozen baseline'):
            driver.load_frozen(self.base,self.base)

    def test_subject_split_overlap_fails(self):
        self.rows[1]['subject_id']=self.rows[0]['subject_id'];self.persist()
        with patch.object(driver,'csv_rows',return_value=iter(self.admission_rows())):
            with self.assertRaisesRegex(ValueError,'Patient split overlap'):
                driver.load_frozen(self.base,self.base)

    def test_admission_subject_mismatch_fails(self):
        self.persist();admissions=self.admission_rows();admissions[0]['subject_id']='wrong'
        with patch.object(driver,'csv_rows',return_value=iter(admissions)):
            with self.assertRaisesRegex(ValueError,'Frozen subject mismatch'):
                driver.load_frozen(self.base,self.base)


def procedure(*,start=None,end=None,stored=None,status='FinishedRunning',item='225792'):
    start=T0-timedelta(hours=3) if start is None else start
    end=T0-timedelta(hours=1) if end is None else end
    stored=end+timedelta(minutes=5) if stored is None else stored
    fmt=lambda value:value.isoformat() if isinstance(value,datetime) else value
    return {'subject_id':'s1','hadm_id':'h1','stay_id':'st1','itemid':item,
            'starttime':fmt(start),'endtime':fmt(end),'storetime':fmt(stored),
            'statusdescription':status}


class ProcedureScanTests(unittest.TestCase):
    def scan(self,records,*,icu_overlap=True):
        admissions={'h1':{'subject_id':'s1','admittime':ADMIT,'dischtime':T0,
                          'window_start':T0-timedelta(hours=48)}}
        stays={'st1':{'hadm_id':'h1','subject_id':'s1','intime':ADMIT,'outtime':T0}}
        coverage={'h1':{'has_icu_overlap':icu_overlap}}
        spec={'respiratory_procedure_items':{'225792':'invasive_min48','225794':'noninvasive_min48'}}
        with patch.object(driver,'csv_rows',return_value=iter(records)):
            return driver.scan_procedures(Path('/synthetic'),admissions,stays,coverage,spec)

    def test_completed_and_stored_intervals_union_without_double_counting(self):
        records=[procedure(start=T0-timedelta(hours=4),end=T0-timedelta(hours=2)),
                 procedure(start=T0-timedelta(hours=3),end=T0-timedelta(hours=1))]
        values,audit=self.scan(records)
        self.assertEqual(values['h1']['invasive_min48'],180)
        self.assertEqual(audit['eligible_positive_overlap_rows'],2)

    def test_store_before_end_makes_duration_unknown(self):
        values,audit=self.scan([procedure(stored=T0-timedelta(hours=2))])
        self.assertIsNone(values['h1']['invasive_min48'])
        self.assertEqual(audit['completion_time_not_independently_stored'],1)

    def test_missing_time_with_potential_overlap_is_unknown(self):
        for field in ['starttime','endtime','storetime']:
            row=procedure();row[field]=''
            values,audit=self.scan([row])
            self.assertIsNone(values['h1']['invasive_min48'],field)
            self.assertEqual(audit['time_missing_or_invalid'],1)

    def test_incomplete_status_with_potential_overlap_is_unknown(self):
        values,audit=self.scan([procedure(status='Running')])
        self.assertIsNone(values['h1']['invasive_min48'])
        self.assertEqual(audit['status_not_completed'],1)

    def test_end_after_discharge_is_unknown_even_if_start_record_already_stored(self):
        values,audit=self.scan([procedure(end=T0+timedelta(hours=2),stored=T0-timedelta(hours=1))])
        self.assertIsNone(values['h1']['invasive_min48'])
        self.assertEqual(audit['completion_after_discharge'],1)

    def test_other_positive_interval_does_not_hide_unknown_same_class_duration(self):
        values,audit=self.scan([procedure(),procedure(stored=T0-timedelta(hours=2))])
        self.assertIsNone(values['h1']['invasive_min48'])
        self.assertEqual(audit['eligible_positive_overlap_rows'],1)
        self.assertEqual(audit['uncertain_duration_index_feature_pairs'],1)

    def test_unknown_other_class_does_not_erase_qualified_class(self):
        values,_=self.scan([procedure(),procedure(item='225794',stored=T0-timedelta(hours=2))])
        self.assertEqual(values['h1']['invasive_min48'],120)
        self.assertIsNone(values['h1']['noninvasive_min48'])

    def test_invalid_record_known_outside_window_does_not_poison_current_window(self):
        row=procedure(start=T0-timedelta(hours=60),end=T0-timedelta(hours=50),stored='')
        values,_=self.scan([row])
        self.assertEqual(values['h1']['invasive_min48'],0)

    def test_no_icu_overlap_never_becomes_zero_treatment_duration(self):
        values,_=self.scan([],icu_overlap=False)
        self.assertIsNone(values['h1']['invasive_min48'])
        self.assertIsNone(values['h1']['noninvasive_min48'])


if __name__=='__main__':unittest.main(verbosity=2)
