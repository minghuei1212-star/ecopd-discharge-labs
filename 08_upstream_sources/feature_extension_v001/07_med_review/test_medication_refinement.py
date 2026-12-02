"""Synthetic parent/child route/dose and pharmacy as-of regression tests."""
from datetime import datetime,timedelta
from pathlib import Path
import unittest

import pandas as pd

from medication_refinement import (resolve_administration,medication_exposure_refined,
                                   scan_medications_refined)

T0=datetime(2150,5,4,12)
INDEX={'subject_id':'s1','admittime':T0-timedelta(days=4),'dischtime':T0,
       'window_start':T0-timedelta(hours=48)}
SPEC={'medications':{'steroid':{'routes':['PO','IV'],'pattern':'prednisone'}}}


def event(**kwargs):
    row={'subject_id':'s1','hadm_id':'h1','emar_id':'e1','pharmacy_id':'p1',
         'event_txt':'Administered','medication':'prednisone','classes':['steroid'],
         'charttime':(T0-timedelta(hours=2)).isoformat(),
         'storetime':(T0-timedelta(hours=1)).isoformat()}
    row.update(kwargs);return row


def detail(*,ordinal='',dose='',route='',pid='p1',not_given='',eid='e1'):
    return {'subject_id':'s1','emar_id':eid,'pharmacy_id':pid,'parent_field_ordinal':ordinal,
            'dose_given':dose,'dose_given_unit':'mg','route':route,'complete_dose_not_given':not_given}


def pharmacy(**kwargs):
    row={'subject_id':'s1','hadm_id':'h1','pharmacy_id':'p1','route':'PO',
         'entertime':(T0-timedelta(hours=3)).isoformat(),
         'verifiedtime':(T0-timedelta(hours=2)).isoformat()}
    row.update(kwargs);return row


class EventResolutionTests(unittest.TestCase):
    def resolve(self,rows,*,parent=None,pharm=None):
        return resolve_administration(parent or event(),rows,pharm or {},INDEX,['PO','IV'])

    def test_header_route_and_child_positive_given_dose_are_same_event_evidence(self):
        result=self.resolve([detail(route='PO'),detail(ordinal='1.1',dose='10')])
        self.assertEqual(result['value'],1)
        self.assertEqual(result['detail_only_value'],1)
        self.assertEqual(result['route_source'],'detail_header')
        self.assertEqual(result['dose_evidence_sources'],['detail_child'])
        self.assertEqual(result['selected_evidence']['positive_dose_rows'][0]['dose_given'],'10')

    def test_header_positive_dose_and_child_route_are_same_event_evidence(self):
        result=self.resolve([detail(dose='10'),detail(ordinal='1.1',route='PO')])
        self.assertEqual(result['value'],1)
        self.assertEqual(result['route_source'],'detail_child')
        self.assertEqual(result['dose_evidence_sources'],['detail_header'])

    def test_no_dose_due_substitution(self):
        row=detail(route='PO');row['dose_due']='10'
        result=self.resolve([row])
        self.assertIsNone(result['value'])
        self.assertEqual(result['status_only_value'],1)
        self.assertEqual(result['dose_positive_rows'],0)

    def test_delayed_administered_is_explicit_given(self):
        result=self.resolve([detail(dose='10',route='PO')],parent=event(event_txt='Delayed Administered'))
        self.assertEqual(result['value'],1)

    def test_delayed_stopped_and_confirmed_do_not_prove_given(self):
        for status in ['Delayed','Stopped','Confirmed','']:
            result=self.resolve([detail(dose='10',route='PO')],parent=event(event_txt=status))
            self.assertIsNone(result['value'],status)

    def test_not_given_without_positive_dose_is_observed_zero(self):
        result=self.resolve([],parent=event(event_txt='Not Given'))
        self.assertEqual(result['value'],0)

    def test_not_given_with_positive_dose_is_conflict(self):
        result=self.resolve([detail(dose='10',route='PO')],parent=event(event_txt='Not Given'))
        self.assertIsNone(result['value'])
        self.assertEqual(result['reason'],'not_given_status_but_positive_dose_conflict')

    def test_complete_dose_not_given_on_different_row_prevents_positive(self):
        result=self.resolve([detail(route='PO',not_given='Yes'),detail(ordinal='1.1',dose='10')])
        self.assertIsNone(result['value'])
        self.assertEqual(result['reason'],'conflicting_complete_dose_not_given')

    def test_multiple_pharmacy_ids_cannot_share_header_route(self):
        result=self.resolve([detail(route='PO'),detail(ordinal='1.1',dose='10',pid='p2')])
        self.assertIsNone(result['value'])
        self.assertEqual(result['reason'],'multiple_or_conflicting_pharmacy_ids')

    def test_conflicting_routes_remain_unknown_not_arbitrarily_chosen(self):
        result=self.resolve([detail(dose='10',route='PO'),detail(ordinal='1.1',route='IV')])
        self.assertIsNone(result['value'])
        self.assertEqual(result['reason'],'conflicting_detail_routes')

    def test_non_target_direct_route_is_zero_and_pharmacy_cannot_override_it(self):
        result=self.resolve([detail(dose='10',route='TOPICAL')],pharm={'p1':[pharmacy()]})
        self.assertEqual(result['value'],0)
        self.assertFalse(result['pharmacy_proxy_used'])

    def test_pharmacy_route_proxy_requires_positive_given_dose_and_separate_detail_only(self):
        result=self.resolve([detail(ordinal='1.1',dose='10')],pharm={'p1':[pharmacy()]})
        self.assertEqual(result['value'],1)
        self.assertIsNone(result['detail_only_value'])
        self.assertEqual(result['route_source'],'pharmacy_route_proxy')
        evidence=result['selected_evidence']['pharmacy_route_evidence']
        self.assertFalse(evidence['independent_route_update_time_verified'])
        self.assertTrue(evidence['route_is_intended_prescription_route'])

    def test_pharmacy_entered_after_administration_but_before_t0_is_allowed_proxy(self):
        after_event=(T0-timedelta(minutes=30)).isoformat()
        result=self.resolve([detail(dose='10')],pharm={'p1':[pharmacy(entertime=after_event,verifiedtime=after_event)]})
        self.assertEqual(result['value'],1)

    def test_pharmacy_after_t0_or_missing_verification_cannot_supply_route(self):
        for kwargs in [{'entertime':(T0+timedelta(seconds=1)).isoformat()},
                       {'verifiedtime':(T0+timedelta(seconds=1)).isoformat()},
                       {'verifiedtime':''}]:
            result=self.resolve([detail(dose='10')],pharm={'p1':[pharmacy(**kwargs)]})
            self.assertIsNone(result['value'])

    def test_pharmacy_wrong_subject_or_encounter_cannot_supply_route(self):
        for kwargs in [{'subject_id':'s2'},{'hadm_id':'h2'}]:
            result=self.resolve([detail(dose='10')],pharm={'p1':[pharmacy(**kwargs)]})
            self.assertIsNone(result['value'])
            self.assertEqual(result['reason'],'pharmacy_subject_encounter_key_mismatch')

    def test_duplicate_pharmacy_link_is_unknown(self):
        result=self.resolve([detail(dose='10')],pharm={'p1':[pharmacy(),pharmacy()]})
        self.assertIsNone(result['value'])
        self.assertEqual(result['reason'],'pharmacy_link_not_unique')

    def test_missing_dose_only_enters_separate_status_only_tier(self):
        result=self.resolve([],pharm={'p1':[pharmacy()]})
        self.assertIsNone(result['value'])
        self.assertEqual(result['status_only_value'],1)

    def test_zero_negative_and_censored_dose_not_status_only_positive(self):
        for dose in ['0','-1','<10','5-10']:
            result=self.resolve([detail(dose=dose,route='PO')])
            self.assertIsNone(result['value'],dose)
            self.assertIsNone(result['status_only_value'],dose)


class AggregationTests(unittest.TestCase):
    def test_source_absence_and_unknown_availability_are_not_zero(self):
        values,quality,_,_=medication_exposure_refined([],{}, {},INDEX,SPEC,False)
        self.assertIsNone(values['med_steroid_observed48'])
        values,quality,_,_=medication_exposure_refined([],{}, {},INDEX,SPEC,True,{'steroid':1})
        self.assertIsNone(values['med_steroid_observed48'])
        self.assertEqual(quality['steroid']['unverified_availability_records'],1)

    def test_observed_source_without_target_category_is_documented_zero(self):
        values,_,_,_=medication_exposure_refined([],{}, {},INDEX,SPEC,True)
        self.assertEqual(values['med_steroid_observed48'],0)

    def test_positive_overrides_other_uncertainty_without_erasing_quality(self):
        values,quality,direct,_=medication_exposure_refined([event()],{'e1':[detail(dose='10',route='PO')]},
            {},INDEX,SPEC,True,{'steroid':2})
        self.assertEqual(values['med_steroid_observed48'],1)
        self.assertEqual(direct['med_steroid_observed48'],1)
        self.assertEqual(quality['steroid']['uncertain_category_records'],2)
        self.assertEqual(len(quality['steroid']['selected_evidence']),1)


class StreamingTests(unittest.TestCase):
    def scan(self,tables):
        def reader(path,columns,progress):
            rows=[{name:row.get(name,'') for name in columns} for row in tables.get(path.name,[])]
            yield pd.DataFrame(rows,columns=columns)
        return scan_medications_refined(Path('/synthetic'),{'h1':INDEX},SPEC,lambda *_:None,frame_reader=reader)

    def test_streaming_cross_row_positive_and_route_provenance(self):
        tables={'emar.csv.gz':[event()],
                'emar_detail.csv.gz':[detail(route='PO'),detail(ordinal='1.1',dose='10')],
                'pharmacy.csv.gz':[pharmacy()]}
        output,audit=self.scan(tables)
        self.assertEqual(output['h1']['features']['med_steroid_observed48'],1)
        self.assertEqual(audit['counts']['selected_events_with_positive_dose_given'],1)
        self.assertEqual(audit['detail_route_header_child_counts']['detail_header'],1)
        self.assertEqual(audit['detail_dose_header_child_counts']['detail_child']['positive'],1)
        self.assertEqual(audit['positive_administration_route_source_counts']['detail_header'],1)
        self.assertNotIn('e1',str(audit))
        self.assertEqual(output['h1']['source_any_encounter_rows'],1)

    def test_streaming_pharmacy_proxy_separate_detail_only_and_status_only(self):
        tables={'emar.csv.gz':[event()], 'emar_detail.csv.gz':[detail(ordinal='1.1',dose='10')],
                'pharmacy.csv.gz':[pharmacy()]}
        output,audit=self.scan(tables)
        self.assertEqual(output['h1']['features']['med_steroid_observed48'],1)
        self.assertIsNone(output['h1']['detail_only_features']['med_steroid_observed48'])
        self.assertEqual(output['h1']['status_only_features']['med_steroid_observed48'],1)
        self.assertEqual(audit['positive_administration_route_source_counts']['pharmacy_route_proxy'],1)

    def test_streaming_missing_availability_target_never_becomes_zero(self):
        other=event(emar_id='other',medication='unrelated')
        missing=event(storetime='')
        output,audit=self.scan({'emar.csv.gz':[other,missing]})
        self.assertIsNone(output['h1']['features']['med_steroid_observed48'])
        self.assertEqual(output['h1']['quality']['steroid']['unverified_availability_records'],1)

    def test_streaming_source_absent_is_unknown(self):
        output,audit=self.scan({})
        self.assertIsNone(output['h1']['features']['med_steroid_observed48'])
        self.assertFalse(audit['patient_rows_exported'])

    def test_streaming_wrong_detail_subject_fails(self):
        row=detail(dose='10');row['subject_id']='s2'
        with self.assertRaisesRegex(ValueError,'detail subject mismatch'):
            self.scan({'emar.csv.gz':[event()],'emar_detail.csv.gz':[row]})

    def test_streaming_wrong_emar_subject_fails(self):
        with self.assertRaisesRegex(ValueError,'subject/encounter mismatch'):
            self.scan({'emar.csv.gz':[event(subject_id='s2')]})


if __name__=='__main__':unittest.main(verbosity=2)
