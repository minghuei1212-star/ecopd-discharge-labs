"""Synthetic tests: time leakage, keys, duplicate conflict, missingness and coverage."""
from datetime import datetime, timedelta, timezone
import unittest

from extension_rules import (finite_number, asof_gate, select_last_available,
                             interval_overlap, coverage_seconds, medication_status,
                             fit_train_medians, transform_with_medians)


T0 = datetime(2150, 5, 4, 12)
ADMIT = T0 - timedelta(days=5)


def event(value=7, *, chart=None, store=None, subject='s1', encounter='h1', unit='mg/dL'):
    chart = T0-timedelta(hours=1) if chart is None else chart
    store = chart+timedelta(minutes=10) if store is None else store
    return {'subject_id':subject,'hadm_id':encounter,'charttime':chart,
            'storetime':store,'value':value,'valueuom':unit}


class FiniteNumberTests(unittest.TestCase):
    def test_zero_and_numeric_text_are_observed(self):
        self.assertEqual(finite_number('0'), 0)
        self.assertEqual(finite_number(' 4.25 '), 4.25)

    def test_nonfinite_boolean_and_censored_values_are_not_imputed_as_values(self):
        for value in [None, '', '<5', 'NaN', 'inf', '-Inf', True, False, float('nan')]:
            self.assertIsNone(finite_number(value), repr(value))


class AsOfTests(unittest.TestCase):
    def test_exact_lower_and_upper_are_included(self):
        self.assertTrue(asof_gate(T0-timedelta(hours=48), T0, ADMIT, T0)['eligible'])
        self.assertTrue(asof_gate(T0, T0, ADMIT, T0)['eligible'])

    def test_late_result_is_excluded_even_if_specimen_before_discharge(self):
        result=asof_gate(T0-timedelta(hours=1),T0+timedelta(seconds=1),ADMIT,T0)
        self.assertEqual(result['reason'],'stored_after_discharge')

    def test_missing_availability_is_explicit_unknown(self):
        self.assertEqual(asof_gate(T0,None,ADMIT,T0)['reason'],
                         'availability_time_missing_or_invalid')

    def test_short_admission_clips_window_at_admission(self):
        admitted=T0-timedelta(hours=6)
        self.assertEqual(asof_gate(T0-timedelta(hours=7),T0,admitted,T0)['reason'],
                         'event_before_window')

    def test_post_discharge_event_cannot_enter(self):
        future=T0+timedelta(seconds=1)
        self.assertEqual(asof_gate(future,future,ADMIT,T0)['reason'],'event_after_discharge')

    def test_store_before_event_is_preserved_as_chronology_problem(self):
        self.assertEqual(asof_gate(T0,T0-timedelta(minutes=1),ADMIT,T0)['reason'],
                         'stored_before_event')

    def test_mixed_timestamp_awareness_cannot_silently_compare(self):
        self.assertEqual(asof_gate(T0.replace(tzinfo=timezone.utc),T0,ADMIT,T0)['reason'],
                         'incompatible_time_zones')

    def test_invalid_index_interval_fails(self):
        with self.assertRaises(ValueError):asof_gate(T0,T0,T0,ADMIT)
        with self.assertRaises(ValueError):asof_gate(T0,T0,None,T0)

    def test_nonpositive_nonfinite_window_fails(self):
        for hours in [0,-1,float('inf'),None,True]:
            with self.assertRaises(ValueError):asof_gate(T0,T0,ADMIT,T0,hours=hours)


class LastValueTests(unittest.TestCase):
    def select(self, rows, **kwargs):
        return select_last_available(rows,subject_id='s1',hadm_id='h1',
                                     admittime=ADMIT,dischtime=T0,**kwargs)

    def test_wrong_subject_and_wrong_or_missing_admission_not_linked_by_time(self):
        result=self.select([event(2,subject='s2'),event(3,encounter='h2'),
                            event(4,encounter=''),event(0)])
        self.assertEqual(result['value'],0)
        self.assertEqual(result['audit']['subject_key_mismatch'],1)
        self.assertEqual(result['audit']['encounter_key_missing_or_mismatch'],2)

    def test_latest_timely_numeric_event_selected_and_late_result_ignored(self):
        rows=[event(4,chart=T0-timedelta(hours=3)),
              event(5,chart=T0-timedelta(hours=2)),
              event(10,chart=T0-timedelta(minutes=5),store=T0+timedelta(hours=1))]
        result=self.select(rows)
        self.assertEqual(result['value'],5)
        self.assertEqual(result['audit']['stored_after_discharge'],1)

    def test_conflicting_latest_value_is_missing_even_if_later_stored(self):
        rows=[event(5),event(6,store=T0)]
        result=self.select(rows)
        self.assertIsNone(result['value'])
        self.assertEqual(result['reason'],'ambiguous_latest_value_or_unit')
        self.assertEqual(self.select(list(reversed(rows)))['reason'],result['reason'])

    def test_identical_duplicate_does_not_erase_value(self):
        result=self.select([event(5),event('5.0')])
        self.assertEqual(result['value'],5)
        self.assertEqual(result['latest_time_rows'],2)

    def test_unit_conflict_does_not_mix_scales(self):
        self.assertIsNone(self.select([event(5,unit='mg/dL'),event(5,unit='mmol/L')])['value'])
        result=self.select([event(5,unit='mg/dL'),event(6,unit='mmol/L')],expected_unit='MG/DL')
        self.assertEqual(result['value'],5)
        self.assertEqual(result['audit']['unit_missing_or_mismatch'],1)

    def test_missing_unit_not_assigned_expected_unit(self):
        result=self.select([event(5,unit='')],expected_unit='mg/dL')
        self.assertIsNone(result['value'])

    def test_only_invalid_numeric_events_return_missing_not_zero(self):
        result=self.select([event('nan'),event('<3')])
        self.assertIsNone(result['value'])
        self.assertEqual(result['audit']['nonfinite_or_nonnumeric_value'],2)


class IntervalTests(unittest.TestCase):
    def test_boundary_touch_is_zero_overlap(self):
        self.assertIsNone(interval_overlap(ADMIT,T0-timedelta(hours=48),
                                          T0-timedelta(hours=48),T0))

    def test_missing_end_not_imputed_to_discharge(self):
        self.assertIsNone(interval_overlap(ADMIT,None,ADMIT,T0))

    def test_intersection_clips_and_union_does_not_double_count(self):
        lower=T0-timedelta(hours=4)
        intervals=[(lower-timedelta(hours=1),lower+timedelta(hours=1)),
                   (lower+timedelta(minutes=30),lower+timedelta(hours=2)),
                   (lower+timedelta(hours=2),lower+timedelta(hours=3)),
                   (T0,None)]
        result=coverage_seconds(intervals,lower,T0)
        self.assertEqual(result['observed_seconds'],3*3600)
        self.assertEqual(len(result['merged_intervals']),1)
        self.assertFalse(result['absence_of_treatment_established'])

    def test_no_icu_intervals_not_evidence_of_no_support(self):
        result=coverage_seconds([],ADMIT,T0)
        self.assertEqual(result['observed_seconds'],0)
        self.assertFalse(result['continuous_source_coverage_verified'])
        self.assertFalse(result['absence_of_treatment_established'])

    def test_backwards_interval_invalid(self):
        self.assertIsNone(interval_overlap(T0,ADMIT,ADMIT,T0))


class MedicationTests(unittest.TestCase):
    def test_administered_without_detail_stays_documented_but_detail_missing(self):
        result=medication_status('  ADMINISTERED  ',detail_present=False)
        self.assertIs(result['administration_documented'],True)
        self.assertTrue(result['detail_missing'])

    def test_not_given_is_not_documented_administration(self):
        self.assertIs(medication_status('Not Given',detail_present=True)['administration_documented'],False)

    def test_uninterpretable_status_never_becomes_not_given(self):
        for status in ['',None,'Stopped','Confirmed','Started','unrecognized']:
            self.assertIsNone(medication_status(status,detail_present=False)['administration_documented'])

    def test_detail_presence_must_be_known(self):
        with self.assertRaises(ValueError):medication_status('Administered',detail_present=None)


class TrainingImputationTests(unittest.TestCase):
    def test_train_median_and_missing_indicator_preserve_true_zero(self):
        train=[{'split':'train','features':{'x':0}},
               {'split':'train','features':{'x':10}},
               {'split':'train','features':{'x':None}}]
        fitted=fit_train_medians(train,['x'])
        self.assertEqual(fitted['medians']['x'],5)
        result=transform_with_medians(train,fitted)
        self.assertEqual(result['matrix'],[[0,0],[10,0],[5,1]])

    def test_test_values_cannot_contribute_to_fitted_median(self):
        train=[{'split':'train','features':{'x':2}},{'split':'train','features':{'x':4}}]
        test=[{'split':'test','features':{'x':1000}},{'split':'test','features':{'x':None}}]
        fitted=fit_train_medians(train,['x'])
        transformed=transform_with_medians(test,fitted)
        self.assertEqual(transformed['matrix'],[[1000,0],[3,1]])
        self.assertEqual(fitted['medians']['x'],3)
        with self.assertRaises(ValueError):fit_train_medians(train+test,['x'])

    def test_all_missing_training_feature_cannot_borrow_test_value(self):
        with self.assertRaises(ValueError):
            fit_train_medians([{'split':'train','features':{'x':None}}],['x'])

    def test_transform_does_not_mutate_source(self):
        row={'split':'test','features':{'x':None}}
        fitted=fit_train_medians([{'split':'train','features':{'x':2}}],['x'])
        transform_with_medians([row],fitted)
        self.assertIsNone(row['features']['x'])
        self.assertEqual(fitted['medians']['x'],2)


if __name__=='__main__':
    unittest.main(verbosity=2)
