import copy
import csv
from datetime import datetime
import gzip
import json
from pathlib import Path
import tempfile
import unittest

import enrich_publication_cohort as m


def train_sid(start=1):
    return next(str(i) for i in range(start, start + 1000) if m.expected_split(str(i)) == 'train')


def row(sid=None, hid='100', label=0, A=1, cohorts=None):
    sid = sid or train_sid()
    return {'subject_id': sid, 'hadm_id': hid, 'split': 'train', 'fold': m.patient_fold(sid),
            'cohorts': cohorts or ['all_4237', 'main_3556', 'base_2749'],
            'features': {'L': 4, 'A': A, 'C': 1, 'E': 0, 'lab_creatinine_last48': 1.,
                         'lab_hemoglobin_last48': None, 'lab_bicarbonate_last48': 25.,
                         'med_systemic_steroid_observed48': None},
            'labels': {'readmission': label, 'mortality': label},
            'quality': {'readmission_status': 'positive' if label == 1 else 'no_observed_return',
                        'mortality_status': 'positive' if label == 1 else 'no_linked_death',
                        'no_observed_completed_prior_encounter': True},
            'extension_quality': {'meds': {'systemic_steroid': {'source_observed': False}},
                                  'icu_scope': {'has_icu_overlap': False}}}


class PublicationCohortTests(unittest.TestCase):
    def test_exact_rule_interior_and_boundary(self):
        timestamp = datetime(2115, 6, 1)
        self.assertEqual(m.horizon_category(timestamp, 2115, (2016, 2020)), m.INTERIOR)
        self.assertEqual(m.horizon_category(timestamp, 2115, (2017, 2021)), 'possible_horizon_year_2022_or_after')

    def test_thirty_day_horizon_crosses_year_before_rule(self):
        self.assertEqual(m.horizon_category(datetime(2115, 12, 1), 2115, (2016, 2020)), m.INTERIOR)
        self.assertNotEqual(m.horizon_category(datetime(2115, 12, 2), 2115, (2016, 2020)), m.INTERIOR)

    def test_after_release_and_missing_anchor_are_excluded(self):
        self.assertEqual(m.horizon_category(datetime(2115, 1, 1), 2115, (2024, 2026)), 'earliest_possible_horizon_year_after_2022')
        self.assertEqual(m.horizon_category(datetime(2115, 1, 1), None, (2014, 2016)), 'unknown_anchor_year')
        self.assertEqual(m.horizon_category(None, 2115, (2014, 2016)), 'unknown_anchor_year')

    def test_outcome_independence_for_positive_negative_unknown(self):
        r = row()
        adm = {r['hadm_id']: (r['subject_id'], datetime(2115, 1, 1))}
        pat = {r['subject_id']: (2115, (2014, 2016))}
        flags = []
        for label in (0, 1, None):
            x = copy.deepcopy(r)
            x['labels'] = {'readmission': label, 'mortality': label}
            got = m.enrich([x], adm, pat)[0]['quality']
            flags.append((got['publication_horizon_interior'], got['publication_first_interior_main']))
        self.assertEqual(flags, [(True, True)] * 3)

    def test_outcome_independence_at_right_edge(self):
        r = row()
        adm = {r['hadm_id']: (r['subject_id'], datetime(2115, 1, 1))}
        pat = {r['subject_id']: (2115, (2019, 2021))}
        for label in (0, 1, None):
            r['labels'] = {'readmission': label, 'mortality': label}
            enriched = m.enrich([r], adm, pat)[0]
            self.assertFalse(enriched['quality']['publication_horizon_interior'])
            self.assertFalse(enriched['quality']['publication_first_interior_main'])

    def test_first_index_does_not_skip_missing_label_or_A(self):
        first = row(hid='100', label=None, A=None)
        second = row(sid=first['subject_id'], hid='200', label=1, A=1)
        adm = {'100': (first['subject_id'], datetime(2115, 1, 1)),
               '200': (first['subject_id'], datetime(2115, 2, 1))}
        enriched = m.enrich([second, first], adm, {first['subject_id']: (2115, (2014, 2016))})
        self.assertEqual([r['quality']['publication_first_interior_main'] for r in enriched], [False, True])

    def test_first_tie_is_lexical_hadm_and_main_only(self):
        first = row(hid='100')
        other = row(sid=first['subject_id'], hid='001', cohorts=['all_4237'])
        second = row(sid=first['subject_id'], hid='200')
        adm = {r['hadm_id']: (r['subject_id'], datetime(2115, 1, 1)) for r in [first, other, second]}
        enriched = m.enrich([second, other, first], adm, {first['subject_id']: (2115, (2014, 2016))})
        self.assertEqual([r['quality']['publication_first_interior_main'] for r in enriched], [False, False, True])

    def test_source_payload_unchanged_and_not_modified_in_place(self):
        r = row()
        old = copy.deepcopy(r)
        got = m.enrich([r], {r['hadm_id']: (r['subject_id'], datetime(2115, 1, 1))},
                       {r['subject_id']: (2115, (2014, 2016))})[0]
        self.assertEqual(r, old)
        self.assertEqual(got['features'], old['features'])
        self.assertEqual(got['labels'], old['labels'])
        self.assertTrue(set(old['quality']).issubset(got['quality']))

    def test_explicit_test_row_rejected(self):
        r = row()
        r['split'] = 'test'
        with self.assertRaises(ValueError):
            m.validate_rows([r])

    def test_forged_train_hash_rejected(self):
        sid = next(str(i) for i in range(1, 1000) if m.expected_split(str(i)) == 'test')
        with self.assertRaises(ValueError):
            m.validate_rows([row(sid=sid)])

    def test_fold_change_rejected(self):
        r = row()
        r['fold'] = (r['fold'] + 1) % 5
        with self.assertRaises(ValueError):
            m.validate_rows([r])

    def test_duplicate_index_rejected(self):
        r = row()
        with self.assertRaises(ValueError):
            m.validate_rows([r, copy.deepcopy(r)])

    def test_raw_subject_mismatch_and_missing_metadata_rejected(self):
        r = row()
        with self.assertRaises(ValueError):
            m.enrich([r], {}, {})
        with self.assertRaises(ValueError):
            m.enrich([r], {r['hadm_id']: ('wrong', datetime(2115, 1, 1))},
                     {r['subject_id']: (2115, (2014, 2016))})

    def test_reenrichment_refused(self):
        r = row()
        r['quality']['publication_horizon_interior'] = True
        with self.assertRaises(ValueError):
            m.enrich([r], {r['hadm_id']: (r['subject_id'], datetime(2115, 1, 1))},
                     {r['subject_id']: (2115, (2014, 2016))})

    def test_table1_descriptors_do_not_become_model_features(self):
        r = row()
        got = m.enrich([r], {r['hadm_id']: (r['subject_id'], datetime(2117, 1, 1), 'OBSERVATION ADMIT', 'HOME')},
                       {r['subject_id']: (2115, (2012, 2014), 91, 'F')})[0]
        q = got['quality']
        self.assertEqual(q['publication_discharge_age'], 93)
        self.assertTrue(q['publication_anchor_age_topcoded_over_89'])
        self.assertEqual(q['publication_index_estimated_real_year_interval'], [2013, 2017])
        self.assertEqual(got['features'], r['features'])
        described = m.describe_rows([got])
        self.assertEqual(described['gender_counts'], {'F': 1})
        self.assertEqual(described['numeric']['estimated_discharge_age']['median'], 93)

    def test_unknown_labels_not_negative_and_missing_A_not_zero(self):
        r = row(label=None, A=None)
        got = m.enrich([r], {r['hadm_id']: (r['subject_id'], datetime(2115, 1, 1))},
                       {r['subject_id']: (2115, (2014, 2016))})
        counts = m.sample_counts(got, 'readmission')
        self.assertEqual((counts['unknown_indexes'], counts['negative_indexes']), (1, 0))
        self.assertEqual(m.source_counts(got)['A_missing'], 1)
        self.assertEqual(m.model_census(got, 'readmission')['all_four_primary_complete_known_outcome']['indexes'], 0)

    def test_public_summary_contains_no_patient_keys_or_dates(self):
        r = row()
        got = m.enrich([r], {r['hadm_id']: (r['subject_id'], datetime(2115, 1, 1))},
                       {r['subject_id']: (2115, (2014, 2016))})
        text = json.dumps(m.public_summary(got))
        self.assertNotIn('subject_id', text)
        self.assertNotIn('"hadm_id"', text)
        self.assertNotIn('2115-01-01', text)
        self.assertFalse(m.public_summary(got)['complete_followup_proven'])

    def test_metadata_scan_filters_needed_keys_and_preserves_files(self):
        r = row()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'hosp').mkdir()
            admission_path = root / 'hosp' / 'admissions.csv.gz'
            patient_path = root / 'hosp' / 'patients.csv'
            with gzip.open(admission_path, 'wt', encoding='utf-8', newline='') as handle:
                w = csv.writer(handle)
                w.writerow(['subject_id', 'hadm_id', 'dischtime', 'admission_type', 'discharge_location'])
                w.writerow([r['subject_id'], r['hadm_id'], '2115-01-01 08:00:00', 'EW EMER.', 'HOME'])
                w.writerow(['unrelated', 'unrelated', '2115-01-01 08:00:00', 'OTHER', 'HOME'])
            with patient_path.open('w', encoding='utf-8', newline='') as handle:
                w = csv.writer(handle)
                w.writerow(['subject_id', 'anchor_year', 'anchor_year_group', 'anchor_age', 'gender'])
                w.writerow([r['subject_id'], '2115', '2014–2016', '61', 'F'])
                w.writerow(['unrelated', '2115', '2014-2016', '50', 'M'])
            before = {p.name: p.read_bytes() for p in (admission_path, patient_path)}
            adm, pat, sources = m.read_metadata([r], root)
            self.assertEqual(set(adm), {r['hadm_id']})
            self.assertEqual(set(pat), {r['subject_id']})
            self.assertEqual(pat[r['subject_id']], (2115, (2014, 2016), 61, 'F'))
            self.assertEqual(before, {p.name: p.read_bytes() for p in (admission_path, patient_path)})
            self.assertTrue(all('sha256' in value for value in sources.values()))

    def test_source_fingerprint_change_blocks(self):
        from unittest.mock import patch
        r = row()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'hosp').mkdir()
            (root / 'hosp' / 'admissions.csv').write_text('subject_id,hadm_id,dischtime,admission_type,discharge_location\n', encoding='utf-8')
            (root / 'hosp' / 'patients.csv').write_text('subject_id,anchor_year,anchor_year_group,anchor_age,gender\n', encoding='utf-8')
            with patch.object(m, 'fingerprint', side_effect=[{'v': 1}, {'v': 1}, {'v': 2}, {'v': 1}]):
                with self.assertRaises(ValueError):
                    m.read_metadata([r], root)

    def test_quantile_and_boolean_not_numeric(self):
        got = m.describe_numeric([1., 2., 3., 4., None, True], 6)
        self.assertEqual(got, {'observed': 4, 'missing': 2, 'median': 2.5, 'q25': 1.75, 'q75': 3.25})


if __name__ == '__main__':
    unittest.main()
