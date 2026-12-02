"""Synthetic driver integration checks; no source patients or real model fits."""
import copy
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import run_training_cv as driver
from cv_preprocessing import LACE_FEATURES, LAB_FEATURES, MED_FEATURE
from training_census import counts, expected_split, patient_fold, read_training


OUTCOME = 'readmission'


def fake_prevalence_fit(x_development, labels, x_validation, **settings):
    """A deterministic fit substitute exposes exactly the fold labels used."""
    probability = sum(labels) / len(labels)
    return [probability] * len(x_validation), {
        'converged': True, 'iterations': 1,
        'synthetic_development_prevalence': probability,
        'synthetic_fit_settings': settings,
    }


class TrainingCVDriverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        groups = {fold: [] for fold in range(5)}
        candidate = 1
        while any(len(values) < 3 for values in groups.values()):
            sid = str(candidate)
            if expected_split(sid) == 'train':
                fold = patient_fold(sid)
                if len(groups[fold]) < 3:
                    groups[fold].append(sid)
            candidate += 1
        rows = []
        for fold, people in groups.items():
            for index in range(6):
                sid = people[index // 2]
                # Different fold prevalences make a full-sample null detectable.
                label = int(index < fold + 1)
                feature = {'L': index + 1, 'A': 1, 'C': index % 3, 'E': index % 2,
                           LAB_FEATURES[0]: None if index == 0 else 0.5 + index,
                           LAB_FEATURES[1]: 9.0 + index,
                           LAB_FEATURES[2]: 18.0 + index,
                           MED_FEATURE: index % 2}
                rows.append({'subject_id': sid, 'hadm_id': str(700000 + fold * 100 + index),
                             'split': 'train', 'fold': fold, 'cohorts': ['main_3556'],
                             'features': feature,
                             'labels': {OUTCOME: label, 'mortality': label},
                             'extension_quality': {
                                 'meds': {'systemic_steroid': {'source_observed': True}},
                                 'icu_scope': {'has_icu_overlap': False}}})
        # Input order intentionally differs from fold order.
        cls.synthetic_rows = rows[::2] + rows[1::2]

    def rows(self):
        return copy.deepcopy(self.synthetic_rows)

    @staticmethod
    def specification():
        return {'fit': {'C': 1, 'max_iter': 200, 'tol': 1e-8},
                'families': {'all_training': [
                    {'name': 'LACE', 'features': list(LACE_FEATURES)},
                    {'name': 'LACE_LAB3', 'features': list(LACE_FEATURES + LAB_FEATURES)}]},
                'outcomes': [OUTCOME],
                'evaluation': {'paired_uncertainty': {'seed': 20261128}}}

    @staticmethod
    def feasibility(rows):
        return {'overall': counts(rows, OUTCOME), 'eligible_for_modeling': True,
                'stop_reasons': []}

    def fit(self, rows, directory, features=None, name='LACE'):
        return driver.fit_one(rows,
                              {'name': name, 'features': list(features or LACE_FEATURES)},
                              'all_training', OUTCOME, self.feasibility(rows),
                              Path(directory), self.specification())

    def test_fit_one_scores_each_index_once_and_null_uses_other_patient_folds(self):
        rows = self.rows()
        untouched = copy.deepcopy(rows)
        with tempfile.TemporaryDirectory() as temporary:
            with mock.patch.object(driver, 'fit_predict', side_effect=fake_prevalence_fit) as fit:
                result, probability, null = self.fit(rows, temporary)
            self.assertEqual(fit.call_count, 5)
            self.assertEqual(result['status'], 'evaluated_oof')
            self.assertEqual(result['n_folds_fitted'], 5)
            self.assertFalse(result['original_test_scored'])
            expected = []
            for row in rows:
                other = [r['labels'][OUTCOME] for r in rows if r['fold'] != row['fold']]
                expected.append(sum(other) / len(other))
            self.assertEqual(null, expected)
            self.assertEqual(probability, expected)
            self.assertGreater(len(set(null)), 1)
            self.assertNotEqual(null, [0.5] * len(rows))
            self.assertAlmostEqual(result['metrics']['brier'],
                                   result['metrics']['brier_null_fold_training_prevalence'])
            self.assertEqual(result['metrics']['fold_null_check'],
                             'independently checked against other-fold event rates')
            path = Path(temporary) / 'private' / 'all_training__readmission__LACE_oof_predictions.csv'
            with path.open(newline='', encoding='utf-8') as stream:
                saved = list(csv.DictReader(stream))
            self.assertEqual(len(saved), len(rows))
            self.assertEqual([r['hadm_id'] for r in saved], [r['hadm_id'] for r in rows])
            self.assertEqual(len({r['hadm_id'] for r in saved}), len(rows))
            self.assertEqual({r['split'] for r in saved}, {'train'})
            for source, record, expected_null in zip(rows, saved, null):
                self.assertEqual(int(record['fold']), source['fold'])
                self.assertAlmostEqual(float(record['fold_development_prevalence']), expected_null)
            model_path = path.with_name('all_training__readmission__LACE_fold_models.json')
            models = json.loads(model_path.read_text(encoding='utf-8'))['fold_models']
            self.assertEqual(len(models), 5)
            for item in models:
                self.assertEqual(item['solver']['synthetic_fit_settings'], self.specification()['fit'])
            self.assertEqual(result['sample_membership_fold_sha256'], driver.membership_hash(rows))
        self.assertEqual(rows, untouched)

    def test_fit_one_rejects_original_reserved_row_before_solver(self):
        rows = self.rows()
        rows[0]['split'] = 'test'
        with tempfile.TemporaryDirectory() as temporary:
            with mock.patch.object(driver, 'fit_predict') as fit:
                with self.assertRaises(ValueError):
                    self.fit(rows, temporary)
                fit.assert_not_called()
            self.assertFalse(list(Path(temporary).rglob('*_oof_predictions.csv')))

    def test_all_missing_development_laboratory_is_a_reported_block_not_a_fit(self):
        rows = self.rows()
        for row in rows:
            row['features'][LAB_FEATURES[0]] = None
        with tempfile.TemporaryDirectory() as temporary:
            with mock.patch.object(driver, 'fit_predict') as fit:
                result, probability, null = self.fit(rows, temporary,
                                                     LACE_FEATURES + LAB_FEATURES, 'LACE_LAB3')
                fit.assert_not_called()
            self.assertEqual(result['status'], 'blocked_preprocessing')
            self.assertEqual(result['reason'], 'all_missing_development_feature')
            self.assertEqual(result['feature'], LAB_FEATURES[0])
            self.assertIsNone(probability)
            self.assertIsNone(null)

    def test_constant_medication_in_development_is_a_reported_block(self):
        rows = self.rows()
        for row in rows:
            row['features'][MED_FEATURE] = 1
        with tempfile.TemporaryDirectory() as temporary:
            with mock.patch.object(driver, 'fit_predict') as fit:
                result, probability, null = self.fit(
                    rows, temporary, LACE_FEATURES + LAB_FEATURES + (MED_FEATURE,),
                    'LACE_LAB3_STEROID')
                fit.assert_not_called()
            self.assertEqual(result['status'], 'blocked_preprocessing')
            self.assertEqual(result['reason'], 'constant_medication_feature')
            self.assertEqual(result['feature'], MED_FEATURE)
            self.assertIsNone(probability)
            self.assertIsNone(null)

    def test_nonconvergence_raises_without_producing_successful_predictions(self):
        rows = self.rows()
        def not_converged(x_development, labels, x_validation, **settings):
            return [0.5] * len(x_validation), {'converged': False, 'iterations': 200}
        with tempfile.TemporaryDirectory() as temporary:
            with mock.patch.object(driver, 'fit_predict', side_effect=not_converged) as fit:
                with self.assertRaises(ArithmeticError):
                    self.fit(rows, temporary)
                self.assertEqual(fit.call_count, 1)
            self.assertFalse(list(Path(temporary).rglob('*_oof_predictions.csv')))
            self.assertFalse(list(Path(temporary).rglob('*_fold_models.json')))

    def test_same_family_models_use_identical_order_membership_folds_and_null(self):
        rows = self.rows()
        untouched = copy.deepcopy(rows)
        spec = self.specification()
        selected = driver.sample(rows, 'all_training', OUTCOME)
        profile = {'families': {'all_training': {OUTCOME: self.feasibility(selected)}}}
        fitted_results = []
        original_fit_one = driver.fit_one
        def capture(*args, **kwargs):
            result = original_fit_one(*args, **kwargs)
            fitted_results.append((copy.deepcopy(args[0]), result))
            return result
        with tempfile.TemporaryDirectory() as temporary:
            with mock.patch.object(driver, 'fit_predict', side_effect=fake_prevalence_fit), \
                 mock.patch.object(driver, 'fit_one', side_effect=capture), \
                 mock.patch.object(driver, 'paired_cluster_bootstrap',
                                   return_value={'synthetic_pair_checked': True}) as bootstrap:
                models, pairs = driver.modeling(rows, Path(temporary), spec, profile,
                                                lambda name, state: None)
            self.assertEqual(len(models), 2)
            self.assertEqual(len(pairs), 1)
            self.assertEqual(bootstrap.call_count, 1)
            a_rows, (a_result, _, a_null) = fitted_results[0]
            b_rows, (b_result, _, b_null) = fitted_results[1]
            self.assertEqual([r['hadm_id'] for r in a_rows],
                             [r['hadm_id'] for r in b_rows])
            self.assertEqual([r['fold'] for r in a_rows], [r['fold'] for r in b_rows])
            self.assertEqual(a_result['sample_membership_fold_sha256'],
                             b_result['sample_membership_fold_sha256'])
            self.assertEqual(a_null, b_null)
            self.assertEqual(pairs[0]['same_sample_fold_sha256'], driver.membership_hash(selected))
            self.assertEqual(pairs[0]['status'], 'paired_oof_evaluated')
            args = bootstrap.call_args
            self.assertEqual([r['hadm_id'] for r in args.args[0]],
                             [r['hadm_id'] for r in selected])
            self.assertEqual(args.kwargs, {'replicates': 500, 'seed': 20261128})
        self.assertEqual(rows, untouched)

    def test_feasibility_stop_precedes_any_feature_design_or_solver(self):
        rows = self.rows()
        feasible = self.feasibility(rows)
        feasible.update(eligible_for_modeling=False,
                        stop_reasons=['fold0:development_positive_people_below_policy'])
        for row in rows:
            row['features'] = {}  # A blocked cohort must never reach X construction.
        with tempfile.TemporaryDirectory() as temporary:
            with mock.patch.object(driver, 'feature_gate') as design, \
                 mock.patch.object(driver, 'fit_predict') as fit:
                result, probability, null = driver.fit_one(
                    rows, {'name': 'LACE', 'features': list(LACE_FEATURES)},
                    'all_training', OUTCOME, feasible, Path(temporary), self.specification())
            design.assert_not_called()
            fit.assert_not_called()
            self.assertEqual(result['status'], 'blocked_feasibility')
            self.assertEqual(result['reasons'], feasible['stop_reasons'])
            self.assertIsNone(probability)
            self.assertIsNone(null)

    def test_read_training_filters_reserved_sentinel_before_features_or_labels(self):
        rows = self.rows()
        with tempfile.TemporaryDirectory() as temporary:
            source_run = Path(temporary)
            private = source_run / 'private'
            private.mkdir()
            source = private / 'extended_feature_rows.jsonl'
            # This test sentinel intentionally has no features, labels, IDs or fold.
            # Accessing any of them before rejecting split=test would fail.
            body = '\n'.join(json.dumps(r) for r in rows + [{'split': 'test'}]) + '\n'
            source.write_text(body, encoding='utf-8')
            feature_sha = hashlib.sha256(source.read_bytes()).hexdigest()
            (source_run / 'run_status.json').write_text(json.dumps({
                'status': 'completed', 'revision': 'medication_refinement_v002',
                'run_id': 'synthetic_source_only',
                'outputs_sha256': {'private/extended_feature_rows.jsonl': feature_sha}}))
            (source_run / '06_independent_quality_review.json').write_text(json.dumps({
                'status': 'passed', 'labels_splits_cohorts_original_features_unchanged': True}))
            loaded, provenance = read_training(source_run)
            self.assertEqual(loaded, rows)
            self.assertEqual(provenance['original_reserved_rows_filtered_before_census_or_model'], 1)
            self.assertEqual(provenance['train_rows'], len(rows))
            self.assertEqual(provenance['source_feature_sha256'], feature_sha)
            self.assertFalse(provenance['heldout_predictions_produced'])


if __name__ == '__main__':
    unittest.main()
