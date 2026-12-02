"""Synthetic tests for private full-development reference serialization."""
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace

import fit_reference_models as release
from publication_refit_core import MODELS, OUTCOMES, np, weighted_fit_predict

_test_spec = importlib.util.spec_from_file_location('publication_test_fixtures', release.SOURCE_DIRECTORY/'test_publication_validation.py')
_fixtures = importlib.util.module_from_spec(_test_spec)
_test_spec.loader.exec_module(_fixtures)


def assert_numeric_close(actual, expected, *, atol=1e-12, rtol=1e-12):
    """Stdlib numeric comparison; do not import NumPy testing/LAPACK lazily."""
    actual = actual.tolist() if hasattr(actual, 'tolist') else actual
    expected = expected.tolist() if hasattr(expected, 'tolist') else expected
    if isinstance(actual, (list, tuple)) or isinstance(expected, (list, tuple)):
        if not isinstance(actual, (list, tuple)) or not isinstance(expected, (list, tuple)) or len(actual) != len(expected):
            raise AssertionError('Numeric comparison shape mismatch')
        for left, right in zip(actual, expected):
            assert_numeric_close(left, right, atol=atol, rtol=rtol)
    elif not math.isfinite(float(actual)) or not math.isfinite(float(expected)) or abs(float(actual)-float(expected)) > atol+rtol*abs(float(expected)):
        raise AssertionError('Numeric values exceed prespecified tolerance')


class PrivateReferenceTests(unittest.TestCase):
    def setUp(self):
        self.rows = _fixtures.synthetic_rows()

    def test_all_models_serialize_load_and_score_equal_direct_fitted_prediction(self):
        new_rows = [{'features': {'L': 5, 'A': 1, 'C': 2, 'E': 1,
                                  release.LABS[0]: None, release.LABS[1]: 11., release.LABS[2]: None}},
                    {'features': {'L': 2, 'A': 0, 'C': 0, 'E': 3,
                                  release.LABS[0]: .8, release.LABS[1]: 9., release.LABS[2]: 25.}}]
        for outcome in OUTCOMES:
            for model in MODELS:
                artifact = release.fit_reference_model(self.rows, outcome, model, {'synthetic_only': True})
                design, medians, columns = release.fit_design(self.rows, model)
                direct_x = np.array([release.apply_design(row, model, medians) for row in new_rows])
                expected, _fit = weighted_fit_predict(design, [r['labels'][outcome] for r in self.rows], direct_x, np.ones(len(self.rows), dtype=int))
                with tempfile.TemporaryDirectory() as temporary:
                    path = Path(temporary)/'private_model.json'
                    release.write_json(path, artifact)
                    loaded = release.load_reference_model(path)
                    actual = [release.score_reference_row(loaded, row) for row in new_rows]
                assert_numeric_close(actual, expected, atol=1e-12, rtol=1e-12)
                self.assertEqual(loaded['design_columns'], columns)
                self.assertEqual(loaded['preprocessing']['medians'], medians)
                self.assertEqual(loaded['fit']['training_rows_scored'], 0)
                self.assertEqual(loaded['fit']['reserved_test_rows_scored'], 0)
                self.assertFalse(loaded['fit']['apparent_performance_computed'])
                self.assertFalse(loaded['export_allowed'])

    def test_cli_fit_path_passes_empty_validation_matrix_and_never_scores_a_row(self):
        calls = []
        original = release.weighted_fit_predict
        def capture(x, y, v, weights, **kwargs):
            calls.append(v.shape)
            return original(x, y, v, weights, **kwargs)
        with mock.patch.object(release, 'weighted_fit_predict', side_effect=capture), \
             mock.patch.object(release, 'score_reference_row', side_effect=AssertionError('Fit must not score')):
            release.fit_reference_model(self.rows, 'readmission', 'LACE_LAB3', {})
        self.assertEqual(calls, [(0, 10)])

    def test_new_validation_values_cannot_change_serialized_model(self):
        artifact = release.fit_reference_model(self.rows, 'readmission', 'LACE_LAB3', {})
        before = json.dumps(artifact, sort_keys=True)
        row = {'features': {'L': 500, 'A': 0, 'C': 0, 'E': 0,
                            release.LABS[0]: 9999999., release.LABS[1]: 99999., release.LABS[2]: None}}
        release.score_reference_row(artifact, row)
        self.assertEqual(json.dumps(artifact, sort_keys=True), before)
        refit = release.fit_reference_model(self.rows, 'readmission', 'LACE_LAB3', {})
        self.assertEqual(refit, artifact)

    def test_unknown_A_rejected_and_never_imputed_or_coerced(self):
        for model in MODELS:
            artifact = release.fit_reference_model(self.rows, 'readmission', model, {})
            for invalid in (None, 2, '1', True):
                row = {'features': {'L': 1, 'A': invalid, 'C': 0, 'E': 0}}
                with self.assertRaises(ValueError):
                    release.score_reference_row(artifact, row)

    def test_missing_labs_use_stored_medians_and_preimputation_flags(self):
        artifact = release.fit_reference_model(self.rows, 'readmission', 'LACE_LAB3', {})
        row = {'features': {'L': 2, 'A': 1, 'C': 0, 'E': 1}}
        values = release.apply_design(row, 'LACE_LAB3', artifact['preprocessing']['medians'])
        self.assertEqual(values[4:7], [artifact['preprocessing']['medians'][name] for name in release.LABS])
        self.assertEqual(values[7:], [1, 1, 1])
        self.assertTrue(0 <= release.score_reference_row(artifact, row) <= 1)

    def test_private_artifact_has_all_units_formulas_and_exact_design_order(self):
        artifact = release.fit_reference_model(self.rows, 'readmission', 'LACE_LAB3', {})
        self.assertEqual(len(artifact['design_feature_dictionary']), 10)
        self.assertEqual(artifact['source_feature_dictionary'][release.LABS[0]]['unit'], 'mg/dL')
        self.assertEqual(artifact['source_feature_dictionary'][release.LABS[1]]['unit'], 'g/dL')
        self.assertEqual(artifact['source_feature_dictionary'][release.LABS[2]]['unit'], 'mEq/L')
        self.assertIn('logit', artifact['equation']['standardized'])
        self.assertIn('raw', artifact['equation'])
        self.assertEqual(artifact['design_columns'], list(release.LACE)+list(release.LABS)+[name+'__missing' for name in release.LABS])

    def test_new_scoring_row_needs_no_labels_patient_keys_or_split(self):
        artifact = release.fit_reference_model(self.rows, 'mortality', 'LACE', {})
        row = {'features': {'L': 3, 'A': 1, 'C': 1, 'E': 0}}
        self.assertTrue(0 <= release.score_reference_row(artifact, row) <= 1)

    def test_serialized_coefficient_and_width_corruption_refused(self):
        artifact = release.fit_reference_model(self.rows, 'readmission', 'LACE', {})
        corrupt = copy.deepcopy(artifact)
        corrupt['coefficients']['slopes_raw'][0] += .01
        with self.assertRaises(ValueError):
            release.validate_artifact(corrupt)
        corrupt = copy.deepcopy(artifact)
        corrupt['preprocessing']['means'].pop()
        with self.assertRaises(ValueError):
            release.validate_artifact(corrupt)

    def test_all_source_hashes_and_denominators_must_match(self):
        analysis_path = release.SOURCE_DIRECTORY.parent/'02_protocol'/'publication_analysis_spec.template.json'
        plan_path = Path(release.__file__).with_name('reference_fit_plan.template.json')
        analysis = json.loads(analysis_path.read_text(encoding='utf-8'))
        plan = json.loads(plan_path.read_text(encoding='utf-8'))
        # Synthetic-only adaptation to exercise every guard without clinical data.
        input_sha = hashlib.sha256(json.dumps(self.rows, sort_keys=True).encode()).hexdigest()
        analysis['expected_enriched_training_sha256'] = input_sha
        plan['expected_enriched_training_sha256'] = input_sha
        plan['expected_analysis_spec_sha256'] = hashlib.sha256(b'synthetic analysis specification').hexdigest()
        analysis['expected_training_source_rows'] = len(self.rows)
        plan['expected_training_source_rows'] = len(self.rows)
        for outcome in OUTCOMES:
            plan['expected_samples'][outcome] = release.sample_counts(self.rows, outcome)
        hashes = {p.name: release.sha(p) for p in release.SOURCE_DIRECTORY.glob('*.py')}
        selected = release.validate_inputs(self.rows, plan, analysis,
                    plan['expected_enriched_training_sha256'], plan['expected_analysis_spec_sha256'], hashes)
        self.assertEqual(set(selected), set(OUTCOMES))
        for broken in ('input', 'spec', 'code', 'source_count', 'event_count'):
            invalid = copy.deepcopy(plan)
            if broken == 'input':
                invalid['expected_enriched_training_sha256'] = '0'*64
            elif broken == 'spec':
                invalid['expected_analysis_spec_sha256'] = '0'*64
            elif broken == 'code':
                invalid['expected_analysis_source_sha256']['portable_lr.py'] = '0'*64
            elif broken == 'source_count':
                invalid['expected_training_source_rows'] += 1
            else:
                invalid['expected_samples']['readmission']['events'] += 1
            with self.assertRaises(ValueError):
                release.validate_inputs(self.rows, invalid, analysis,
                    plan['expected_enriched_training_sha256'], plan['expected_analysis_spec_sha256'], hashes)

    def test_reference_fit_does_not_mutate_development_rows(self):
        untouched = copy.deepcopy(self.rows)
        for model in MODELS:
            release.fit_reference_model(self.rows, 'readmission', model, {})
        self.assertEqual(self.rows, untouched)

    def test_test_row_is_refused_before_any_reference_solver_call(self):
        with mock.patch.object(release, 'weighted_fit_predict') as fit:
            with self.assertRaises(ValueError):
                release.fit_design([{'split': 'test'}], 'LACE')
            fit.assert_not_called()

    def test_reference_cli_saves_all_eight_and_public_status_has_no_model_parameters(self):
        analysis_path = release.SOURCE_DIRECTORY.parent/'02_protocol'/'publication_analysis_spec.template.json'
        plan_path = Path(release.__file__).with_name('reference_fit_plan.template.json')
        analysis = json.loads(analysis_path.read_text(encoding='utf-8'))
        plan = json.loads(plan_path.read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root/'synthetic_train.jsonl'
            source.write_text('\n'.join(json.dumps(row) for row in self.rows)+'\n', encoding='utf-8')
            source_sha = release.sha(source)
            analysis['expected_training_source_rows'] = len(self.rows)
            analysis['expected_enriched_training_sha256'] = source_sha
            synthetic_analysis = root/'synthetic_analysis.json'
            release.write_json(synthetic_analysis, analysis)
            plan['expected_training_source_rows'] = len(self.rows)
            plan['expected_enriched_training_sha256'] = source_sha
            plan['expected_analysis_spec_sha256'] = release.sha(synthetic_analysis)
            plan['expected_samples'] = {outcome: release.sample_counts(self.rows, outcome) for outcome in OUTCOMES}
            synthetic_plan = root/'synthetic_plan.json'
            release.write_json(synthetic_plan, plan)
            args = SimpleNamespace(input_jsonl=source, expected_input_sha256=source_sha,
                    analysis_spec=synthetic_analysis, reference_plan=synthetic_plan,
                    output_root=root/'runs')
            with mock.patch.object(release, 'score_reference_row', side_effect=AssertionError('Clinical scoring is forbidden')):
                self.assertEqual(release.run(args), 0)
            status_path = next((root/'runs').glob('*/reference_status.json'))
            status = json.loads(status_path.read_text(encoding='utf-8'))
            self.assertEqual(status['status'], 'completed')
            self.assertEqual(status['models_saved'], 8)
            self.assertEqual({(item['outcome'], item['model']) for item in status['models']},
                             {(outcome, model) for outcome in OUTCOMES for model in MODELS})
            self.assertEqual(status['training_rows_scored'], 0)
            self.assertEqual(status['original_test_rows_scored'], 0)
            self.assertFalse(status['apparent_performance_computed'])
            forbidden_keys = {'coefficients', 'medians', 'means', 'population_standard_deviations',
                              'probability', 'subject_id', 'hadm_id', 'auroc', 'brier'}
            def keys(value):
                if isinstance(value, dict):
                    return set(value) | set().union(*(keys(child) for child in value.values()))
                if isinstance(value, list):
                    return set().union(*(keys(child) for child in value))
                return set()
            self.assertFalse(keys(status) & forbidden_keys)
            artifacts = list((status_path.parent/'private').glob('*_reference_model.json'))
            self.assertEqual(len(artifacts), 8)
            for item in status['models']:
                artifact = status_path.parent/item['private_artifact_relative_path']
                self.assertEqual(release.sha(artifact), item['private_artifact_sha256'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
