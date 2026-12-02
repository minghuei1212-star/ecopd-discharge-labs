"""Synthetic invariants for cluster re-fitting; never accesses clinical data."""
import copy
import hashlib
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest import mock

import numpy as np
import publication_refit_core as core
import run_publication_validation as driver
from portable_lr import fit_predict as reference_fit
from cv_evaluation_reference import calibration_estimates as reference_calibration


def synthetic_rows():
    groups = {fold: [] for fold in range(5)}
    candidate = 1
    while any(len(g) < 8 for g in groups.values()):
        sid = str(candidate)
        if core.original_split(sid) == 'train':
            fold = core._hashfold(sid)
            if len(groups[fold]) < 8:
                groups[fold].append(sid)
        candidate += 1
    rows = []
    for fold, people in groups.items():
        for person_index, sid in enumerate(people):
            for index in range(3):
                y = (index+person_index) % 2
                rows.append({'subject_id': sid, 'hadm_id': str(100000+len(rows)),
                             'split': 'train', 'fold': fold,
                             'cohorts': ['main_3556', 'base_2749', 'all_4237'],
                             'features': {'L': 1+index+person_index % 3, 'A': (index+1) % 2,
                                          'C': person_index % 4, 'E': index % 3,
                                          core.LABS[0]: None if (index+person_index) % 5 == 0 else .5+person_index/3+index,
                                          core.LABS[1]: 8.+person_index/2+index,
                                          core.LABS[2]: None if index == 0 else 20.+person_index+index},
                             'labels': {'readmission': y, 'mortality': y},
                             'quality': {'publication_horizon_interior': True,
                                         'publication_first_interior_main': index == 0}})
    return rows


class PublicationValidationTests(unittest.TestCase):
    def setUp(self):
        self.rows = synthetic_rows()

    def test_weighted_median_matches_even_frequency_expansion_and_zero_exclusion(self):
        self.assertEqual(core.weighted_median([1., 9.], [1, 1]), 5.)
        self.assertEqual(core.weighted_median([1., 9., 999.], [1, 3, 0]), 9.)
        for seed in range(10):
            rng = random.Random(seed)
            values = [rng.randrange(30) for _ in range(8)]
            weights = [rng.randrange(4) for _ in values]
            expanded = [v for v, w in zip(values, weights) for _ in range(w)]
            from statistics import median
            self.assertEqual(core.weighted_median(values, weights), median(expanded))

    def test_weighted_median_missing_is_development_only(self):
        self.assertEqual(core.weighted_median([None, 1., 9.], [8, 1, 1]), 5.)
        with self.assertRaises(core.AnalysisBlocked):
            core.weighted_median([None, 2.], [1, 0])

    def test_numpy_solver_matches_expanded_reference_objective_predictions_and_scale(self):
        for seed in range(6):
            rng = random.Random(seed)
            x = [[rng.gauss(0, 1), rng.randrange(4), 1., rng.gauss(4, 1)] for _ in range(24)]
            y = [i % 2 for i in range(24)]
            w = [0 if i % 7 == 0 else 1+i % 3 for i in range(24)]
            v = [[-2, 1, 1, 3], [1, 3, 1, 5], [0, 0, 1, 4]]
            expanded_x = [line for line, weight in zip(x, w) for _ in range(weight)]
            expanded_y = [label for label, weight in zip(y, w) for _ in range(weight)]
            actual, fit = core.weighted_fit_predict(x, y, v, w)
            expected, reference = reference_fit(expanded_x, expanded_y, v, C=1, max_iter=200, tol=1e-8)
            self.assertTrue(reference['converged'])
            np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-8)
            np.testing.assert_allclose(fit['means'], reference['means'], atol=1e-12)
            np.testing.assert_allclose(fit['scales'], reference['scales'], atol=1e-12)
            self.assertAlmostEqual(fit['objective'], reference['objective'], places=8)
            np.testing.assert_allclose(fit['coefficients_standardized'], reference['coefficients_standardized'], atol=2e-8)

    def test_portable_small_linear_solver_satisfies_equations_without_numpy_linalg(self):
        matrix = np.array([[4., 1., 2.], [1., 5., .5], [2., .5, 6.]])
        vector = np.array([2., -1., 5.])
        solution = core.solve_small(matrix, vector)
        np.testing.assert_allclose(matrix @ solution, vector, atol=1e-12)
        from portable_lr import _solve
        np.testing.assert_array_equal(solution, _solve(matrix.tolist(), vector.tolist()))

    def test_ridge_and_calibration_never_call_numpy_linalg_solve(self):
        import ast
        tree = ast.parse(Path(core.__file__).read_text(encoding='utf-8'))
        # Do not getattr/mock NumPy's lazy linalg module on the broken Windows
        # installation: attribute lookup itself can initialize the failing DLL.
        forbidden = [node for node in ast.walk(tree) if isinstance(node, ast.Attribute)
                     and node.attr == 'linalg' and isinstance(node.value, ast.Name)
                     and node.value.id == 'np']
        self.assertEqual(forbidden, [])
        probability, fit = core.weighted_fit_predict([[-2.], [-1.], [.5], [1.], [2.], [3.]],
                                                     [0, 1, 0, 1, 0, 1], [[0.], [1.]], [1]*6)
        cal = core.weighted_calibration([0, 1, 0, 1, 0, 1], [.1, .3, .4, .25, .3, .6], [1]*6)
        self.assertTrue(fit['converged'])
        self.assertEqual(len(probability), 2)
        self.assertEqual(cal['calibration_status'], 'estimated')

    def test_direct_einsum_hessian_matches_python_weighted_crossproducts(self):
        import math
        rng = random.Random(42)
        matrix = np.array([[1.]+[rng.gauss(0, 2) for _ in range(5)] for _ in range(23)])
        curvature = np.array([rng.random() for _ in range(23)])
        actual = core.weighted_hessian(matrix, curvature)
        expected = [[math.fsum(float(curvature[i])*float(matrix[i, j])*float(matrix[i, k])
                               for i in range(len(matrix))) for k in range(matrix.shape[1])]
                    for j in range(matrix.shape[1])]
        for j in range(matrix.shape[1]):
            for k in range(matrix.shape[1]):
                self.assertTrue(math.isclose(float(actual[j, k]), expected[j][k], abs_tol=1e-12, rel_tol=1e-12))

    def test_large_n2500_p10_fit_and_direct_products_match_portable_reference(self):
        import ast
        import math
        tree = ast.parse(Path(core.__file__).read_text(encoding='utf-8'))
        self.assertFalse(any(isinstance(node, ast.MatMult) for node in ast.walk(tree)))
        self.assertFalse(any(isinstance(node, ast.Attribute) and node.attr in ('dot', 'matmul', 'linalg')
                             and isinstance(node.value, ast.Name) and node.value.id == 'np'
                             for node in ast.walk(tree)))
        rng = random.Random(250010)
        x = [[rng.gauss(0, 1) for _ in range(10)] for _ in range(2500)]
        y = [int(rng.random() < .2+.1*(line[0] > 0)) for line in x]
        validation = [[rng.gauss(0, 1) for _ in range(10)] for _ in range(12)]
        expected, reference = reference_fit(x, y, validation, C=1, max_iter=200, tol=1e-8)
        actual, fitted = core.weighted_fit_predict(x, y, validation, [1]*len(x))
        self.assertTrue(reference['converged'])
        self.assertTrue(fitted['converged'])
        for a, b in zip(actual, expected):
            self.assertTrue(math.isclose(float(a), b, abs_tol=1e-8, rel_tol=1e-8))
        self.assertAlmostEqual(fitted['objective'], reference['objective'], places=8)
        matrix, beta = np.array(x), np.arange(10, dtype=float)/10
        products = core.matvec(matrix, beta)
        for index in (0, 1000, 2499):
            self.assertTrue(math.isclose(float(products[index]), math.fsum(a*float(b) for a, b in zip(x[index], beta)), abs_tol=1e-12, rel_tol=1e-12))
        residual = np.array([rng.gauss(0, 1) for _ in x])
        gradient = core.crossvec(matrix, residual)
        for column in range(10):
            self.assertTrue(math.isclose(float(gradient[column]), math.fsum(x[i][column]*float(residual[i]) for i in range(len(x))), abs_tol=1e-10, rel_tol=1e-10))

    def test_weight_normalization_would_change_ridge_and_is_not_used(self):
        x = [[-3], [-1], [.2], [1], [2], [4]]
        y = [0, 1, 0, 0, 1, 1]
        a, _ = core.weighted_fit_predict(x, y, x, [1]*6)
        b, _ = core.weighted_fit_predict(x, y, x, [5]*6)
        self.assertGreater(float(np.max(np.abs(a-b))), .01)

    def test_patient_cluster_draw_reuses_identical_frequency_across_encounters(self):
        weights = core.cluster_weights(self.rows, random.Random(4))
        seen = {}
        for row, weight in zip(self.rows, weights):
            sid = row['subject_id']
            self.assertEqual(seen.setdefault(sid, weight), weight)
        self.assertEqual(sum(seen.values()), len(seen))
        self.assertTrue(any(weight > 1 for weight in seen.values()))
        self.assertTrue(any(weight == 0 for weight in seen.values()))

    def test_fold_design_excludes_zero_weight_people_and_preserves_patient_fold(self):
        weights = core.cluster_weights(self.rows, random.Random(6))
        for fold in range(5):
            design = core.fold_design(self.rows, fold, 'LACE_LAB3', weights)
            dev, val = design['development'], design['validation']
            self.assertTrue(all(weights[i] > 0 for i in list(dev)+list(val)))
            self.assertFalse({self.rows[i]['subject_id'] for i in dev} & {self.rows[i]['subject_id'] for i in val})
            self.assertTrue(all(core._hashfold(self.rows[i]['subject_id']) == fold for i in val))

    def test_held_fold_labs_never_change_development_medians_or_fits(self):
        weights = np.ones(len(self.rows), dtype=int)
        before = core.fold_design(self.rows, 0, 'LACE_LAB3', weights)
        changed = copy.deepcopy(self.rows)
        for row in changed:
            if row['fold'] == 0:
                for name in core.LABS:
                    row['features'][name] = 999999.
        after = core.fold_design(changed, 0, 'LACE_LAB3', weights)
        self.assertEqual(before['medians'], after['medians'])
        np.testing.assert_array_equal(before['x_development'], after['x_development'])

    def test_bootstrap_weighted_medians_recomputed_instead_of_full_sample_reuse(self):
        one = np.ones(len(self.rows), dtype=int)
        weighted = np.array([10 if r['features']['C'] == 3 else 1 for r in self.rows])
        a = core.fold_design(self.rows, 0, 'LACE_LAB3', one)
        b = core.fold_design(self.rows, 0, 'LACE_LAB3', weighted)
        self.assertNotEqual(a['medians'][core.LABS[0]], b['medians'][core.LABS[0]])

    def test_four_design_models_have_exact_decomposition_columns(self):
        weights = np.ones(len(self.rows), dtype=int)
        expected = {'LACE': 4, 'LACE_MISSING3': 7, 'LACE_VALUES3': 7, 'LACE_LAB3': 10}
        for model, width in expected.items():
            design = core.fold_design(self.rows, 0, model, weights)
            self.assertEqual(len(design['columns']), width)
            self.assertEqual(design['x_development'].shape[1], width)
            self.assertEqual(bool(design['medians']), model in ('LACE_VALUES3', 'LACE_LAB3'))

    def test_bootstrap_rebuilds_all_twenty_fits_and_applies_shared_null_weights(self):
        weights = core.cluster_weights(self.rows, random.Random(6))
        calls = []
        def fake_fit(x, y, v, w):
            calls.append((x.copy(), list(y), list(w)))
            return np.full(len(v), np.dot(y, w)/sum(w)), {'converged': True}
        with mock.patch.object(core, 'weighted_fit_predict', side_effect=fake_fit):
            fitted = core.fit_oof(self.rows, 'readmission', weights)
        self.assertEqual(len(calls), 20)
        labels = np.array([r['labels']['readmission'] for r in self.rows])
        for model in core.MODELS:
            for i, row in enumerate(self.rows):
                if not weights[i]:
                    continue
                dev = np.array([r['fold'] != row['fold'] for r in self.rows])
                expected = np.dot(labels[dev], weights[dev])/weights[dev].sum()
                self.assertAlmostEqual(fitted['predictions'][model][i], expected)
            self.assertAlmostEqual(fitted['models'][model]['brier'], fitted['models'][model]['brier_null_fold_training_prevalence'])

    def test_nonshared_patient_weight_is_rejected(self):
        weights = np.ones(len(self.rows), dtype=int)
        weights[0] = 2
        with self.assertRaisesRegex(ValueError, 'differs across encounters'):
            core.fit_oof(self.rows, 'readmission', weights)

    def test_reserved_row_rejected_before_identifiers_features_or_solver(self):
        with mock.patch.object(core, 'weighted_fit_predict') as fit:
            with self.assertRaises(ValueError):
                core.fit_oof([{'split': 'test'}], 'readmission')
            fit.assert_not_called()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'source.jsonl'
            path.write_text(json.dumps({'split': 'test'})+'\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                driver.read_input(path, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_input_hash_and_original_split_hash_are_verified(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'source.jsonl'
            path.write_text('\n'.join(json.dumps(r) for r in self.rows)+'\n', encoding='utf-8')
            self.assertEqual(len(driver.read_input(path, hashlib.sha256(path.read_bytes()).hexdigest())), len(self.rows))
            with self.assertRaises(ValueError):
                driver.read_input(path, '0'*64)
        row = copy.deepcopy(self.rows[0])
        candidate = 1
        while core.original_split(str(candidate)) != 'test':
            candidate += 1
        row['subject_id'] = str(candidate)
        with self.assertRaisesRegex(ValueError, 'split hash'):
            core.validate_rows([row])

    def test_unknown_A_and_unknown_outcome_excluded_before_any_imputation(self):
        changed = copy.deepcopy(self.rows)
        changed[0]['features']['A'] = None
        changed[1]['labels']['readmission'] = None
        selected = core.select_sample(changed, 'readmission', True)
        self.assertEqual(len(selected), len(changed)-2)
        self.assertTrue(all(r['features']['A'] is not None and r['labels']['readmission'] is not None for r in selected))

    def test_interior_is_symmetric_for_both_positive_and_negative(self):
        changed = copy.deepcopy(self.rows)
        changed[0]['quality']['publication_horizon_interior'] = False
        changed[1]['quality']['publication_horizon_interior'] = False
        selected = core.select_sample(changed, 'readmission', True)
        self.assertEqual(len(selected), len(changed)-2)
        self.assertEqual(len(core.select_sample(changed, 'readmission', False)), len(changed))

    def test_first_index_is_not_replaced_after_A_or_outcome_exclusion(self):
        changed = copy.deepcopy(self.rows)
        sid = changed[0]['subject_id']
        changed[0]['features']['A'] = None
        selected = core.select_sample(changed, 'readmission', True, first=True)
        self.assertNotIn(sid, {r['subject_id'] for r in selected})

    def test_fixed_cohort_membership_is_respected(self):
        changed = copy.deepcopy(self.rows)
        changed[0]['cohorts'].remove('base_2749')
        self.assertEqual(len(core.select_sample(changed, 'readmission', True, cohort='base_2749')), len(changed)-1)

    def test_all_missing_development_value_blocks_but_missingness_model_runs(self):
        changed = copy.deepcopy(self.rows)
        for row in changed:
            if row['fold'] != 0:
                row['features'][core.LABS[0]] = None
        weights = np.ones(len(changed), dtype=int)
        with self.assertRaises(core.AnalysisBlocked):
            core.fold_design(changed, 0, 'LACE_LAB3', weights)
        self.assertEqual(core.fold_design(changed, 0, 'LACE_MISSING3', weights)['x_development'].shape[1], 7)

    def test_weighted_calibration_matches_expanded_reference_and_ignores_zero_rows(self):
        y = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
        p = [.1, .3, .4, .25, .3, .6, .65, .8, .7, .9]
        w = [1, 3, 0, 2, 1, 3, 2, 1, 2, 1]
        expected = reference_calibration([label for label, count in zip(y, w) for _ in range(count)],
                                         [score for score, count in zip(p, w) for _ in range(count)])
        actual = core.weighted_calibration(y, p, w)
        self.assertEqual(actual['calibration_status'], 'estimated')
        self.assertAlmostEqual(actual['calibration_slope'], expected['slope'], places=7)
        self.assertAlmostEqual(actual['calibration_intercept'], expected['intercept'], places=7)
        self.assertAlmostEqual(actual['calibration_in_the_large'], expected['calibration_in_the_large'], places=9)

    def test_metrics_ignore_zero_weight_admissions(self):
        result = core.repeated_metrics([0, 1, 1], [.2, .7, 0.], [2, 3, 0])
        self.assertAlmostEqual(result['brier'], (2*.2**2+3*.3**2)/5)
        self.assertEqual(result['auroc'], 1)

    def test_timing_rule_uses_only_elapsed_time_and_does_not_emit_pairs(self):
        samples = {'readmission': self.rows}
        with mock.patch.object(driver, 'bootstrap_replicate', return_value=({'status': 'completed', 'pairs': {'sentinel': 123}}, [])), \
             mock.patch.object(driver, 'perf_counter', side_effect=[0., 19.]):
            plan = driver.timing_plan(samples, 20261128)
        self.assertEqual(plan['chosen_attempted_replicates_per_outcome'], 250)
        self.assertNotIn('sentinel', json.dumps(plan))
        with mock.patch.object(driver, 'bootstrap_replicate', return_value=({'status': 'completed'}, [])), \
             mock.patch.object(driver, 'perf_counter', side_effect=[0., 1.]):
            self.assertEqual(driver.timing_plan(samples, 20261128)['chosen_attempted_replicates_per_outcome'], 500)

    def test_precision_policy_does_not_fill_failed_draws_or_report_small_sample_CIs(self):
        result = core.interval_summary([{'status': 'invalid', 'reason': 'single_class_held_fold'}]*250, 250)
        self.assertFalse(result['valid_fraction_at_least_95pct'])
        self.assertEqual(result['n_valid'], 0)
        self.assertIsNone(result['intervals_95']['LACE_LAB3__minus__LACE']['brier']['lower'])
        self.assertEqual(result['invalid_reasons'], {'single_class_held_fold': 250})

    def test_fixed_pair_list_has_no_values_vs_missing_selection(self):
        self.assertEqual(core.PAIRS, (('LACE', 'LACE_LAB3'), ('LACE', 'LACE_MISSING3'),
                                     ('LACE_MISSING3', 'LACE_LAB3'), ('LACE_VALUES3', 'LACE_LAB3')))

    def test_actual_oof_baseline_and_both_match_reference_solver_in_each_identical_fold(self):
        fitted = core.fit_oof(self.rows, 'readmission')
        weights = np.ones(len(self.rows), dtype=int)
        for model in ('LACE', 'LACE_LAB3'):
            for fold in range(5):
                design = core.fold_design(self.rows, fold, model, weights)
                dev, val = design['development'], design['validation']
                expected, reference = reference_fit(design['x_development'].tolist(),
                                                    [self.rows[i]['labels']['readmission'] for i in dev],
                                                    design['x_validation'].tolist(),
                                                    C=1, max_iter=200, tol=1e-8)
                self.assertTrue(reference['converged'])
                np.testing.assert_allclose(fitted['predictions'][model][val], expected, atol=1e-8, rtol=1e-8)

    def test_day30_sensitivity_excludes_only_flagged_mortality_without_mutating_inputs(self):
        rows = copy.deepcopy(self.rows)
        for index in range(3):
            rows[index]['quality']['mortality_reason'] = 'death_on_30th_calendar_day_date_only'
        untouched = copy.deepcopy(rows)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/'private').mkdir()
            census, results, samples = driver.point_analysis(rows, root, lambda _stage, _state: None)
        self.assertEqual(census['main_interior_mortality_D30_excluded']['mortality']['overall']['indexes'], len(rows)-3)
        self.assertEqual(census['main_interior']['mortality']['overall']['indexes'], len(rows))
        self.assertNotIn('readmission', census['main_interior_mortality_D30_excluded'])
        self.assertEqual(set(results['main_interior_mortality_D30_excluded']['mortality']['models']), {'LACE', 'LACE_LAB3'})
        self.assertEqual(set(samples), {'readmission', 'mortality'})
        self.assertEqual(rows, untouched)


if __name__ == '__main__':
    unittest.main(verbosity=2)
