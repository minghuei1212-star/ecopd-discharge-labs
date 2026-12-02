"""Published worked examples, mathematical bounds and independent-sample guard."""
import math
import unittest
from sample_size_adequacy import (
    maximum_cox_snell, shrinkage_n, independent_binary_requirements,
    assumption_grid, compare_independent_sample,
)


class SampleSizeTests(unittest.TestCase):
    def test_published_chagas_criteria_one_and_three(self):
        r = independent_binary_requirements(24, .174, .288, risk_margin=.05)
        self.assertEqual(r['criterion1_n_ceil'], 623)
        self.assertEqual(r['criterion3_n_ceil'], 221)
        self.assertAlmostEqual(r['criterion1_n_continuous'], 622.3058034960966, places=8)

    def test_published_rounded_chagas_criterion_two_is_not_full_precision(self):
        self.assertAlmostEqual(shrinkage_n(24, .288, .906), 667.4123188600056, places=8)
        self.assertEqual(math.ceil(shrinkage_n(24, .288, .906)), 668)
        r = independent_binary_requirements(24, .174, .288, risk_margin=.05)
        self.assertAlmostEqual(r['criterion2_n_continuous'], 661.0973427261007, places=8)
        self.assertEqual(r['criterion2_n_ceil'], 662)
        self.assertNotEqual(r['criterion2_n_ceil'], 668)

    def test_published_equation_eleven_hypothetical_twenty_parameters(self):
        # Riley section2.3 prints1698; full Eq11 is1698.0374 (nearest1698,
        # strict ceiling1699). Retain the stricter ceiling in this program.
        n = shrinkage_n(20, .1, .9)
        self.assertAlmostEqual(n, 1698.0374031407518, places=8)
        self.assertEqual(round(n), 1698)
        self.assertEqual(math.ceil(n), 1699)

    def test_bernoulli_theoretical_maximum(self):
        self.assertAlmostEqual(maximum_cox_snell(.5), .75)
        self.assertAlmostEqual(maximum_cox_snell(.03), maximum_cox_snell(.97))
        self.assertLess(maximum_cox_snell(.03), maximum_cox_snell(.15))

    def test_grid_is_prespecified_and_bounds_reconcile(self):
        grid = assumption_grid()
        self.assertEqual(len(grid), 36)
        for r in grid:
            self.assertEqual(r['required_n_independent_assumption'],
                max(r[f'criterion{i}_n_ceil'] for i in (1, 2, 3)))
            self.assertGreater(r['maximum_rcs2_at_assumed_pi'], r['anticipated_rcs2_assumption'])
            self.assertTrue(all(math.isfinite(r[f'criterion{i}_n_continuous']) for i in (1, 2, 3)))
            self.assertEqual(r['risk_margin_95pct'], .01 if r['outcome']=='mortality' else .03)

    def test_more_parameters_and_lower_signal_require_more(self):
        a = independent_binary_requirements(4, .15, .02)
        b = independent_binary_requirements(10, .15, .02)
        c = independent_binary_requirements(10, .15, .10)
        self.assertLess(a['required_n_independent_assumption'], b['required_n_independent_assumption'])
        self.assertGreater(b['required_n_independent_assumption'], c['required_n_independent_assumption'])

    def test_invalid_assumptions_fail(self):
        for args in [(0,.15,.02), (4,0,.02), (4,1,.02), (4,.15,float('nan')),
                     (True,.15,.02), (4,.03,.5), (4,.15,0)]:
            with self.assertRaises(ValueError):
                independent_binary_requirements(*args)

    def test_independent_contract_and_conditional_comparison(self):
        s = {'name':'synthetic_contract_only', 'outcome':'readmission', 'n_indexes':100,
             'n_people':100, 'n_events':15, 'one_index_per_person':True,
             'index_selected_before_labels_and_features':True, 'original_split':'train',
             'interior_rule':'synthetic_rule'}
        result = compare_independent_sample(s, assumption_grid())
        self.assertEqual(len(result), 24)
        self.assertTrue(all(r['comparison_interpretation']=='conditional_screen_not_adequacy_declaration' for r in result))
        for change in ({'n_indexes':200}, {'one_index_per_person':False},
                       {'index_selected_before_labels_and_features':False},
                       {'original_split':'test'}, {'n_events':101}, {'outcome':'unplanned'}):
            with self.assertRaises(ValueError):
                compare_independent_sample({**s, **change}, assumption_grid())


if __name__ == '__main__':
    unittest.main()
