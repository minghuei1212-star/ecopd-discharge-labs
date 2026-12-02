"""Synthetic evaluations for patient-cluster pairing and OOF-only safeguards."""
import copy
import math
import unittest

from cv_evaluation import (evaluate_oof, paired_cluster_bootstrap,
                           calibration_estimates)


def rows(labels, *, same_patient=False):
    return [{'subject_id': 'one' if same_patient else str(i+1),
             'hadm_id': str(100+i), 'split': 'train', 'labels': {'readmission': y}}
            for i, y in enumerate(labels)]


class InputGuardTests(unittest.TestCase):
    def setUp(self):
        self.rows = rows([0, 1, 0, 1])
        self.p = [.1, .2, .8, .9]

    def test_original_test_row_rejected_by_metrics_and_bootstrap(self):
        self.rows[0]['split'] = 'test'
        with self.assertRaises(ValueError):
            evaluate_oof(self.rows, 'readmission', self.p, [.5]*4)
        with self.assertRaises(ValueError):
            paired_cluster_bootstrap(self.rows, 'readmission', self.p, self.p)

    def test_duplicate_encounter_rejected(self):
        self.rows[1]['hadm_id'] = self.rows[0]['hadm_id']
        with self.assertRaises(ValueError):
            evaluate_oof(self.rows, 'readmission', self.p, [.5]*4)

    def test_unknown_or_boolean_outcome_rejected(self):
        for invalid in [None, True, '1', 2]:
            current=copy.deepcopy(self.rows);current[0]['labels']['readmission']=invalid
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                evaluate_oof(current, 'readmission', self.p, [.5]*4)

    def test_nonfinite_and_out_of_bounds_scores_rejected(self):
        for invalid in [math.nan, math.inf, -math.inf, -.1, 1.1, True]:
            prediction=self.p[:];prediction[0]=invalid
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                evaluate_oof(self.rows, 'readmission', prediction, [.5]*4)
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                paired_cluster_bootstrap(self.rows, 'readmission', self.p, prediction)

    def test_null_nonfinite_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_oof(self.rows, 'readmission', self.p, [math.nan]*4)

    def test_length_misalignment_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_oof(self.rows, 'readmission', self.p[:-1], [.5]*4)
        with self.assertRaises(ValueError):
            evaluate_oof(self.rows, 'readmission', self.p, [.5]*3)
        with self.assertRaises(ValueError):
            paired_cluster_bootstrap(self.rows, 'readmission', self.p, self.p[:-1])

    def test_patient_cannot_span_folds(self):
        current=rows([0,1],same_patient=True)
        current[0]['fold']=0;current[1]['fold']=1
        with self.assertRaises(ValueError):
            evaluate_oof(current,'readmission',[.2,.8],[.5,.5])

    def test_partial_fold_metadata_rejected(self):
        self.rows[0]['fold']=0
        with self.assertRaises(ValueError):
            evaluate_oof(self.rows,'readmission',self.p,[.5]*4)

    def test_both_outcome_classes_required(self):
        with self.assertRaises(ValueError):
            evaluate_oof(rows([0,0]),'readmission',[.2,.3],[.1,.1])

    def test_non_mapping_row_rejected_explicitly(self):
        with self.assertRaises(ValueError):
            evaluate_oof([1],'readmission',[.2],[.2])


class FoldNullTests(unittest.TestCase):
    def setUp(self):
        self.rows=rows([0,0,0,1,0,1,1,1])
        for index,row in enumerate(self.rows):row['fold']=index//4
        self.p=[.1,.2,.7,.3,.4,.5,.8,.9]
        self.null=[.75]*4+[.25]*4

    def test_fold_development_prevalences_not_full_training_constant(self):
        result=evaluate_oof(self.rows,'readmission',self.p,self.null)
        self.assertAlmostEqual(result['brier_null_fold_training_prevalence'],.4375)
        self.assertNotEqual(result['brier_null_fold_training_prevalence'],.25)
        self.assertEqual(result['fold_null_check'],
                         'independently checked against other-fold event rates')

    def test_global_training_prevalence_fails_independent_null_check(self):
        with self.assertRaises(ValueError):
            evaluate_oof(self.rows,'readmission',self.p,[.5]*8)

    def test_nonconstant_null_inside_same_fold_rejected(self):
        self.null[1]=.7
        with self.assertRaises(ValueError):
            evaluate_oof(self.rows,'readmission',self.p,self.null)

    def test_no_fold_metadata_never_claims_independent_null_verification(self):
        for row in self.rows:del row['fold']
        result=evaluate_oof(self.rows,'readmission',self.p,self.null)
        self.assertIn('fold metadata not available',result['fold_null_check'])


class PairedBootstrapTests(unittest.TestCase):
    def test_identical_predictions_have_exactly_zero_paired_intervals(self):
        data=rows([0,1,0,1,1,0]);p=[.2,.6,.4,.7,.8,.9]
        result=paired_cluster_bootstrap(data,'readmission',p,p,replicates=80,seed=9)
        self.assertEqual(result['point_difference'],dict.fromkeys(
            ['auroc','average_precision','brier'],0.0))
        for bounds in result['intervals_95'].values():
            self.assertEqual(bounds,{'lower':0.0,'upper':0.0})
        self.assertTrue(result['same_patient_draws_for_both_models'])
        self.assertFalse(result['model_refit'])

    def test_patient_draw_keeps_all_same_patient_admissions(self):
        # One cluster contains two different-index outcomes. Index-level draws
        # would sometimes lose a class; whole-patient draws always keep both.
        data=rows([0,1],same_patient=True)
        result=paired_cluster_bootstrap(data,'readmission',[.5,.5],[.1,.9],
                                        replicates=20,seed=2)
        self.assertEqual(result['n_patient_clusters'],1)
        self.assertEqual(result['n_valid'],20)
        self.assertEqual(result['n_skipped_single_class'],0)
        self.assertAlmostEqual(result['point_difference']['brier'],-.24)
        self.assertEqual(result['intervals_95']['auroc'],{'lower':.5,'upper':.5})

    def test_improved_probabilities_have_negative_delta_brier(self):
        result=paired_cluster_bootstrap(rows([0,1,0,1]),'readmission',
                [.5]*4,[.1,.9,.2,.8],replicates=80,seed=6)
        self.assertLess(result['point_difference']['brier'],0)
        self.assertLess(result['intervals_95']['brier']['upper'],0)

    def test_single_class_bootstrap_draws_are_skipped_and_counted(self):
        result=paired_cluster_bootstrap(rows([0,1]),'readmission',
                [.5,.5],[.1,.9],replicates=100,seed=4)
        self.assertGreater(result['n_skipped_single_class'],0)
        self.assertGreater(result['n_valid'],0)
        self.assertEqual(result['n_valid']+result['n_skipped_single_class'],100)

    def test_fixed_seed_is_deterministic(self):
        data=rows([0,1,0,1,1,0]);a=[.2,.6,.4,.7,.8,.9];b=[.1,.7,.3,.8,.6,.5]
        self.assertEqual(paired_cluster_bootstrap(data,'readmission',a,b,replicates=30),
                         paired_cluster_bootstrap(data,'readmission',a,b,replicates=30))

    def test_replicate_and_seed_types_rejected(self):
        for invalid in [-1,True,1.5]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                paired_cluster_bootstrap(rows([0,1]),'readmission',[.5,.5],[.1,.9],replicates=invalid)
        with self.assertRaises(ValueError):
            paired_cluster_bootstrap(rows([0,1]),'readmission',[.5,.5],[.1,.9],seed=True)

    def test_zero_replicates_returns_point_and_explicit_empty_bounds(self):
        result=paired_cluster_bootstrap(rows([0,1]),'readmission',[.5,.5],[.1,.9],replicates=0)
        self.assertEqual(result['n_valid'],0)
        self.assertEqual(result['intervals_95']['brier'],{'lower':None,'upper':None})


class CalibrationTests(unittest.TestCase):
    def test_finite_nonseparated_diagnostic_is_estimable_without_mutation(self):
        data=rows([0,1,0,1]);p=[.1,.2,.8,.9];original=p[:]
        result=evaluate_oof(data,'readmission',p,[.5]*4)
        self.assertEqual(result['calibration']['status'],'estimated')
        self.assertTrue(math.isfinite(result['calibration']['slope']))
        self.assertFalse(result['calibration_applied_to_predictions'])
        self.assertEqual(p,original)
        self.assertEqual(sum(row['n'] for row in result['calibration_bins_5']),4)

    def test_constant_predictions_report_not_estimable_joint_calibration(self):
        result=calibration_estimates([0,1,0,1],[.5]*4)
        self.assertEqual(result['status'],'not_estimable')
        self.assertEqual(result['reason'],'constant_predictions')
        self.assertIsNone(result['slope'])
        self.assertAlmostEqual(result['calibration_in_the_large'],0,places=8)

    def test_separated_scores_not_given_spurious_finite_calibration(self):
        result=calibration_estimates([0,0,1,1],[.1,.2,.8,.9])
        self.assertEqual(result['status'],'not_estimable')
        self.assertEqual(result['reason'],'complete_or_quasi_separation')

    def test_calibration_nonfinite_and_label_errors_rejected(self):
        with self.assertRaises(ValueError):calibration_estimates([0,1],[.2,math.nan])
        with self.assertRaises(ValueError):calibration_estimates([False,True],[.2,.8])


if __name__=='__main__':
    unittest.main()
