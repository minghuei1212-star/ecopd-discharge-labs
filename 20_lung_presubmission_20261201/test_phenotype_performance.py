"""Verify the S8 paired Brier calculation using three synthetic discharges."""
import unittest

from phenotype_performance import conditional_interval, describe


class FixedRiskSubgroupTests(unittest.TestCase):
    def setUp(self):
        # Each row gives person, outcome, baseline loss, extended-model loss, fold.
        # The first person's two changes cancel only when kept in the same cluster.
        self.rows = {
            "first": ("person-A", 0, 0.25, 0.00, 1),
            "second": ("person-A", 1, 0.00, 0.25, 1),
            "third": ("person-B", 0, 0.00, 0.125, 2),
        }
        self.keys = list(self.rows)

    def test_signed_brier_difference_uses_one_weight_per_discharge(self):
        result = describe(self.rows, self.keys)
        self.assertEqual((result["discharges"], result["patients"], result["events"]), (3, 2, 1))
        self.assertAlmostEqual(result["brier_baseline"], 0.25 / 3)
        self.assertAlmostEqual(result["brier_combined"], 0.375 / 3)
        self.assertAlmostEqual(result["difference_combined_minus_baseline"], 0.125 / 3)

    def test_interval_resamples_whole_people(self):
        # Drawing two people with replacement gives AA, AB/BA, or BB.
        # Their discharge-weighted differences are zero, 0.125/3, and 0.125.
        self.assertEqual(conditional_interval(self.rows, self.keys, 0.125 / 3), [0.0, 0.125])

    def test_patient_weighted_point_estimate_fails_reconciliation(self):
        with self.assertRaisesRegex(RuntimeError, "weighting mismatch"):
            conditional_interval(self.rows, self.keys, 0.125 / 2)


if __name__ == "__main__":
    unittest.main()
