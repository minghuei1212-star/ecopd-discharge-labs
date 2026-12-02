"""Test endpoint boundary and sensitivity decisions on fabricated admissions."""

from datetime import datetime, timedelta
import unittest

from coverage_core import Admission, Patient
from death_rules import audit_death
from readmit_rules import audit_readmission


ORIGIN = datetime(2150, 1, 10, 12, 0)
PATIENT = Patient(65, 2150, (2014, 2016), None)


def make_admission(hadm, start, end, *, kind="EW EMER.", location="HOME", discharge="HOME"):
    return Admission("1", hadm, start, end, None, kind, location, discharge, None, None, 0)


class EndpointRulesTest(unittest.TestCase):
    def setUp(self):
        self.index = make_admission("10", ORIGIN - timedelta(days=2), ORIGIN)
        self.key = "non_observation_returns_edge_unknown"

    def readmit(self, records, patient=PATIENT):
        return audit_readmission({"1": [self.index, *records]}, {"1": patient}, [self.index])["scenarios"]

    def test_observation_and_exact_720h(self):
        observation = make_admission(
            "11", ORIGIN + timedelta(hours=3), ORIGIN + timedelta(hours=5), kind="EU OBSERVATION",
        )
        final = make_admission("12", ORIGIN + timedelta(hours=720), ORIGIN + timedelta(hours=740))
        result = self.readmit([observation, final])
        self.assertEqual(result[self.key]["label_counts"]["positive"], 1)
        self.assertEqual(result[self.key]["positive_event_position"]["later_than_first_strict_start"], 1)
        after = make_admission("12", final.admittime + timedelta(seconds=1), final.dischtime)
        self.assertEqual(self.readmit([observation, after])[self.key]["label_counts"]["no_observed_return"], 1)

    def test_transfer_then_independent_return(self):
        transfer = make_admission(
            "11", ORIGIN + timedelta(hours=1), ORIGIN + timedelta(hours=7), location="TRANSFER FROM HOSPITAL",
        )
        later = make_admission("12", ORIGIN + timedelta(hours=25), ORIGIN + timedelta(hours=30))
        self.assertEqual(self.readmit([transfer])[self.key]["label_counts"]["unresolved"], 1)
        self.assertEqual(self.readmit([transfer, later])[self.key]["label_counts"]["positive"], 1)

    def test_no_return_at_release_edge(self):
        near_end = Patient(65, 2150, (2020, 2022), None)
        result = self.readmit([], near_end)
        self.assertEqual(result[self.key]["label_counts"]["unresolved"], 1)
        self.assertEqual(result["non_observation_returns_release_assumed"]["label_counts"]["no_observed_return"], 1)

    def test_same_day_sensitivity(self):
        later = make_admission("11", ORIGIN + timedelta(hours=3), ORIGIN + timedelta(hours=4))
        result = self.readmit([later])
        self.assertEqual(result[self.key]["label_counts"]["positive"], 1)
        self.assertEqual(result[self.key + "_exclude_same_day"]["label_counts"]["no_observed_return"], 1)

    def test_null_dod_and_date_only_boundary(self):
        result = audit_death({"1": [self.index]}, {"1": PATIENT}, [self.index])["scenarios"]
        self.assertEqual(result["linked_death_main"]["status_counts"]["no_linked_death"], 1)
        self.assertEqual(result["direct_date_only_null_unresolved"]["status_counts"]["unresolved"], 1)
        patient = Patient(65, 2150, (2014, 2016), ORIGIN.date() + timedelta(days=30))
        result = audit_death({"1": [self.index]}, {"1": patient}, [self.index])["scenarios"]
        self.assertEqual(result["linked_death_main"]["status_counts"]["positive"], 1)
        self.assertEqual(result["date_only_day30_unresolved"]["status_counts"]["unresolved"], 1)


if __name__ == "__main__":
    unittest.main()
