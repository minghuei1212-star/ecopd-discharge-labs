"""Exercise explicit admission-order evidence using fabricated source tables."""

import csv
from datetime import datetime, timedelta
from pathlib import Path
import tempfile
import unittest

from coverage_core import Admission
from poe_orders import audit_poe
from run_obs_status import add_counts


TIME = datetime(2150, 1, 10, 12)
DETAIL = ("poe_id", "poe_seq", "subject_id", "field_name", "field_value")
ORDER = (
    "poe_id", "poe_seq", "subject_id", "hadm_id", "ordertime", "order_type", "order_subtype",
    "transaction_type", "discontinue_of_poe_id", "discontinued_by_poe_id", "order_status",
)


def write_table(root, name, fields, rows):
    with (root / "hosp" / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


class ObsStatusTest(unittest.TestCase):
    def test_inpatient_and_observation_order_are_not_equivalent(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            (root / "hosp").mkdir()
            indexes = [
                Admission(str(i), str(i*10), TIME, TIME + timedelta(hours=24), None,
                          "OBSERVATION ADMIT", "", "", None, None, 0)
                for i in range(1, 5)
            ]
            details = [("obs", "1", "1", "Admit category", "Place in observation"),
                       ("ip", "2", "1", "Admit category", "Admit to inpatient"),
                       ("obs2", "1", "2", "Admit category", "Place in observation"),
                       ("ip3", "1", "3", "Admit category", "Admit to inpatient"),
                       ("badkey", "1", "4", "Admit category", "Admit to inpatient")]
            orders = [
                ("obs", "1", "1", "10", TIME, "ADT orders", "Admit", "New", "", "", "Inactive"),
                ("ip", "2", "1", "10", TIME + timedelta(hours=2), "ADT orders", "Admit", "New", "", "", "Inactive"),
                ("obs2", "1", "2", "20", TIME, "ADT orders", "Admit", "New", "", "", "Inactive"),
                ("ip3", "1", "3", "30", TIME, "ADT orders", "Admit", "New", "", "cancel", "Inactive"),
                ("cancel", "2", "3", "30", TIME + timedelta(hours=1), "ADT orders", "Admit", "Cancel", "ip3", "", "Inactive"),
                ("badkey", "2", "4", "40", TIME, "ADT orders", "Admit", "New", "", "", "Inactive"),
            ]
            write_table(root, "poe_detail", DETAIL, details)
            write_table(root, "poe", ORDER, orders)
            statuses, audit = audit_poe(root, indexes)
            self.assertEqual(statuses, {"10": "inpatient_order_supported", "20": "unknown",
                                        "30": "unknown", "40": "unknown"})
            self.assertEqual(audit["reason_counts"]["observation_then_inpatient_orders"], 1)
            self.assertEqual(audit["status_counts"]["confirmed_observation_only"], 0)

    def test_label_counts_add_without_changing_definitions(self):
        base = {"positive": 506, "no_observed_return": 1967, "competing_death": 44, "unresolved": 232}
        second = {"positive": 100, "no_observed_return": 300, "competing_death": 10, "unresolved": 55}
        self.assertEqual(add_counts(base, second), {
            "positive": 606, "no_observed_return": 2267, "competing_death": 54, "unresolved": 287,
        })


if __name__ == "__main__":
    unittest.main()
