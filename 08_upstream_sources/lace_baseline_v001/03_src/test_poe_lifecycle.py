"""Regression cases use fabricated orders only; never open a MIMIC source.

The quality gate is conservative recorded-order support, not final billing class.
"""

from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
import tempfile
import unittest

from coverage_core import Admission, Patient
from obs_evidence import audit_evidence
from poe_orders import Order, _classify, audit_poe
from run_obs_status import outcome_comparison
from test_obs_status import DETAIL, ORDER, write_table


T = datetime(2150, 1, 10, 12)
INDEX = Admission("synthetic", "synthetic_hadm", T, T + timedelta(hours=24),
                  None, "OBSERVATION ADMIT", "", "HOME", None, None, 0)


def order(oid, *, hour=0, category="inpatient", tx="new", status="inactive",
          prior="", following="", subject=INDEX.subject_id, hadm=INDEX.hadm_id):
    return Order(oid, subject, hadm, T + timedelta(hours=hour), True, "admit",
                 tx, prior, following, status,
                 frozenset(() if category is None else (category,)))


def classify(*orders):
    by_id, reverse = defaultdict(set), defaultdict(set)
    for item in orders:
        by_id[(item.subject, item.oid)].add(item)
        if item.prior:
            reverse[(item.subject, item.prior)].add(item)
    records = [item for item in orders if item.subject == INDEX.subject_id
               and item.hadm == INDEX.hadm_id and item.admit]
    return _classify(INDEX, records, by_id, reverse)


class PoeLifecycleRegression(unittest.TestCase):
    def test_uninterpreted_category_transactions_block_support(self):
        for transaction in ("co", "h", "t", "unmapped", "d/c"):
            with self.subTest(transaction=transaction):
                result = classify(order("ip"), order("later", hour=2,
                                  category="observation", tx=transaction))
                self.assertEqual(result[0], "unknown")
                self.assertIn("admit_transaction_or_status_unsupported", result[3])

    def test_unsupported_ancestor_transaction(self):
        for transaction in ("co", "h", "t", "cancel"):
            with self.subTest(transaction=transaction):
                self.assertEqual(classify(order("a", category=None, tx=transaction),
                                 order("b", hour=2, tx="change", prior="a"))[0], "unknown")

    def test_unsupported_ancestor_status(self):
        for status in ("", "unmapped"):
            with self.subTest(status=status):
                self.assertEqual(classify(order("a", category=None, status=status),
                                 order("b", hour=2, tx="change", prior="a"))[0], "unknown")

    def test_deep_change_chain_requires_new_root(self):
        self.assertEqual(classify(order("a", category=None, tx="co"),
                         order("b", hour=1, category=None, tx="change", prior="a"),
                         order("c", hour=2, tx="change", prior="b"))[0], "unknown")

    def test_valid_change_chain_without_ancestor_categories(self):
        self.assertEqual(classify(order("a", category=None),
                         order("b", hour=1, category=None, tx="change", prior="a"),
                         order("c", hour=2, tx="change", prior="b"))[0],
                         "inpatient_order_supported")

    def test_cancelled_ancestor_blocks_later_change(self):
        for transaction in ("cancel", "d/c"):
            with self.subTest(transaction=transaction):
                self.assertEqual(classify(order("a", category=None),
                                 order("cancel", hour=1, category=None, tx=transaction, prior="a"),
                                 order("b", hour=2, tx="change", prior="a"))[0], "unknown")

    def test_csv_collector_keeps_non_adt_ancestor_reversal(self):
        cases = ((INDEX.subject_id, 1, "unknown"),
                 (INDEX.subject_id, 25, "inpatient_order_supported"),
                 ("other_synthetic_subject", 1, "inpatient_order_supported"))
        for cancel_subject, cancel_hour, expected in cases:
            with self.subTest(cancel_subject=cancel_subject, cancel_hour=cancel_hour):
                with tempfile.TemporaryDirectory() as folder:
                    root = Path(folder)
                    (root / "hosp").mkdir()
                    write_table(root, "poe_detail", DETAIL, [
                        ("b", "3", INDEX.subject_id, "Admit category", "Admit to inpatient")])
                    write_table(root, "poe", ORDER, [
                        ("a", "1", INDEX.subject_id, INDEX.hadm_id, T,
                         "ADT orders", "Admit", "New", "", "", "Inactive"),
                        ("cancel", "2", cancel_subject, INDEX.hadm_id,
                         T + timedelta(hours=cancel_hour), "General Care", "Other", "D/C",
                         "a", "", "Inactive"),
                        ("b", "3", INDEX.subject_id, INDEX.hadm_id, T + timedelta(hours=2),
                         "ADT orders", "Admit", "Change", "a", "", "Inactive")])
                    statuses, report = audit_poe(root, [INDEX])
                self.assertEqual(statuses[INDEX.hadm_id], expected)
                self.assertEqual(report["poe_linkage_audit"].get(
                    "retained_non_adt_linked_lifecycle_rows", 0),
                    int(cancel_subject == INDEX.subject_id))

    def test_missing_ancestor_forward_link_is_unknown(self):
        self.assertEqual(classify(order("a", category=None, following="missing"),
                         order("b", hour=2, tx="change", prior="a"))[0], "unknown")

    def test_cyclic_change_chain_is_unknown(self):
        self.assertEqual(classify(order("a", tx="change", prior="b"),
                         order("b", category=None, tx="change", prior="a"))[0], "unknown")

    def test_forward_link_cannot_point_back_into_lineage(self):
        self.assertEqual(classify(order("a", category=None),
                         order("b", category=None, tx="change", prior="a"),
                         order("c", tx="change", prior="b", following="b"))[0], "unknown")

    def test_time_inversion_and_cross_encounter_ancestors(self):
        for ancestor in (order("a", hour=3, category=None),
                         order("a", category=None, hadm="another_synthetic_hadm"),
                         order("a", hour=-1, category=None)):
            with self.subTest(ancestor=ancestor):
                self.assertEqual(classify(ancestor, order("b", hour=2, tx="change", prior="a"))[0],
                                 "unknown")

    def test_normal_closure_preserves_historical_support(self):
        for hour in (24, 25):
            with self.subTest(hour=hour):
                self.assertEqual(classify(order("a", following="close"),
                                 order("close", hour=hour, category=None, tx="d/c", prior="a"))[0],
                                 "inpatient_order_supported")

    def test_observation_only_is_not_final_billing_confirmation(self):
        result = classify(order("obs", category="observation"))
        self.assertEqual(result[0], "unknown")
        self.assertEqual(result[1], "observation_order_without_final_status_confirmation")

    def test_later_observation_conflicts_with_inpatient_support(self):
        self.assertEqual(classify(order("ip"),
                         order("obs", hour=2, category="observation"))[0], "conflict")

    def test_evidence_summary_accepts_new_order_support_label(self):
        with tempfile.TemporaryDirectory() as folder:
            evidence = audit_evidence(Path(folder), [INDEX],
                                      direct_status={INDEX.hadm_id: "inpatient_order_supported"})
        self.assertEqual(evidence["adjudication_counts"]["inpatient_order_supported"], 1)
        self.assertEqual(evidence["adjudication_counts"]["confirmed_observation_only"], 0)

    def test_addback_uses_new_evidence_label_and_same_return_rules(self):
        successor = replace(INDEX, hadm_id="synthetic_return", admission_type="EW EMER.",
                            admittime=T + timedelta(days=3), dischtime=T + timedelta(days=4))
        base = {"positive": 0, "no_observed_return": 0, "competing_death": 0, "unresolved": 0}
        result = outcome_comparison({INDEX.subject_id: [INDEX, successor]},
                                    {INDEX.subject_id: Patient(60, 2150, (2014, 2016), None)},
                                    [INDEX], {"non_observation_index": base, "label_counts": base},
                                    {INDEX.hadm_id: "inpatient_order_supported"})
        self.assertEqual(result["target_with_documented_inpatient_order"]["positive"], 1)
        self.assertEqual(result["base_plus_target_with_documented_inpatient_order"]["positive"], 1)


if __name__ == "__main__":
    unittest.main()
