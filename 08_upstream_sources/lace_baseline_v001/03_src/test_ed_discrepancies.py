"""Fabricated-only checks for the ED discrepancy diagnostics."""

from datetime import datetime, timedelta
from pathlib import Path
import csv
import tempfile
from unittest.mock import patch
import unittest

import audit_ed_discrepancies as audit
from coverage_core import Admission
from coverage_ed import EDEvent


T = datetime(2150, 7, 1, 12)


def admission(hadm, *, index=False):
    start = T if index else T - timedelta(days=14)
    edreg = start - timedelta(hours=2)
    return Admission("SYN_PATIENT", hadm, start, start + timedelta(days=1), None,
                     "EW EMER.", "", "HOME", edreg, start, 0)


class EdDiscrepancyTest(unittest.TestCase):
    def test_missing_link_and_time_exclusions_explain_proxy_priors(self):
        index = admission("SYN_INDEX", index=True)
        priors = [admission("SYN_PRIOR_" + str(i)) for i in range(4)]
        lower = audit._minus_six_months(T)
        events = [EDEvent(priors[0].hadm_id, priors[0].edregtime, priors[0].admittime),
                  EDEvent(priors[1].hadm_id, lower - timedelta(days=1), lower),
                  EDEvent(priors[2].hadm_id, priors[2].edregtime, None)]
        result = audit.explain_one(index, priors + [index], events)
        self.assertEqual(result["proxy_count"], 4)
        self.assertEqual(result["transfer_count"], 1)
        self.assertEqual(result["unrepresented_proxy_prior_pairs"], 3)
        self.assertEqual(result["shortfall"], 3)
        self.assertEqual(result["pair_reasons"], {
            "transfer_start_outside_six_month_window": 1,
            "transfer_stop_missing": 1,
            "no_valid_start_linked_ed_transfer_for_proxy_prior": 1})
        self.assertTrue(all(row["subject_id"] == "SYN_PATIENT" for row in result["trace"]))
        self.assertEqual(sum(row["transfer_countable"] for row in result["trace"]), 1)

    def test_duplicate_linked_and_other_ed_events_reconcile_shortfall(self):
        index = admission("SYN_INDEX", index=True)
        priors = [admission("SYN_PRIOR_" + str(i)) for i in range(4)]
        start = priors[0].edregtime
        events = [EDEvent(priors[0].hadm_id, start, start + timedelta(hours=1)),
                  EDEvent(priors[0].hadm_id, start + timedelta(hours=2), start + timedelta(hours=3)),
                  EDEvent("", T - timedelta(days=4), T - timedelta(days=4) + timedelta(hours=1))]
        result = audit.explain_one(index, priors + [index], events)
        self.assertEqual(result["proxy_count"], 4)
        self.assertEqual(result["transfer_count"], 3)
        self.assertEqual(result["unrepresented_proxy_prior_pairs"], 3)
        self.assertEqual(result["extra_counted_transfer_events_within_represented_proxy_priors"], 1)
        self.assertEqual(result["other_counted_transfer_events"], 1)
        self.assertEqual(result["shortfall"], 1)
        summaries = audit.summarize_group([index], {index.subject_id: priors + [index]},
                                         {index.subject_id: events}, {index.hadm_id: result})
        self.assertTrue(summaries["all_low_count_indexes_have_excluded_proxy_prior"])
        self.assertEqual(summaries["exclusion_reason_index_counts_nonexclusive"], {
            "no_valid_start_linked_ed_transfer_for_proxy_prior": 1})
        self.assertEqual(summaries["exclusion_reason_unrepresented_proxy_prior_pair_counts_nonexclusive"], {
            "no_valid_start_linked_ed_transfer_for_proxy_prior": 3})

    def test_bridge_private_hash_and_metadata_guards(self):
        fabricated_counts = {"inpatient_order_supported": 702, "unknown": 108, "conflict": 64,
                             "confirmed_observation_only": 0}
        with patch.object(audit, "read_expected_poe", return_value=fabricated_counts), tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "private").mkdir()
            checkpoint = root / audit.CHECKPOINT
            statuses = [status for status, count in fabricated_counts.items() for _ in range(count)]
            with checkpoint.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("hadm_id", "status"))
                writer.writerows(("SYN_HADM_" + str(i), status) for i, status in enumerate(statuses))
            for name in audit.EXPECTED_COMPARISON:
                audit.write_json(root / ("04_ed_" + name + ".json"), {})
            metadata = {"synthetic_source": {"size_bytes": 0, "mtime_ns": 0}}
            committed = {p.relative_to(root).as_posix(): audit.digest(p)
                         for p in root.rglob("*") if p.is_file()}
            status = {"status": "completed", "exit_code": 0, "source_metadata_unchanged": True,
                      "private_checkpoint_written": True, "inputs": metadata, "additional_ed_inputs": {},
                      "outputs_sha256": committed, "source_sha256": {
                          "audit_ed_discrepancies.py": audit.digest(Path(audit.__file__))},
                      "private_checkpoint": {"relative_path": audit.CHECKPOINT,
                          "sha256": audit.digest(checkpoint), "rows": 874, "local_only": True}}
            audit.write_json(root / "run_status.json", status)
            _, loaded, reports = audit.verify_bridge(root, metadata, {})
            self.assertEqual(len(loaded), 874)
            with self.assertRaises(ValueError):
                audit.verify_bridge(root, {"different_metadata": {}}, {})
            with checkpoint.open("a", encoding="utf-8") as stream:
                stream.write("SYN_TAMPER,unknown\n")
            with self.assertRaises(ValueError) as caught:
                audit.verify_bridge(root, metadata, {})
            self.assertNotIn("SYN_TAMPER", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
