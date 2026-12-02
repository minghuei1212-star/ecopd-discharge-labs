"""Fabricated-only integration checks for the aggregate/private bridge boundary."""

from contextlib import redirect_stdout
from dataclasses import replace
from datetime import datetime, timedelta
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import audit_cohort_labels as bridge
from coverage_core import Admission


def counts(n):
    return {"positive": n, "no_observed_return": 0, "competing_death": 0, "unresolved": 0}


class BridgeTest(unittest.TestCase):
    def fixture(self, folder):
        full = folder / "prior"
        full.mkdir()
        impact = {"fixed_outcome_rule": bridge.SCENARIO,
                  "base_non_observation_indexes": counts(1),
                  "base_plus_target_with_documented_inpatient_order": counts(2),
                  "all_4237_index_sensitivity_from_previous_audit": counts(3),
                  "target_with_documented_inpatient_order": counts(1)}
        poe_counts = {"inpatient_order_supported": 1, "confirmed_observation_only": 0,
                      "unknown": 1, "conflict": 0}
        files = {"01_target.json": {"index_candidates": 3, "index_people": 3,
                                   "target_indexes": 2, "target_people": 2},
                 "02_poe_evidence.json": {"status_counts": poe_counts},
                 "03_supporting_evidence.json": {}, "04_fixed_outcome_impact.json": impact}
        for name, value in files.items():
            bridge.write_json(full / name, value)
        metadata = {"synthetic_source": {"size_bytes": 0, "mtime_ns": 0}}
        status = {"status": "completed", "exit_code": 0, "source_metadata_unchanged": True,
                  "full_poe_scanned": True, "mode": "full", "run_id": "fabricated_full_run",
                  "inputs": metadata, "source_sha256": {},
                  "outputs_sha256": {name: bridge.digest(full / name) for name in files}}
        bridge.write_json(full / "run_status.json", status)
        t = datetime(2150, 1, 1, 12)
        indexes = [Admission("SYN_PATIENT_" + str(i), "SYN_ENCOUNTER_" + str(i),
                            t, t + timedelta(days=2), None,
                            "EW EMER." if i == 1 else "OBSERVATION ADMIT",
                            "", "HOME", t - timedelta(hours=2), t, 0) for i in (1, 2, 3)]
        statuses = {indexes[1].hadm_id: "inpatient_order_supported", indexes[2].hadm_id: "unknown"}
        return full, metadata, status, indexes, statuses, poe_counts

    def execute(self, folder, *, wrong_poe=False, wrong_labels=False, changed_metadata=False):
        full, metadata, prior, indexes, statuses, poe_counts = self.fixture(folder)
        def readmission(by_subject, patients, group):
            n = len(group) + int(wrong_labels)
            return {"scenarios": {bridge.SCENARIO: {"label_counts": counts(n)}}}
        def mortality(by_subject, patients, group):
            return {"scenarios": {name: {"status_counts": {
                "positive": 0, "no_linked_death": len(group), "unresolved": 0}}
                for name in ("linked_death_main", "direct_date_only_null_unresolved",
                             "date_only_day30_unresolved", "both_stricter_rules")}}
        def ed(root, by_subject, patients, group):
            return {"index_history": {"index_episodes": len(group)}}
        reported = dict(poe_counts)
        if wrong_poe:
            reported["inpatient_order_supported"] = 0
        after = {"synthetic_source": {"size_bytes": 1, "mtime_ns": 0}} if changed_metadata else metadata
        stdout = io.StringIO()
        with patch.object(bridge, "EXPECTED_CORE", (3, 3, 2, 2)), \
             patch.object(bridge, "read_expected_poe", return_value=poe_counts), \
             patch.object(bridge, "data_metadata", side_effect=[metadata, after]), \
             patch.object(bridge, "load_core", return_value=({}, {}, indexes, {})), \
             patch.object(bridge, "audit_poe", return_value=(statuses, {"status_counts": reported,
                                                                        "scope": "fabricated"})), \
             patch.object(bridge, "audit_readmission", side_effect=readmission), \
             patch.object(bridge, "audit_death", side_effect=mortality), \
             patch.object(bridge, "audit_ed", side_effect=ed), \
             redirect_stdout(stdout):
            result = bridge.run(folder / "synthetic_root", full, folder / "output")
        run_dir = next((folder / "output").iterdir())
        return result, run_dir, stdout.getvalue(), indexes

    def test_complete_bridge_keeps_keys_only_in_private_checkpoint(self):
        with tempfile.TemporaryDirectory() as name:
            result, output, stdout, indexes = self.execute(Path(name))
            self.assertEqual(result, 0)
            status = bridge.read_json(output / "run_status.json")
            self.assertTrue(status["source_metadata_unchanged"])
            self.assertTrue(status["private_checkpoint_written"])
            self.assertEqual(status["private_checkpoint"]["rows"], 2)
            self.assertFalse(status["models_trained"])
            for item in indexes:
                self.assertNotIn(item.hadm_id, stdout)
                self.assertNotIn(item.subject_id, stdout)
                for path in output.glob("*.json"):
                    self.assertNotIn(item.hadm_id, path.read_text())
                    self.assertNotIn(item.subject_id, path.read_text())
            private = output / "private/observation_admit_status.csv"
            self.assertIn(indexes[1].hadm_id, private.read_text())
            self.assertEqual(bridge.digest(private), status["private_checkpoint"]["sha256"])
            self.assertEqual(len(list(output.glob("04_ed_*.json"))), 2)

    def test_changed_poe_counts_fail_before_private_checkpoint(self):
        with tempfile.TemporaryDirectory() as name:
            result, output, stdout, indexes = self.execute(Path(name), wrong_poe=True)
            self.assertEqual(result, 1)
            self.assertFalse((output / "private").exists())
            self.assertEqual(bridge.read_json(output / "run_status.json")["status"], "failed")

    def test_fixed_return_count_mismatch_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as name:
            result, output, stdout, indexes = self.execute(Path(name), wrong_labels=True)
            self.assertEqual(result, 1)
            self.assertEqual(bridge.read_json(output / "run_status.json")["status"], "failed")
            self.assertFalse((output / "05_summary.json").exists())

    def test_source_mutation_invalidates_a_completed_label_pass(self):
        with tempfile.TemporaryDirectory() as name:
            result, output, stdout, indexes = self.execute(Path(name), changed_metadata=True)
            self.assertEqual(result, 1)
            status = bridge.read_json(output / "run_status.json")
            self.assertNotEqual(status.get("source_metadata_unchanged"), True)
            self.assertEqual(status["status"], "failed")

    def test_original_output_hash_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            full, metadata, *_ = self.fixture(Path(name))
            (full / "01_target.json").write_text("{}")
            with self.assertRaises(ValueError):
                bridge.verify_prior(full, metadata)

    def test_original_source_module_hash_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            full, metadata, status, *_ = self.fixture(Path(name))
            status["source_sha256"] = {"audit_cohort_labels.py": "wrong_digest"}
            bridge.write_json(full / "run_status.json", status)
            with self.assertRaises(ValueError):
                bridge.verify_prior(full, metadata)

    def test_lace_time_audit_does_not_create_cci_or_binary_admission(self):
        with tempfile.TemporaryDirectory() as name:
            full, metadata, status, indexes, *_ = self.fixture(Path(name))
            result = bridge.audit_lace_time(indexes)
            self.assertFalse(result["C"]["real_cci_computed"])
            self.assertFalse(result["C"]["diagnosis_available_by_discharge_verified"])
            self.assertEqual(result["L"]["inclusive_calendar_days"]["median"], 3)
            self.assertEqual(result["L"]["elapsed_hours"]["median"], 48)
            self.assertEqual(result["A"]["admission_type_counts"]["OBSERVATION ADMIT"], 2)

    def test_admission_and_ed_time_flags_preserve_unknown_or_inconsistent(self):
        t = datetime(2150, 1, 1, 12)
        row = Admission("SYN_PATIENT_TIME", "SYN_ENCOUNTER_TIME", t, t + timedelta(days=1),
                        None, "OBSERVATION ADMIT", "", "HOME", t + timedelta(days=2), t, 0)
        result = bridge.audit_lace_time([row, replace(row, edregtime=None)])
        flags = result["A"]["ed_time_flags_nonexclusive"]
        self.assertEqual(flags["edregtime_after_admittime"], 1)
        self.assertEqual(flags["edregtime_after_dischtime"], 1)
        self.assertEqual(flags["edouttime_before_edregtime"], 1)
        self.assertEqual(flags["edouttime_present_without_edregtime"], 1)
        self.assertEqual(flags["edregtime_missing"], 1)
        self.assertIn("Not performed", result["A"]["binary_mapping"])


if __name__ == "__main__":
    unittest.main()
