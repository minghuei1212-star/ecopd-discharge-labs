"""Provenance-binding tests using short, fabricated data only."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from bind_private_spec import bind


class PrivateSpecTests(unittest.TestCase):
    def test_binds_to_manifest_rejects_changed_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            cohort = work / "synthetic"
            fake = cohort / "private/enriched_training_rows.jsonl"
            fake.parent.mkdir(parents=True)
            fake.write_text('{"fabricated":true}\n')
            fingerprint = hashlib.sha256(fake.read_bytes()).hexdigest()
            status = {
                "status": "completed", "exit_code": 0, "original_training_rows": 3383,
                "enriched_training_rows_sha256": fingerprint,
                "outputs_sha256": {"private/enriched_training_rows.jsonl": fingerprint},
            }
            (cohort / "run_status.json").write_text(json.dumps(status))
            bind(cohort, work / "specs")
            spec = work / "specs/publication_analysis_spec.json"
            plan = json.loads((work / "specs/reference_fit_plan.json").read_text())
            self.assertEqual(json.loads(spec.read_text())["expected_enriched_training_sha256"], fingerprint)
            self.assertEqual(plan["expected_analysis_spec_sha256"], hashlib.sha256(spec.read_bytes()).hexdigest())
            with self.assertRaises(FileExistsError):
                bind(cohort, work / "specs")
            fake.write_text('{"fabricated":false}\n')
            with self.assertRaisesRegex(ValueError, "disagrees"):
                bind(cohort, work / "different")
