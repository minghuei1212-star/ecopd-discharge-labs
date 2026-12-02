"""Exercise the GO16 aggregate run on a temporary fabricated dataset."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

from run_coverage import run


def table(directory, name, fields, rows):
    with (directory / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields.split(","))
        writer.writerows(rows)


class CoverageIntegrationTest(unittest.TestCase):
    def test_dates_s1_branch_and_ed_source(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            hosp = root / "hosp"
            hosp.mkdir()
            table(hosp, "patients", "subject_id,anchor_age,anchor_year,anchor_year_group,dod", [
                ("1", 65, 2150, "2014 - 2016", "2150-02-08"),
                ("2", 60, 2150, "2014 - 2016", ""),
            ])
            table(hosp, "admissions", (
                "subject_id,hadm_id,admittime,dischtime,deathtime,admission_type,admission_location,"
                "discharge_location,edregtime,edouttime,hospital_expire_flag"
            ), [
                ("1", "11", "2150-01-08 10:00:00", "2150-01-10 10:00:00", "", "EW EMER.",
                 "EMERGENCY ROOM", "HOME", "2150-01-08 07:00:00", "2150-01-08 10:00:00", 0),
                ("1", "12", "2150-01-12 11:00:00", "2150-01-13 11:00:00", "", "ELECTIVE",
                 "", "HOME", "", "", 0),
                ("2", "21", "2150-01-01 00:00:00", "2150-01-03 00:00:00", "", "EW EMER.",
                 "", "HOME", "", "", 0),
            ])
            table(hosp, "diagnoses_icd", "subject_id,hadm_id,seq_num,icd_code,icd_version", [
                ("1", "11", 1, "J441", 10), ("1", "12", 1, "A419", 10),
                ("2", "21", 1, "J9621", 10), ("2", "21", 2, "J441", 10),
            ])
            table(hosp, "transfers", "subject_id,hadm_id,transfer_id,eventtype,careunit,intime,outtime", [
                ("1", "", "801", "ED", "Emergency Department", "2149-11-01 10:00:00", "2149-11-01 12:00:00"),
                ("1", "11", "802", "ed", "Emergency Department", "2150-01-08 07:00:00", "2150-01-08 10:00:00"),
                ("1", "11", "803", "admit", "Ward", "2150-01-08 10:00:00", "2150-01-10 10:00:00"),
            ])
            out = root / "audit"
            self.assertEqual(run(root, out), 0)
            run_dir = next(out.iterdir())
            results = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in run_dir.glob("*.json")}
            self.assertEqual(results["01_cohort"]["s1_candidate_live_index_admissions"], 2)
            self.assertEqual(results["01_cohort"]["s1_candidate_j962_additional"], 1)
            self.assertEqual(results["02_followup"]["readmission"]["observations"][
                "at_least_one_distinct_inpatient_start_within_720h"], 1)
            self.assertEqual(results["02_followup"]["death"]["evidence_categories"][
                "death_within_30d_date_only"], 1)
            ed = results["03_ed_capture"]["index_history"]["hospital_transfers_completed_history"]
            self.assertEqual(ed["index_with_completed_visit_without_hadm_id"], 1)
            self.assertEqual(ed["excluded_index_hadm_pairs"], 1)
            self.assertFalse(results["run_status"]["patient_rows_written"])
            self.assertEqual(set(results), {"01_cohort", "02_followup", "03_ed_capture", "run_status"})


if __name__ == "__main__":
    unittest.main()
