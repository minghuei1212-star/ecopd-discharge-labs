"""Fabricated-input tests for baseline extraction; no MIMIC source is accessed."""

import csv
from dataclasses import replace
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from coverage_core import Admission, Patient
from coverage_ed import EDEvent
from death_rules import DeathClassification
import run_lace_baseline as driver


T = datetime(2150, 6, 15, 12)
INDEX = Admission("SYNTHETIC_S", "SYNTHETIC_INDEX", T, T + timedelta(days=3), None,
                  "OBSERVATION ADMIT", "", "HOME", T - timedelta(hours=2),
                  T + timedelta(hours=1), 0)


def stay(key, discharge):
    return replace(INDEX, hadm_id=key, admittime=discharge - timedelta(days=1),
                   dischtime=discharge, edregtime=None, edouttime=None)


def fake_row():
    return {"subject_id": INDEX.subject_id, "hadm_id": INDEX.hadm_id, "split": "train",
            "cohorts": list(driver.COHORT_MAP),
            "features": {"L": 4, "A": None, "A_admin": 1, "C": 0,
                         "C_index": 1, "E": 0, "E_proxy": 0},
            "labels": {"readmission": None, "mortality": None},
            "quality": {"readmission_status": "unresolved", "mortality_status": "unresolved",
                        "acuity_reason": "missing_or_contradictory_ed_route_evidence",
                        "no_observed_completed_prior_encounter": True,
                        "no_observed_prior_nonempty_diagnosis_codes": True,
                        "index_condition_flags_add_to_prior": True,
                        "ed_source_raw_below_proxy": False,
                        "ed_overlap_merge_changes_count": False}}


def fabricated_driver(base, model_result):
    root, bridge, output = base / "source", base / "bridge", base / "output"
    root.mkdir(); bridge.mkdir()
    spec = base / "spec.json"
    spec.write_text(json.dumps({"version": driver.VERSION, "fit": {"predictor_count": 4}}))
    with patch.object(driver, "data_metadata", return_value={}), patch.object(
        driver, "additional_ed_metadata", return_value={}), patch.object(
        driver, "verify_bridge", return_value=({"run_id": "synthetic_bridge"},
            {INDEX.hadm_id: "inpatient_order_supported"}, {})), patch.object(
        driver, "load_core", return_value=({INDEX.subject_id: [INDEX]}, {}, [INDEX], {})), patch.object(
        driver, "EXPECTED_COHORT", {k: (1, 1) for k in driver.COHORT_MAP}), patch.object(
        driver, "EXPECTED_TARGET_N", 1), patch.object(
        driver, "scan_diagnosis_flags", return_value=({}, {}, {"synthetic_rows": 1})), patch.object(
        driver, "_table", return_value=Path("synthetic_transfers.csv")), patch.object(
        driver, "_collect_transfers", return_value=({}, {"status": "synthetic_audit"})), patch.object(
        driver, "extract_rows", return_value=[fake_row()]), patch.object(
        driver, "verify_aggregates"), patch.dict(sys.modules,
        {"lace_modeling": SimpleNamespace(run_models=Mock(return_value=model_result))}):
        code = driver.run(root, bridge, output, spec)
    return code, next(output.iterdir())


class ExtractionTest(unittest.TestCase):
    def test_acuity_keeps_missing_or_contradictory_evidence_unknown(self):
        self.assertEqual(driver.acuity(INDEX)[:2], (1, 1))
        urgent = replace(INDEX, admission_type="URGENT", edregtime=None, edouttime=None)
        self.assertEqual(driver.acuity(urgent)[:2], (None, 1))
        direct = replace(urgent, admission_type="DIRECT EMER.")
        self.assertEqual(driver.acuity(direct)[:2], (0, 1))
        self.assertEqual(driver.acuity(replace(INDEX, edregtime=T + timedelta(minutes=1)))[:2],
                         (None, None))
        self.assertEqual(driver.acuity(replace(INDEX, admission_type="ELECTIVE"))[:2], (1, 0))

    def test_cci_uses_completed_prior_window_and_or_not_encounter_sum(self):
        lower = driver.minus_months(T, 12)
        earlier = stay("SYNTHETIC_P1", lower)
        repeated = stay("SYNTHETIC_P2", T - timedelta(days=1))
        at_index = stay("SYNTHETIC_EQUAL", T)
        future = stay("SYNTHETIC_FUTURE", T + timedelta(days=1))
        too_old = stay("SYNTHETIC_OLD", lower - timedelta(seconds=1))
        flags = {earlier.hadm_id: {"congestive_heart_failure"},
                 repeated.hadm_id: {"congestive_heart_failure"},
                 at_index.hadm_id: {"aids"}, future.hadm_id: {"aids"},
                 too_old.hadm_id: {"aids"}, INDEX.hadm_id: {"metastatic_solid_tumor"}}
        history = [INDEX, earlier, repeated, at_index, future, too_old]
        c, c_index, quality = driver.prior_cci(INDEX, history, flags,
                                               {x.hadm_id: 1 for x in history})
        self.assertEqual(c, 1)
        self.assertEqual(c_index, 7)
        self.assertEqual(quality["prior_completed_encounters"], 2)
        self.assertFalse(quality["prior_code_available_timestamp_independently_verified"])
        self.assertEqual(driver.minus_months(datetime(2024, 2, 29, 12), 12),
                         datetime(2023, 2, 28, 12))

    def test_diagnosis_source_checks_subject_and_keeps_index_flags_separate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "hosp").mkdir()
            path = root / "hosp/diagnoses_icd.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(("subject_id", "hadm_id", "icd_code", "icd_version"))
                writer.writerow((INDEX.subject_id, INDEX.hadm_id, "J44.1", 10))
                writer.writerow(("SYNTHETIC_OTHER", "SYNTHETIC_OTHER_ADMIT", "I50.9", 10))
            flags, counts, audit = driver.scan_diagnosis_flags(root, {INDEX.subject_id: [INDEX]},
                                                               {INDEX.subject_id})
            self.assertEqual(flags[INDEX.hadm_id], {"chronic_pulmonary_disease"})
            self.assertEqual(counts[INDEX.hadm_id], 1)
            self.assertEqual(audit["selected_diagnosis_rows"], 1)
            with path.open("a", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow(("SYNTHETIC_OTHER", INDEX.hadm_id, "I50.9", 10))
            with self.assertRaisesRegex(ValueError, "subject keys disagree"):
                driver.scan_diagnosis_flags(root, {INDEX.subject_id: [INDEX]}, {INDEX.subject_id})

    def test_unknown_outcomes_remain_none_and_never_enter_feature_whitelist(self):
        report = {"scenarios": {driver.RETURN_SCENARIO: {
            "label_counts": {"positive": 0, "no_observed_return": 0,
                             "competing_death": 0, "unresolved": 1},
            "decision_reasons": {"synthetic_uncertainty": 1}}}}
        by_subject = {INDEX.subject_id: [INDEX]}
        patients = {INDEX.subject_id: Patient(60, 2150, (2014, 2016), None)}
        with patch.object(driver, "audit_readmission", return_value=report), patch.object(
                driver, "classify_death", return_value=DeathClassification("unresolved", "synthetic")):
            rows = driver.extract_rows([INDEX], by_subject, patients,
                {INDEX.hadm_id: "inpatient_order_supported"}, {}, {}, {})
        self.assertEqual(rows[0]["labels"], {"readmission": None, "mortality": None})
        self.assertEqual(set(rows[0]["features"]), set(driver.FEATURES))
        self.assertNotIn("death", rows[0]["features"])
        self.assertNotIn("quality", rows[0]["features"])

    def test_no_prior_codes_is_observed_zero_burden_not_verified_disease_absence(self):
        c, retrospective, quality = driver.prior_cci(
            INDEX, [INDEX], {INDEX.hadm_id: {"chronic_pulmonary_disease"}}, {INDEX.hadm_id: 1})
        self.assertEqual((c, retrospective), (0, 1))
        self.assertTrue(quality["no_observed_completed_prior_encounter"])
        self.assertTrue(quality["no_observed_prior_nonempty_diagnosis_codes"])

    def test_patient_split_is_stable_and_not_outcome_dependent(self):
        self.assertEqual(driver.patient_split(INDEX.subject_id), driver.patient_split(INDEX.subject_id))
        self.assertEqual({driver.patient_split("SYNTHETIC_" + str(i)) for i in range(100)},
                         {"train", "test"})
        row = fake_row()
        old = driver.patient_split(row["subject_id"])
        row["labels"] = {"readmission": 1, "mortality": 0}
        self.assertEqual(old, driver.patient_split(row["subject_id"]))

    def test_aggregate_keeps_a_missing_and_label_unresolved_counts(self):
        out = driver.aggregate_rows([fake_row()])
        for group in out.values():
            self.assertEqual(group["features"]["A"]["missing"], 1)
            self.assertEqual(group["features"]["A"]["zero"], 0)
            self.assertEqual(group["binary_label_counts"]["readmission"],
                             {"positive": 0, "negative": 0, "unresolved": 1})

    def test_driver_keeps_patient_keys_only_in_private_files(self):
        with tempfile.TemporaryDirectory() as folder:
            code, run = fabricated_driver(Path(folder), {"models": [], "synthetic": True,
                "model_status_counts": {"fitted": 1}, "n_models_requested": 1,
                "all_models_fitted": True, "all_estimable_models_converged": True})
            self.assertEqual(code, 0)
            status = json.loads((run / "run_status.json").read_text())
            self.assertEqual(status["status"], "completed")
            self.assertTrue(status["source_metadata_unchanged"])
            private = run / "private/feature_label_rows.jsonl"
            self.assertIn(INDEX.subject_id, private.read_text())
            for path in run.glob("*.json"):
                self.assertNotIn(INDEX.subject_id, path.read_text())
                self.assertNotIn(INDEX.hadm_id, path.read_text())

    def test_nonconverged_model_preserves_partial_results_and_fails_run(self):
        with tempfile.TemporaryDirectory() as folder:
            partial = {"models": [], "synthetic": True,
                       "model_status_counts": {"fitted": 1, "not_converged": 1},
                       "n_models_requested": 2, "all_models_fitted": False,
                       "all_estimable_models_converged": False}
            code, run = fabricated_driver(Path(folder), partial)
            status = json.loads((run / "run_status.json").read_text())
            self.assertEqual(code, 1)
            self.assertEqual(status["status"], "failed")
            self.assertTrue(status["models_trained"])
            self.assertEqual(status["models_fitted_count"], 1)
            self.assertFalse(status["all_estimable_models_converged"])
            self.assertEqual(json.loads((run / "04_model_results.json").read_text()), partial)


if __name__ == "__main__":
    unittest.main()
