"""Meaningful numerical/privacy checks using fabricated records only."""

from copy import deepcopy
import csv
import json
import math
from pathlib import Path
import tempfile
import unittest

from lace_modeling import (run_models, patient_split, cluster_bootstrap,
                           calibration_estimates, PRIMARY_FEATURES, SCENARIOS)
from portable_lr import fit_predict, auroc, average_precision, brier


def spec(replicates=8):
    return {"version": "synthetic_model_check", "scenarios": [s[0] for s in SCENARIOS],
            "fit": {"penalty_C": 1, "max_iter": 200, "tol": 1e-8},
            "confidence_interval": {"replicates": replicates, "seed": 20261127}}


def fabricated_rows():
    rows = []
    for i in range(160):
        subject = "synthetic_%03d" % i
        for j in range(2 if i % 3 == 0 else 1):
            a = i % 2
            rows.append({
                "subject_id": subject, "hadm_id": "synthetic_hadm_%03d_%d" % (i, j),
                "split": patient_split(subject),
                "cohorts": ["all_4237"] + (["main_3556"] if i < 140 else [])
                           + (["base_2749"] if i < 120 else []),
                "features": {"L": 1+i % 7, "A": None if i % 23 == 0 else a,
                             "A_admin": a if i % 11 else 1-a,
                             "C": i % 5, "C_index": i % 5 + (2 if i % 3 == 0 else 0),
                             "E": (i*3+j) % 6, "E_proxy": max((i*3+j) % 6-1, 0)},
                "labels": {"readmission": None if i % 17 == 0 else int((i+j) % 4 == 0),
                           "mortality": None if i % 19 == 0 else int((i+j) % 7 == 0)},
            })
    return rows


class LaceModelingTest(unittest.TestCase):
    def test_training_transform_is_unchanged_by_heldout_extremes(self):
        train = [[1, 0, 0, 1], [2, 1, 2, 0], [3, 0, 1, 2], [4, 1, 0, 1], [5, 0, 2, 3], [6, 1, 1, 0]]
        labels = [0, 1, 0, 1, 1, 0]
        _, first = fit_predict(train, labels, [[3, 1, 1, 1]])
        _, extreme = fit_predict(train, labels, [[1e8, 1e7, 1e8, 1e8]])
        for field in ("medians", "means", "scales", "coefficients_standardized", "coefficients_raw"):
            self.assertEqual(first[field], extreme[field])
        self.assertTrue(first["converged"])

    def test_unknown_labels_and_A_keep_exclusive_exclusion_counts(self):
        rows = fabricated_rows()
        with tempfile.TemporaryDirectory() as folder:
            result = run_models(rows, folder, spec(0))
            model = next(m for m in result["models"] if m["scenario"] == "main_primary" and m["outcome"] == "readmission")
            candidates = [r for r in rows if "main_3556" in r["cohorts"]]
            unknown = sum(r["labels"]["readmission"] is None for r in candidates)
            missing_a = sum(r["labels"]["readmission"] is not None and r["features"]["A"] is None for r in candidates)
            self.assertEqual(model["flow"]["unknown_label_rows"], unknown)
            self.assertEqual(model["flow"]["missing_primary_feature_rows_among_known_labels"], missing_a)
            self.assertEqual(model["flow"]["complete_case_rows"], len(candidates)-unknown-missing_a)
            pred = Path(folder)/"private/main_primary__readmission_test_predictions.csv"
            with pred.open(newline="", encoding="utf-8") as stream:
                saved = list(csv.DictReader(stream))
            expected = [r for r in candidates if r["split"] == "test" and r["labels"]["readmission"] is not None
                        and r["features"]["A"] is not None]
            self.assertEqual(len(saved), len(expected))
            self.assertEqual(sum(int(r["observed_label"]) for r in saved),
                             sum(r["labels"]["readmission"] for r in expected))

    def test_patient_split_overlap_and_wrong_hash_assignment_are_rejected(self):
        rows = fabricated_rows()
        duplicate = deepcopy(rows[0])
        duplicate["hadm_id"] += "_zzz"
        duplicate["split"] = "test" if duplicate["split"] == "train" else "train"
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                run_models(rows+[duplicate], folder, spec(0))
            altered = deepcopy(rows)
            altered[0]["split"] = "test" if altered[0]["split"] == "train" else "train"
            with self.assertRaises(ValueError):
                run_models(altered, folder, spec(0))

    def test_predictor_whitelist_and_public_privacy(self):
        first_rows = fabricated_rows()
        altered = deepcopy(first_rows)
        for row in altered:
            row["features"]["future_death"] = 10**6 if row["labels"]["mortality"] else -10**6
            row["features"]["future_readmission"] = 999 if row["labels"]["readmission"] else -999
            row["labels"]["extra_label_field"] = "do not select automatically"
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            baseline = run_models(first_rows, first, spec(0))
            updated = run_models(altered, second, spec(0))
            self.assertEqual(baseline, updated)
            public = json.dumps(updated)
            self.assertNotIn("synthetic_000", public)
            self.assertNotIn("synthetic_hadm", public)
            self.assertNotIn("coefficients_raw", public)
            self.assertTrue(updated["all_models_fitted"])
            private = json.loads((Path(second)/"private/main_primary__readmission_model.json").read_text())
            self.assertEqual(private["predictor_order"], list(PRIMARY_FEATURES))
            self.assertEqual(len(private["fit"]["coefficients_raw"]), 5)

    def test_tied_metrics_and_bootstrap_resample_entire_patient_clusters(self):
        labels, probabilities = [0, 1, 0, 1], [.5]*4
        self.assertEqual(auroc(labels, probabilities), .5)
        self.assertEqual(average_precision(labels, probabilities), .5)
        self.assertEqual(brier(labels, probabilities), .25)
        rows = [{"subject_id": "cluster_a" if i < 2 else "cluster_b",
                 "labels": {"readmission": y}} for i, y in enumerate(labels)]
        first = cluster_bootstrap(rows, "readmission", probabilities, replicates=30, seed=91)
        second = cluster_bootstrap(rows, "readmission", probabilities, replicates=30, seed=91)
        self.assertEqual(first, second)
        self.assertEqual(first["n_valid"], 30)
        self.assertEqual(first["intervals_95"]["average_precision"], {"lower": .5, "upper": .5})
        self.assertEqual(first["intervals_95"]["brier"], {"lower": .25, "upper": .25})

    def test_main_sensitivities_use_identical_primary_complete_cases(self):
        with tempfile.TemporaryDirectory() as folder:
            result = run_models(fabricated_rows(), folder, spec(0))
        for outcome in ("readmission", "mortality"):
            selected = [m for m in result["models"] if m["cohort"] == "main_3556" and m["outcome"] == outcome]
            self.assertEqual(len(selected), 4)
            self.assertTrue(all(m["flow"] == selected[0]["flow"] for m in selected))
        rows = fabricated_rows()
        row = next(r for r in rows if r["features"]["A"] is not None and r["labels"]["readmission"] is not None)
        row["features"]["C_index"] = None
        with tempfile.TemporaryDirectory() as folder:
            result = run_models(rows, folder, spec(0))
        sensitivity = next(m for m in result["models"] if m["scenario"] == "main_C_index_retrospective"
                           and m["outcome"] == "readmission")
        self.assertEqual(sensitivity["status"], "not_estimable")
        self.assertEqual(sensitivity["reason"], "paired_variant_feature_missing")

    def test_calibration_is_evaluation_only_and_separation_is_not_a_finite_slope(self):
        labels = [0, 1, 0, 1, 0, 1, 0, 1]
        scores = [.1, .2, .25, .4, .6, .7, .8, .9]
        original = scores[:]
        fit = calibration_estimates(labels, scores)
        self.assertEqual(scores, original)
        self.assertEqual(fit["status"], "estimated")
        self.assertTrue(math.isfinite(fit["intercept"]))
        logits = [math.log(p/(1-p)) for p in scores]
        recalibrated = [1/(1+math.exp(-(fit["intercept"]+fit["slope"]*x))) for x in logits]
        self.assertAlmostEqual(sum(recalibrated)/len(scores), .5, places=7)
        separated = calibration_estimates([0, 0, 1, 1], [.1, .2, .8, .9])
        self.assertIsNone(separated["slope"])
        self.assertEqual(separated["reason"], "complete_or_quasi_separation")
        self.assertTrue(math.isfinite(separated["calibration_in_the_large"]))

    def test_one_class_holdout_is_not_estimable_and_is_not_resplit(self):
        rows = fabricated_rows()
        for row in rows:
            if row["split"] == "test":
                row["labels"]["mortality"] = 0
        with tempfile.TemporaryDirectory() as folder:
            result = run_models(rows, folder, spec(0))
        failures = [m for m in result["models"] if m["outcome"] == "mortality"]
        self.assertTrue(all(m["status"] == "not_estimable" for m in failures))
        self.assertTrue(all(m["reason"] == "requires_both_classes_in_training_and_test" for m in failures))

    def test_nonconvergence_has_no_performance_claim(self):
        settings = spec(0)
        settings["fit"].update(max_iter=1, tol=1e-14)
        with tempfile.TemporaryDirectory() as folder:
            result = run_models(fabricated_rows(), folder, settings)
        failures = [m for m in result["models"] if m["status"] == "not_converged"]
        self.assertTrue(failures)
        self.assertFalse(result["all_estimable_models_converged"])
        self.assertTrue(all("metrics" not in m for m in failures))


if __name__ == "__main__":
    unittest.main()
