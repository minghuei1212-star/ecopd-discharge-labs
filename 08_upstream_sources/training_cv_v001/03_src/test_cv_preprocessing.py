"""Synthetic checks for patient-grouped, original-training-only preprocessing.

Run with ``python -m unittest discover -s 03_src -p 'test_cv_preprocessing.py'``.
No source data or outcome labels are required by these checks.
"""

import hashlib
import statistics
import unittest

from cv_preprocessing import (
    LAB_FEATURES,
    LACE_FEATURES,
    MED_FEATURE,
    PreprocessingError,
    build_fold_design,
    fit_preprocessor,
    partition_fold,
    patient_fold,
    transform_rows,
    validate_train_rows,
)


def reference_fold(subject_id, n_folds=5):
    digest = hashlib.sha256(
        ("ECOPD_TRAIN_CV_v001|" + str(subject_id)).encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big") % n_folds


class PoisonLabels(dict):
    """Outcomes may accompany a row, but preprocessing must not examine them."""

    def _reject(self, *args, **kwargs):
        raise AssertionError("Preprocessing accessed outcome labels")

    __getitem__ = _reject
    get = _reject
    items = _reject
    values = _reject
    keys = _reject
    __iter__ = _reject


class WatchedFeatures(dict):
    """Record feature-value access while a forbidden fit row is rejected."""

    def __init__(self, values, accesses):
        super().__init__(values)
        self.accesses = accesses

    def __getitem__(self, key):
        self.accesses.append(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self.accesses.append(key)
        return super().get(key, default)

    def items(self):
        self.accesses.append("<items>")
        return super().items()

    def values(self):
        self.accesses.append("<values>")
        return super().values()


class TrainingCVPreprocessingTests(unittest.TestCase):
    HELD_FOLD = 0

    @classmethod
    def setUpClass(cls):
        cls.subjects = {fold: [] for fold in range(5)}
        candidate = 1
        while any(len(values) < 4 for values in cls.subjects.values()):
            fold = reference_fold(candidate)
            if len(cls.subjects[fold]) < 4:
                cls.subjects[fold].append(candidate)
            candidate += 1

    def row(self, subject_id, hadm_id, *, labs=(1.0, 12.0, 24.0), med=0,
            lace=(3, 1, 2, 0), labels=None):
        values = dict(zip(LACE_FEATURES, lace))
        values.update(zip(LAB_FEATURES, labs))
        values[MED_FEATURE] = med
        row = {
            "subject_id": subject_id,
            "hadm_id": hadm_id,
            "split": "train",
            "features": values,
        }
        if labels is not None:
            row["labels"] = labels
        return row

    def development_rows(self):
        return [
            self.row(self.subjects[1][0], 1001, labs=(0.0, 10.0, 20.0), med=0),
            self.row(self.subjects[2][0], 1002, labs=(2.0, 14.0, 28.0), med=1),
            self.row(self.subjects[3][0], 1003, labs=(None, None, None), med=0),
        ]

    def validation_rows(self):
        return [
            self.row(self.subjects[0][0], 2001, labs=(10000, 10000, 10000)),
            self.row(self.subjects[0][1], 2002, labs=(None, None, None)),
        ]

    def fit(self, rows=None, features=None, **kwargs):
        if rows is None:
            rows = self.development_rows()
        if features is None:
            features = LACE_FEATURES + LAB_FEATURES
        return fit_preprocessor(rows, features, held_fold=self.HELD_FOLD, **kwargs)

    @staticmethod
    def value(design, row_index, column):
        return design["matrix"][row_index][design["columns"].index(column)]

    def test_hash_contract_is_stable_and_independent_of_admission(self):
        for subject_id in (1, 100, "500", "patient-17"):
            for n_folds in (3, 5, 7):
                with self.subTest(subject_id=subject_id, n_folds=n_folds):
                    self.assertEqual(
                        patient_fold(subject_id, n_folds=n_folds),
                        reference_fold(subject_id, n_folds),
                    )
        self.assertEqual(patient_fold(500), patient_fold("500"))

    def test_repeated_admissions_stay_with_their_patient_in_every_fold(self):
        rows = []
        for fold, subject_ids in self.subjects.items():
            for offset, subject_id in enumerate(subject_ids[:2]):
                rows.append(self.row(subject_id, 10000 + fold * 100 + offset * 2))
                rows.append(self.row(subject_id, 10001 + fold * 100 + offset * 2))
        for held_fold in range(5):
            with self.subTest(held_fold=held_fold):
                development, validation, audit = partition_fold(rows, held_fold)
                development_people = {str(row["subject_id"]) for row in development}
                validation_people = {str(row["subject_id"]) for row in validation}
                self.assertFalse(development_people & validation_people)
                self.assertEqual(len(development) + len(validation), len(rows))
                self.assertEqual(len(validation), 4)
                self.assertIsInstance(audit, dict)
                self.assertEqual(audit["patient_overlap"], 0)
                self.assertEqual(audit["n_development_rows"], len(development))
                self.assertEqual(audit["n_validation_rows"], len(validation))
                self.assertEqual(audit["n_development_people"], len(development_people))
                self.assertEqual(audit["n_validation_people"], len(validation_people))
                self.assertTrue(all(reference_fold(r["subject_id"]) != held_fold
                                    for r in development))
                self.assertTrue(all(reference_fold(r["subject_id"]) == held_fold
                                    for r in validation))

    def test_nontraining_rows_are_rejected_before_partition_or_fit(self):
        for split in ("test", "validation", "TRAIN", "", None):
            for entry in (validate_train_rows,
                          lambda rows: partition_fold(rows, self.HELD_FOLD),
                          lambda rows: self.fit(rows)):
                with self.subTest(split=split, entry=entry):
                    rows = self.development_rows()
                    rows[0]["split"] = split
                    with self.assertRaises(PreprocessingError):
                        entry(rows)

    def test_empty_and_noncanonical_identity_keys_are_rejected(self):
        for key in ("subject_id", "hadm_id"):
            for bad_value in (None, "", " ", " 123", "123 "):
                with self.subTest(key=key, value=bad_value):
                    rows = self.development_rows()
                    rows[0][key] = bad_value
                    with self.assertRaises(PreprocessingError):
                        validate_train_rows(rows)
            rows = self.development_rows()
            del rows[0][key]
            with self.assertRaises(PreprocessingError):
                validate_train_rows(rows)

    def test_duplicate_admission_is_rejected_even_for_different_patients(self):
        rows = self.development_rows()
        rows[1]["hadm_id"] = rows[0]["hadm_id"]
        with self.assertRaises(PreprocessingError):
            validate_train_rows(rows)
        with self.assertRaises(PreprocessingError):
            self.fit(rows)

    def test_held_fold_is_required_for_fit(self):
        with self.assertRaises(TypeError):
            fit_preprocessor(self.development_rows(), LACE_FEATURES)

    def test_fit_rejects_held_patients_before_any_feature_value_access(self):
        rows = self.development_rows() + self.validation_rows()[:1]
        accesses = []
        for row in rows:
            row["features"] = WatchedFeatures(row["features"], accesses)
        with self.assertRaises(PreprocessingError):
            self.fit(rows)
        self.assertEqual(accesses, [])

    def test_medians_and_counts_use_fold_development_only(self):
        design = build_fold_design(
            self.development_rows() + self.validation_rows(), self.HELD_FOLD,
            LACE_FEATURES + LAB_FEATURES,
        )
        fitted = design["fitted"]
        for feature, expected in zip(LAB_FEATURES, (1.0, 12.0, 24.0)):
            with self.subTest(feature=feature):
                self.assertEqual(fitted["medians"][feature], expected)
                self.assertEqual(fitted["observed_counts"][feature], 2)
                self.assertEqual(fitted["missing_counts"][feature], 1)
        missing_validation_index = next(
            i for i, row in enumerate(design["validation_rows"])
            if row["hadm_id"] == 2002
        )
        column_index = design["columns"].index(LAB_FEATURES[0])
        self.assertEqual(design["x_validation"][missing_validation_index][column_index], 1.0)

    def test_repeated_admissions_contribute_rows_but_people_count_once(self):
        rows = self.development_rows()
        repeat = self.row(rows[0]["subject_id"], 1004, labs=(6, 18, 32))
        rows.append(repeat)
        fitted = self.fit(rows)
        self.assertEqual(fitted["n_development_rows"], 4)
        self.assertEqual(fitted["n_development_people"], 3)
        self.assertEqual(fitted["medians"][LAB_FEATURES[0]], statistics.median([0, 2, 6]))

    def test_labels_are_never_read_and_do_not_change_design(self):
        rows = self.development_rows() + self.validation_rows()
        expected = build_fold_design(rows, self.HELD_FOLD, LACE_FEATURES + LAB_FEATURES)
        for row in rows:
            row["labels"] = PoisonLabels({"readmission_30d": object(), "death_30d": object()})
        actual = build_fold_design(rows, self.HELD_FOLD, LACE_FEATURES + LAB_FEATURES)
        self.assertEqual(actual["fitted"]["medians"], expected["fitted"]["medians"])
        self.assertEqual(actual["columns"], expected["columns"])
        self.assertEqual(actual["x_development"], expected["x_development"])
        self.assertEqual(actual["x_validation"], expected["x_validation"])

    def test_zero_is_observed_and_missing_has_its_own_indicator(self):
        fitted = self.fit()
        transformed = transform_rows(self.development_rows(), fitted, role="development")
        for feature in LAB_FEATURES:
            self.assertEqual(self.value(transformed, 0, feature + "__missing"), 0)
            self.assertEqual(self.value(transformed, 2, feature + "__missing"), 1)
        self.assertEqual(self.value(transformed, 0, LAB_FEATURES[0]), 0.0)
        self.assertEqual(self.value(transformed, 2, LAB_FEATURES[0]), 1.0)

    def test_all_missing_development_lab_cannot_borrow_validation_values(self):
        rows = self.development_rows()
        for row in rows:
            row["features"][LAB_FEATURES[0]] = None
        with self.assertRaises(PreprocessingError):
            build_fold_design(rows + self.validation_rows(), self.HELD_FOLD,
                              LACE_FEATURES + (LAB_FEATURES[0],))

    def test_constant_values_and_constant_missing_flags_are_retained(self):
        rows = self.development_rows()
        for row in rows:
            row["features"][LAB_FEATURES[0]] = 4.5
        features = LACE_FEATURES + (LAB_FEATURES[0],)
        fitted = self.fit(rows, features)
        self.assertIn(LAB_FEATURES[0], fitted["constant_value_features"])
        self.assertIn("L", fitted["constant_value_features"])
        missing_column = LAB_FEATURES[0] + "__missing"
        self.assertIn(missing_column, fitted["constant_missing_indicator_features"])
        self.assertIn(LAB_FEATURES[0], fitted["columns"])
        self.assertIn(missing_column, fitted["columns"])
        transformed = transform_rows(rows, fitted, role="development")
        self.assertTrue(all(row[transformed["columns"].index(missing_column)] == 0
                            for row in transformed["matrix"]))

    def test_indicator_exists_for_every_selected_lab_even_without_missingness(self):
        rows = self.development_rows()[:2]
        fitted = self.fit(rows)
        for feature in LAB_FEATURES:
            self.assertIn(feature + "__missing", fitted["columns"])
        self.assertEqual(len(fitted["columns"]), len(LACE_FEATURES) + 2 * len(LAB_FEATURES))

    def test_missing_indicators_can_be_explicitly_disabled(self):
        fitted = self.fit(add_missing_indicators=False)
        self.assertEqual(list(fitted["columns"]), list(LACE_FEATURES + LAB_FEATURES))
        self.assertEqual(list(fitted["constant_missing_indicator_features"]), [])

    def test_missing_lace_values_and_unknown_admission_flag_are_rejected(self):
        for feature in LACE_FEATURES:
            rows = self.development_rows()
            rows[0]["features"][feature] = None
            with self.subTest(feature=feature), self.assertRaises(PreprocessingError):
                self.fit(rows)
        for unknown in ("unknown", 2, -1, 0.5):
            rows = self.development_rows()
            rows[0]["features"]["A"] = unknown
            with self.subTest(unknown=unknown), self.assertRaises(PreprocessingError):
                self.fit(rows)

    def test_unknown_medication_is_rejected_in_fit_and_transform(self):
        features = LACE_FEATURES + (MED_FEATURE,)
        for unknown in (None, "unknown", 2, -1, 0.5):
            rows = self.development_rows()
            rows[0]["features"][MED_FEATURE] = unknown
            with self.subTest(stage="fit", unknown=unknown):
                with self.assertRaises(PreprocessingError) as raised:
                    self.fit(rows, features)
                self.assertNotEqual(raised.exception.reason, "constant_medication_feature")
        fitted = self.fit(features=features)
        rows = self.validation_rows()
        rows[0]["features"][MED_FEATURE] = None
        with self.assertRaises(PreprocessingError):
            transform_rows(rows, fitted)

    def test_constant_medication_predictor_has_specific_gate(self):
        features = LACE_FEATURES + (MED_FEATURE,)
        for value in (0, 1):
            rows = self.development_rows()
            for row in rows:
                row["features"][MED_FEATURE] = value
            with self.subTest(value=value), self.assertRaises(PreprocessingError) as raised:
                self.fit(rows, features)
            self.assertEqual(raised.exception.reason, "constant_medication_feature")
            self.assertEqual(raised.exception.feature, MED_FEATURE)

    def test_observed_zero_and_one_medication_values_are_preserved(self):
        features = LACE_FEATURES + (MED_FEATURE,)
        fitted = self.fit(features=features)
        transformed = transform_rows(self.development_rows(), fitted, role="development")
        self.assertEqual([self.value(transformed, i, MED_FEATURE) for i in range(3)], [0, 1, 0])
        self.assertNotIn(MED_FEATURE, fitted["medians"])
        self.assertNotIn(MED_FEATURE + "__missing", fitted["columns"])

    def test_feature_whitelist_and_complete_lace_core_are_enforced(self):
        invalid_sets = (
            ("L", "A", "C"),
            LACE_FEATURES + ("readmission_30d",),
            LACE_FEATURES + ("lab_other",),
            LACE_FEATURES + ("subject_id",),
            LACE_FEATURES + ("L",),
        )
        for features in invalid_sets:
            with self.subTest(features=features), self.assertRaises(PreprocessingError):
                self.fit(features=features)

    def test_lace_and_medication_cannot_be_added_to_imputation_whitelist(self):
        for feature in ("A", "L", MED_FEATURE):
            with self.subTest(feature=feature), self.assertRaises(PreprocessingError):
                self.fit(features=LACE_FEATURES + (MED_FEATURE,),
                         impute_features=LAB_FEATURES + (feature,))

    def test_transform_enforces_both_patient_roles_and_original_training_split(self):
        fitted = self.fit()
        self.assertEqual(len(transform_rows(self.validation_rows(), fitted)["matrix"]), 2)
        for rows, role in ((self.development_rows(), "validation"),
                           (self.validation_rows(), "development")):
            with self.subTest(role=role), self.assertRaises(PreprocessingError):
                transform_rows(rows, fitted, role=role)
        rows = self.validation_rows()
        rows[0]["split"] = "test"
        with self.assertRaises(PreprocessingError):
            transform_rows(rows, fitted)
        with self.assertRaises(PreprocessingError):
            transform_rows(self.validation_rows(), fitted, role="test")

    def test_transform_rejects_missing_lace_even_after_successful_fit(self):
        fitted = self.fit()
        rows = self.validation_rows()
        rows[0]["features"]["A"] = None
        with self.assertRaises(PreprocessingError):
            transform_rows(rows, fitted)

    def test_fit_metadata_names_original_training_fold_development(self):
        fitted = self.fit()
        self.assertEqual(list(fitted["feature_names"]), list(LACE_FEATURES + LAB_FEATURES))
        self.assertEqual(fitted["held_fold"], self.HELD_FOLD)
        self.assertEqual(fitted["n_folds"], 5)
        self.assertEqual(fitted["fit_partition"], "fold_development_in_original_train")
        self.assertEqual(fitted["n_development_rows"], 3)
        self.assertEqual(fitted["n_development_people"], 3)

    def test_explicit_none_or_noninteger_fold_cannot_disable_isolation(self):
        for value in (None, True, -1, 5, 0.0):
            with self.subTest(held_fold=value):
                with self.assertRaises(PreprocessingError):
                    partition_fold(self.development_rows(), value)
                with self.assertRaises(PreprocessingError):
                    fit_preprocessor(self.development_rows(), LACE_FEATURES,
                                     held_fold=value)

    def test_build_design_columns_align_between_both_partitions(self):
        design = build_fold_design(
            self.development_rows() + self.validation_rows(), self.HELD_FOLD,
            LACE_FEATURES + LAB_FEATURES,
        )
        for key in ("development_rows", "validation_rows", "x_development", "x_validation",
                    "columns", "fitted", "partition_audit"):
            self.assertIn(key, design)
        self.assertEqual(design["columns"], design["fitted"]["columns"])
        for key, row_key in (("x_development", "development_rows"),
                             ("x_validation", "validation_rows")):
            self.assertEqual(len(design[key]), len(design[row_key]))
            self.assertTrue(all(len(row) == len(design["columns"]) for row in design[key]))


if __name__ == "__main__":
    unittest.main()
