"""Pure preprocessing for grouped CV inside the frozen original training set.

No source files, outcomes, models, tuning, or held-out-test data are read here.
Only the three prespecified laboratory features may be median imputed. The
four LACE inputs and any selected medication exposure must already be known.
Scaling remains the responsibility of the fold-development-only LR solver.
"""

from collections.abc import Mapping
import hashlib
import math
from statistics import median


LACE_FEATURES = ('L', 'A', 'C', 'E')
LAB_FEATURES = ('lab_creatinine_last48', 'lab_hemoglobin_last48',
                'lab_bicarbonate_last48')
MED_FEATURE = 'med_systemic_steroid_observed48'
ALLOWED_FEATURES = LACE_FEATURES + LAB_FEATURES + (MED_FEATURE,)
FOLD_PREFIX = 'ECOPD_TRAIN_CV_v001|'
FIT_PARTITION = 'fold_development_in_original_train'
_UNSET = object()


class PreprocessingError(ValueError):
    """Sanitized reason/feature for explicit, reportable preprocessing gates."""

    def __init__(self, reason, feature=None):
        self.reason = reason
        self.feature = feature
        super().__init__(reason + (':' + str(feature) if feature else ''))


def _identifier(value):
    if value is None or isinstance(value, bool):
        raise PreprocessingError('empty_or_invalid_identifier')
    text = str(value)
    if not text or not text.strip() or text != text.strip():
        raise PreprocessingError('empty_or_noncanonical_identifier')
    return text


def _fold_settings(held_fold=_UNSET, n_folds=5):
    if type(n_folds) is not int or n_folds < 2:
        raise PreprocessingError('invalid_fold_count')
    if held_fold is not _UNSET and (type(held_fold) is not int or
                                   not 0 <= held_fold < n_folds):
        raise PreprocessingError('invalid_held_fold')


def patient_fold(subject_id, n_folds=5):
    """Outcome-independent patient assignment; exact UTF-8 SHA256 prefix rule."""
    _fold_settings(n_folds=n_folds)
    raw = hashlib.sha256((FOLD_PREFIX + _identifier(subject_id)).encode('utf-8')).digest()
    return int.from_bytes(raw[:8], 'big') % n_folds


def finite_number(value):
    """Return a finite number or missing; booleans/censored text are not values."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def validate_train_rows(rows):
    """Reject test/unassigned rows and duplicate encounter keys before X or y use.

    The frozen source's split assignments are inputs, never reassigned here.
    Labels are deliberately neither required nor accessed. Return input-order
    row references without changing any record or feature dictionary.
    """
    records = list(rows)
    encounters = set()
    for row in records:
        if not isinstance(row, Mapping):
            raise PreprocessingError('row_must_be_mapping')
        if row.get('split') != 'train':
            raise PreprocessingError('original_training_rows_only')
        _identifier(row.get('subject_id'))
        encounter = _identifier(row.get('hadm_id'))
        if encounter in encounters:
            raise PreprocessingError('duplicate_encounter_key')
        encounters.add(encounter)
        if not isinstance(row.get('features'), Mapping):
            raise PreprocessingError('features_must_be_mapping')
    return records


def partition_fold(rows, held_fold, n_folds=5):
    """Split original-train rows by patient, without inspecting any labels."""
    _fold_settings(held_fold, n_folds)
    records = validate_train_rows(rows)
    development, validation = [], []
    for row in records:
        target = validation if patient_fold(row['subject_id'], n_folds) == held_fold else development
        target.append(row)
    development_people = {_identifier(r['subject_id']) for r in development}
    validation_people = {_identifier(r['subject_id']) for r in validation}
    if development_people & validation_people:
        raise PreprocessingError('patient_fold_overlap')
    audit = {'held_fold': held_fold, 'n_folds': n_folds,
             'n_development_rows': len(development), 'n_validation_rows': len(validation),
             'n_development_people': len(development_people),
             'n_validation_people': len(validation_people), 'patient_overlap': 0,
             'empty_development': not development, 'empty_validation': not validation,
             'original_partition': 'train', 'labels_used_to_assign_fold': False}
    return development, validation, audit


def _feature_settings(features, impute_features, add_missing_indicators):
    if isinstance(features, (str, bytes)) or isinstance(impute_features, (str, bytes)):
        raise PreprocessingError('feature_names_require_sequences')
    names, requested_imputation = tuple(features), tuple(impute_features)
    if any(not isinstance(name, str) for name in names + requested_imputation):
        raise PreprocessingError('feature_names_must_be_strings')
    if not names or len(names) != len(set(names)):
        raise PreprocessingError('nonempty_unique_features_required')
    if not set(LACE_FEATURES).issubset(names):
        raise PreprocessingError('all_four_lace_features_required')
    if not set(names).issubset(ALLOWED_FEATURES):
        raise PreprocessingError('feature_outside_prespecified_whitelist')
    if not set(requested_imputation).issubset(LAB_FEATURES):
        raise PreprocessingError('only_prespecified_laboratories_may_be_imputed')
    if len(requested_imputation) != len(set(requested_imputation)):
        raise PreprocessingError('duplicate_imputation_feature_names')
    if type(add_missing_indicators) is not bool:
        raise PreprocessingError('explicit_missing_indicator_policy_required')
    imputed = tuple(name for name in names if name in requested_imputation)
    columns = list(names) + ([name + '__missing' for name in imputed]
                             if add_missing_indicators else [])
    return names, imputed, columns


def _numeric_features(row, names, imputed):
    values = {}
    for name in names:
        value = finite_number(row['features'].get(name))
        if value is None and name not in imputed:
            raise PreprocessingError('required_feature_missing_or_nonfinite', name)
        if value is not None and name in ('A', MED_FEATURE) and value not in (0.0, 1.0):
            raise PreprocessingError('binary_feature_outside_zero_one', name)
        if value is not None and name in LAB_FEATURES and value < 0:
            raise PreprocessingError('negative_laboratory_value', name)
        values[name] = value
    return values


def fit_preprocessor(development_rows, features, *, held_fold, n_folds=5,
                     impute_features=LAB_FEATURES, add_missing_indicators=True):
    """Fit only outside the held patient fold and only within original train.

    All selected lab indicators are retained, including constant indicators.
    All-missing development labs fail. Constant raw/filled features are explicit
    metadata; an added medication feature without both 0 and 1 fails the gate.
    No held-fold values or labels are inspected, and no feature is auto-dropped.
    """
    _fold_settings(held_fold, n_folds)
    records = validate_train_rows(development_rows)
    if not records:
        raise PreprocessingError('empty_development_rows')
    if any(patient_fold(r['subject_id'], n_folds) == held_fold for r in records):
        raise PreprocessingError('held_fold_in_development_input')
    names, imputed, columns = _feature_settings(features, impute_features,
                                                add_missing_indicators)
    numeric = [_numeric_features(row, names, imputed) for row in records]
    medians, observed_counts, missing_counts = {}, {}, {}
    constants, constant_indicators = [], []
    for name in names:
        column = [r[name] for r in numeric]
        observed = [value for value in column if value is not None]
        observed_counts[name] = len(observed)
        missing_counts[name] = len(column) - len(observed)
        if not observed:
            raise PreprocessingError('all_missing_development_feature', name)
        if name in imputed:
            medians[name] = float(median(observed))
            filled = [medians[name] if value is None else value for value in column]
            if not missing_counts[name] or not observed_counts[name]:
                constant_indicators.append(name + '__missing')
        else:
            filled = column
        if len(set(filled)) <= 1:
            constants.append(name)
        if name == MED_FEATURE and set(filled) != {0.0, 1.0}:
            raise PreprocessingError('constant_medication_feature', name)
    return {'fit_partition': FIT_PARTITION, 'held_fold': held_fold, 'n_folds': n_folds,
            'feature_names': list(names), 'columns': columns,
            'impute_features': list(imputed), 'add_missing_indicators': add_missing_indicators,
            'medians': medians, 'observed_counts': observed_counts, 'missing_counts': missing_counts,
            'constant_value_features': constants,
            'constant_missing_indicator_features': constant_indicators,
            'n_development_rows': len(records),
            'n_development_people': len({_identifier(r['subject_id']) for r in records}),
            'labels_used_in_preprocessing': False, 'features_automatically_dropped': []}


def transform_rows(rows, fitted, *, role='validation'):
    """Apply already fitted fold medians; do not update them or inspect labels."""
    if not isinstance(fitted, Mapping) or fitted.get('fit_partition') != FIT_PARTITION:
        raise PreprocessingError('invalid_fitted_partition')
    if role not in ('development', 'validation'):
        raise PreprocessingError('invalid_transform_role')
    held_fold, n_folds = fitted['held_fold'], fitted['n_folds']
    _fold_settings(held_fold, n_folds)
    names, imputed, columns = _feature_settings(fitted['feature_names'],
                                                fitted['impute_features'],
                                                fitted['add_missing_indicators'])
    if list(fitted.get('columns', [])) != columns:
        raise PreprocessingError('invalid_fitted_columns')
    medians = {name: finite_number(fitted.get('medians', {}).get(name)) for name in imputed}
    if any(value is None for value in medians.values()):
        raise PreprocessingError('fitted_medians_must_be_finite')
    records = validate_train_rows(rows)
    for row in records:
        is_held = patient_fold(row['subject_id'], n_folds) == held_fold
        if is_held != (role == 'validation'):
            raise PreprocessingError('row_outside_transform_fold_role')
    matrix = []
    for row in records:
        values = _numeric_features(row, names, imputed)
        line = [medians[name] if values[name] is None else values[name] for name in names]
        if fitted['add_missing_indicators']:
            line += [int(values[name] is None) for name in imputed]
        matrix.append(line)
    return {'matrix': matrix, 'columns': columns}


def build_fold_design(rows, held_fold, features, *, n_folds=5,
                      impute_features=LAB_FEATURES, add_missing_indicators=True):
    """Return paired fold matrices with an explicit, train-only preprocessing fit."""
    development, validation, audit = partition_fold(rows, held_fold, n_folds)
    if not development:
        raise PreprocessingError('empty_development_rows')
    if not validation:
        raise PreprocessingError('empty_validation_fold')
    fitted = fit_preprocessor(development, features, held_fold=held_fold,
                              n_folds=n_folds, impute_features=impute_features,
                              add_missing_indicators=add_missing_indicators)
    x_development = transform_rows(development, fitted, role='development')
    x_validation = transform_rows(validation, fitted, role='validation')
    return {'development_rows': development, 'validation_rows': validation,
            'x_development': x_development['matrix'], 'x_validation': x_validation['matrix'],
            'columns': fitted['columns'], 'fitted': fitted, 'partition_audit': audit}
