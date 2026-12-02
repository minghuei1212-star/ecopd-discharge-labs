"""Aggregate-only evaluation of fixed OOF predictions in original train patients.

No clinical source files or model fits are read here. Calibration is diagnostic
only and never changes probabilities. Paired intervals condition on the fixed
OOF predictions: overlapping CV development fits and redevelopment uncertainty
are not captured by resampling the validation-patient clusters alone.
"""

from collections import defaultdict
from collections.abc import Mapping
import math
import random

from portable_lr import (auroc, average_precision, brier, calibration,
                         _gradient_hessian, _objective, _solve, _dot, _sigmoid)


def _key(value):
    if value is None or isinstance(value, bool):
        raise ValueError('Nonempty canonical patient and encounter keys required')
    text = str(value)
    if not text or text != text.strip():
        raise ValueError('Nonempty canonical patient and encounter keys required')
    return text


def _scores(values, length, name):
    result = list(values)
    if len(result) != length:
        raise ValueError(name + ' must align with every OOF row')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or
           not math.isfinite(v) or not 0 <= v <= 1 for v in result):
        raise ValueError(name + ' must be finite numeric probabilities in [0,1]')
    return [float(v) for v in result]


def _validated_rows(rows, outcome):
    records = list(rows)
    if not records or not isinstance(outcome, str) or not outcome:
        raise ValueError('Nonempty original-train OOF rows and outcome required')
    if any(not isinstance(row, Mapping) for row in records):
        raise ValueError('Explicit original-train row mappings required')
    encounters, people, folds, labels = set(), set(), {}, []
    has_fold = [('fold' in row) for row in records]
    if any(has_fold) and not all(has_fold):
        raise ValueError('Fold metadata must be present for every row or none')
    for row in records:
        if not isinstance(row, Mapping) or row.get('split') != 'train':
            raise ValueError('Evaluation accepts original split=train rows only')
        person, encounter = _key(row.get('subject_id')), _key(row.get('hadm_id'))
        if encounter in encounters:
            raise ValueError('OOF encounter keys must be unique')
        encounters.add(encounter); people.add(person)
        raw_labels = row.get('labels')
        if not isinstance(raw_labels, Mapping):
            raise ValueError('Explicit outcome mapping required')
        label = raw_labels.get(outcome)
        if type(label) is not int or label not in (0, 1):
            raise ValueError('OOF outcomes must be known integer zero/one')
        labels.append(label)
        if all(has_fold):
            fold = row['fold']
            if type(fold) is not int or fold < 0:
                raise ValueError('Invalid OOF fold metadata')
            previous = folds.setdefault(person, fold)
            if previous != fold:
                raise ValueError('A patient cannot span OOF folds')
    if set(labels) != {0, 1}:
        raise ValueError('OOF discrimination evaluation requires both classes')
    return records, labels, people


def _validate_fold_null(rows, labels, probability):
    """When fold metadata is supplied, independently reject global-y constants."""
    if 'fold' not in rows[0]:
        return 'supplied_per_index; fold metadata not available for independent null check'
    folds = {row['fold'] for row in rows}
    if len(folds) < 2:
        raise ValueError('Fold-specific null verification requires multiple folds')
    for fold in folds:
        development = [y for row, y in zip(rows, labels) if row['fold'] != fold]
        expected = math.fsum(development) / len(development)
        supplied = [p for row, p in zip(rows, probability) if row['fold'] == fold]
        if any(not math.isclose(p, expected, rel_tol=0.0, abs_tol=1e-12) for p in supplied):
            raise ValueError('Null must use each fold-development event rate only')
    return 'independently checked against other-fold event rates'


def calibration_estimates(labels, probability):
    """Joint intercept/slope and offset-only CITL; no prediction recalibration.

    Newton/line-search logic is carried forward from lace_baseline_v001. Only
    input guards and OOF wording are changed; parameters remain evaluation-only.
    """
    labels = list(labels)
    scores = _scores(probability, len(labels), 'Calibration probabilities')
    if any(type(y) is not int or y not in (0, 1) for y in labels):
        raise ValueError('Calibration labels must be known integer zero/one')
    if not labels or set(labels) != {0, 1}:
        return {'intercept': None, 'slope': None, 'calibration_in_the_large': None,
                'status': 'not_estimable', 'reason': 'requires_both_oof_classes'}
    logits = [math.log(min(max(p, 1e-12), 1-1e-12) /
                       (1-min(max(p, 1e-12), 1-1e-12))) for p in scores]
    lower, upper = -100.0, 100.0
    for _ in range(100):
        middle = (lower + upper) / 2
        gradient = math.fsum(_sigmoid(x + middle) - y for x, y in zip(logits, labels))
        if gradient > 0:
            upper = middle
        else:
            lower = middle
        if upper - lower <= 1e-10:
            break
    citl = (lower + upper) / 2
    base = {'intercept': None, 'slope': None, 'calibration_in_the_large': citl,
            'method': 'diagnostic joint unpenalized OOF logit calibration; offset-only intercept also reported'}
    mean = math.fsum(logits) / len(logits)
    scale = math.sqrt(math.fsum((x-mean)**2 for x in logits) / len(logits))
    if scale <= 1e-12:
        return {**base, 'status': 'not_estimable', 'reason': 'constant_predictions'}
    positives = [x for x, y in zip(logits, labels) if y]
    negatives = [x for x, y in zip(logits, labels) if not y]
    if max(negatives) <= min(positives) or max(positives) <= min(negatives):
        return {**base, 'status': 'not_estimable', 'reason': 'complete_or_quasi_separation'}
    matrix = [[1.0, (x-mean)/scale] for x in logits]
    fraction = sum(labels)/len(labels)
    coefficients = [math.log(fraction/(1-fraction)), 0.0]
    current = _objective(matrix, labels, coefficients, 0.0)
    converged = False
    try:
        for _ in range(200):
            gradient, hessian = _gradient_hessian(matrix, labels, coefficients, 0.0)
            if max(map(abs, gradient)) <= 1e-7:
                converged = True
                break
            direction = _solve(hessian, gradient)
            decrease = _dot(gradient, direction)
            if not math.isfinite(decrease) or decrease <= 0:
                break
            step = 1.0
            for _ in range(40):
                trial = [a-step*b for a, b in zip(coefficients, direction)]
                objective = _objective(matrix, labels, trial, 0.0)
                if objective <= current - 1e-4*step*decrease:
                    coefficients, current = trial, objective
                    break
                step *= .5
            else:
                break
        if not converged:
            return {**base, 'status': 'not_estimable', 'reason': 'calibration_not_converged'}
        slope = coefficients[1]/scale
        intercept = coefficients[0]-slope*mean
        if not all(map(math.isfinite, (intercept, slope))):
            raise ArithmeticError('Nonfinite diagnostic calibration coefficient')
        return {**base, 'intercept': intercept, 'slope': slope,
                'status': 'estimated', 'reason': None}
    except (ArithmeticError, OverflowError, ValueError):
        return {**base, 'status': 'not_estimable', 'reason': 'singular_or_nonfinite_calibration'}


def evaluate_oof(rows, outcome, probability, null_probability, *, bins=5):
    """Evaluate original-train OOF predictions and supplied per-fold null values.

    The caller supplies the event-rate constant learned in each development
    fold, in validation-row order. This function never derives a full-sample
    constant. If rows carry fold IDs, it verifies the supplied fold constants.
    """
    records, labels, people = _validated_rows(rows, outcome)
    scores = _scores(probability, len(records), 'OOF probabilities')
    null = _scores(null_probability, len(records), 'Fold null probabilities')
    null_check = _validate_fold_null(records, labels, null)
    return {
        'n_index': len(records), 'n_people': len(people), 'events': sum(labels),
        'positive_people': len({_key(r['subject_id']) for r, y in zip(records, labels) if y}),
        'oof_prevalence': sum(labels)/len(labels),
        'auroc': auroc(labels, scores), 'average_precision': average_precision(labels, scores),
        'brier': brier(labels, scores),
        'brier_null_fold_training_prevalence': brier(labels, null),
        'null_probability_min': min(null), 'null_probability_max': max(null),
        'fold_null_check': null_check,
        'calibration': calibration_estimates(labels, scores),
        'calibration_bins_5': calibration(labels, scores, bins=bins),
        'calibration_applied_to_predictions': False,
        'scope': 'original-training-patient pooled OOF diagnostic evaluation only',
    }


def _quantile(values, q):
    ordered = sorted(values)
    if not ordered:
        return None
    point = (len(ordered)-1)*q
    low = int(point); high = min(low+1, len(ordered)-1)
    return ordered[low] + (ordered[high]-ordered[low])*(point-low)


def paired_cluster_bootstrap(rows, outcome, baseline_probability,
                             augmented_probability, *, replicates=500,
                             seed=20261128):
    """B−A intervals using identical patient-cluster draws for both fixed scores.

    A patient draw includes every supplied admission/index for that patient.
    Single-class bootstrap draws are skipped and counted. These descriptive
    intervals neither refit models nor cover the overlapping-fold development
    process, model selection, or future independent validation uncertainty.
    """
    if type(replicates) is not int or replicates < 0:
        raise ValueError('Bootstrap replicate count must be a nonnegative integer')
    if type(seed) is not int:
        raise ValueError('Bootstrap seed must be an integer')
    records, labels, people = _validated_rows(rows, outcome)
    a = _scores(baseline_probability, len(records), 'Baseline probabilities')
    b = _scores(augmented_probability, len(records), 'Augmented probabilities')
    groups = defaultdict(list)
    for index, row in enumerate(records):
        groups[_key(row['subject_id'])].append(index)
    keys = sorted(groups)
    metrics = {'auroc': auroc, 'average_precision': average_precision, 'brier': brier}
    point = {name: metric(labels, b)-metric(labels, a) for name, metric in metrics.items()}
    differences = {name: [] for name in metrics}
    rng = random.Random(seed)
    skipped = 0
    for _ in range(replicates):
        sampled = [i for _ in keys for i in groups[keys[rng.randrange(len(keys))]]]
        sample_y = [labels[i] for i in sampled]
        if set(sample_y) != {0, 1}:
            skipped += 1
            continue
        sample_a, sample_b = [a[i] for i in sampled], [b[i] for i in sampled]
        for name, metric in metrics.items():
            differences[name].append(metric(sample_y, sample_b)-metric(sample_y, sample_a))
    return {
        'method': 'paired original-train patient-cluster percentile bootstrap of fixed OOF predictions',
        'difference_direction': 'augmented_minus_baseline; negative delta Brier is better',
        'seed': seed, 'n_requested': replicates, 'n_valid': replicates-skipped,
        'n_skipped_single_class': skipped, 'n_patient_clusters': len(people),
        'same_patient_draws_for_both_models': True, 'model_refit': False,
        'point_difference': point,
        'intervals_95': {name: {'lower': _quantile(values, .025),
                                'upper': _quantile(values, .975)}
                         for name, values in differences.items()},
        'interpretation': 'Conditional descriptive differences only; overlapping CV fits, redevelopment and model-selection uncertainty are not captured.',
    }
