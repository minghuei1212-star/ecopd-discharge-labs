"""Fixed-fold, original-training-only laboratory decomposition and refit bootstrap.

No feature/penalty selection occurs. A bootstrap patient draw is made once and
used in every development fold, held fold, and model. Integer cluster weights
are mathematically equivalent to expanding each patient's admissions. Missing
laboratory values, scaling, and ridge coefficients are re-fitted in each draw.
"""
import os
for _variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_variable] = '1'
from collections import Counter
import hashlib
import math
import random
from statistics import median

import numpy as np
from portable_lr import auroc, average_precision, brier, calibration, _solve as _portable_solve
from cv_evaluation_reference import calibration_estimates

LACE = ('L', 'A', 'C', 'E')
LABS = ('lab_creatinine_last48', 'lab_hemoglobin_last48', 'lab_bicarbonate_last48')
MODELS = ('LACE', 'LACE_MISSING3', 'LACE_VALUES3', 'LACE_LAB3')
PAIRS = (('LACE', 'LACE_LAB3'), ('LACE', 'LACE_MISSING3'),
         ('LACE_MISSING3', 'LACE_LAB3'),
         ('LACE_VALUES3', 'LACE_LAB3'))
OUTCOMES = ('readmission', 'mortality')


class AnalysisBlocked(ValueError):
    """Sanitized reportable class/coverage/preprocessing failure."""


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _hashfold(subject):
    digest = hashlib.sha256(('ECOPD_TRAIN_CV_v001|' + str(subject)).encode()).digest()
    return int.from_bytes(digest[:8], 'big') % 5


def original_split(subject):
    digest = hashlib.sha256(('ECOPD_LACE_v001|' + str(subject)).encode()).digest()
    return 'train' if int.from_bytes(digest[:8], 'big') % 10000 < 8000 else 'test'


def validate_rows(rows):
    records = list(rows)
    seen = set()
    for row in records:
        # Reject reserved rows before touching their IDs, labels, or features.
        if row.get('split') != 'train':
            raise ValueError('Only original split=train rows are accepted')
        if not row.get('subject_id') or not row.get('hadm_id'):
            raise ValueError('Nonempty patient/encounter identifiers required')
        if original_split(row['subject_id']) != 'train':
            raise ValueError('Original training split hash mismatch')
        key = str(row['hadm_id'])
        if key in seen:
            raise ValueError('Duplicate encounter')
        seen.add(key)
        if row.get('fold', _hashfold(row['subject_id'])) != _hashfold(row['subject_id']):
            raise ValueError('Patient fixed fold hash mismatch')
        if type(row.get('quality', {}).get('publication_horizon_interior')) is not bool:
            raise ValueError('Explicit symmetric interior flag required for every row')
    return records


def select_sample(rows, outcome, interior, *, cohort='main_3556', first=False):
    records = validate_rows(rows)
    if outcome not in OUTCOMES or type(interior) is not bool or cohort not in ('main_3556', 'base_2749', 'all_4237') or type(first) is not bool:
        raise ValueError('Fixed outcome and explicit sample required')
    chosen = []
    for row in records:
        if cohort not in row['cohorts']:
            continue
        if interior and not row['quality']['publication_horizon_interior']:
            continue
        if first:
            if type(row['quality'].get('publication_first_interior_main')) is not bool:
                raise ValueError('Explicit pre-outcome first interior index flag required')
            if not row['quality']['publication_first_interior_main']:
                continue
        label = row['labels'][outcome]
        if label is None:
            continue
        if type(label) is not int or label not in (0, 1):
            raise ValueError('Invalid binary outcome')
        if not all(finite(row['features'].get(name)) for name in LACE):
            continue
        if row['features']['A'] not in (0, 1):
            raise ValueError('A must be known binary')
        for name in LABS:
            value = row['features'].get(name)
            if value is not None and (not finite(value) or value < 0):
                raise ValueError('Laboratory must be nonnegative finite or missing')
        chosen.append(row)
    return sorted(chosen, key=lambda row: (str(row['subject_id']), str(row['hadm_id'])))


def sample_counts(rows, outcome):
    return {'indexes': len(rows), 'people': len({str(r['subject_id']) for r in rows}),
            'events': sum(r['labels'][outcome] for r in rows),
            'non_events': sum(1-r['labels'][outcome] for r in rows),
            'positive_people': len({str(r['subject_id']) for r in rows if r['labels'][outcome]}),
            'negative_people': len({str(r['subject_id']) for r in rows if not r['labels'][outcome]})}


def feasibility(rows, outcome, minimum_development=20, minimum_validation=5):
    validate_rows(rows)
    details, reasons = [], []
    for fold in range(5):
        dev = [r for r in rows if _hashfold(r['subject_id']) != fold]
        val = [r for r in rows if _hashfold(r['subject_id']) == fold]
        dc, vc = sample_counts(dev, outcome), sample_counts(val, outcome)
        local = []
        if dc['positive_people'] < minimum_development:
            local.append('development_positive_people_below_fixed_policy')
        if vc['positive_people'] < minimum_validation:
            local.append('validation_positive_people_below_fixed_policy')
        if not dc['negative_people'] or not vc['negative_people']:
            local.append('requires_two_classes')
        details.append({'fold': fold, 'development': dc, 'validation': vc, 'reasons': local})
        reasons.extend('fold'+str(fold)+':'+reason for reason in local)
    return {'overall': sample_counts(rows, outcome), 'folds': details,
            'eligible': not reasons, 'reasons': reasons,
            'policy_is_not_a_sample_size_adequacy_formula': True}


def cluster_weights(rows, rng):
    """Uniformly sample N patient clusters once, return per-original-row counts."""
    people = sorted({str(r['subject_id']) for r in rows})
    if not people:
        raise AnalysisBlocked('empty_patient_sample')
    draw = Counter(people[rng.randrange(len(people))] for _ in people)
    return np.array([draw[str(r['subject_id'])] for r in rows], dtype=np.int64)


def weighted_median(values, weights):
    """Ordinary median of the conceptual integer-frequency-expanded sample."""
    v, w = np.asarray(values, dtype=float), np.asarray(weights, dtype=np.int64)
    active = np.isfinite(v) & (w > 0)
    if not np.any(active):
        raise AnalysisBlocked('all_missing_development_laboratory')
    ordered = np.argsort(v[active], kind='stable')
    sv, sw = v[active][ordered], w[active][ordered]
    cumsum, total = np.cumsum(sw), int(sw.sum())
    left, right = (total-1)//2, total//2
    return float((sv[np.searchsorted(cumsum, left, side='right')]+
                  sv[np.searchsorted(cumsum, right, side='right')])/2)


def _sigmoid(z):
    answer = np.empty_like(z, dtype=float)
    positive = z >= 0
    answer[positive] = 1/(1+np.exp(-z[positive]))
    expz = np.exp(z[~positive])
    answer[~positive] = expz/(1+expz)
    return answer


def solve_small(matrix, vector):
    """Portable pivoted elimination avoids a broken Windows LAPACK backend.

    The original portable LR's exact small-Hessian algorithm is reused. NumPy
    arrays and matrix products remain, but np.linalg.solve is never called.
    """
    return np.asarray(_portable_solve(np.asarray(matrix).tolist(), np.asarray(vector).tolist()), dtype=float)


def weighted_hessian(matrix, curvature):
    """Compute X' diag(curvature) X without the broken Windows BLAS GEMM.

    optimize=False keeps this as direct summation rather than a BLAS dispatch.
    All matrix-vector products remain unchanged and were isolated as working.
    """
    return np.einsum('ij,ik,i->jk', matrix, matrix, curvature, optimize=False)


def matvec(matrix, vector):
    """Direct matrix-vector summation; deliberately bypass BLAS at any size."""
    return np.einsum('ij,j->i', matrix, vector, optimize=False)


def crossvec(matrix, vector):
    return np.einsum('ij,i->j', matrix, vector, optimize=False)


def vecdot(left, right):
    return float(np.sum(np.asarray(left)*np.asarray(right)))


def weighted_fit_predict(x_train, y_train, x_valid, weights, *, C=1, max_iter=200, tol=1e-8):
    """Same sum-loss+L2 objective as portable_lr, with integer cluster weights.

    Unpenalized intercept; population mean/SD use development frequency weights.
    All inputs are already imputed by development-fold weighted lab medians.
    """
    x, y = np.asarray(x_train, dtype=float), np.asarray(y_train, dtype=float)
    v, w = np.asarray(x_valid, dtype=float), np.asarray(weights, dtype=float)
    if x.ndim != 2 or not 1 <= x.shape[1] <= 16 or v.ndim != 2 or v.shape[1] != x.shape[1]:
        raise ValueError('Aligned one to sixteen feature matrices required')
    if y.shape != (len(x),) or w.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(v).all():
        raise ValueError('Aligned finite design and weights required')
    if not np.isfinite(w).all() or np.any(w < 0) or np.any(w != np.floor(w)) or w.sum() <= 0:
        raise ValueError('Nonnegative integer frequency weights required')
    if not np.isin(y, [0, 1]).all() or set(y[w > 0]) != {0., 1.}:
        raise AnalysisBlocked('single_class_development')
    if not math.isfinite(C) or C <= 0 or not math.isfinite(tol) or tol <= 0 or max_iter < 1:
        raise ValueError('Positive fit settings required')
    total = float(w.sum())
    mean = np.sum(x*w[:, None], axis=0)/total
    variance = np.sum((x-mean)**2*w[:, None], axis=0)/total
    scale = np.sqrt(variance)
    scale[scale == 0] = 1
    design = np.column_stack([np.ones(len(x)), (x-mean)/scale])
    validation = np.column_stack([np.ones(len(v)), (v-mean)/scale])
    event = vecdot(w, y)
    beta = np.zeros(x.shape[1]+1)
    beta[0] = math.log(event/(total-event))
    penalty = 1/C

    def objective(coef):
        risk = (1-2*y)*matvec(design, coef)
        return vecdot(w, np.logaddexp(0, risk)) + .5*penalty*vecdot(coef[1:], coef[1:])

    def derivatives(coef):
        score = matvec(design, coef)
        probability = _sigmoid(score)
        residual = np.where(y == 1, -_sigmoid(-score), probability)
        gradient = crossvec(design, w*residual)
        gradient[1:] += penalty*coef[1:]
        curvature = w*probability*_sigmoid(-score)
        hessian = weighted_hessian(design, curvature)
        hessian[1:, 1:] += penalty*np.eye(len(coef)-1)
        return gradient, hessian

    current, converged, steps = objective(beta), False, 0
    for _ in range(max_iter):
        gradient, hessian = derivatives(beta)
        if np.max(np.abs(gradient)) <= tol:
            converged = True
            break
        direction = solve_small(hessian, gradient)
        if np.max(np.abs(direction)) <= tol*(1+np.max(np.abs(beta))):
            converged = True
            break
        decrease = vecdot(gradient, direction)
        if not math.isfinite(decrease) or decrease <= 0:
            raise ArithmeticError('Newton direction did not decrease objective')
        step = 1.
        for _ in range(36):
            trial = beta-step*direction
            candidate = objective(trial)
            if candidate <= current-1e-4*step*decrease:
                beta, current, steps = trial, candidate, steps+1
                break
            step *= .5
        else:
            break
    if not converged:
        converged = bool(np.max(np.abs(derivatives(beta)[0])) <= tol)
    if not converged:
        raise AnalysisBlocked('ridge_fit_not_converged')
    predictions = _sigmoid(matvec(validation, beta))
    if not np.isfinite(predictions).all():
        raise ArithmeticError('Nonfinite predictions')
    return predictions, {'converged': True, 'iterations': steps, 'objective': current,
                         'means': mean.tolist(), 'scales': scale.tolist(),
                         'coefficients_standardized': beta.tolist(),
                         'coefficients_raw': [float(beta[0]-np.sum(beta[1:]*mean/scale))]+(beta[1:]/scale).tolist(),
                         'development_frequency_weight': int(total)}


def fold_design(rows, fold, model, weights):
    if model not in MODELS:
        raise ValueError('Fixed decomposition model required')
    weights = np.asarray(weights)
    if weights.shape != (len(rows),) or np.any(weights < 0) or np.any(weights != np.floor(weights)):
        raise ValueError('Aligned nonnegative integer row weights required')
    folds = np.array([_hashfold(r['subject_id']) for r in rows])
    dev = np.flatnonzero((folds != fold) & (weights > 0))
    val = np.flatnonzero((folds == fold) & (weights > 0))
    if not len(dev) or not len(val):
        raise AnalysisBlocked('empty_bootstrap_fold')
    dev_people = {str(rows[i]['subject_id']) for i in dev}
    val_people = {str(rows[i]['subject_id']) for i in val}
    if dev_people & val_people:
        raise ValueError('Patient leaked across fold')
    base = np.array([[r['features'][name] for name in LACE] for r in rows], dtype=float)
    raw = np.array([[r['features'].get(name) if r['features'].get(name) is not None else np.nan
                     for name in LABS] for r in rows], dtype=float)
    missing = np.isnan(raw).astype(float)
    columns, medians = list(LACE), {}
    if model in ('LACE_VALUES3', 'LACE_LAB3'):
        filled = raw.copy()
        for j, name in enumerate(LABS):
            middle = weighted_median(raw[dev, j], weights[dev])
            medians[name] = middle
            filled[np.isnan(filled[:, j]), j] = middle
        base = np.column_stack([base, filled])
        columns.extend(LABS)
    if model in ('LACE_MISSING3', 'LACE_LAB3'):
        base = np.column_stack([base, missing])
        columns.extend(name+'__missing' for name in LABS)
    return {'development': dev, 'validation': val, 'x_development': base[dev],
            'x_validation': base[val], 'development_weights': weights[dev],
            'validation_weights': weights[val], 'columns': columns, 'medians': medians,
            'patient_overlap': 0}


def repeated_metrics(labels, predictions, weights):
    labels, predictions, weights = np.asarray(labels), np.asarray(predictions), np.asarray(weights)
    if weights.shape != labels.shape or predictions.shape != labels.shape:
        raise ValueError('Aligned metric arrays required')
    if np.any(weights < 0) or np.any(weights != np.floor(weights)):
        raise ValueError('Integer metric frequency weights required')
    y = np.repeat(labels, weights.astype(np.int64)).tolist()
    p = np.repeat(predictions, weights.astype(np.int64)).tolist()
    if set(y) != {0, 1}:
        raise AnalysisBlocked('single_class_validation')
    return {'auroc': auroc(y, p), 'average_precision': average_precision(y, p), 'brier': brier(y, p)}


def fit_oof(rows, outcome, weights=None, *, save_fits=False, models=MODELS):
    """Rebuild every model and fold under one shared cluster frequency draw."""
    validate_rows(rows)
    if weights is None:
        weights = np.ones(len(rows), dtype=np.int64)
    weights = np.asarray(weights)
    if weights.shape != (len(rows),) or not np.isfinite(weights).all() or np.any(weights < 0) or np.any(weights != np.floor(weights)):
        raise ValueError('Aligned nonnegative integer patient frequencies required')
    weights = weights.astype(np.int64)
    # Require the same patient multiplier on all of that patient's encounters.
    patient_weights = {}
    for row, weight in zip(rows, weights):
        key = str(row['subject_id'])
        if patient_weights.setdefault(key, int(weight)) != int(weight):
            raise ValueError('Patient frequency differs across encounters')
    if len(weights) != len(rows):
        raise ValueError('Aligned weights required')
    labels = np.array([r['labels'][outcome] for r in rows], dtype=np.int64)
    predictions, model_results, private_models = {}, {}, {}
    if not models or not set(models).issubset(MODELS):
        raise ValueError('Fixed model names required')
    for model in models:
        probability = np.zeros(len(rows))
        null = np.zeros(len(rows))
        seen = np.zeros(len(rows), dtype=int)
        fitted = []
        for fold in range(5):
            design = fold_design(rows, fold, model, weights)
            dev, val = design['development'], design['validation']
            if set(labels[val].tolist()) != {0, 1}:
                raise AnalysisBlocked('single_class_held_fold')
            p, fit = weighted_fit_predict(design['x_development'], labels[dev],
                                          design['x_validation'], weights[dev])
            probability[val] = p
            null[val] = vecdot(labels[dev], weights[dev])/float(weights[dev].sum())
            seen[val] += 1
            if save_fits:
                fitted.append({'fold': fold, 'columns': design['columns'],
                               'medians': design['medians'], 'solver': fit,
                               'patient_overlap': 0})
        if not np.all(seen[weights > 0] == 1) or np.any(seen[weights == 0]):
            raise ArithmeticError('Incomplete or repeated OOF validation')
        metrics = repeated_metrics(labels, probability, weights)
        metrics['brier_null_fold_training_prevalence'] = repeated_metrics(labels, null, weights)['brier']
        model_results[model] = metrics
        predictions[model] = probability
        private_models[model] = fitted
    return {'models': model_results,
            'pairs': {b+'__minus__'+a: {metric: model_results[b][metric]-model_results[a][metric]
                                      for metric in ('auroc', 'average_precision', 'brier')}
                      for a, b in PAIRS if a in models and b in models},
            'predictions': predictions, 'fold_models': private_models}


def point_diagnostics(rows, outcome, fitted):
    labels = [r['labels'][outcome] for r in rows]
    for name, result in fitted['models'].items():
        probability = fitted['predictions'][name].tolist()
        result['calibration'] = calibration_estimates(labels, probability)
        result['calibration_bins_5'] = calibration(labels, probability, bins=5)
        result['n_design_slopes'] = {'LACE': 4, 'LACE_MISSING3': 7,
                                   'LACE_VALUES3': 7, 'LACE_LAB3': 10}[name]


def weighted_calibration(labels, probability, weights):
    """Unpenalized diagnostic calibration; never changes model probabilities."""
    y, p, w = np.asarray(labels, dtype=float), np.asarray(probability, dtype=float), np.asarray(weights, dtype=float)
    active = w > 0
    y, p, w = y[active], p[active], w[active]
    if not len(y) or set(y.tolist()) != {0., 1.}:
        return {'calibration_intercept': None, 'calibration_slope': None, 'calibration_in_the_large': None, 'calibration_status': 'requires_both_classes'}
    p = np.clip(p, 1e-12, 1-1e-12)
    logits = np.log(p/(1-p))
    lower, upper = -100., 100.
    for _ in range(100):
        middle = (lower+upper)/2
        if vecdot(w, _sigmoid(logits+middle)-y) > 0:
            upper = middle
        else:
            lower = middle
        if upper-lower <= 1e-10:
            break
    citl = (lower+upper)/2
    base = {'calibration_intercept': None, 'calibration_slope': None,
            'calibration_in_the_large': citl, 'calibration_status': 'not_estimable'}
    mean = vecdot(w, logits)/float(w.sum())
    scale = math.sqrt(vecdot(w, (logits-mean)**2)/float(w.sum()))
    positive, negative = logits[y == 1], logits[y == 0]
    if scale <= 1e-12 or max(negative) <= min(positive) or max(positive) <= min(negative):
        return base
    x = np.column_stack([np.ones(len(y)), (logits-mean)/scale])
    prevalence = vecdot(w, y)/float(w.sum())
    beta = np.array([math.log(prevalence/(1-prevalence)), 0.])
    def objective(coef):
        return vecdot(w, np.logaddexp(0, (1-2*y)*matvec(x, coef)))
    current = objective(beta)
    try:
        for _ in range(200):
            z = matvec(x, beta)
            residual = np.where(y == 1, -_sigmoid(-z), _sigmoid(z))
            gradient = crossvec(x, w*residual)
            if np.max(np.abs(gradient)) <= 1e-7:
                slope = float(beta[1]/scale)
                return {**base, 'calibration_intercept': float(beta[0]-slope*mean),
                        'calibration_slope': slope, 'calibration_status': 'estimated'}
            curvature = w*_sigmoid(z)*_sigmoid(-z)
            direction = solve_small(weighted_hessian(x, curvature), gradient)
            decrease = vecdot(gradient, direction)
            if not math.isfinite(decrease) or decrease <= 0:
                return base
            step = 1.
            for _ in range(40):
                trial = beta-step*direction
                candidate = objective(trial)
                if candidate <= current-1e-4*step*decrease:
                    beta, current = trial, candidate
                    break
                step *= .5
            else:
                return base
    except (ArithmeticError, ValueError):
        return base
    return base


def add_bootstrap_calibration(rows, outcome, fitted, weights):
    labels = [r['labels'][outcome] for r in rows]
    for model in MODELS:
        fitted['models'][model].update(weighted_calibration(labels, fitted['predictions'][model], weights))


def quantile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered)-1)*fraction
    low, high = math.floor(position), math.ceil(position)
    return ordered[low]+(ordered[high]-ordered[low])*(position-low)


def interval_summary(replicate_results, attempted):
    successful = [r for r in replicate_results if r['status'] == 'completed']
    adequate = len(successful) >= max(200, math.ceil(.95*attempted))
    pairs = {}
    for a, b in PAIRS:
        key = b+'__minus__'+a
        pairs[key] = {metric: {'lower': quantile([r['pairs'][key][metric] for r in successful], .025) if adequate else None,
                               'upper': quantile([r['pairs'][key][metric] for r in successful], .975) if adequate else None}
                      for metric in ('brier', 'auroc', 'average_precision')}
    models = {}
    for model in MODELS:
        models[model] = {}
        for metric in ('brier', 'auroc', 'average_precision', 'calibration_slope', 'calibration_in_the_large'):
            values = [r['models'][model][metric] for r in successful if r['models'][model].get(metric) is not None]
            models[model][metric] = {'n_estimable': len(values),
                                    'lower': quantile(values, .025) if adequate and len(values) >= max(200, math.ceil(.95*attempted)) else None,
                                    'upper': quantile(values, .975) if adequate and len(values) >= max(200, math.ceil(.95*attempted)) else None}
    return {'n_attempted': attempted, 'n_valid': len(successful),
            'n_invalid': attempted-len(successful), 'valid_fraction_at_least_95pct': adequate,
            'invalid_reasons': dict(Counter(r['reason'] for r in replicate_results if r['status'] != 'completed')),
            'intervals_95': pairs, 'model_intervals_95': models,
            'primary_difference_metric': 'brier',
            'auroc_average_precision_are_descriptive': True,
            'difference_direction': 'named augmented minus baseline; negative Brier is better',
            'method': 'patient-cluster percentile bootstrap; all fold models and preprocessing refitted using the shared patient frequencies',
            'fixed_patient_folds': True,
            'interpretation': 'Exploratory sampling uncertainty conditional on original training population, fixed folds, fixed features/penalty, and outcome definitions. Does not establish independent validation or cover prior research selection.'}
