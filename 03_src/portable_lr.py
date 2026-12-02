"""Small, deterministic, standard-library L2 logistic regression for CPU teaching."""

from bisect import bisect_right
from itertools import groupby
import math
from statistics import median


def _numeric_matrix(rows, width):
    values = []
    for row in rows:
        if len(row) != width:
            raise ValueError("All feature rows must have the same width")
        line = []
        for value in row:
            if value is None:
                line.append(None)
                continue
            value = float(value)
            line.append(value if math.isfinite(value) else None)
        values.append(line)
    return values


def _fit_transform(training, validation):
    if not training or not 1 <= len(training[0]) <= 16:
        raise ValueError("Require at least one training row and one to sixteen features")
    width = len(training[0])
    training = _numeric_matrix(training, width)
    validation = _numeric_matrix(validation, width)
    medians, means, scales = [], [], []
    for column in zip(*training):
        observed = [value for value in column if value is not None]
        if not observed:
            raise ValueError("A training feature has no finite value")
        center = float(median(observed))
        filled = [center if value is None else value for value in column]
        mean = math.fsum(filled) / len(filled)
        scale = math.sqrt(math.fsum((value - mean) ** 2 for value in filled) / len(filled))
        medians.append(center)
        means.append(mean)
        scales.append(scale or 1.0)

    def transform(matrix):
        return [
            [1.0] + [((middle if value is None else value) - mean) / scale
                     for value, middle, mean, scale in zip(row, medians, means, scales)]
            for row in matrix
        ]

    return transform(training), transform(validation), medians, means, scales


def _dot(left, right):
    return math.fsum(a * b for a, b in zip(left, right))


def _sigmoid(value):
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


def _objective(matrix, labels, coefficients, penalty):
    # For y=1, softplus(-linear predictor); for y=0, softplus(linear predictor).
    risks = [(-1 if label else 1) * _dot(row, coefficients) for row, label in zip(matrix, labels)]
    deviance = math.fsum(max(value, 0.0) + math.log1p(math.exp(-abs(value))) for value in risks)
    return deviance + 0.5 * penalty * _dot(coefficients[1:], coefficients[1:])


def _gradient_hessian(matrix, labels, coefficients, penalty):
    size = len(coefficients)
    gradient = [0.0] + [penalty * value for value in coefficients[1:]]
    hessian = [[0.0] * size for _ in coefficients]
    for row, label in zip(matrix, labels):
        score = _dot(row, coefficients)
        probability = _sigmoid(score)
        residual = -_sigmoid(-score) if label else probability
        weight = probability * _sigmoid(-score)
        for j, value in enumerate(row):
            gradient[j] += residual * value
            weighted = weight * value
            for k in range(j + 1):
                hessian[j][k] += weighted * row[k]
    for j in range(1, size):
        hessian[j][j] += penalty
        for k in range(j):
            hessian[k][j] = hessian[j][k]
    return gradient, hessian


def _solve(matrix, vector):
    """Gaussian elimination with partial pivoting for the small Hessian."""
    augmented = [row[:] + [value] for row, value in zip(matrix, vector)]
    size = len(augmented)
    for j in range(size):
        pivot = max(range(j, size), key=lambda i: abs(augmented[i][j]))
        if abs(augmented[pivot][j]) <= 1e-15:
            raise ArithmeticError("Numerically singular logistic-regression Hessian")
        augmented[j], augmented[pivot] = augmented[pivot], augmented[j]
        for i in range(j + 1, size):
            multiplier = augmented[i][j] / augmented[j][j]
            for k in range(j + 1, size + 1):
                augmented[i][k] -= multiplier * augmented[j][k]
    answer = [0.0] * size
    for j in range(size - 1, -1, -1):
        remainder = math.fsum(augmented[j][k] * answer[k] for k in range(j + 1, size))
        answer[j] = (augmented[j][-1] - remainder) / augmented[j][j]
    return answer


def fit_predict(x_train, y_train, x_valid, *, C=1, max_iter=100, tol=1e-8):
    """Fit a ridge-penalized binomial model and score validation probabilities.

    Sum of Bernoulli log loss plus ||slopes||² / (2*C) is minimized. The
    intercept is unpenalized. Imputation and scaling use training data only.
    """
    if C <= 0 or not math.isfinite(C) or tol <= 0 or not math.isfinite(tol) or max_iter < 1:
        raise ValueError("C, max_iter and tol must be positive and finite")
    training = list(x_train)
    labels = list(y_train)
    if len(training) != len(labels) or set(labels) != {0, 1}:
        raise ValueError("Training rows must align with binary labels containing both classes")
    training, validation, medians, means, scales = _fit_transform(training, list(x_valid))
    n_events = sum(labels)
    coefficients = [math.log(n_events / (len(labels) - n_events))] + [0.0] * len(medians)
    penalty = 1.0 / C
    current = _objective(training, labels, coefficients, penalty)
    converged = False
    steps = 0
    for _ in range(max_iter):
        gradient, hessian = _gradient_hessian(training, labels, coefficients, penalty)
        if max(map(abs, gradient)) <= tol:
            converged = True
            break
        direction = _solve(hessian, gradient)
        if max(map(abs, direction)) <= tol * (1.0 + max(map(abs, coefficients))):
            converged = True
            break
        decrease = _dot(gradient, direction)
        if decrease <= 0:
            raise ArithmeticError("Newton direction must decrease the logistic objective")
        step_size = 1.0
        for _ in range(36):
            trial = [value - step_size * change for value, change in zip(coefficients, direction)]
            trial_objective = _objective(training, labels, trial, penalty)
            if trial_objective <= current - 1e-4 * step_size * decrease:
                coefficients, current = trial, trial_objective
                steps += 1
                break
            step_size *= 0.5
        else:
            break
    if not converged:
        gradient, _ = _gradient_hessian(training, labels, coefficients, penalty)
        converged = max(map(abs, gradient)) <= tol

    probability = [_sigmoid(_dot(row, coefficients)) for row in validation]
    return probability, {
        "medians": medians, "means": means, "scales": scales,
        "iterations": steps, "converged": converged, "objective": current,
        "coefficients_standardized": coefficients,
        "coefficients_raw": [coefficients[0] - math.fsum(
            coefficient * mean / scale
            for coefficient, mean, scale in zip(coefficients[1:], means, scales)
        )] + [coefficient / scale for coefficient, scale in zip(coefficients[1:], scales)],
    }


def _validated_scores(labels, probability):
    y = list(labels)
    scores = [float(value) for value in probability]
    if not y or len(y) != len(scores) or any(label not in (0, 1) for label in y):
        raise ValueError("Require aligned, nonempty binary labels and probabilities")
    if any(not 0 <= value <= 1 for value in scores):
        raise ValueError("Predicted probabilities must be finite and between 0 and 1")
    return y, scores


def _score_groups(y, scores):
    ordered = sorted(zip(scores, y), reverse=True)
    for _, group in groupby(ordered, key=lambda pair: pair[0]):
        labels = [label for _, label in group]
        positive = sum(labels)
        yield positive, len(labels) - positive


def auroc(labels, probability):
    """Probability that an event outranks a non-event, with half credit for ties."""
    y, scores = _validated_scores(labels, probability)
    positives = sum(y)
    negatives = len(y) - positives
    if not positives or not negatives:
        raise ValueError("AUROC requires both classes")
    below_negatives = negatives
    credit = 0.0
    for positive, negative in _score_groups(y, scores):
        below_negatives -= negative
        credit += positive * (below_negatives + 0.5 * negative)
    return credit / (positives * negatives)


def average_precision(labels, probability):
    """Average precision using precision weighted by recall increments at tied scores."""
    y, scores = _validated_scores(labels, probability)
    positives = sum(y)
    if not positives:
        return 0.0
    seen, true_positives = 0, 0
    increments = []
    for positive, negative in _score_groups(y, scores):
        seen += positive + negative
        true_positives += positive
        increments.append(positive / positives * true_positives / seen)
    return math.fsum(increments)


def brier(labels, probability):
    y, scores = _validated_scores(labels, probability)
    return math.fsum((estimate - label) ** 2 for label, estimate in zip(y, scores)) / len(y)


def calibration(labels, probability, bins=10):
    """Calibration groups from quantile edges, with tied probabilities kept together."""
    y, scores = _validated_scores(labels, probability)
    if not isinstance(bins, int) or bins < 1:
        raise ValueError("bins must be a positive integer")
    ordered = sorted(scores)
    cuts = set()
    for quantile in range(bins + 1):
        low, remainder = divmod(quantile * (len(ordered) - 1), bins)
        value = ordered[low]
        if remainder:
            value += remainder / bins * (ordered[low + 1] - value)
        cuts.add(value)
    edges = sorted(cuts)[1:-1]
    groups = {}
    for label, estimate in zip(y, scores):
        groups.setdefault(bisect_right(edges, estimate), []).append((label, estimate))
    results = []
    for bin_number, key in enumerate(sorted(groups), start=1):
        rows = groups[key]
        count = len(rows)
        events = sum(label for label, _ in rows)
        results.append({
            "bin": bin_number, "n": count, "events": events,
            "mean_predicted": math.fsum(value for _, value in rows) / count,
            "observed_fraction": events / count,
        })
    return results
