"""Prespecified four-component LR fits; record-level artifacts remain private.

This module does not load clinical source tables, select predictors, tune models,
or use an outcome to choose a patient split. Generic solver imputation is not
used: all four primary values must be finite before a record enters a model.
"""

from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random

from portable_lr import (fit_predict, auroc, average_precision, brier, calibration,
                         _gradient_hessian, _objective, _solve, _dot, _sigmoid)


PRIMARY_FEATURES = ("L", "A", "C", "E")
OUTCOMES = ("readmission", "mortality")
SCENARIOS = (
    ("main_primary", "main_3556", PRIMARY_FEATURES),
    ("base_primary", "base_2749", PRIMARY_FEATURES),
    ("all_primary", "all_4237", PRIMARY_FEATURES),
    ("main_C_index_retrospective", "main_3556", ("L", "A", "C_index", "E")),
    ("main_A_administrative_paired", "main_3556", ("L", "A_admin", "C", "E")),
    ("main_E_proxy", "main_3556", ("L", "A", "C", "E_proxy")),
)


def patient_split(subject_id):
    """Fixed, outcome-independent patient assignment (big-endian hash prefix)."""
    value = hashlib.sha256(("ECOPD_LACE_v001|" + str(subject_id)).encode("utf-8")).digest()
    return "train" if int.from_bytes(value[:8], "big") % 10000 < 8000 else "test"


def _finite(value):
    return value is not None and isinstance(value, (int, float)) and math.isfinite(value)


def _write_json(path, payload):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2)
                   + "\n", encoding="utf-8")
    tmp.replace(path)


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _partition_counts(rows, outcome):
    result = {}
    for split in ("train", "test"):
        subset = [r for r in rows if r["split"] == split]
        result[split] = {
            "n_index": len(subset), "n_people": len({r["subject_id"] for r in subset}),
            "events": sum(r["labels"][outcome] == 1 for r in subset),
            "non_events": sum(r["labels"][outcome] == 0 for r in subset),
            "unknown_labels": sum(r["labels"][outcome] is None for r in subset),
        }
    return result


def _validate_rows(rows):
    subjects, encounters = {}, set()
    for row in rows:
        if not row.get("subject_id") or not row.get("hadm_id"):
            raise ValueError("Model rows require nonempty patient and encounter keys")
        if row["hadm_id"] in encounters:
            raise ValueError("Model encounter keys must be unique")
        encounters.add(row["hadm_id"])
        split = row.get("split")
        if split not in {"train", "test"}:
            raise ValueError("Unrecognized model split")
        previous = subjects.setdefault(row["subject_id"], split)
        if previous != split:
            raise ValueError("A patient occurs in both training and test data")
        if split != patient_split(row["subject_id"]):
            raise ValueError("Supplied split differs from the fixed patient-hash rule")
        if not isinstance(row.get("features"), dict) or not isinstance(row.get("labels"), dict):
            raise ValueError("Model rows require explicit feature and label dictionaries")
        if not isinstance(row.get("cohorts"), (list, tuple, set)):
            raise ValueError("Model rows require explicit cohort membership")
        for name in OUTCOMES:
            value = row["labels"].get(name)
            if value is not None and (type(value) is not int or value not in (0, 1)):
                raise ValueError("Outcomes must be integer zero/one or missing")


def _quantile(values, q):
    ordered = sorted(values)
    if not ordered:
        return None
    point = (len(ordered) - 1) * q
    left = int(point)
    right = min(left + 1, len(ordered) - 1)
    return ordered[left] + (ordered[right] - ordered[left]) * (point - left)


def cluster_bootstrap(test_rows, outcome, probability, *, replicates=500, seed=20261127):
    """Percentile intervals resampling held-out patients, without model refitting."""
    if type(replicates) is not int or replicates < 0:
        raise ValueError("Bootstrap replicates must be a nonnegative integer")
    if len(test_rows) != len(probability):
        raise ValueError("Bootstrap probabilities do not align with test records")
    groups = defaultdict(list)
    for i, row in enumerate(test_rows):
        groups[str(row["subject_id"])].append(i)
    keys = sorted(groups)
    if not keys:
        raise ValueError("Bootstrap requires held-out patients")
    rng = random.Random(seed)
    estimates = {name: [] for name in ("auroc", "average_precision", "brier")}
    skipped = 0
    for _ in range(replicates):
        selected = [i for _ in keys for i in groups[keys[rng.randrange(len(keys))]]]
        labels = [test_rows[i]["labels"][outcome] for i in selected]
        if set(labels) != {0, 1}:
            skipped += 1
            continue
        scores = [probability[i] for i in selected]
        estimates["auroc"].append(auroc(labels, scores))
        estimates["average_precision"].append(average_precision(labels, scores))
        estimates["brier"].append(brier(labels, scores))
    return {
        "method": "held-out patient-cluster percentile bootstrap; fitted model not refit",
        "seed": seed, "n_requested": replicates, "n_valid": replicates - skipped,
        "n_skipped_single_class": skipped, "n_test_clusters": len(keys),
        "intervals_95": {name: {"lower": _quantile(values, .025), "upper": _quantile(values, .975)}
                         for name, values in estimates.items()},
    }


def calibration_estimates(labels, probability):
    """Unpenalized recalibration intercept/slope and offset-only intercept.

    The test-set calibration fit is an evaluation statistic, never a change to
    the deployed/frozen predictions. Its parameters are not fed back to the LR.
    """
    if len(labels) != len(probability) or set(labels) != {0, 1}:
        return {"intercept": None, "slope": None, "calibration_in_the_large": None,
                "status": "not_estimable", "reason": "requires_both_test_classes"}
    logits = [math.log(min(max(p, 1e-12), 1-1e-12) / (1-min(max(p, 1e-12), 1-1e-12)))
              for p in probability]
    # Offset-only calibration-in-the-large has a finite root with both classes.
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
    base = {"intercept": None, "slope": None, "calibration_in_the_large": citl,
            "method": "joint unpenalized logit recalibration; offset-only intercept also reported"}
    mean = math.fsum(logits) / len(logits)
    scale = math.sqrt(math.fsum((x-mean)**2 for x in logits) / len(logits))
    if scale <= 1e-12:
        return {**base, "status": "not_estimable", "reason": "constant_predictions"}
    positives = [x for x, y in zip(logits, labels) if y]
    negatives = [x for x, y in zip(logits, labels) if not y]
    if max(negatives) <= min(positives) or max(positives) <= min(negatives):
        return {**base, "status": "not_estimable", "reason": "complete_or_quasi_separation"}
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
            return {**base, "status": "not_estimable", "reason": "recalibration_not_converged"}
        slope = coefficients[1]/scale
        intercept = coefficients[0]-slope*mean
        if not all(map(math.isfinite, (intercept, slope))):
            raise ArithmeticError("Nonfinite recalibration coefficient")
        return {**base, "intercept": intercept, "slope": slope, "status": "estimated", "reason": None}
    except (ArithmeticError, OverflowError, ValueError):
        return {**base, "status": "not_estimable", "reason": "singular_or_nonfinite_recalibration"}


def _private_artifacts(private, model_name, outcome, train, test, predictions, metadata, features):
    prefix = model_name + "__" + outcome
    model_path = private / (prefix + "_model.json")
    _write_json(model_path, {
        "model": model_name, "outcome": outcome, "predictor_order": list(features),
        "fit": metadata, "n_train": len(train), "n_test": len(test),
        "row_level_or_fitted_model_export_allowed": False,
    })
    prediction_path = private / (prefix + "_test_predictions.csv")
    with prediction_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("subject_id", "hadm_id", "split", "observed_label", "probability"))
        writer.writerows((r["subject_id"], r["hadm_id"], r["split"], r["labels"][outcome], p)
                         for r, p in zip(test, predictions))
    return [{"relative_path": "private/" + p.name, "sha256": _digest(p), "local_only": True,
             "export_allowed": False} for p in (model_path, prediction_path)]


def _fit_one(rows, model_name, cohort, features, outcome, private, spec):
    candidates = [r for r in rows if cohort in r["cohorts"]]
    known = [r for r in candidates if r["labels"][outcome] is not None]
    complete = [r for r in known if all(_finite(r["features"].get(k)) for k in PRIMARY_FEATURES)]
    missing = {k: sum(not _finite(r["features"].get(k)) for r in known) for k in PRIMARY_FEATURES}
    flow = {"candidate_rows": len(candidates), "candidate_people": len({r["subject_id"] for r in candidates}),
            "unknown_label_rows": len(candidates)-len(known), "known_label_rows": len(known),
            "missing_primary_feature_rows_among_known_labels": len(known)-len(complete),
            "missing_by_primary_feature_nonexclusive": missing,
            "complete_case_rows": len(complete), "complete_case_people": len({r["subject_id"] for r in complete}),
            "candidate_partitions": _partition_counts(candidates, outcome),
            "complete_case_partitions": _partition_counts(complete, outcome)}
    result = {"scenario": model_name, "cohort": cohort, "outcome": outcome,
              "predictor_names": list(features), "n_predictors": 4, "flow": flow,
              "sample_rule": "known outcome and all four primary features finite; variants keep this same sample",
              "preprocessing": "complete cases; train-only mean/scale; no unknown A imputed as zero",
              "status": "not_estimable"}
    if any(not all(_finite(r["features"].get(k)) for k in features) for r in complete):
        result["reason"] = "paired_variant_feature_missing"
        return result
    train = [r for r in complete if r["split"] == "train"]
    test = [r for r in complete if r["split"] == "test"]
    y_train = [r["labels"][outcome] for r in train]
    y_test = [r["labels"][outcome] for r in test]
    if set(y_train) != {0, 1} or set(y_test) != {0, 1}:
        result["reason"] = "requires_both_classes_in_training_and_test"
        return result
    x_train = [[float(r["features"][k]) for k in features] for r in train]
    x_test = [[float(r["features"][k]) for k in features] for r in test]
    settings = spec.get("fit", {})
    try:
        probability, metadata = fit_predict(x_train, y_train, x_test,
                                           C=settings.get("penalty_C", 1),
                                           max_iter=settings.get("max_iter", 200),
                                           tol=settings.get("tol", 1e-8))
    except (ArithmeticError, OverflowError, ValueError) as error:
        result.update(status="fit_failed", reason="numerical_fit_error", error_type=type(error).__name__)
        return result
    result["fit_diagnostics"] = {key: metadata[key] for key in ("iterations", "converged", "objective")}
    if not metadata["converged"]:
        result.update(status="not_converged", reason="optimizer_did_not_converge")
        diagnostic = private / (model_name + "__" + outcome + "_nonconverged_fit.json")
        _write_json(diagnostic, metadata)
        result["private_artifacts"] = [{"relative_path": "private/"+diagnostic.name,
                                       "sha256": _digest(diagnostic), "local_only": True, "export_allowed": False}]
        return result
    prevalence = sum(y_train)/len(y_train)
    result["metrics"] = {"test_prevalence": sum(y_test)/len(y_test),
                         "auroc": auroc(y_test, probability),
                         "average_precision": average_precision(y_test, probability),
                         "brier": brier(y_test, probability),
                         "brier_null_train_prevalence": brier(y_test, [prevalence]*len(y_test)),
                         "calibration": calibration_estimates(y_test, probability),
                         "calibration_bins_5": calibration(y_test, probability, bins=5)}
    ci = spec.get("confidence_interval", {})
    result["confidence_intervals"] = cluster_bootstrap(test, outcome, probability,
                                                       replicates=ci.get("replicates", 500),
                                                       seed=ci.get("seed", 20261127))
    result["private_artifacts"] = _private_artifacts(private, model_name, outcome, train, test,
                                                    probability, metadata, features)
    result.update(status="fitted", reason=None)
    return result


def run_models(rows, output_dir, spec):
    """Fit the six prespecified scenarios for two observed outcomes.

    Returns aggregate information only. Fitted coefficients, transformation
    parameters and individual predictions are written exclusively to private/.
    """
    rows = sorted(list(rows), key=lambda r: (str(r.get("subject_id", "")), str(r.get("hadm_id", ""))))
    _validate_rows(rows)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    private = output_dir / "private"
    private.mkdir(exist_ok=True)
    declared = spec.get("scenarios", [s[0] for s in SCENARIOS])
    if set(declared) != {s[0] for s in SCENARIOS}:
        raise ValueError("Scenario list differs from frozen numerical modeling specification")
    results = [_fit_one(rows, name, cohort, features, outcome, private, spec)
               for name, cohort, features in SCENARIOS for outcome in OUTCOMES]
    counts = Counter(r["status"] for r in results)
    paired_samples = []
    for outcome in OUTCOMES:
        main = next(r for r in results if r["scenario"] == "main_primary" and r["outcome"] == outcome)
        for result in results:
            if result["cohort"] == "main_3556" and result["outcome"] == outcome:
                if result["flow"] != main["flow"]:
                    raise ValueError("A sensitivity changed the primary complete-case sample")
                paired_samples.append({"outcome": outcome, "scenario": result["scenario"],
                                       "same_primary_complete_case_sample": True})
    aggregate = {
        "version": spec.get("version", "lace_baseline_v001"), "models": results,
        "model_status_counts": dict(counts), "n_models_requested": len(results),
        "all_models_fitted": all(r["status"] == "fitted" for r in results),
        "all_estimable_models_converged": not any(r["status"] in {"fit_failed", "not_converged"} for r in results),
        "patient_split": "fixed SHA256 patient groups; supplied assignments independently checked; no outcome stratification",
        "patient_split_overlap": 0, "paired_main_sensitivity_samples": paired_samples,
        "predictor_selection": "explicit four-column whitelist; no feature selection or hyperparameter search",
        "fitted_models_and_patient_rows_exported": False,
        "bootstrap_limit": "Confidence intervals condition on the already fitted model and resample held-out patients only.",
    }
    _write_json(output_dir / "model_metrics.json", aggregate)
    with (output_dir / "model_metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fieldnames = ("scenario", "outcome", "status", "n_train", "events_train", "n_test", "events_test",
                      "auroc", "auroc_lower", "auroc_upper", "average_precision", "brier",
                      "calibration_intercept", "calibration_slope", "calibration_in_the_large")
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            parts = result["flow"]["complete_case_partitions"]
            metrics = result.get("metrics", {})
            calibration_result = metrics.get("calibration", {})
            interval = result.get("confidence_intervals", {}).get("intervals_95", {}).get("auroc", {})
            writer.writerow({"scenario": result["scenario"], "outcome": result["outcome"], "status": result["status"],
                             "n_train": parts["train"]["n_index"], "events_train": parts["train"]["events"],
                             "n_test": parts["test"]["n_index"], "events_test": parts["test"]["events"],
                             "auroc": metrics.get("auroc"), "auroc_lower": interval.get("lower"),
                             "auroc_upper": interval.get("upper"), "average_precision": metrics.get("average_precision"),
                             "brier": metrics.get("brier"), "calibration_intercept": calibration_result.get("intercept"),
                             "calibration_slope": calibration_result.get("slope"),
                             "calibration_in_the_large": calibration_result.get("calibration_in_the_large")})
    return aggregate
