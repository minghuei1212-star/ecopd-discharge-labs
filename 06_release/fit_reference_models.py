"""Serialize all eight fixed full-development reference models, without scoring.

These are reproducible research reference fits. They are not selected winners,
independent validation, clinically authorized models, or deployment releases.
The CLI never reads the original test, predicts development rows, recalibrates,
or computes apparent performance. Model parameters and all scoring stay private.
"""
from datetime import datetime, timezone
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from traceback import extract_tb
from uuid import uuid4

SOURCE_DIRECTORY = Path(__file__).resolve().parents[1]/'03_src'
sys.path.insert(0, str(SOURCE_DIRECTORY))
from publication_refit_core import (MODELS, OUTCOMES, LACE, LABS, finite,
    validate_rows, select_sample, sample_counts, weighted_median,
    weighted_fit_predict, np)
from run_publication_validation import read_input, validate_spec

SCHEMA = 'ecopd_private_reference_model_v001'
FEATURE_DICTIONARY = {
    'L': {'unit': 'inclusive calendar-day count', 'definition': 'calendar date difference between original discharge/admission plus one'},
    'A': {'unit': '0/1', 'definition': 'observed ED-route chronology proxy; unknown is refused, not imputed'},
    'C': {'unit': 'disease-only score points', 'definition': 'hierarchical Quan ICD9/10 flags, 1987 weights, observed completed diagnoses in prior12 calendar months; no age points'},
    'E': {'unit': 'encounter count', 'definition': 'overlap-merged completed observed ED encounters in prior6 calendar months excluding the index'},
    LABS[0]: {'unit': 'mg/dL', 'definition': 'item50912 creatinine; qualifying same-index value in last48h before discharge; chart/store both no later than discharge'},
    LABS[1]: {'unit': 'g/dL', 'definition': 'item51222 hemoglobin; qualifying same-index value in last48h before discharge; chart/store both no later than discharge'},
    LABS[2]: {'unit': 'mEq/L', 'definition': 'item50882 bicarbonate; qualifying same-index value in last48h before discharge; chart/store both no later than discharge'}
}
for _name in LABS:
    FEATURE_DICTIONARY[_name+'__missing'] = {'unit': '0/1', 'definition': 'one if the corresponding qualified pre-imputation laboratory value is missing; includes unmeasured/unobserved/ineligible source events'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+'\n', encoding='utf-8')
    temporary.replace(path)


def feature_values(row):
    """Only features are read; new labels, IDs and other metadata are unused."""
    features = row.get('features')
    if not isinstance(features, dict):
        raise ValueError('An explicit feature mapping is required')
    lace = []
    for name in LACE:
        value = features.get(name)
        if not finite(value):
            raise ValueError('All four LACE inputs must be finite and known')
        if name == 'A' and value not in (0, 1):
            raise ValueError('Unknown or invalid A is refused')
        if name == 'L' and value < 1 or name in ('C', 'E') and value < 0:
            raise ValueError('Invalid LACE value range')
        lace.append(float(value))
    labs = []
    for name in LABS:
        value = features.get(name)
        if value is not None and (not finite(value) or value < 0):
            raise ValueError('Laboratory value must be nonnegative finite or missing')
        labs.append(None if value is None else float(value))
    return lace, labs


def columns_for(model):
    if model not in MODELS:
        raise ValueError('Fixed reference model name required')
    columns = list(LACE)
    if model in ('LACE_VALUES3', 'LACE_LAB3'):
        columns.extend(LABS)
    if model in ('LACE_MISSING3', 'LACE_LAB3'):
        columns.extend(name+'__missing' for name in LABS)
    return columns


def fit_design(rows, model):
    """Fit laboratory medians to all eligible original-training interior rows."""
    validate_rows(rows)
    values = [feature_values(row) for row in rows]
    medians = {}
    if model in ('LACE_VALUES3', 'LACE_LAB3'):
        for j, name in enumerate(LABS):
            medians[name] = weighted_median([np.nan if labs[j] is None else labs[j] for _lace, labs in values], [1]*len(rows))
    design = [apply_design(row, model, medians) for row in rows]
    return np.array(design, dtype=float), medians, columns_for(model)


def apply_design(row, model, medians):
    lace, labs = feature_values(row)
    values = list(lace)
    if model in ('LACE_VALUES3', 'LACE_LAB3'):
        values.extend(float(medians[name]) if value is None else value for name, value in zip(LABS, labs))
    if model in ('LACE_MISSING3', 'LACE_LAB3'):
        values.extend(int(value is None) for value in labs)
    if len(values) != len(columns_for(model)):
        raise ValueError('Reference design width mismatch')
    return values


def fit_reference_model(rows, outcome, model, provenance):
    """Return a private serialized fit; x_valid is empty, so no apparent scores."""
    if outcome not in OUTCOMES:
        raise ValueError('Fixed outcome required')
    labels = [row['labels'][outcome] for row in rows]
    if any(type(label) is not int or label not in (0, 1) for label in labels) or set(labels) != {0, 1}:
        raise ValueError('Known binary development labels in both classes required')
    design, medians, columns = fit_design(rows, model)
    # An empty validation design explicitly prevents development/test scoring.
    predictions, fit = weighted_fit_predict(design, labels, np.empty((0, len(columns))), np.ones(len(rows), dtype=int))
    if len(predictions) != 0 or not fit['converged']:
        raise ArithmeticError('Reference fit unexpectedly scored rows or did not converge')
    artifact = {
        'schema': SCHEMA, 'purpose': 'all fixed full-development reference fits for research reconstruction; no winner selected',
        'export_allowed': False, 'model': model, 'outcome': outcome,
        'prediction_time': 'original actual discharge time',
        'source_input_features': list(LACE)+list(LABS),
        'feature_contract': 'Caller must construct the identical frozen as-of-discharge inputs and units. Scorer cannot independently verify raw timestamps, source coverage, eligibility or follow-up. Unknown A is refused.',
        'source_feature_dictionary': {name: FEATURE_DICTIONARY[name] for name in list(LACE)+list(LABS)},
        'design_columns': columns, 'design_feature_dictionary': {name: FEATURE_DICTIONARY[name] for name in columns},
        'preprocessing': {'fit_partition': 'all eligible original-training main3556 interior rows for this outcome',
                          'medians': medians, 'means': fit['means'], 'population_standard_deviations': fit['scales'],
                          'missingness_indicators_created_before_imputation': model in ('LACE_MISSING3', 'LACE_LAB3'),
                          'no_A_imputation': True, 'new_rows_never_change_parameters': True},
        'equation': {'standardized': 'logit(p) = intercept_standardized + sum_j coefficient_standardized[j] * (g_j(x)-mean[j])/SD[j]',
                     'raw': 'logit(p) = intercept_raw + sum_j coefficient_raw[j] * g_j(x)',
                     'probability': 'p = 1/(1+exp(-logit)); no recalibration or clinical threshold',
                     'g_j': 'fixed design order; development median for missing value columns; corresponding missing flags generated from original qualified lab availability'},
        'coefficients': {'intercept_standardized': fit['coefficients_standardized'][0],
                         'slopes_standardized': fit['coefficients_standardized'][1:],
                         'intercept_raw': fit['coefficients_raw'][0], 'slopes_raw': fit['coefficients_raw'][1:]},
        'fit': {'model': 'ridge logistic regression', 'C': 1, 'max_iter': 200, 'tol': 1e-8,
                'converged': True, 'iterations': fit['iterations'], 'n_design_slopes': len(columns),
                'unpenalized_intercept': True,
                'objective_definition': 'sum Bernoulli loss + squared standardized slopes/(2*C); no weight normalization',
                'training_rows_scored': 0, 'reserved_test_rows_scored': 0,
                'apparent_performance_computed': False, 'recalibration_performed': False},
        'sample': sample_counts(rows, outcome), 'provenance': provenance}
    validate_artifact(artifact)
    return artifact


def validate_artifact(artifact):
    if artifact.get('schema') != SCHEMA or artifact.get('export_allowed') is not False:
        raise ValueError('Unexpected private reference artifact schema')
    model = artifact['model']
    columns = columns_for(model)
    if artifact['design_columns'] != columns or artifact['outcome'] not in OUTCOMES:
        raise ValueError('Artifact fixed design/outcome mismatch')
    preprocessing, coefficients = artifact['preprocessing'], artifact['coefficients']
    means, scales = preprocessing['means'], preprocessing['population_standard_deviations']
    beta, raw = coefficients['slopes_standardized'], coefficients['slopes_raw']
    if not all(len(vector) == len(columns) for vector in (means, scales, beta, raw)):
        raise ValueError('Artifact parameter widths differ')
    if not all(finite(value) for vector in (means, scales, beta, raw) for value in vector) or any(scale <= 0 for scale in scales):
        raise ValueError('Artifact parameters must be finite with positive SD')
    for name in LABS:
        if model in ('LACE_VALUES3', 'LACE_LAB3') and not finite(preprocessing['medians'].get(name)):
            raise ValueError('Required laboratory median missing')
    for standardized, scale, raw_value in zip(beta, scales, raw):
        if not math.isclose(standardized/scale, raw_value, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError('Serialized raw coefficient is inconsistent')
    intercept = coefficients['intercept_standardized']
    raw_intercept = coefficients['intercept_raw']
    if not finite(intercept) or not finite(raw_intercept):
        raise ValueError('Artifact intercepts must be finite')
    expected_intercept = intercept-math.fsum(b*m/s for b, m, s in zip(beta, means, scales))
    if not math.isclose(expected_intercept, raw_intercept, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError('Serialized raw intercept is inconsistent')
    return artifact


def load_reference_model(path):
    return validate_artifact(json.loads(Path(path).read_text(encoding='utf-8')))


def score_reference_row(artifact, row):
    """Private research application to new same-time-point features; no updates."""
    validate_artifact(artifact)
    values = apply_design(row, artifact['model'], artifact['preprocessing']['medians'])
    preprocessing, coefficients = artifact['preprocessing'], artifact['coefficients']
    score = coefficients['intercept_standardized']+math.fsum(
        beta*(value-mean)/scale for beta, value, mean, scale in zip(
            coefficients['slopes_standardized'], values, preprocessing['means'], preprocessing['population_standard_deviations']))
    if score >= 0:
        return 1/(1+math.exp(-score))
    exponent = math.exp(score)
    return exponent/(1+exponent)


def validate_inputs(rows, plan, analysis_spec, input_sha, analysis_spec_sha, source_hashes):
    validate_spec(analysis_spec)
    validate_rows(rows)
    if plan['version'] != 'reference_fit_v001' or plan['models'] != list(MODELS) or plan['outcomes'] != list(OUTCOMES):
        raise ValueError('Reference plan fixed models/outcomes mismatch')
    if input_sha != plan['expected_enriched_training_sha256'] or input_sha != analysis_spec['expected_enriched_training_sha256']:
        raise ValueError('Reference input version differs from frozen analysis')
    if analysis_spec_sha != plan['expected_analysis_spec_sha256']:
        raise ValueError('Analysis specification version mismatch')
    if source_hashes != plan['expected_analysis_source_sha256']:
        raise ValueError('Read-only analysis source version mismatch')
    if len(rows) != analysis_spec['expected_training_source_rows'] or len(rows) != plan['expected_training_source_rows']:
        raise ValueError('Training source denominator mismatch')
    selected = {}
    for outcome in OUTCOMES:
        selected[outcome] = select_sample(rows, outcome, True)
        counts = sample_counts(selected[outcome], outcome)
        for key, expected in plan['expected_samples'][outcome].items():
            if counts[key] != expected:
                raise ValueError('Reference interior sample denominator mismatch')
    return selected


def run(args):
    run_dir = args.output_root/('reference_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8])
    run_dir.mkdir(parents=True, exist_ok=False)
    private = run_dir/'private'
    private.mkdir()
    status = {'version': 'reference_fit_v001', 'run_id': run_dir.name, 'status': 'running', 'started_utc': now(),
              'input_sha256': args.expected_input_sha256, 'analysis_spec_sha256': sha(args.analysis_spec),
              'reference_plan_sha256': sha(args.reference_plan),
              'analysis_source_sha256': {p.name: sha(p) for p in SOURCE_DIRECTORY.glob('*.py')},
              'reference_source_sha256': {p.name: sha(p) for p in Path(__file__).parent.glob('*.py')},
              'training_rows_scored': 0, 'original_test_rows_scored': 0,
              'apparent_performance_computed': False, 'model_selection_performed': False,
              'recalibration_performed': False, 'clinical_threshold_proposed': False,
              'patient_rows_or_parameters_exported': False, 'models': []}
    write_json(run_dir/'reference_status.json', status)
    try:
        plan = json.loads(args.reference_plan.read_text(encoding='utf-8'))
        analysis = json.loads(args.analysis_spec.read_text(encoding='utf-8'))
        rows = read_input(args.input_jsonl, args.expected_input_sha256)
        samples = validate_inputs(rows, plan, analysis, args.expected_input_sha256, status['analysis_spec_sha256'], status['analysis_source_sha256'])
        provenance = {key: status[key] for key in ['input_sha256', 'analysis_spec_sha256', 'reference_plan_sha256', 'analysis_source_sha256', 'reference_source_sha256']}
        for outcome in OUTCOMES:
            for model in MODELS:
                artifact = fit_reference_model(samples[outcome], outcome, model, provenance)
                path = private/(outcome+'__'+model+'_reference_model.json')
                write_json(path, artifact)
                # Re-load to validate JSON round-trip, without generating scores.
                load_reference_model(path)
                status['models'].append({'outcome': outcome, 'model': model,
                    'sample': artifact['sample'], 'converged': artifact['fit']['converged'],
                    'iterations': artifact['fit']['iterations'], 'n_design_slopes': artifact['fit']['n_design_slopes'],
                    'private_artifact_relative_path': path.relative_to(run_dir).as_posix(), 'private_artifact_sha256': sha(path),
                    'export_allowed': False})
                write_json(run_dir/'reference_status.json', status)
                print(outcome+'__'+model+' reference_fit_serialized', flush=True)
        if sha(args.input_jsonl) != args.expected_input_sha256 or sha(args.analysis_spec) != status['analysis_spec_sha256'] or sha(args.reference_plan) != status['reference_plan_sha256']:
            raise ValueError('Frozen reference inputs changed during fitting')
        if {p.name: sha(p) for p in SOURCE_DIRECTORY.glob('*.py')} != status['analysis_source_sha256'] or {p.name: sha(p) for p in Path(__file__).parent.glob('*.py')} != status['reference_source_sha256']:
            raise ValueError('Frozen reference source changed during fitting')
        if len(status['models']) != 8:
            raise ArithmeticError('Not all fixed reference models were saved')
        status.update(status='completed', exit_code=0, models_saved=8, all_converged=True)
    except Exception as error:
        status.update(status='failed', exit_code=1, error_type=type(error).__name__,
                      error_sites=[{'file': Path(frame.filename).name, 'line': frame.lineno, 'function': frame.name} for frame in extract_tb(error.__traceback__)])
        print('Reference fitting failed; inspect sanitized public status', flush=True)
    finally:
        status['ended_utc'] = now()
        write_json(run_dir/'reference_status.json', status)
        print('run_id='+run_dir.name+' status='+status['status'], flush=True)
    return status['exit_code']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-jsonl', type=Path, required=True)
    parser.add_argument('--expected-input-sha256', required=True)
    parser.add_argument('--analysis-spec', type=Path, required=True)
    parser.add_argument('--reference-plan', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    raise SystemExit(run(parser.parse_args()))
