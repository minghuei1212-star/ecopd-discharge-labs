"""Run the amended fixed-model publication sensitivity plan on enriched train rows.

Example (paths are local to the authorized analysis computer):
python run_publication_validation.py --input-jsonl TRAIN_ONLY_ENRICHED.jsonl \
 --expected-input-sha256 HEX --spec publication_analysis_spec.json --output-root RUNS
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter
from traceback import extract_tb
from uuid import uuid4

from publication_refit_core import (AnalysisBlocked, MODELS, OUTCOMES, validate_rows,
    select_sample, feasibility, fit_oof, point_diagnostics, cluster_weights,
    add_bootstrap_calibration, interval_summary)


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


def read_input(path, expected_sha):
    if sha(path) != expected_sha:
        raise ValueError('Enriched training input hash mismatch')
    rows = []
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            # Reject before touching reserved-row features/labels/IDs.
            if row.get('split') != 'train':
                raise ValueError('Enriched input contains non-training row')
            rows.append(row)
    return validate_rows(rows)


def validate_spec(spec):
    if spec['version'] != 'publication_validation_v001':
        raise ValueError('Unexpected publication specification')
    if spec['fit'] != {'model': 'ridge logistic regression', 'C': 1, 'max_iter': 200, 'tol': 1e-8, 'hyperparameter_search': False, 'feature_selection': False}:
        raise ValueError('Fixed model settings changed')
    if spec['models'] != list(MODELS) or spec['outcomes'] != list(OUTCOMES):
        raise ValueError('Fixed models/outcomes changed')
    uncertainty = spec['uncertainty']
    if (uncertainty['planned_replicates'], uncertainty['timing_replicates'],
        uncertainty['estimated_seconds_threshold'], uncertainty['runtime_fallback_replicates'],
        uncertainty['minimum_valid_replicates'], uncertainty['minimum_valid_fraction']) != (500, 5, 1800, 250, 200, .95):
        raise ValueError('Prespecified runtime/precision rule changed')


def member_hash(rows):
    return hashlib.sha256('\n'.join(str(r['hadm_id']) for r in rows).encode()).hexdigest()


def public_fit(fitted):
    return {'models': fitted['models'], 'pairs': fitted['pairs'],
            'model_selection_performed': False, 'original_test_scored': False}


def save_private_point(run_dir, family, outcome, rows, fitted):
    prefix = family+'__'+outcome
    write_json(run_dir/'private'/(prefix+'_fold_models.json'), fitted['fold_models'])
    path = run_dir/'private'/(prefix+'_oof_predictions.csv')
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['subject_id', 'hadm_id', 'split', 'fold', 'label']+list(fitted['predictions']))
        from publication_refit_core import _hashfold
        for i, row in enumerate(rows):
            writer.writerow([row['subject_id'], row['hadm_id'], 'train', _hashfold(row['subject_id']), row['labels'][outcome]]+
                            [float(fitted['predictions'][model][i]) for model in fitted['predictions']])


def point_analysis(rows, run_dir, progress):
    census, results, bootstrap_samples = {}, {}, {}
    families = [('main_interior', True, 'main_3556', False, MODELS, OUTCOMES),
                ('original_all_training', False, 'main_3556', False, MODELS, OUTCOMES),
                ('base_interior', True, 'base_2749', False, ('LACE', 'LACE_LAB3'), OUTCOMES),
                ('all_s1_interior', True, 'all_4237', False, ('LACE', 'LACE_LAB3'), OUTCOMES),
                ('main_first_interior', True, 'main_3556', True, ('LACE', 'LACE_LAB3'), OUTCOMES),
                ('main_interior_mortality_D30_excluded', True, 'main_3556', False, ('LACE', 'LACE_LAB3'), ('mortality',))]
    for family, interior, cohort, first, models, outcomes in families:
        census[family], results[family] = {}, {}
        for outcome in outcomes:
            selected = select_sample(rows, outcome, interior, cohort=cohort, first=first)
            # Date-only deaths on calendar day30 have uncertain elapsed-time order.
            # Exclusion is sensitivity only; never modify a source label in place.
            if family == 'main_interior_mortality_D30_excluded':
                selected = [r for r in selected if r['quality'].get('mortality_reason') != 'death_on_30th_calendar_day_date_only']
            gate = feasibility(selected, outcome)
            census[family][outcome] = gate
            header = {'sample': gate['overall'], 'sample_membership_sha256': member_hash(selected),
                      'symmetric_interior_rule': interior, 'same_patient_folds_as_previous_training': True,
                      'bootstrap_planned': family == 'main_interior',
                      'patient_rows_exported': False}
            if not gate['eligible']:
                results[family][outcome] = {**header, 'status': 'blocked_feasibility', 'reasons': gate['reasons']}
                progress(family+'__'+outcome, 'blocked_feasibility')
                continue
            try:
                fitted = fit_oof(selected, outcome, save_fits=True, models=models)
                point_diagnostics(selected, outcome, fitted)
            except AnalysisBlocked as error:
                results[family][outcome] = {**header, 'status': 'blocked_preprocessing', 'reason': str(error)}
                progress(family+'__'+outcome, 'blocked_preprocessing')
                continue
            results[family][outcome] = {**header, 'status': 'evaluated_oof', **public_fit(fitted)}
            save_private_point(run_dir, family, outcome, selected, fitted)
            if family == 'main_interior':
                bootstrap_samples[outcome] = selected
            progress(family+'__'+outcome, 'evaluated_oof')
    return census, results, bootstrap_samples


def bootstrap_replicate(rows, outcome, rng):
    weights = cluster_weights(rows, rng)
    try:
        fitted = fit_oof(rows, outcome, weights)
        add_bootstrap_calibration(rows, outcome, fitted, weights)
        result = {'status': 'completed', **public_fit(fitted)}
    except AnalysisBlocked as error:
        result = {'status': 'invalid', 'reason': str(error)}
    return result, weights


def timing_plan(samples, seed):
    """Performance-only pilot; no timing-pilot comparison values are emitted."""
    start = perf_counter()
    attempts, invalid = 0, 0
    for index, (outcome, rows) in enumerate(samples.items()):
        rng = random.Random(seed+1000000+index)
        for _ in range(5):
            result, _weights = bootstrap_replicate(rows, outcome, rng)
            attempts += 1
            invalid += result['status'] != 'completed'
    elapsed = perf_counter()-start
    estimate = elapsed/5*500 if samples else 0.
    chosen = 250 if estimate > 1800 else 500
    return {'timing_replicates_per_eligible_outcome': 5, 'timing_attempts': attempts,
            'timing_invalid_attempts': invalid, 'elapsed_seconds': elapsed,
            'estimated_total_seconds_for_500_per_outcome': estimate,
            'chosen_attempted_replicates_per_outcome': chosen,
            'rule': '500 if timing-only estimate <=1800 sec, else 250; no outcome metric or CI is used to stop',
            'timing_draws_included_in_intervals': False,
            'timing_comparison_values_saved_or_reported': False}


def run_bootstrap(samples, run_dir, seed, progress):
    timing = timing_plan(samples, seed)
    write_json(run_dir/'03_runtime_only_pilot.json', timing)
    target = timing['chosen_attempted_replicates_per_outcome']
    results = {}
    for index, (outcome, rows) in enumerate(samples.items()):
        rng = random.Random(seed+index)
        replicates = []
        with (run_dir/'private'/(outcome+'_bootstrap_weights.jsonl')).open('w', encoding='utf-8') as weight_stream, \
             (run_dir/'private'/(outcome+'_bootstrap_metrics.jsonl')).open('w', encoding='utf-8') as metric_stream:
            for replicate in range(target):
                result, weights = bootstrap_replicate(rows, outcome, rng)
                result['replicate'] = replicate
                replicates.append(result)
                people = {}
                for row, weight in zip(rows, weights):
                    people[str(row['subject_id'])] = int(weight)
                weight_stream.write(json.dumps({'replicate': replicate, 'patient_frequencies': people}, allow_nan=False)+'\n')
                metric_stream.write(json.dumps(result, allow_nan=False)+'\n')
                if (replicate+1) % 10 == 0:
                    weight_stream.flush()
                    metric_stream.flush()
                    progress('bootstrap_'+outcome, str(replicate+1)+'/'+str(target))
        results[outcome] = interval_summary(replicates, target)
        results[outcome]['status'] = 'intervals_reported' if results[outcome]['valid_fraction_at_least_95pct'] else 'precision_insufficient_no_intervals'
    return {'runtime_plan': timing, 'outcomes': results, 'reserved_test_predictions_produced': False,
            'primary_estimand': 'main_interior readmission LACE_LAB3 minus LACE Brier',
            'mortality_exploratory': True, 'no_model_selected': True}


def run(args):
    run_dir = args.output_root/('publication_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8])
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir/'private').mkdir()
    started = perf_counter()
    status = {'run_id': run_dir.name, 'version': 'publication_validation_v001', 'status': 'running',
              'started_utc': now(), 'original_test_scored': False, 'patient_rows_exported': False,
              'input_sha256': args.expected_input_sha256, 'spec_sha256': sha(args.spec),
              'source_code_sha256': {p.name: sha(p) for p in Path(__file__).parent.glob('*.py')}, 'stages': []}
    def progress(stage, state):
        status['stages'].append({'stage': stage, 'status': state, 'time_utc': now()})
        write_json(run_dir/'run_status.json', status)
        print(stage+' '+state, flush=True)
    try:
        spec = json.loads(args.spec.read_text(encoding='utf-8'))
        validate_spec(spec)
        if spec.get('expected_enriched_training_sha256', args.expected_input_sha256) != args.expected_input_sha256:
            raise ValueError('Input CLI hash differs from fixed enriched-input version')
        rows = read_input(args.input_jsonl, args.expected_input_sha256)
        expected = spec.get('expected_training_source_rows')
        if expected is not None and len(rows) != expected:
            raise ValueError('Training-only source row count changed')
        status['input_training_rows'] = len(rows)
        census, points, samples = point_analysis(rows, run_dir, progress)
        write_json(run_dir/'01_sample_census.json', census)
        write_json(run_dir/'02_point_model_results.json', points)
        uncertainty = run_bootstrap(samples, run_dir, spec['uncertainty']['seed'], progress)
        write_json(run_dir/'04_refit_bootstrap_results.json', uncertainty)
        if sha(args.input_jsonl) != args.expected_input_sha256 or sha(args.spec) != status['spec_sha256']:
            raise ValueError('Input or frozen protocol changed during computation')
        if {p.name: sha(p) for p in Path(__file__).parent.glob('*.py')} != status['source_code_sha256']:
            raise ValueError('Source code changed during computation')
        if not samples:
            status.update(status='completed_feasibility_only', exit_code=0, no_eligible_interior_outcome=True)
        else:
            status.update(status='completed', exit_code=0, interior_outcomes_evaluated=list(samples),
                          all_refit_intervals_precision_adequate=all(v['valid_fraction_at_least_95pct'] for v in uncertainty['outcomes'].values()))
    except Exception as error:
        status.update(status='failed', exit_code=1, error_type=type(error).__name__,
                      error_sites=[{'file': Path(frame.filename).name, 'line': frame.lineno, 'function': frame.name}
                                   for frame in extract_tb(error.__traceback__)])
        print('Publication validation failed; inspect sanitized status', flush=True)
    finally:
        status['ended_utc'] = now()
        status['elapsed_seconds'] = round(perf_counter()-started, 3)
        status['outputs_sha256'] = {p.relative_to(run_dir).as_posix(): sha(p) for p in run_dir.rglob('*') if p.is_file() and p.name != 'run_status.json'}
        write_json(run_dir/'run_status.json', status)
        print('run_id='+run_dir.name+' status='+status['status'], flush=True)
    return status['exit_code']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-jsonl', required=True, type=Path)
    parser.add_argument('--expected-input-sha256', required=True)
    parser.add_argument('--spec', required=True, type=Path)
    parser.add_argument('--output-root', required=True, type=Path)
    raise SystemExit(run(parser.parse_args()))
