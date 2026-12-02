"""Independent aggregate-only review. Run on GO16; never export private rows.

Reads frozen train/enriched rows and small raw metadata tables locally. Rebuilds
interior/first-index selection independently; reconstructs point OOF probabilities
from saved coefficients; checks bootstrap draws and interval aggregation.
This does NOT independently repeat model fitting or the bootstrap refits.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta
import gzip
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path
import random
import re
from statistics import median

LACE = ('L', 'A', 'C', 'E')
LABS = ('lab_creatinine_last48', 'lab_hemoglobin_last48', 'lab_bicarbonate_last48')
MODELS = ('LACE', 'LACE_MISSING3', 'LACE_VALUES3', 'LACE_LAB3')
PAIRS = (('LACE', 'LACE_LAB3'), ('LACE', 'LACE_MISSING3'),
         ('LACE_MISSING3', 'LACE_LAB3'), ('LACE_VALUES3', 'LACE_LAB3'))
OUTCOMES = ('readmission', 'mortality')
FAMILIES = (('main_interior', True, 'main_3556', False, MODELS, OUTCOMES),
            ('original_all_training', False, 'main_3556', False, MODELS, OUTCOMES),
            ('base_interior', True, 'base_2749', False, ('LACE', 'LACE_LAB3'), OUTCOMES),
            ('all_s1_interior', True, 'all_4237', False, ('LACE', 'LACE_LAB3'), OUTCOMES),
            ('main_first_interior', True, 'main_3556', True, ('LACE', 'LACE_LAB3'), OUTCOMES),
            ('main_interior_mortality_D30_excluded', True, 'main_3556', False, ('LACE', 'LACE_LAB3'), ('mortality',)))


class VerificationFailure(RuntimeError):
    pass


def check(condition, message):
    if not condition:
        raise VerificationFailure(message)


def close(a, b, message='numeric_reconstruction_disagrees'):
    check(a is not None and b is not None and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-10), message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def jsonlines(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def fold(sid):
    return int.from_bytes(hashlib.sha256(('ECOPD_TRAIN_CV_v001|'+str(sid)).encode()).digest()[:8], 'big') % 5


def is_train(sid):
    return int.from_bytes(hashlib.sha256(('ECOPD_LACE_v001|'+str(sid)).encode()).digest()[:8], 'big') % 10000 < 8000


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def sigmoid(value):
    if value >= 0:
        return 1/(1+math.exp(-value))
    v = math.exp(value)
    return v/(1+v)


def metrics(y, p, null):
    events = sum(y)
    negatives = len(y)-events
    check(events > 0 and negatives > 0, 'requires_both_classes_for_independent_metrics')
    rank, event_rank_sum = 1, 0.0
    for _, group in groupby(sorted(zip(p, y)), key=lambda pair: pair[0]):
        block = list(group)
        event_rank_sum += sum(v for _, v in block)*(rank+(len(block)-1)/2)
        rank += len(block)
    auc = (event_rank_sum-events*(events+1)/2)/(events*negatives)
    seen, positives, ap = 0, 0, 0.0
    for _, group in groupby(sorted(zip(p, y), reverse=True), key=lambda pair: pair[0]):
        block = list(group)
        local = sum(v for _, v in block)
        seen += len(block)
        positives += local
        ap += (local/events)*(positives/seen)
    return {'auroc': auc, 'average_precision': ap,
            'brier': math.fsum((v-label)**2 for v, label in zip(p, y))/len(y),
            'brier_null_fold_training_prevalence': math.fsum((v-label)**2 for v, label in zip(null, y))/len(y)}


def counts(rows, outcome):
    y = [r['labels'][outcome] for r in rows]
    check(all(type(v) is int and v in (0, 1) for v in y), 'known_binary_sample_required')
    return {'indexes': len(rows), 'people': len({str(r['subject_id']) for r in rows}),
            'events': sum(y), 'non_events': len(y)-sum(y),
            'positive_people': len({str(r['subject_id']) for r in rows if r['labels'][outcome] == 1}),
            'negative_people': len({str(r['subject_id']) for r in rows if r['labels'][outcome] == 0})}


def raw_csv(root, name):
    path = next((Path(root)/'hosp'/(name+suffix) for suffix in ('.csv.gz', '.csv')
                 if (Path(root)/'hosp'/(name+suffix)).is_file()), None)
    check(path is not None, 'raw_metadata_table_missing')
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def independent_metadata(rows, raw_root):
    wanted_h = {r['hadm_id'] for r in rows}
    wanted_s = {r['subject_id'] for r in rows}
    admissions, patients = {}, {}
    for r in raw_csv(raw_root, 'admissions'):
        if r['hadm_id'] in wanted_h:
            check(r['hadm_id'] not in admissions, 'duplicate_raw_index_metadata')
            admissions[r['hadm_id']] = (r['subject_id'], datetime.fromisoformat(r['dischtime']))
    for r in raw_csv(raw_root, 'patients'):
        if r['subject_id'] in wanted_s:
            check(r['subject_id'] not in patients, 'duplicate_raw_patient_metadata')
            m = re.fullmatch(r'(\d{4})\s*[-–]\s*(\d{4})', r['anchor_year_group'] or '')
            patients[r['subject_id']] = (int(r['anchor_year']) if r['anchor_year'] else None,
                                         tuple(map(int, m.groups())) if m else None)
    check(set(admissions) == wanted_h and set(patients) == wanted_s, 'required_raw_metadata_absent')
    categories, first = {}, {}
    for r in rows:
        sid, hid = r['subject_id'], r['hadm_id']
        raw_sid, timestamp = admissions[hid]
        check(raw_sid == sid, 'raw_subject_index_mismatch')
        anchor, group = patients[sid]
        if anchor is None or group is None:
            category = 'unknown_anchor_year'
        else:
            offset = (timestamp+timedelta(days=30)).year-anchor
            if group[1]+offset+1 <= 2021:
                category = 'latest_possible_horizon_year_at_most_2021'
            elif group[0]+offset-1 > 2022:
                category = 'earliest_possible_horizon_year_after_2022'
            else:
                category = 'possible_horizon_year_2022_or_after'
        categories[hid] = category
        interior = category == 'latest_possible_horizon_year_at_most_2021'
        check(r['quality']['publication_horizon_category'] == category, 'horizon_category_disagrees')
        check(r['quality']['publication_horizon_interior'] is interior, 'interior_flag_disagrees')
        if interior and 'main_3556' in r['cohorts']:
            key = (timestamp, str(hid))
            if sid not in first or key < first[sid][0]:
                first[sid] = (key, hid)
    first_ids = {value[1] for value in first.values()}
    for r in rows:
        check(r['quality']['publication_first_interior_main'] is (r['hadm_id'] in first_ids),
              'prelabel_first_index_flag_disagrees')
    return categories, first_ids


def selected(rows, outcome, interior, cohort, first, categories, first_ids):
    out = []
    for r in rows:
        if cohort not in r['cohorts']:
            continue
        if interior and categories[r['hadm_id']] != 'latest_possible_horizon_year_at_most_2021':
            continue
        if first and r['hadm_id'] not in first_ids:
            continue
        if r['labels'][outcome] is None or not all(finite(r['features'].get(k)) for k in LACE):
            continue
        out.append(r)
    return sorted(out, key=lambda r: (str(r['subject_id']), str(r['hadm_id'])))


def matrix_row(row, columns, medians):
    out = []
    for name in columns:
        if name.endswith('__missing'):
            out.append(float(row['features'].get(name[:-9]) is None))
        else:
            v = row['features'].get(name)
            out.append(float(medians[name] if v is None else v))
    check(all(math.isfinite(v) for v in out), 'nonfinite_reconstructed_matrix')
    return out


def quantile(values, fraction):
    v = sorted(values)
    position = (len(v)-1)*fraction
    low, high = math.floor(position), math.ceil(position)
    return v[low]+(v[high]-v[low])*(position-low)


def verify_bootstrap(run, payload, samples, seed):
    summary = payload['outcomes']
    draw_checks, replicate_checks, intervals = 0, 0, 0
    for index, (outcome, sample) in enumerate(samples.items()):
        people = sorted({str(r['subject_id']) for r in sample})
        rng = random.Random(seed+index)
        weights = jsonlines(run/'private'/(outcome+'_bootstrap_weights.jsonl'))
        records = jsonlines(run/'private'/(outcome+'_bootstrap_metrics.jsonl'))
        out = summary[outcome]
        check(len(weights) == len(records) == out['n_attempted'], 'bootstrap_record_count_disagrees')
        for pos, (w, record) in enumerate(zip(weights, records)):
            check(w['replicate'] == record['replicate'] == pos, 'bootstrap_replicate_sequence_disagrees')
            freq = w['patient_frequencies']
            check(set(freq) == set(people), 'bootstrap_patient_universe_disagrees')
            check(all(type(v) is int and v >= 0 for v in freq.values()), 'bootstrap_frequency_not_nonnegative_integer')
            expected = Counter(people[rng.randrange(len(people))] for _ in people)
            check(all(freq[s] == expected[s] for s in people), 'bootstrap_patient_draw_disagrees_with_fixed_rng')
            check(sum(freq.values()) == len(people), 'bootstrap_draw_size_disagrees')
            draw_checks += 1
            if record['status'] != 'completed':
                continue
            for a, b in PAIRS:
                for metric in ('auroc', 'average_precision', 'brier'):
                    close(record['pairs'][b+'__minus__'+a][metric],
                          record['models'][b][metric]-record['models'][a][metric],
                          'bootstrap_pair_arithmetic_disagrees')
            replicate_checks += 1
        valid = [r for r in records if r['status'] == 'completed']
        adequate = len(valid) >= max(200, math.ceil(.95*len(records)))
        check(out['n_valid'] == len(valid) and out['n_invalid'] == len(records)-len(valid), 'bootstrap_valid_count_disagrees')
        check(out['valid_fraction_at_least_95pct'] is adequate, 'bootstrap_interval_policy_disagrees')
        check(out['invalid_reasons'] == dict(Counter(r['reason'] for r in records if r['status'] != 'completed')),
              'bootstrap_invalid_reason_count_disagrees')
        for a, b in PAIRS:
            for metric in ('auroc', 'average_precision', 'brier'):
                entry = out['intervals_95'][b+'__minus__'+a][metric]
                values = [r['pairs'][b+'__minus__'+a][metric] for r in valid]
                if adequate:
                    close(entry['lower'], quantile(values, .025), 'bootstrap_lower_percentile_disagrees')
                    close(entry['upper'], quantile(values, .975), 'bootstrap_upper_percentile_disagrees')
                else:
                    check(entry['lower'] is None and entry['upper'] is None, 'insufficient_bootstrap_still_reports_interval')
                intervals += 1
        for model, entries in out['model_intervals_95'].items():
            for metric, entry in entries.items():
                values = [r['models'][model][metric] for r in valid if r['models'][model].get(metric) is not None]
                check(entry['n_estimable'] == len(values), 'bootstrap_model_estimable_count_disagrees')
                if adequate and len(values) >= max(200, math.ceil(.95*len(records))):
                    close(entry['lower'], quantile(values, .025), 'bootstrap_model_lower_disagrees')
                    close(entry['upper'], quantile(values, .975), 'bootstrap_model_upper_disagrees')
                else:
                    check(entry['lower'] is None and entry['upper'] is None, 'unestimable_model_interval_present')
                intervals += 1
    return {'bootstrap_patient_draws_rebuilt': draw_checks,
            'valid_replicate_pair_arithmetic_checked': replicate_checks,
            'bootstrap_interval_entries_recomputed': intervals,
            'independent_second_bootstrap_refit_performed': False}


def verify(args):
    run, cohort_run = args.model_run, args.cohort_run
    status, cohort_status = read(run/'run_status.json'), read(cohort_run/'run_status.json')
    spec = read(args.spec)
    check(status['status'] in ('completed', 'completed_feasibility_only'), 'model_run_not_completed')
    check(cohort_status['status'] == 'completed', 'cohort_run_not_completed')
    check(not status['original_test_scored'] and not cohort_status['original_test_scored'], 'reserved_test_scoring_reported')
    check(sha(args.spec) == status['spec_sha256'], 'frozen_spec_hash_disagrees')
    check(spec['expected_enriched_training_sha256'] == status['input_sha256'], 'spec_expected_source_sha_disagrees')
    output_hash_checks = 0
    for parent, s in ((run, status), (cohort_run, cohort_status)):
        for name, digest in s['outputs_sha256'].items():
            check(sha(parent/name) == digest, 'recorded_output_hash_disagrees')
            output_hash_checks += 1
    source = jsonlines(args.source_train_jsonl)
    enriched_path = cohort_run/'private'/'enriched_training_rows.jsonl'
    rows = jsonlines(enriched_path)
    check(sha(args.source_train_jsonl) == cohort_status['source_training_rows_sha256'], 'frozen_training_source_sha_disagrees')
    check(sha(enriched_path) == status['input_sha256'] == cohort_status['enriched_training_rows_sha256'],
          'enriched_input_sha_disagrees')
    check(len(rows) == len(source) == status['input_training_rows'], 'source_training_row_count_disagrees')
    check(len({r['hadm_id'] for r in rows}) == len(rows), 'duplicate_enriched_index')
    for old, row in zip(source, rows):
        check(row['split'] == 'train' and is_train(row['subject_id']), 'reserved_test_in_source')
        check(row['fold'] == fold(row['subject_id']), 'fixed_patient_fold_disagrees')
        restored = {**row, 'quality': {k: v for k, v in row['quality'].items() if not k.startswith('publication_')}}
        check(restored == old, 'original_source_payload_modified')
    raw_hashes = {}
    for name, state in cohort_status.get('metadata_sources_sha256_and_stat', {}).items():
        path = next((args.raw_root/'hosp'/(name+suffix) for suffix in ('.csv.gz', '.csv')
                     if (args.raw_root/'hosp'/(name+suffix)).is_file()), None)
        check(path is not None and sha(path) == state['sha256'], 'frozen_raw_metadata_sha_disagrees')
        raw_hashes[path] = state['sha256']
    categories, first_ids = independent_metadata(rows, args.raw_root)
    for path, digest in raw_hashes.items():
        check(sha(path) == digest, 'raw_metadata_changed_during_independent_review')
    flow = read(cohort_run/'01_cohort_flow.json')
    for cohort in ('base_2749', 'main_3556', 'all_4237'):
        group = [r for r in rows if cohort in r['cohorts']]
        check(flow['groups'][cohort]['horizon_category_counts'] == dict(Counter(categories[r['hadm_id']] for r in group)),
              'cohort_horizon_flow_disagrees')
        for stratum, chosen in (
            ('all', group),
            ('interior', [r for r in group if categories[r['hadm_id']] == 'latest_possible_horizon_year_at_most_2021']),
            ('excluded_noninterior', [r for r in group if categories[r['hadm_id']] != 'latest_possible_horizon_year_at_most_2021']),
        ):
            for outcome in OUTCOMES:
                recorded = flow['groups'][cohort]['strata'][stratum]['outcomes'][outcome]
                check(recorded['indexes'] == len(chosen) and recorded['people'] == len({r['subject_id'] for r in chosen}),
                      'cohort_outcome_denominator_disagrees')
                check(recorded['positive_indexes'] == sum(r['labels'][outcome] == 1 for r in chosen) and
                      recorded['negative_indexes'] == sum(r['labels'][outcome] == 0 for r in chosen) and
                      recorded['unknown_indexes'] == sum(r['labels'][outcome] is None for r in chosen),
                      'cohort_outcome_counts_disagree')
    points, census = read(run/'02_point_model_results.json'), read(run/'01_sample_census.json')
    fold_checks, predictions_checked, pair_checks, scenario_checks = 0, 0, 0, 0
    prediction_tail_summary = []
    bootstrap_samples = {}
    for family, interior, cohort, first, models, family_outcomes in FAMILIES:
        for outcome in family_outcomes:
            sample = selected(rows, outcome, interior, cohort, first, categories, first_ids)
            if family == 'main_interior_mortality_D30_excluded':
                sample = [r for r in sample if r['quality'].get('mortality_reason') != 'death_on_30th_calendar_day_date_only']
            observed, gate = points[family][outcome], census[family][outcome]
            check(observed['sample'] == gate['overall'] == counts(sample, outcome), 'model_sample_counts_disagree')
            member = hashlib.sha256('\n'.join(str(r['hadm_id']) for r in sample).encode()).hexdigest()
            check(member == observed['sample_membership_sha256'], 'sample_membership_sha_disagrees')
            if first:
                check(len(sample) == len({r['subject_id'] for r in sample}), 'first_index_sample_repeats_patient')
            development_by_fold, null_by_fold = {}, {}
            for f in range(5):
                dev = [r for r in sample if fold(r['subject_id']) != f]
                val = [r for r in sample if fold(r['subject_id']) == f]
                development_by_fold[f] = dev
                null_by_fold[f] = sum(r['labels'][outcome] for r in dev)/len(dev) if dev else None
                check(gate['folds'][f]['development'] == counts(dev, outcome) and
                      gate['folds'][f]['validation'] == counts(val, outcome), 'fold_census_disagrees')
                check(not ({r['subject_id'] for r in dev} & {r['subject_id'] for r in val}), 'patient_leak_across_folds')
            if observed['status'] != 'evaluated_oof':
                continue
            scenario_checks += 1
            if family == 'main_interior':
                bootstrap_samples[outcome] = sample
            prefix = family+'__'+outcome
            with (run/'private'/(prefix+'_oof_predictions.csv')).open(encoding='utf-8', newline='') as f:
                pred = list(csv.DictReader(f))
            check([r['hadm_id'] for r in sample] == [r['hadm_id'] for r in pred], 'OOF_membership_or_order_disagrees')
            fits = read(run/'private'/(prefix+'_fold_models.json'))
            own_metrics = {}
            for model in models:
                expected_cols = list(LACE)
                if model in ('LACE_VALUES3', 'LACE_LAB3'):
                    expected_cols += list(LABS)
                if model in ('LACE_MISSING3', 'LACE_LAB3'):
                    expected_cols += [k+'__missing' for k in LABS]
                check(len(fits[model]) == 5, 'five_point_folds_required')
                nulls = []
                for row, predicted in zip(sample, pred):
                    check(predicted['subject_id'] == row['subject_id'] and predicted['split'] == 'train' and
                          int(predicted['fold']) == fold(row['subject_id']) and int(predicted['label']) == row['labels'][outcome],
                          'OOF_subject_fold_label_disagrees')
                    nulls.append(null_by_fold[fold(row['subject_id'])])
                for fitted in fits[model]:
                    f = fitted['fold']
                    dev = development_by_fold[f]
                    check(fitted['columns'] == expected_cols, 'model_design_columns_disagree')
                    for name, value in fitted['medians'].items():
                        close(value, median(r['features'][name] for r in dev if r['features'].get(name) is not None),
                              'point_development_median_disagrees')
                    matrix = [matrix_row(r, expected_cols, fitted['medians']) for r in dev]
                    means = [math.fsum(col)/len(matrix) for col in zip(*matrix)]
                    scales = [math.sqrt(math.fsum((v-center)**2 for v in col)/len(matrix)) or 1.0
                              for col, center in zip(zip(*matrix), means)]
                    solver = fitted['solver']
                    check(solver['converged'], 'point_fit_not_converged')
                    for a, b in zip(means, solver['means']): close(a, b, 'point_development_mean_disagrees')
                    for a, b in zip(scales, solver['scales']): close(a, b, 'point_development_scale_disagrees')
                    beta = solver['coefficients_standardized']
                    check(len(beta) == len(expected_cols)+1, 'coefficient_dimension_disagrees')
                    for row, predicted in zip(sample, pred):
                        if fold(row['subject_id']) != f:
                            continue
                        x = matrix_row(row, expected_cols, fitted['medians'])
                        rebuilt = sigmoid(beta[0]+math.fsum(b*(v-m)/s for b, v, m, s in zip(beta[1:], x, means, scales)))
                        close(rebuilt, float(predicted[model]), 'private_point_probability_reconstruction_disagrees')
                        predictions_checked += 1
                    fold_checks += 1
                y = [r['labels'][outcome] for r in sample]
                p = [float(r[model]) for r in pred]
                own_metrics[model] = metrics(y, p, nulls)
                prediction_tail_summary.append({
                    'family': family, 'outcome': outcome, 'model': model,
                    'n_indexes': len(y), 'n_positive_labels': sum(y),
                    'minimum_probability': min(p), 'maximum_probability': max(p),
                    'at_or_above_threshold': {
                        str(threshold): {'n_indexes': sum(v >= threshold for v in p),
                                         'n_positive_labels': sum(label for v, label in zip(p, y) if v >= threshold)}
                        for threshold in (.5, .9)},
                    'interpretation': 'Aggregate tail counts; calibration-bin mean risks can conceal extreme individual predictions.'})
                for name, value in own_metrics[model].items():
                    close(value, observed['models'][model][name], 'independent_point_metric_disagrees')
            for key, entries in observed['pairs'].items():
                b, a = key.split('__minus__')
                for metric, value in entries.items():
                    close(value, own_metrics[b][metric]-own_metrics[a][metric], 'independent_point_pair_disagrees')
                pair_checks += 1
    boot = verify_bootstrap(run, read(run/'04_refit_bootstrap_results.json'), bootstrap_samples, spec['uncertainty']['seed'])
    return {'status': 'passed', 'source_kind': 'GO16_frozen_actual_original_training_cohort',
            'original_train_rows_checked': len(rows), 'original_reserved_test_rows': 0,
            'original_reserved_test_predictions': 0,
            'source_payload_unchanged_independently_verified': True,
            'symmetric_horizon_and_prelabel_first_index_rebuilt_from_raw_metadata': True,
            'complete_individual_or_cross_hospital_followup_proven': False,
            'original_patient_hash_folds_independently_verified': True,
            'evaluated_family_outcomes_checked': scenario_checks, 'point_fold_models_checked': fold_checks,
            'point_probabilities_reconstructed': predictions_checked, 'paired_point_comparisons_checked': pair_checks,
            'fold_development_medians_means_scales_and_null_rates_verified': True,
            'point_auroc_ap_brier_recomputed_independently': True,
            'prediction_tail_summary': prediction_tail_summary,
            'recorded_output_hashes_checked': output_hash_checks,
            'patient_rows_exported': False, **boot,
            'scope': 'Independent point reconstruction, source-flow, fixed-patient-draw and interval-aggregation audit; not a second clinical adjudication or second full bootstrap refit.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('model-run', 'cohort-run', 'source-train-jsonl', 'raw-root', 'spec', 'output'):
        p.add_argument('--'+name, required=True, type=Path)
    args = p.parse_args()
    try:
        report = verify(args)
    except Exception as error:
        report = {'status': 'failed', 'error_type': type(error).__name__,
                  'failure_reason': str(error) if isinstance(error, VerificationFailure) else 'unexpected_sanitized_error',
                  'patient_rows_exported': False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False))
    raise SystemExit(0 if report['status'] == 'passed' else 1)


if __name__ == '__main__':
    main()
