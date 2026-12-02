"""End-to-end independent audit tests use generated synthetic data only."""
import copy
import csv
from datetime import datetime, timedelta
import importlib
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'03_src'), str(ROOT/'01_cohort')]
import publication_refit_core as core
import run_publication_validation as driver
import enrich_publication_cohort as cohort
from test_publication_validation import synthetic_rows
import verify_publication_results as verify


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False), encoding='utf-8')


def lines(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(v, allow_nan=False)+'\n' for v in values), encoding='utf-8')


def fixture(root):
    original = synthetic_rows()
    for row in original:
        row['quality'] = {k: v for k, v in row['quality'].items() if not k.startswith('publication_')}
    raw = root/'raw'/'hosp'
    raw.mkdir(parents=True)
    admissions = {r['hadm_id']: (r['subject_id'], datetime(2015, 1, 1)+timedelta(days=i)) for i, r in enumerate(original)}
    patients = {r['subject_id']: (2015, (2014, 2016)) for r in original}
    for name, header, values in (
        ('admissions', ['subject_id','hadm_id','dischtime'],
         [[sid, hid, timestamp.isoformat()] for hid, (sid, timestamp) in admissions.items()]),
        ('patients', ['subject_id','anchor_year','anchor_year_group'],
         [[sid, 2015, '2014 - 2016'] for sid in patients]),
    ):
        with (raw/(name+'.csv')).open('w', encoding='utf-8', newline='') as f:
            w = csv.writer(f); w.writerow(header); w.writerows(values)
    rows = cohort.enrich(original, admissions, patients)
    source = root/'source.jsonl'; lines(source, original)
    crun, mrun = root/'cohort_run', root/'model_run'
    (mrun/'private').mkdir(parents=True)
    enriched = crun/'private'/'enriched_training_rows.jsonl'; lines(enriched, rows)
    write_json(crun/'01_cohort_flow.json', cohort.public_summary(rows))
    cstatus = {'status':'completed', 'original_test_scored':False,
               'source_training_rows_sha256': verify.sha(source),
               'enriched_training_rows_sha256': verify.sha(enriched),
               'metadata_sources_sha256_and_stat': {name: {'sha256': verify.sha(raw/(name+'.csv'))} for name in ('admissions','patients')}}
    cstatus['outputs_sha256'] = {p.relative_to(crun).as_posix():verify.sha(p) for p in crun.rglob('*') if p.is_file()}
    write_json(crun/'run_status.json', cstatus)
    census, points, samples = driver.point_analysis(rows, mrun, lambda *a:None)
    write_json(mrun/'01_sample_census.json', census)
    write_json(mrun/'02_point_model_results.json', points)
    uncertainty = {'outcomes':{}}
    for index, (outcome, sample) in enumerate(samples.items()):
        result, weights = driver.bootstrap_replicate(sample, outcome, random.Random(20261128+index))
        result['replicate'] = 0
        freqs = {str(r['subject_id']):int(w) for r, w in zip(sample, weights)}
        lines(mrun/'private'/(outcome+'_bootstrap_weights.jsonl'), [{'replicate':0,'patient_frequencies':freqs}])
        lines(mrun/'private'/(outcome+'_bootstrap_metrics.jsonl'), [result])
        uncertainty['outcomes'][outcome] = core.interval_summary([result], 1)
    write_json(mrun/'04_refit_bootstrap_results.json', uncertainty)
    spec_path = root/'spec.json'
    write_json(spec_path, {'uncertainty':{'seed':20261128}, 'expected_enriched_training_sha256':verify.sha(enriched)})
    mstatus = {'status':'completed','original_test_scored':False,'spec_sha256':verify.sha(spec_path),
               'input_sha256':verify.sha(enriched),'input_training_rows':len(rows)}
    mstatus['outputs_sha256'] = {p.relative_to(mrun).as_posix():verify.sha(p) for p in mrun.rglob('*') if p.is_file()}
    write_json(mrun/'run_status.json', mstatus)
    return SimpleNamespace(model_run=mrun,cohort_run=crun,source_train_jsonl=source,raw_root=root/'raw',spec=spec_path)


class IndependentReviewTests(unittest.TestCase):
    def test_synthetic_full_artifact_reconstruction_and_tails(self):
        with tempfile.TemporaryDirectory() as d:
            args = fixture(Path(d))
            report = verify.verify(args)
            self.assertEqual(report['status'], 'passed')
            self.assertGreater(report['point_probabilities_reconstructed'], 0)
            self.assertEqual(report['bootstrap_patient_draws_rebuilt'], 2)
            self.assertFalse(report['independent_second_bootstrap_refit_performed'])
            self.assertTrue(report['prediction_tail_summary'])
            self.assertTrue(all('0.5' in r['at_or_above_threshold'] for r in report['prediction_tail_summary']))

    def test_changed_private_probability_caught_even_with_updated_file_hash(self):
        with tempfile.TemporaryDirectory() as d:
            args = fixture(Path(d))
            path = args.model_run/'private'/'main_interior__readmission_oof_predictions.csv'
            with path.open(encoding='utf-8',newline='') as f:
                rows = list(csv.DictReader(f)); fieldnames = list(rows[0])
            rows[0]['LACE'] = str(.99 if float(rows[0]['LACE']) < .5 else .01)
            with path.open('w',encoding='utf-8',newline='') as f:
                w=csv.DictWriter(f,fieldnames=fieldnames); w.writeheader(); w.writerows(rows)
            status_path = args.model_run/'run_status.json'
            status = verify.read(status_path)
            status['outputs_sha256'][path.relative_to(args.model_run).as_posix()] = verify.sha(path)
            write_json(status_path, status)
            with self.assertRaisesRegex(verify.VerificationFailure, 'private_point_probability_reconstruction_disagrees'):
                verify.verify(args)

    def test_bootstrap_draw_not_just_frequency_sum_is_checked(self):
        with tempfile.TemporaryDirectory() as d:
            args = fixture(Path(d))
            path = args.model_run/'private'/'readmission_bootstrap_weights.jsonl'
            rows = verify.jsonlines(path)
            freq = rows[0]['patient_frequencies']
            positive = next(k for k,v in freq.items() if v > 0)
            other = next(k for k in freq if k != positive)
            freq[positive] -= 1; freq[other] += 1
            lines(path, rows)
            status_path = args.model_run/'run_status.json'; status=verify.read(status_path)
            status['outputs_sha256'][path.relative_to(args.model_run).as_posix()] = verify.sha(path)
            write_json(status_path, status)
            with self.assertRaisesRegex(verify.VerificationFailure, 'bootstrap_patient_draw_disagrees_with_fixed_rng'):
                verify.verify(args)


if __name__ == '__main__':
    unittest.main()
