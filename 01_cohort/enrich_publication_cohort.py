"""Outcome-independent publication horizon metadata for ORIGINAL TRAIN rows only.

No patient rows, dates, membership lists or fitted parameters may be exported.
The interior rule is deliberately conservative nominal-release diagnostics,
not proof of complete individual or cross-hospital follow-up.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import csv
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
from time import perf_counter
from traceback import extract_tb
from uuid import uuid4

OUTCOMES = ('readmission', 'mortality')
COHORTS = ('base_2749', 'main_3556', 'all_4237')
PRIMARY = ('L', 'A', 'C', 'E')
LAB3 = ('lab_creatinine_last48', 'lab_hemoglobin_last48', 'lab_bicarbonate_last48')
INTERIOR = 'latest_possible_horizon_year_at_most_2021'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def expected_split(sid):
    value = hashlib.sha256(('ECOPD_LACE_v001|' + str(sid)).encode()).digest()
    return 'train' if int.from_bytes(value[:8], 'big') % 10000 < 8000 else 'test'


def patient_fold(sid):
    value = hashlib.sha256(('ECOPD_TRAIN_CV_v001|' + str(sid)).encode()).digest()
    return int.from_bytes(value[:8], 'big') % 5


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_rows(rows):
    indexes = set()
    for row in rows:
        if row.get('split') != 'train':
            raise ValueError('Original reserved test row prohibited')
        sid, hid = row.get('subject_id'), row.get('hadm_id')
        if not sid or not hid or hid in indexes:
            raise ValueError('Empty or duplicated index key')
        indexes.add(hid)
        if expected_split(sid) != 'train':
            raise ValueError('Original split disagrees with fixed patient hash')
        if row.get('fold') != patient_fold(sid):
            raise ValueError('Original patient fold missing or changed')
        if not isinstance(row.get('quality'), dict):
            raise ValueError('Source quality metadata missing')
        for outcome in OUTCOMES:
            label = row['labels'][outcome]
            if label is not None and (type(label) is not int or label not in (0, 1)):
                raise ValueError('Invalid source outcome')


def horizon_category(dischtime, anchor_year, anchor_group):
    """Identical arithmetic to frozen coverage_core._approximate_release_edge.

    Patient-specific de-identification may cross one calendar-year boundary;
    expand the approximate real-year interval by one year at each end.
    Do NOT use observed return, death, maximum contact or label to set this flag.
    """
    if dischtime is None or anchor_year is None or anchor_group is None:
        return 'unknown_anchor_year'
    horizon = dischtime + timedelta(days=30)
    offset = horizon.year - anchor_year
    earliest = anchor_group[0] + offset - 1
    latest = anchor_group[1] + offset + 1
    if latest <= 2021:
        return INTERIOR
    if earliest > 2022:
        return 'earliest_possible_horizon_year_after_2022'
    return 'possible_horizon_year_2022_or_after'


def enrich(rows, admissions, patients):
    """Metadata tuples require the first two entries; later entries describe Table 1."""
    validate_rows(rows)
    result = copy.deepcopy(rows)
    first = {}
    for row in result:
        hid, sid = row['hadm_id'], row['subject_id']
        if hid not in admissions or sid not in patients:
            raise ValueError('Required index metadata missing from raw source')
        raw_sid, dischtime = admissions[hid][:2]
        if raw_sid != sid:
            raise ValueError('Raw admission-patient key mismatch')
        if not isinstance(dischtime, datetime):
            raise ValueError('Required index discharge timestamp invalid')
        anchor_year, anchor_group = patients[sid][:2]
        category = horizon_category(dischtime, anchor_year, anchor_group)
        quality = row['quality']
        if any(key.startswith('publication_') for key in quality):
            raise ValueError('Publication metadata already present; do not overwrite')
        quality['publication_horizon_category'] = category
        quality['publication_horizon_interior'] = category == INTERIOR
        quality['publication_first_interior_main'] = False
        anchor_age = patients[sid][2] if len(patients[sid]) > 2 else None
        quality['publication_gender'] = patients[sid][3] if len(patients[sid]) > 3 else None
        quality['publication_discharge_age'] = (anchor_age + dischtime.year - anchor_year
                                               if anchor_age is not None and anchor_year is not None else None)
        quality['publication_anchor_age_topcoded_over_89'] = anchor_age > 89 if anchor_age is not None else None
        quality['publication_admission_type'] = admissions[hid][2] if len(admissions[hid]) > 2 else None
        quality['publication_discharge_location'] = admissions[hid][3] if len(admissions[hid]) > 3 else None
        # Descriptive real-year interval at the INDEX, not outcome or shifted-year sorting.
        index_offset = dischtime.year - anchor_year if anchor_year is not None else None
        quality['publication_index_estimated_real_year_interval'] = ([anchor_group[0] + index_offset - 1,
                                                                    anchor_group[1] + index_offset + 1]
                                                                   if anchor_group is not None and index_offset is not None else None)
        if category == INTERIOR and 'main_3556' in row['cohorts']:
            candidate = (dischtime, str(hid))
            if sid not in first or candidate < first[sid][0]:
                first[sid] = (candidate, hid)
    first_ids = {value[1] for value in first.values()}
    for row in result:
        row['quality']['publication_first_interior_main'] = row['hadm_id'] in first_ids
    # Every original payload is retained. No source labels/features are changed.
    for old, new in zip(rows, result):
        restored = copy.deepcopy(new)
        restored['quality'] = {k: v for k, v in restored['quality'].items() if not k.startswith('publication_')}
        if restored != old:
            raise ValueError('Source payload altered by metadata enrichment')
    validate_rows(result)
    return result


def table_path(root, name):
    for suffix in ('.csv.gz', '.csv'):
        path = Path(root) / 'hosp' / (name + suffix)
        if path.is_file():
            return path
    raise FileNotFoundError('Required raw metadata table missing')


def fingerprint(path):
    state = Path(path).stat()
    return {'size_bytes': state.st_size, 'mtime_ns': state.st_mtime_ns, 'sha256': sha(path)}


def read_csv(path, required):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if not set(required).issubset(reader.fieldnames or []):
            raise ValueError('Required raw metadata columns missing')
        yield from reader


def parse_group(value):
    match = re.fullmatch(r'(\d{4})\s*[-–]\s*(\d{4})', value or '')
    if match:
        low, high = map(int, match.groups())
        if low <= high:
            return low, high
    return None


def read_metadata(rows, raw_root):
    wanted_indexes = {r['hadm_id'] for r in rows}
    wanted_people = {r['subject_id'] for r in rows}
    sources = {name: table_path(raw_root, name) for name in ('admissions', 'patients')}
    before = {name: fingerprint(path) for name, path in sources.items()}
    admissions, patients = {}, {}
    for raw in read_csv(sources['admissions'], ('subject_id', 'hadm_id', 'dischtime', 'admission_type', 'discharge_location')):
        hid = raw['hadm_id']
        if hid not in wanted_indexes:
            continue
        if hid in admissions:
            raise ValueError('Duplicated raw index metadata')
        try:
            timestamp = datetime.fromisoformat(raw['dischtime'])
        except (TypeError, ValueError):
            raise ValueError('Invalid raw discharge timestamp') from None
        admissions[hid] = (raw['subject_id'], timestamp, raw['admission_type'] or None, raw['discharge_location'] or None)
    for raw in read_csv(sources['patients'], ('subject_id', 'anchor_year', 'anchor_year_group', 'anchor_age', 'gender')):
        sid = raw['subject_id']
        if sid not in wanted_people:
            continue
        if sid in patients:
            raise ValueError('Duplicated raw patient metadata')
        try:
            anchor = int(raw['anchor_year']) if raw['anchor_year'] else None
        except (TypeError, ValueError):
            anchor = None
        try:
            age = int(raw['anchor_age']) if raw['anchor_age'] else None
        except (TypeError, ValueError):
            age = None
        patients[sid] = (anchor, parse_group(raw['anchor_year_group']), age, raw['gender'] or None)
    after = {name: fingerprint(path) for name, path in sources.items()}
    if before != after:
        raise ValueError('Read-only raw metadata source changed during scan')
    return admissions, patients, before


def sample_counts(rows, outcome):
    known = [r for r in rows if r['labels'][outcome] is not None]
    positive = [r for r in known if r['labels'][outcome] == 1]
    negative = [r for r in known if r['labels'][outcome] == 0]
    return {
        'indexes': len(rows), 'people': len({r['subject_id'] for r in rows}),
        'known_indexes': len(known), 'positive_indexes': len(positive),
        'negative_indexes': len(negative), 'unknown_indexes': len(rows) - len(known),
        'positive_people': len({r['subject_id'] for r in positive}),
        'negative_people': len({r['subject_id'] for r in negative}),
        'status_counts': dict(Counter(str(r['quality'].get(outcome + '_status', 'metadata_absent')) for r in rows)),
        'reason_counts': dict(Counter(str(r['quality'].get(outcome + '_reason', 'metadata_absent')) for r in rows)),
    }


def model_census(rows, outcome):
    selected = [r for r in rows if r['labels'][outcome] is not None and all(finite(r['features'].get(k)) for k in PRIMARY)]
    folds = []
    for fold in range(5):
        dev = [r for r in selected if r['fold'] != fold]
        val = [r for r in selected if r['fold'] == fold]
        folds.append({'fold': fold, 'development': sample_counts(dev, outcome), 'validation': sample_counts(val, outcome)})
    return {'all_four_primary_complete_known_outcome': sample_counts(selected, outcome), 'folds': folds,
            'table1_description': describe_rows(selected)}


def quantile(values, fraction):
    values = sorted(values)
    if not values:
        return None
    location = fraction * (len(values) - 1)
    lower = int(location)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (location - lower)


def describe_numeric(values, total):
    observed = [v for v in values if finite(v)]
    return {'observed': len(observed), 'missing': total - len(observed),
            'median': quantile(observed, .5), 'q25': quantile(observed, .25), 'q75': quantile(observed, .75)}


def describe_rows(rows):
    result = {'indexes': len(rows), 'people': len({r['subject_id'] for r in rows}),
              'unit': 'Index encounters; repeated patients retained unless first-index stratum.',
              'numeric': {name: describe_numeric([r['features'].get(name) for r in rows], len(rows))
                          for name in PRIMARY + LAB3},
              'source_availability': source_counts(rows)}
    result['numeric']['estimated_discharge_age'] = describe_numeric(
        [r['quality'].get('publication_discharge_age') for r in rows], len(rows))
    for name in ('gender', 'admission_type', 'discharge_location', 'anchor_age_topcoded_over_89'):
        result[name + '_counts'] = dict(Counter(str(r['quality'].get('publication_' + name)) for r in rows))
    result['index_estimated_real_year_interval_counts'] = dict(Counter(
        ('-'.join(map(str, value)) if value is not None else 'unknown')
        for r in rows for value in [r['quality'].get('publication_index_estimated_real_year_interval')]))
    result['age_interpretation'] = 'Deidentified estimate anchor_age+index_discharge_year-anchor_year; anchor_age>89 is topcoded, so older ages are not exact chronological ages.'
    result['gender_interpretation'] = 'Raw patients.gender field; descriptive category, not self-reported gender identity.'
    return result


def source_counts(rows):
    return {
        'A_missing': sum(not finite(r['features'].get('A')) for r in rows),
        'any_LACE_missing': sum(not all(finite(r['features'].get(k)) for k in PRIMARY) for r in rows),
        'lab_observed': {name: sum(finite(r['features'].get(name)) for r in rows) for name in LAB3},
        'systemic_steroid_unknown': sum(r['features'].get('med_systemic_steroid_observed48') is None for r in rows),
        'eligible_emar_source_absent': sum(not r.get('extension_quality', {}).get('meds', {}).get('systemic_steroid', {}).get('source_observed', False) for r in rows),
        'icu_overlap_absent': sum(not r.get('extension_quality', {}).get('icu_scope', {}).get('has_icu_overlap', False) for r in rows),
        'no_observed_completed_prior_encounter': sum(bool(r['quality'].get('no_observed_completed_prior_encounter')) for r in rows),
        'no_observed_prior_nonempty_diagnosis_codes': sum(bool(r['quality'].get('no_observed_prior_nonempty_diagnosis_codes')) for r in rows),
    }


def public_summary(rows):
    validate_rows(rows)
    groups = {'all_original_training': rows}
    groups.update({cohort: [r for r in rows if cohort in r['cohorts']] for cohort in COHORTS})
    result = {}
    for name, group in groups.items():
        strata = {
            'all': group,
            'interior': [r for r in group if r['quality']['publication_horizon_interior']],
            'excluded_noninterior': [r for r in group if not r['quality']['publication_horizon_interior']],
        }
        if name == 'main_3556':
            strata['first_interior_main_before_label_or_feature_filter'] = [r for r in group if r['quality']['publication_first_interior_main']]
        result[name] = {
            'horizon_category_counts': dict(Counter(r['quality']['publication_horizon_category'] for r in group)),
            'strata': {s: {'outcomes': {o: sample_counts(rs, o) for o in OUTCOMES}, 'source_availability': source_counts(rs),
                           'table1_description': describe_rows(rs),
                           'model_census': {o: model_census(rs, o) for o in OUTCOMES}} for s, rs in strata.items()},
            'horizon_category_outcome_cross_tab': {
                category: {o: sample_counts([r for r in group if r['quality']['publication_horizon_category'] == category], o) for o in OUTCOMES}
                for category in sorted({r['quality']['publication_horizon_category'] for r in group})
            },
        }
    return {
        'rule': 'index dischtime+30 days; anchor_year_group translated by horizon year-anchor_year and expanded +/-one calendar year; include if latest possible horizon year<=2021',
        'outcome_independent_inclusion': True,
        'complete_followup_proven': False,
        'first_index_rule': 'Within original training, main_3556 and interior: earliest original dischtime, ties lexical hadm_id; select before labels or feature availability.',
        'original_test_scored': False, 'patient_rows_exported': False,
        'groups': result,
    }


def run(args):
    run_dir = args.output_root / ('cohort_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8])
    run_dir.mkdir(parents=True, exist_ok=False)
    status = {'version': 'publication_cohort_v001', 'run_id': run_dir.name, 'status': 'running', 'started_utc': now(),
              'source_code_sha256': {p.name: sha(p) for p in Path(__file__).parent.glob('*.py')},
              'original_test_scored': False, 'patient_rows_exported': False, 'raw_metadata_read_only': True}
    write_json(run_dir / 'run_status.json', status)
    started = perf_counter()
    try:
        source_status_path = args.source_run / 'run_status.json'
        source_status = json.loads(source_status_path.read_text(encoding='utf-8'))
        if source_status.get('status') != 'completed' or source_status.get('version') != 'training_cv_v001':
            raise ValueError('Unexpected original-training source run')
        source = args.source_run / 'private' / 'train_only_source_rows.jsonl'
        expected = source_status['outputs_sha256']['private/train_only_source_rows.jsonl']
        if sha(source) != expected:
            raise ValueError('Frozen original-training rows changed')
        status.update(source_training_run_id=source_status['run_id'], source_training_rows_sha256=expected,
                      source_run_status_sha256=sha(source_status_path))
        with source.open(encoding='utf-8') as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        if len(rows) != args.expected_rows:
            raise ValueError('Original-training row count changed')
        validate_rows(rows)
        admissions, patients, metadata_sources = read_metadata(rows, args.raw_root)
        enriched = enrich(rows, admissions, patients)
        private = run_dir / 'private'
        private.mkdir()
        output = private / 'enriched_training_rows.jsonl'
        with output.open('w', encoding='utf-8') as handle:
            for row in enriched:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        summary = public_summary(enriched)
        write_json(run_dir / '01_cohort_flow.json', summary)
        if sha(source) != expected or sha(source_status_path) != status['source_run_status_sha256']:
            raise ValueError('Frozen training source changed during run')
        if {p.name: sha(p) for p in Path(__file__).parent.glob('*.py')} != status['source_code_sha256']:
            raise ValueError('Metadata enrichment source code changed during run')
        status.update(status='completed', exit_code=0, original_training_rows=len(rows),
                      source_labels_features_and_original_metadata_unchanged=True,
                      original_training_source_unchanged=True, metadata_sources_unchanged=True,
                      metadata_sources_sha256_and_stat=metadata_sources,
                      enriched_training_rows_sha256=sha(output),
                      complete_followup_proven=False)
    except Exception as error:
        status.update(status='failed', exit_code=1, error_type=type(error).__name__,
                      error_sites=[{'file': Path(f.filename).name, 'line': f.lineno, 'function': f.name} for f in extract_tb(error.__traceback__)])
    finally:
        status.update(ended_utc=now(), elapsed_seconds=round(perf_counter() - started, 2))
        status['outputs_sha256'] = {p.relative_to(run_dir).as_posix(): sha(p) for p in run_dir.rglob('*') if p.is_file() and p.name != 'run_status.json'}
        write_json(run_dir / 'run_status.json', status)
        print(json.dumps({'run_id': run_dir.name, 'status': status['status'], 'original_test_scored': False,
                          'patient_rows_exported': False, 'elapsed_seconds': status['elapsed_seconds']}), flush=True)
    return status['exit_code']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--raw-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--expected-rows', type=int, default=3383)
    raise SystemExit(run(parser.parse_args()))
