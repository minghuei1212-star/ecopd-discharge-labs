"""Pure, conservative feature-extension rules; no files, source scans or fitting.

The caller must keep cohort membership and outcomes frozen. Missing observed
history, lack of ICU coverage and missing medication detail are not absence of
disease/treatment. These rules are operational definitions, not source truth.
"""

from collections import Counter
from datetime import datetime, timedelta
import math
from statistics import median


def finite_number(value):
    """Return a finite float, preserving zero; do not coerce censored strings."""
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _time(value):
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return datetime.fromisoformat(value.strip())
    except ValueError:
        return None


def asof_gate(charttime, storetime, admittime, dischtime, *, hours=48):
    """Gate on both event and availability time in inclusive [max(admit,t0-h),t0].

    Missing/invalid storetime is unverified availability, never assumed timely.
    A storetime earlier than event time is rejected conservatively, with its own
    reason. All timestamps must use the same awareness convention.
    """
    window_hours = finite_number(hours)
    if window_hours is None or window_hours <= 0:
        raise ValueError('Window hours must be positive and finite')
    admit, discharge = _time(admittime), _time(dischtime)
    event, available = _time(charttime), _time(storetime)
    if admit is None or discharge is None:
        raise ValueError('Index admission and discharge timestamps are required')
    if admit.tzinfo != discharge.tzinfo:
        raise ValueError('Index timestamps have incompatible time zones')
    if discharge < admit:
        raise ValueError('Index discharge precedes admission')
    lower = max(admit, discharge - timedelta(hours=window_hours))
    if event is None:
        reason = 'event_time_missing_or_invalid'
    elif available is None:
        reason = 'availability_time_missing_or_invalid'
    elif event.tzinfo != discharge.tzinfo or available.tzinfo != discharge.tzinfo:
        reason = 'incompatible_time_zones'
    elif event < lower:
        reason = 'event_before_window'
    elif event > discharge:
        reason = 'event_after_discharge'
    elif available > discharge:
        reason = 'stored_after_discharge'
    elif available < event:
        reason = 'stored_before_event'
    else:
        reason = 'eligible'
    return {'eligible': reason == 'eligible', 'reason': reason,
            'charttime': event, 'storetime': available, 'window_start': lower,
            'window_end': discharge}


def _key(value):
    return str(value).strip() if value is not None else ''


def _unit(value):
    return str(value).strip().casefold() if value is not None else ''


def select_last_available(events, *, subject_id, hadm_id, admittime,
                          dischtime, hours=48, expected_unit=None):
    """Select latest usable numeric event after key/time/unit validation.

    Rows use subject_id, hadm_id, charttime, storetime, value and valueuom.
    Non-numeric rows are counted, never coerced. Conflicting values or units at
    the latest eligible numeric charttime yield None; input order cannot break
    the tie. Identical value/unit duplicates at that time are equivalent. No
    default unit is assigned when expected_unit is supplied.
    """
    subject, encounter = _key(subject_id), _key(hadm_id)
    if not subject or not encounter:
        raise ValueError('Nonempty index subject and encounter keys required')
    counts = Counter()
    eligible = []
    for row in events:
        counts['source_rows'] += 1
        if _key(row.get('subject_id')) != subject:
            counts['subject_key_mismatch'] += 1
            continue
        if _key(row.get('hadm_id')) != encounter:
            counts['encounter_key_missing_or_mismatch'] += 1
            continue
        gate = asof_gate(row.get('charttime'), row.get('storetime'), admittime,
                         dischtime, hours=hours)
        if not gate['eligible']:
            counts[gate['reason']] += 1
            continue
        value = finite_number(row.get('value'))
        if value is None:
            counts['nonfinite_or_nonnumeric_value'] += 1
            continue
        unit = _unit(row.get('valueuom'))
        if expected_unit is not None and unit != _unit(expected_unit):
            counts['unit_missing_or_mismatch'] += 1
            continue
        eligible.append((gate['charttime'], value, unit, gate['storetime']))
        counts['usable_numeric_rows'] += 1
    result = {'value': None, 'charttime': None, 'storetime': None,
              'valueuom': None, 'reason': 'no_usable_asof_numeric_event',
              'audit': dict(counts)}
    if not eligible:
        return result
    last = max(row[0] for row in eligible)
    ties = [row for row in eligible if row[0] == last]
    result['charttime'] = last
    result['latest_time_rows'] = len(ties)
    if len({(row[1], row[2]) for row in ties}) != 1:
        result['reason'] = 'ambiguous_latest_value_or_unit'
        return result
    result.update(value=ties[0][1], valueuom=ties[0][2],
                  storetime=max(row[3] for row in ties), reason='observed')
    return result


def interval_overlap(start, stop, window_start, window_end):
    """Return clipped positive-duration overlap, or None; unknown stop stays unknown.

    Interval windows are [start,stop), so an interval ending at the window start
    contributes zero. Invalid/missing interval times are not filled by t0.
    """
    low, high = _time(window_start), _time(window_end)
    if low is None or high is None or low.tzinfo != high.tzinfo or high < low:
        raise ValueError('Invalid interval window')
    begin, end = _time(start), _time(stop)
    if begin is None or end is None:
        return None
    if begin.tzinfo != low.tzinfo or end.tzinfo != low.tzinfo or end < begin:
        return None
    clipped = max(begin, low), min(end, high)
    return clipped if clipped[1] > clipped[0] else None


def coverage_seconds(intervals, window_start, window_end):
    """Union observed valid intervals; does not establish treatment absence."""
    clipped = []
    rejected = 0
    for start, stop in intervals:
        overlap = interval_overlap(start, stop, window_start, window_end)
        if overlap is None:
            rejected += 1
        else:
            clipped.append(overlap)
    merged = []
    for begin, end in sorted(clipped):
        if merged and begin <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((begin, end))
    return {'observed_seconds': math.fsum((b-a).total_seconds() for a,b in merged),
            'merged_intervals': merged, 'intervals_without_positive_valid_overlap': rejected,
            'continuous_source_coverage_verified': False,
            'absence_of_treatment_established': False}


def medication_status(event_status, *, detail_present):
    """Conservative eMAR status normalization, separate from detail completeness.

    Only explicit administered/applied statuses are counted as documentation of
    actual administration. Started/stopped/confirmed/unknown are not interpreted
    as an administered dose. Missing detail never turns an actual status into
    'not given', and no-record exposure must remain separate at the caller.
    """
    if type(detail_present) is not bool:
        raise ValueError('Medication detail presence must be an explicit boolean')
    status = ' '.join(str(event_status or '').strip().casefold().split())
    if status in {'administered', 'administered in other location',
                  'partial administered', 'applied'}:
        actual, reason = True, 'explicit_administration_status'
    elif status == 'not given':
        actual, reason = False, 'explicit_not_given_status'
    else:
        actual, reason = None, 'status_not_sufficient_to_classify_administration'
    return {'administration_documented': actual, 'status_normalized': status,
            'detail_present': detail_present, 'detail_missing': not detail_present,
            'reason': reason}


def fit_train_medians(rows, features):
    """Fit medians only from explicitly supplied train rows, never from test rows.

    All-missing columns fail rather than inventing a zero or using test values.
    Feature eligibility/drop rules must be decided from training data upstream.
    """
    records = list(rows)
    names = tuple(features)
    if not records or not names or len(names) != len(set(names)):
        raise ValueError('Nonempty train rows and unique feature names required')
    if any(row.get('split') != 'train' for row in records):
        raise ValueError('Imputation fit accepts train rows only')
    medians, observed = {}, {}
    for feature in names:
        values = [finite_number(row.get('features', {}).get(feature)) for row in records]
        values = [value for value in values if value is not None]
        if not values:
            raise ValueError('No observed training values for feature: ' + str(feature))
        medians[feature] = float(median(values))
        observed[feature] = len(values)
    return {'features': names, 'medians': medians, 'observed_train_counts': observed,
            'n_train_rows': len(records), 'fit_partition': 'train'}


def transform_with_medians(rows, fitted, *, add_missing_indicators=True):
    """Return matrices, leaving source rows and fitted medians unchanged."""
    names = tuple(fitted['features'])
    if fitted.get('fit_partition') != 'train':
        raise ValueError('Imputation metadata must identify the training partition')
    fill = [finite_number(fitted['medians'].get(name)) for name in names]
    if any(value is None for value in fill):
        raise ValueError('Training imputation medians must be finite')
    matrix = []
    for row in rows:
        values = [finite_number(row.get('features', {}).get(name)) for name in names]
        missing = [value is None for value in values]
        vector = [impute if value is None else value for value,impute in zip(values,fill)]
        if add_missing_indicators:
            vector += [int(value) for value in missing]
        matrix.append(vector)
    columns = list(names) + ([name+'__missing' for name in names] if add_missing_indicators else [])
    return {'matrix': matrix, 'columns': columns}
