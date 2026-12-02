"""Aggregate ED source and six-calendar-month history audit for MIMIC-IV."""

from calendar import monthrange
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime
import gzip
from pathlib import Path


BRIDGE_TOLERANCE_SECONDS = 5 * 60


@dataclass(frozen=True)
class EDEvent:
    hadm_id: str
    start: datetime
    stop: datetime | None


def _text(value):
    return str(value).strip() if value is not None else ""


def _time(value):
    value = _text(value)
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _rows(path, required):
    opener = gzip.open if path.suffix.casefold() == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path.name} missing fields: {', '.join(sorted(missing))}")
        yield from reader


def _table(root, module, name):
    candidates = [Path(root) / module / f"{name}{suffix}" for suffix in (".csv.gz", ".csv")]
    return next((path for path in candidates if path.is_file()), None)


def _minus_six_months(stamp):
    months = stamp.year * 12 + stamp.month - 1 - 6
    year, month_zero = divmod(months, 12)
    month = month_zero + 1
    day = min(stamp.day, monthrange(year, month)[1])
    return stamp.replace(year=year, month=month, day=day)


def _difference(start, reference, audit, field):
    if start is None:
        audit[f"{field}_missing_transfer_time"] += 1
    elif reference is None:
        audit[f"{field}_missing_admissions_time"] += 1
    else:
        seconds = abs((start - reference).total_seconds())
        audit[f"{field}_paired"] += 1
        if seconds == 0:
            audit[f"{field}_exact"] += 1
        if seconds <= BRIDGE_TOLERANCE_SECONDS:
            audit[f"{field}_within_5_minutes"] += 1


def _collect_transfers(path, index_subjects, admissions):
    event_types = Counter()
    audit = Counter()
    bridge = Counter()
    selected = defaultdict(list)
    linked_hadms = set()
    seen_ids = set()

    for row in _rows(path, ("subject_id", "hadm_id", "transfer_id", "eventtype", "intime", "outtime")):
        event_type = _text(row["eventtype"]).casefold() or "(missing)"
        event_types[event_type] += 1
        if event_type != "ed":
            continue

        audit["ed_rows_before_dedup"] += 1
        record_id = _text(row["transfer_id"])
        if not record_id:
            audit["missing_transfer_id_rows"] += 1
            continue
        if record_id in seen_ids:
            audit["duplicate_transfer_id_rows"] += 1
            continue
        seen_ids.add(record_id)
        audit["unique_ed_transfers"] += 1

        subject = _text(row["subject_id"])
        hadm = _text(row["hadm_id"])
        start, stop = _time(row["intime"]), _time(row["outtime"])
        if not hadm:
            audit["null_hadm_id_unique_ed_transfers"] += 1
        if not subject:
            audit["missing_subject_id_unique_ed_transfers"] += 1
        if start is None:
            audit["missing_or_invalid_start_unique_ed_transfers"] += 1
        if stop is None:
            audit["missing_or_invalid_stop_unique_ed_transfers"] += 1
        if start is not None and stop is not None and stop < start:
            audit["negative_duration_unique_ed_transfers"] += 1
        if start is not None and stop == start:
            audit["zero_duration_unique_ed_transfers"] += 1

        if hadm:
            bridge["ed_transfers_with_hadm_id"] += 1
            admission = admissions.get(hadm)
            if admission is None:
                bridge["hadm_id_not_in_loaded_admissions"] += 1
            elif _text(admission.subject_id) != subject:
                bridge["hadm_id_subject_mismatch"] += 1
            else:
                bridge["hadm_id_and_subject_match"] += 1
                linked_hadms.add(hadm)
                _difference(start, admission.edregtime, bridge, "edregtime")
                _difference(stop, admission.edouttime, bridge, "edouttime")

        if subject in index_subjects and start is not None:
            selected[subject].append(EDEvent(hadm, start, stop))
            audit["valid_start_ed_transfers_of_index_subjects"] += 1

    bridge["unique_hadm_id_and_subject_matched_admissions"] = len(linked_hadms)
    bridge["loaded_admissions_with_edregtime"] = sum(a.edregtime is not None for a in admissions.values())
    bridge["loaded_admissions_with_edregtime_but_no_matched_ed_transfer"] = sum(
        a.edregtime is not None and hadm not in linked_hadms for hadm, a in admissions.items()
    )
    return selected, {
        "status": "audited",
        "file": path.name,
        "all_rows": sum(event_types.values()),
        "all_eventtype_counts": dict(sorted(event_types.items())),
        "ed_quality": dict(audit),
        "ed_to_inpatient_admission_bridge": dict(bridge),
        "bridge_time_tolerance_minutes": BRIDGE_TOLERANCE_SECONDS // 60,
    }


def _collect_edstays(path, index_subjects, transfers):
    seen_ids = set()
    stats = Counter()
    selected = defaultdict(list)
    for row in _rows(path, ("subject_id", "hadm_id", "stay_id", "intime", "outtime")):
        stats["rows"] += 1
        stay_id = _text(row["stay_id"])
        if not stay_id:
            stats["missing_stay_id_rows"] += 1
            continue
        if stay_id in seen_ids:
            stats["duplicate_stay_id_rows"] += 1
            continue
        seen_ids.add(stay_id)
        stats["unique_stays"] += 1
        subject = _text(row["subject_id"])
        hadm = _text(row["hadm_id"])
        if not hadm:
            stats["null_hadm_id_unique_stays"] += 1
        if subject not in index_subjects:
            continue
        start, stop = _time(row["intime"]), _time(row["outtime"])
        if start is None:
            stats["missing_or_invalid_start_stays_of_index_subjects"] += 1
            continue
        selected[subject].append(EDEvent(hadm, start, stop))
        stats["valid_start_stays_of_index_subjects"] += 1
        if transfers is None:
            continue
        times = [abs((t.start - start).total_seconds()) for t in transfers.get(subject, ()) if t.hadm_id == hadm]
        if times and min(times) == 0:
            stats["index_subject_stays_matched_exactly_by_subject_hadm_and_start"] += 1
        if times and min(times) <= BRIDGE_TOLERANCE_SECONDS:
            stats["index_subject_stays_matched_within_5_minutes_by_subject_hadm_and_start"] += 1

    return selected, {
        "status": "audited", "file": path.name, "quality_and_transfer_comparison": dict(stats),
        "transfer_crosswalk_status": "audited_for_index_subjects" if transfers is not None else "transfers_unavailable",
    }


def _events_before_index(events, index, lower):
    hadm = _text(index.hadm_id)
    anchor = index.admittime
    strict = []
    pairs = Counter()
    for event in events:
        if not lower <= event.start < anchor:
            continue
        pairs["window_start_pairs"] += 1
        if event.hadm_id == hadm:
            pairs["excluded_index_hadm_pairs"] += 1
        elif event.stop is None:
            pairs["unknown_stop_pairs"] += 1
        elif event.stop < event.start:
            pairs["negative_duration_pairs"] += 1
        elif event.stop > anchor:
            pairs["overlaps_index_admission_pairs"] += 1
            if not event.hadm_id:
                pairs["unlinked_overlaps_index_admission_pairs"] += 1
        elif not event.hadm_id and event.stop == anchor:
            pairs["unlinked_ends_at_index_admission_ambiguous_pairs"] += 1
        else:
            strict.append(event)
            if not event.hadm_id:
                pairs["completed_without_hadm_pairs"] += 1
    return strict, pairs


def _merged_count(events):
    """Count positive-duration overlaps as one; touching intervals stay separate."""
    end = None
    groups = 0
    for event in sorted(events, key=lambda row: (row.start, row.stop)):
        if event.start == event.stop:
            groups += 1
        elif end is None or event.start >= end:
            groups += 1
            end = event.stop
        elif event.stop > end:
            end = event.stop
    return groups


def _history_bucket(patient, lower, upper):
    # Translate each shifted year to an approximate real-year bracket.
    # A further one-year margin allows the unknown day offset to cross year boundaries.
    if patient is None or patient.anchor_year is None or patient.anchor_year_group is None:
        return "unknown_anchor_metadata"
    first, last = patient.anchor_year_group
    earliest = first + (lower.year - patient.anchor_year) - 1
    latest = last + (upper.year - patient.anchor_year) + 1
    if earliest >= 2011 and latest <= 2019:
        return "approx_whole_window_inside_2011_2019"
    if latest < 2011 or earliest > 2019:
        return "approx_whole_window_outside_2011_2019"
    return "uncertain_or_crosses_release_edge"


def _prior_ed_proxy(admissions, index, lower):
    return sum(
        _text(a.hadm_id) != _text(index.hadm_id)
        and a.edregtime is not None
        and a.admittime is not None
        and lower <= a.edregtime < index.admittime
        and a.admittime < index.admittime
        and (a.edouttime is None or a.edregtime <= a.edouttime <= index.admittime)
        for a in admissions
    )


def _add_history(summary, strict, pairs):
    summary.update(pairs)
    summary["index_with_at_least_one_completed_visit"] += bool(strict)
    summary["index_with_zero_observed_completed_visits"] += not strict
    summary["index_with_completed_visit_without_hadm_id"] += any(not row.hadm_id for row in strict)
    summary["index_with_unknown_or_unreconciled_window_events"] += any(
        pairs[key] for key in (
            "unknown_stop_pairs", "negative_duration_pairs", "overlaps_index_admission_pairs",
            "unlinked_ends_at_index_admission_ambiguous_pairs",
        )
    )
    summary["completed_visit_pairs"] += len(strict)
    groups = _merged_count(strict)
    summary["overlap_merged_completed_visit_pairs"] += groups
    summary["index_where_overlap_merge_reduces_count"] += groups < len(strict)


def audit_ed(root, by_subject, patients, indexes, edstays_path=None):
    """Return only aggregate results, with admissions treated as an ED history proxy."""
    indexes = list(indexes)
    index_subjects = {_text(index.subject_id) for index in indexes}
    transfer_path = _table(root, "hosp", "transfers")
    transfer_events = None
    transfer_report = {"status": "not_found_in_mimic_core_path"}
    if transfer_path is not None:
        admissions = {_text(a.hadm_id): a for records in by_subject.values() for a in records if _text(a.hadm_id)}
        transfer_events, transfer_report = _collect_transfers(transfer_path, index_subjects, admissions)

    standalone_path = Path(edstays_path) if edstays_path else _table(root, "ed", "edstays")
    standalone_events = None
    standalone_report = {"status": "not_audited_local_edstays_unavailable"}
    if standalone_path is not None:
        standalone_events, standalone_report = _collect_edstays(standalone_path, index_subjects, transfer_events)

    trans_history = Counter()
    stand_history = Counter()
    trans_minus_proxy = Counter()
    stand_minus_trans = Counter()
    proxy_history = Counter()
    era_buckets = Counter()
    prior_record_evidence = 0
    for index in indexes:
        subject = _text(index.subject_id)
        lower = _minus_six_months(index.admittime)
        admissions = by_subject.get(subject, ())
        proxy = _prior_ed_proxy(admissions, index, lower)
        proxy_history["index_with_at_least_one_prior_inpatient_edregtime"] += bool(proxy)
        proxy_history["index_with_zero_observed_prior_inpatient_edregtime"] += not proxy
        proxy_history["prior_inpatient_edregtime_pairs"] += proxy
        era_buckets[_history_bucket(patients.get(subject), lower, index.admittime)] += 1
        observed_by_lower = any(a.admittime is not None and a.admittime <= lower for a in admissions)

        trans_count = None
        if transfer_events is not None:
            events = transfer_events.get(subject, ())
            strict, pairs = _events_before_index(events, index, lower)
            _add_history(trans_history, strict, pairs)
            trans_count = len(strict)
            trans_minus_proxy["index_transfer_count_exceeds_inpatient_proxy"] += trans_count > proxy
            trans_minus_proxy["index_transfer_count_equals_inpatient_proxy"] += trans_count == proxy
            trans_minus_proxy["index_transfer_count_below_inpatient_proxy"] += trans_count < proxy
            trans_minus_proxy["index_inpatient_proxy_zero_but_transfer_positive"] += proxy == 0 and trans_count > 0
            observed_by_lower = observed_by_lower or any(row.start <= lower for row in events)

        if standalone_events is not None:
            strict, pairs = _events_before_index(standalone_events.get(subject, ()), index, lower)
            _add_history(stand_history, strict, pairs)
            if trans_count is not None:
                stand_minus_trans["index_standalone_count_exceeds_transfer_count"] += len(strict) > trans_count
                stand_minus_trans["index_standalone_count_equals_transfer_count"] += len(strict) == trans_count
                stand_minus_trans["index_standalone_count_below_transfer_count"] += len(strict) < trans_count
        prior_record_evidence += observed_by_lower

    return {
        "sources": {"hosp_transfers": transfer_report, "standalone_edstays": standalone_report},
        "index_history": {
            "index_episodes": len(indexes),
            "window": "Six calendar months before index admission, left-inclusive and right-exclusive.",
            "completed_visit_rule": (
                "Start within window, valid stop by admission, and distinct from index hadm_id. "
                "Unlinked visits ending exactly at index admission are unresolved."
            ),
            "pair_counts": "One ED visit may contribute to multiple index windows.",
            "hospital_transfers_completed_history": dict(trans_history) if transfer_events is not None else None,
            "standalone_edstays_completed_history": dict(stand_history) if standalone_events is not None else None,
            "admissions_edregtime_inpatient_proxy": dict(proxy_history),
            "transfers_vs_admissions_proxy": dict(trans_minus_proxy) if transfer_events is not None else None,
            "standalone_vs_transfers": dict(stand_minus_trans) if standalone_events is not None and transfer_events is not None else None,
            "index_with_institutional_record_at_or_before_window_start": prior_record_evidence,
            "standalone_release_approx_window_buckets": dict(era_buckets),
            "standalone_release_window_note": (
                "Approximate year bracket from anchor_year_group and shifted year, expanded by one year for "
                "unknown calendar offset. Descriptive only; no exact coverage claim."
            ),
        },
        "interpretation": (
            "Counts measure ED events visible in these institutional files. "
            "Zero observed visits or earlier institutional contact cannot establish continuous or external coverage."
        ),
    }
