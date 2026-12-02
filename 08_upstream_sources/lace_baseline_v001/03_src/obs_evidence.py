"""Audit observation-admission proxies without exporting encounter-level data."""

import csv
import gzip
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Iterable, Mapping

from coverage_core import Admission, csv_source


_TARGET = "OBSERVATION ADMIT"
_OBSERVATION_HCPCS = {"G0378", "G0379"}
_DRG_TYPES = {"HCFA", "APR"}
_ADJUDICATION_STATUSES = {
    "inpatient_order_supported",
    "confirmed_observation_only",
    "unknown",
}
_DIRECT_STATUSES = _ADJUDICATION_STATUSES | {"conflict"}
_TRANSFER_COLUMNS = ("subject_id", "hadm_id", "eventtype", "careunit", "intime", "outtime")
_DRG_COLUMNS = ("subject_id", "hadm_id", "drg_type", "drg_code")
_HCPCS_COLUMNS = ("subject_id", "hadm_id", "hcpcs_cd")


def _normalize(value):
    return (value or "").strip().upper()


def _timestamp(value):
    try:
        parsed = datetime.fromisoformat(value)
        return parsed if parsed.tzinfo is None else None
    except (ValueError, TypeError):
        return None


def _careunit_marker(value):
    unit = _normalize(value)
    if not unit:
        return "missing_careunit"
    if "OBSERVATION" in unit:
        return "observation_named_careunit"
    if "EMERGENCY" in unit or unit == "ED":
        return "emergency_named_careunit"
    if "INTENSIVE CARE" in unit or "ICU" in unit:
        return "intensive_care_named_careunit"
    if "WARD" in unit or "FLOOR" in unit:
        return "ward_named_careunit"
    return "other_named_careunit"


def _scan(root, table, columns, target, on_row):
    """Use both admission and patient keys, and emit counts rather than source rows."""
    summary = {"available": False, "rows_matched": 0, "episodes_matched": 0,
               "subject_mismatch": 0}
    try:
        path = csv_source(root, table)
    except FileNotFoundError:
        return summary

    summary["available"] = True
    summary["source_bytes"] = path.stat().st_size
    opener = gzip.open if path.suffix == ".gz" else open
    matched = set()
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        missing = [column for column in columns if column not in header]
        if missing:
            summary["schema_missing_columns"] = missing
            return summary
        positions = {column: header.index(column) for column in columns}
        hid_index, sid_index = positions["hadm_id"], positions["subject_id"]
        max_position = max(positions.values())
        malformed = 0
        for row in reader:
            if len(row) <= max_position:
                malformed += 1
                continue
            hid = row[hid_index]
            candidate = target.get(hid)
            if candidate is None:
                continue
            if row[sid_index] != candidate.subject_id:
                summary["subject_mismatch"] += 1
                continue
            matched.add(hid)
            summary["rows_matched"] += 1
            on_row(candidate, {key: row[pos] for key, pos in positions.items()})
        summary["malformed_rows"] = malformed

    summary["episodes_matched"] = len(matched)
    return summary


def audit_evidence(root: Path, indexes: Iterable[Admission], *,
                   direct_status: Mapping[str, str] | None = None):
    """Count supportive administrative signals and only apply verified direct status.

    Any optional direct_status map must come from a separate, validated adjudicator.
    Inputs and intermediate keys remain on the local host.
    """
    target = {}
    for admission in indexes:
        if admission.admission_type != _TARGET:
            continue
        if admission.hadm_id in target:
            raise ValueError("Duplicate candidate admission keys")
        target[admission.hadm_id] = admission
    if direct_status and (set(direct_status) - target.keys()
                          or set(direct_status.values()) - _DIRECT_STATUSES):
        raise ValueError("Direct status contains a noncandidate key or unsupported status")
    markers = defaultdict(set)

    def transfer(candidate, row):
        flags = markers[candidate.hadm_id]
        event = _normalize(row["eventtype"])
        if event in {"ED", "ADMIT", "TRANSFER", "DISCHARGE"}:
            flags.add("transfer_event_" + event.lower())
        else:
            flags.add("transfer_event_other_or_missing")
        start, end = _timestamp(row["intime"]), _timestamp(row["outtime"])
        if start is None or end is None:
            flags.add("transfer_time_missing_or_invalid")
            return
        if end < start:
            flags.add("transfer_time_inverted")
            return
        if end == start:
            flags.add("transfer_zero_duration")
            return
        if candidate.admittime is None or candidate.dischtime is None:
            flags.add("index_time_missing")
            return
        if max(start, candidate.admittime) < min(end, candidate.dischtime):
            flags.add("overlapping_" + _careunit_marker(row["careunit"]))
        else:
            flags.add("transfer_no_positive_index_overlap")

    def drg(candidate, row):
        if not row["drg_code"].strip():
            markers[candidate.hadm_id].add("drg_code_empty")
            return
        group = _normalize(row["drg_type"])
        markers[candidate.hadm_id].add("drg_grouping_present")
        markers[candidate.hadm_id].add("drg_type_" + (
            group.lower() if group in _DRG_TYPES else "other_or_missing"))

    def hcpcs(candidate, row):
        code = _normalize(row["hcpcs_cd"])
        if code:
            markers[candidate.hadm_id].add("hcpcs_nonempty")
        if code in _OBSERVATION_HCPCS:
            markers[candidate.hadm_id].add("hcpcs_observation_service")
            markers[candidate.hadm_id].add("hcpcs_" + code.lower())

    sources = {
        "transfers": _scan(root, "transfers", _TRANSFER_COLUMNS, target, transfer),
        "drgcodes": _scan(root, "drgcodes", _DRG_COLUMNS, target, drg),
        "hcpcsevents": _scan(root, "hcpcsevents", _HCPCS_COLUMNS, target, hcpcs),
    }
    flags = Counter()
    overlap = Counter()
    adjudication = Counter(dict.fromkeys(sorted(_ADJUDICATION_STATUSES), 0))
    direct_conflicts = 0
    for hid in target:
        current = markers.get(hid, ())
        flags.update(current)
        drg_seen = "drg_grouping_present" in current
        obs_seen = "hcpcs_observation_service" in current
        overlap[f"drg_{int(drg_seen)}__hcpcs_observation_{int(obs_seen)}"] += 1
        status = direct_status.get(hid, "unknown") if direct_status else "unknown"
        direct_conflicts += status == "conflict"
        adjudication["unknown" if status == "conflict" else status] += 1

    return {
        "index_admission_type": _TARGET,
        "candidate_episodes": len(target),
        "sources": sources,
        "proxy_marker_counts_nonexclusive": dict(sorted(flags.items())),
        "drg_and_observation_service_marker_overlap": dict(sorted(overlap.items())),
        "adjudication_counts": dict(adjudication),
        "direct_evidence_conflicts_subset_of_unknown": direct_conflicts,
        "adjudication_note": (
            "Transfers, careunit names, DRG grouping and HCPCS observation service markers "
            "are supportive. None establishes final inpatient or observation-only status. "
            "Without a validated direct status, the episode is unknown."
        ),
    }
