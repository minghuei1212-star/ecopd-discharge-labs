"""Audit linked admission-category POE orders without exporting source rows."""

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
import gzip
from pathlib import Path

from coverage_core import csv_source


_TARGET = "OBSERVATION ADMIT"
_DETAIL = ("poe_id", "poe_seq", "subject_id", "field_name", "field_value")
_ORDER = (
    "poe_id", "poe_seq", "subject_id", "hadm_id", "ordertime", "order_type", "order_subtype",
    "transaction_type", "discontinue_of_poe_id", "discontinued_by_poe_id", "order_status",
)
_ADMIT_CATEGORIES = {"admit to inpatient": "inpatient", "place in observation": "observation"}


def _label(value):
    return " ".join((value or "").casefold().split())


def _time(value):
    try:
        stamp = datetime.fromisoformat(value)
        return stamp if stamp.tzinfo is None else None
    except (ValueError, TypeError):
        return None


def _rows(path, columns):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
        missing = [column for column in columns if column not in header]
        if missing:
            raise ValueError("Missing required POE columns: " + ", ".join(missing))
        positions = tuple(header.index(column) for column in columns)
        last = max(positions)
        for row in reader:
            if len(row) > last:
                yield row, positions


def _category_details(path, subjects):
    detail = defaultdict(set)
    stats = Counter()
    for row, (oid, seq, sid, name, value) in _rows(path, _DETAIL):
        subject = row[sid]
        if subject not in subjects or _label(row[name]) != "admit category":
            continue
        stats["admit_category_rows_for_target_subjects"] += 1
        if not row[oid] or not row[seq]:
            stats["detail_key_missing"] += 1
            continue
        category = _ADMIT_CATEGORIES.get(_label(row[value]), "other_or_blank")
        detail[(row[oid], row[seq], subject)].add(category)
        stats["admit_category_detail_rows_" + category] += 1
    return detail, stats


@dataclass(frozen=True, slots=True)
class Order:
    oid: str
    subject: str
    hadm: str
    when: datetime | None
    adt: bool
    subtype: str
    transaction: str
    prior: str
    next: str
    status: str
    categories: frozenset

    @property
    def admit(self):
        return self.adt and self.subtype == "admit"

    @property
    def activation(self):
        return self.transaction in {"new", "change"} and self.status in {"active", "inactive"}


def _collect_orders(path, target, subjects, detail):
    categories_by_admission = defaultdict(list)
    lifecycle = defaultdict(set)
    stats = Counter()
    detail_ids = {(subject, order) for order, _, subject in detail}
    linked_keys = set()
    admission_keys_with_poe = set()
    for row, pos in _rows(path, _ORDER):
        oid, seq, sid, hid, when, typ, subtype, transaction, prior, next_id, status = pos
        subject = row[sid]
        if subject not in subjects:
            continue
        hadm = row[hid]
        index = target.get(hadm)
        on_target = index is not None and index.subject_id == subject
        if index is not None and not on_target:
            stats["poe_target_hadm_subject_mismatch_rows"] += 1
        if on_target:
            admission_keys_with_poe.add(hadm)
        order_id, previous = row[oid], row[prior]
        adt = _label(row[typ]) == "adt orders"
        category_key = (order_id, row[seq], subject)
        raw_categories = detail.get(category_key)
        if raw_categories is not None:
            linked_keys.add(category_key)
        linked_lifecycle = bool(previous or row[next_id])
        if not (adt or (subject, order_id) in detail_ids
                or (subject, previous) in detail_ids or linked_lifecycle):
            continue
        if not order_id:
            stats["poe_lifecycle_key_missing_rows"] += 1
            continue
        record = Order(
            order_id, subject, hadm, _time(row[when]), adt, _label(row[subtype]), _label(row[transaction]),
            previous, row[next_id], _label(row[status]), frozenset(raw_categories or ()),
        )
        lifecycle[(subject, order_id)].add(record)
        stats["retained_lifecycle_rows"] += 1
        if not adt and linked_lifecycle:
            stats["retained_non_adt_linked_lifecycle_rows"] += 1
        if record.admit and on_target:
            categories_by_admission[hadm].append(record)

    stats["target_episodes_with_any_matched_poe"] = len(admission_keys_with_poe)
    stats["target_episodes_with_adt_admit_poe"] = len(categories_by_admission)
    stats["detail_keys_without_matching_poe_key_in_target_subjects"] = len(detail.keys() - linked_keys)
    reverse = defaultdict(set)
    for entries in lifecycle.values():
        for order in entries:
            if order.prior:
                reverse[(order.subject, order.prior)].add(order)
    return categories_by_admission, lifecycle, reverse, stats


def _usable_time(order, index):
    if index.admittime is None or index.dischtime is None or order.when is None:
        return False
    start = index.admittime
    if index.edregtime is not None and index.edregtime <= start:
        start = index.edregtime
    return start <= order.when <= index.dischtime


def _admit_lineage(order, index, by_id):
    """Validate a Change back to a unique, activated New in this encounter.

    Transactions whose semantics are not established are never inferred to be
    admission activation. Repeated keys, cycles and time inversions stay unknown.
    """
    lineage, seen = [], set()
    current = order
    while True:
        key = (current.subject, current.oid)
        if (key in seen or len(by_id.get(key, ())) != 1
                or current.subject != order.subject or current.hadm != order.hadm
                or not current.admit or not current.activation
                or not _usable_time(current, index)):
            return None
        seen.add(key)
        lineage.append(current)
        if current.transaction == "new":
            return tuple(lineage)
        if current.transaction != "change" or not current.prior:
            return None
        prior = by_id.get((current.subject, current.prior), ())
        if len(prior) != 1:
            return None
        previous = next(iter(prior))
        if previous.when is None or previous.when > current.when:
            return None
        current = previous


def _lifecycle_is_supported(order, index, by_id, reverse):
    lineage = _admit_lineage(order, index, by_id)
    if lineage is None:
        return False
    lineage_keys = {(entry.subject, entry.oid) for entry in lineage}
    for member in lineage:
        changes = set(reverse.get((member.subject, member.oid), ()))
        if member.next:
            following = by_id.get((member.subject, member.next), ())
            if len(following) != 1:
                return False
            changes.update(following)
        for action in changes:
            if (action.oid == member.oid or action.subject != member.subject
                    or action.hadm != member.hadm or action.when is None
                    or action.when < member.when):
                return False
            if action.adt and action.subtype == "discharge" and action.activation and action.when > member.when:
                continue
            if (action.transaction in {"d/c", "discontinue"} and action.when >= index.dischtime
                    and action.when > member.when and not action.categories):
                continue
            if (action.admit and action.activation and action.transaction == "change"
                    and _admit_lineage(action, index, by_id) is not None):
                if (action.subject, action.oid) in lineage_keys:
                    if action.prior == member.oid:
                        continue
                    return False
                if len(action.categories) == 1 and action.categories <= {"inpatient", "observation"}:
                    continue
            return False
    return True


def _classify(index, records, by_id, reverse):
    pattern = set()
    supported = defaultdict(list)
    unresolved = set()
    category_records = [order for order in set(records) if order.categories]
    if category_records:
        pattern.add("linked_admit_category")
    for order in category_records:
        pattern.update(order.categories)
        if len(order.categories) > 1:
            unresolved.add("same_order_multiple_category_values")
            continue
        category = next(iter(order.categories))
        if not order.activation:
            if order.transaction in {"d/c", "discontinue"}:
                pattern.add("discontinue_transaction_has_category")
            else:
                pattern.add("category_on_transaction_or_status_not_used")
            unresolved.add("admit_transaction_or_status_unsupported")
            continue
        if not _usable_time(order, index):
            unresolved.add("admit_order_time_missing_or_outside_encounter")
            continue
        if not _lifecycle_is_supported(order, index, by_id, reverse):
            unresolved.add("admit_order_reversal_or_lifecycle_unresolved")
            continue
        supported[category].append(order.when)

    inpatient = supported["inpatient"]
    observation = supported["observation"]
    other = supported["other_or_blank"]
    if inpatient:
        pattern.add("supported_inpatient_order")
    if observation:
        pattern.add("supported_observation_order")
    if unresolved:
        return "unknown", "order_quality_or_lifecycle_unresolved", pattern, unresolved
    if inpatient:
        first_ip = min(inpatient)
        if any(when >= first_ip for when in observation):
            return "conflict", "observation_at_or_after_first_inpatient_order", pattern, unresolved
        if any(when >= first_ip for when in other):
            return "unknown", "other_admit_category_at_or_after_first_inpatient_order", pattern, unresolved
        reason = (
            "observation_then_inpatient_orders" if observation
            else "inpatient_order_without_linked_observation_order"
        )
        return "inpatient_order_supported", reason, pattern, unresolved
    if observation:
        return "unknown", "observation_order_without_final_status_confirmation", pattern, unresolved
    reason = "no_supported_explicit_status_order" if category_records else "no_linked_admit_category"
    return "unknown", reason, pattern, unresolved


def audit_poe(root, indexes):
    """Return a local status map and aggregate report for exact OBSERVATION ADMIT.

    Only report the aggregate. Values and encounter keys are retained in memory.
    """
    target = {}
    for index in indexes:
        if index.admission_type != _TARGET:
            continue
        if index.hadm_id in target:
            raise ValueError("Duplicate POE target admission keys")
        target[index.hadm_id] = index
    subjects = {index.subject_id for index in target.values()}
    statuses = dict.fromkeys(target, "unknown")
    report = {
        "target_episodes": len(target),
        "sources": {},
        "status_counts": {"inpatient_order_supported": 0, "confirmed_observation_only": 0,
                          "unknown": len(target), "conflict": 0},
        "scope": "Recorded order evidence. No final encounter class or claims adjudication established.",
        "admission_category_field": "Admit category",
        "accepted_category_values": ["Admit to inpatient", "Place in observation"],
        "inactive_policy": "Inactive historical New or validated Change can document an order. Linked reversals are checked.",
        "observation_only_policy": "An observation order alone leaves final observation-only status unknown.",
        "unsupported_transaction_policy": "Any linked category on unsupported transaction/status is unresolved.",
        "change_lineage_policy": "Validate complete New/Change ancestry and linked reversals, including ancestors without category.",
    }
    paths = {}
    for name in ("poe_detail", "poe"):
        try:
            path = csv_source(Path(root), name)
        except FileNotFoundError:
            report["sources"][name] = {"available": False}
        else:
            paths[name] = path
            report["sources"][name] = {"available": True, "bytes": path.stat().st_size}
    if len(paths) != 2:
        report["reason_counts"] = {"required_poe_source_missing": len(target)}
        return statuses, report
    detail, detail_stats = _category_details(paths["poe_detail"], subjects)
    records, by_id, reverse, order_stats = _collect_orders(paths["poe"], target, subjects, detail)
    counts = Counter()
    reasons = Counter()
    patterns = Counter()
    quality = Counter()
    for hadm, index in target.items():
        result, reason, evidence_pattern, issues = _classify(index, records.get(hadm, ()), by_id, reverse)
        statuses[hadm] = result
        counts[result] += 1
        reasons[reason] += 1
        patterns.update(evidence_pattern)
        quality.update(issues)
    assert sum(counts.values()) == sum(reasons.values()) == len(target)
    report["status_counts"].update(counts)
    report["reason_counts"] = dict(reasons)
    report["target_episode_evidence_patterns"] = dict(patterns)
    report["target_episode_quality_flags"] = dict(quality)
    report["detail_linkage_audit"] = dict(detail_stats)
    report["poe_linkage_audit"] = dict(order_stats)
    return statuses, report
