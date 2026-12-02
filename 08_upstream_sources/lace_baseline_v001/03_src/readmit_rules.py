"""Aggregate sensitivity audit for 30-day BIDMC-recorded returns after an S1 index."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import datetime, time, timedelta

from coverage_core import _ACUTE_TRANSFER, _approximate_release_edge
from death_rules import death_evidence


_WINDOW = timedelta(days=30)
_TRANSITION_REVIEW = timedelta(hours=24)
_INTERIOR = "latest_possible_horizon_year_at_most_2021"
_STATUSES = ("positive", "no_observed_return", "competing_death", "unresolved")
_SCENARIOS = (
    ("all_return_types_release_assumed", True, False, True),
    ("all_return_types_edge_unknown", True, True, True),
    ("non_observation_returns_release_assumed", False, False, True),
    ("non_observation_returns_edge_unknown", False, True, True),
    ("non_observation_returns_edge_unknown_exclude_same_day", False, True, False),
)


def _observation(admission):
    return "OBSERVATION" in admission.admission_type


def _possible_death_before_start(start, exact, dod):
    if exact is not None:
        if exact < start:
            return "death_before_return"
        if exact == start:
            return "death_return_order_unknown"
    elif dod is not None:
        if dod < start.date():
            return "death_before_return"
        if dod == start.date():
            return "death_return_order_unknown"
    return None


def _decision(index, events, death, edge, death_edge, *, keep_observation, edge_unknown, keep_same_day):
    origin = index.dischtime
    horizon = origin + _WINDOW
    exact, dod = death.exact, death.dod
    if death.conflict:
        return "unresolved", "death_source_conflict", None, {}
    if death.expire_without_death_time:
        return "unresolved", "expire_signal_without_death_time", None, {}
    if (exact is not None and exact <= origin) or (
        exact is None and dod is not None and dod < origin.date()
    ):
        return "unresolved", "death_at_or_before_index_discharge", None, {}
    if exact is None and dod == origin.date():
        return "unresolved", "index_day_death_time_unknown", None, {}

    flags = Counter()
    uncertainty = None
    ambiguous_end = None
    ambiguous_end_missing = False
    transferred_out = index.discharge_location in _ACUTE_TRANSFER

    for rank, event in enumerate(events):
        start = event.admittime
        interval = start - origin
        near_transfer = interval <= _TRANSITION_REVIEW and (
            event.admission_location in _ACUTE_TRANSFER or (rank == 0 and transferred_out)
        )
        if start == origin or near_transfer:
            reason = "return_start_equals_discharge" if start == origin else "acute_transfer_signal_within_24h"
            flags[reason] += 1
            uncertainty = uncertainty or reason
            if event.dischtime is None or event.dischtime < start:
                ambiguous_end_missing = True
            elif ambiguous_end is None or event.dischtime > ambiguous_end:
                ambiguous_end = event.dischtime
            continue
        if event.admission_location in _ACUTE_TRANSFER or (rank == 0 and transferred_out):
            flags["acute_transfer_signal_after_24h"] += 1
        if not keep_same_day and start.date() == origin.date():
            flags["same_calendar_day_return_excluded"] += 1
            continue
        if not keep_observation:
            if _observation(event):
                flags["observation_return_excluded"] += 1
                continue
            if not event.admission_type:
                uncertainty = uncertainty or "return_admission_type_missing"
                flags["return_admission_type_missing"] += 1
                continue
        if event.dischtime is None or event.dischtime < start:
            uncertainty = uncertainty or "return_discharge_time_missing_or_invalid"
            flags["return_discharge_time_missing_or_invalid"] += 1
            continue
        if ambiguous_end_missing or (ambiguous_end is not None and start <= ambiguous_end):
            flags["possible_overlap_with_ambiguous_account"] += 1
            continue
        death_order = _possible_death_before_start(start, exact, dod)
        if death_order is not None:
            uncertainty = uncertainty or death_order
            flags[death_order] += 1
            continue
        reason = "later_independent_return" if uncertainty else "eligible_return"
        return "positive", reason, event, flags

    if uncertainty is None and transferred_out and (
        not events or events[0].admittime - origin > _TRANSITION_REVIEW
    ):
        uncertainty = "acute_transfer_out_without_observed_successor"
    if uncertainty is not None:
        return "unresolved", uncertainty, None, flags
    if (exact is not None and exact <= horizon) or (
        exact is None and dod is not None and dod < horizon.date()
    ):
        if edge_unknown and death_edge != _INTERIOR:
            flags["known_competing_death_possible_release_edge"] += 1
            return "unresolved", "possible_nominal_release_right_edge_before_death", None, flags
        return "competing_death", "death_within_720h_before_eligible_return", None, flags
    if exact is None and dod == horizon.date():
        return "unresolved", "death_on_horizon_calendar_day_time_unknown", None, flags
    if edge_unknown and edge != _INTERIOR:
        return "unresolved", "possible_nominal_release_right_edge", None, flags
    return "no_observed_return", "no_eligible_BIDMC_return_observed", None, flags


def audit_readmission(by_subject, patients, indexes):
    """Return scenario and flow counts without returning identifiers or row-level labels."""
    by_index_subject = defaultdict(list)
    for index in indexes:
        by_index_subject[index.subject_id].append(index)
    scenarios = {name: defaultdict(Counter) for name, *_ in _SCENARIOS}
    first_observed_types = Counter()
    all_observed_types = Counter()
    index_types = Counter()
    candidate_flow = Counter()
    primary = "non_observation_returns_edge_unknown"
    for subject, group in by_index_subject.items():
        history = by_subject.get(subject, ())
        patient = patients.get(subject)
        death = death_evidence(history, patient)
        death_end = death.exact or (
            datetime.combine(death.dod, time.max) if death.dod is not None else None
        )
        death_edge = _approximate_release_edge(patient, death_end) if death_end is not None else None
        timestamped = sorted(
            (item for item in history if item.admittime is not None),
            key=lambda item: (item.admittime, item.hadm_id),
        )
        starts = [item.admittime for item in timestamped]
        for index in group:
            origin = index.dischtime
            horizon = origin + _WINDOW
            edge = _approximate_release_edge(patient, horizon)
            from_origin = bisect_left(starts, origin)
            to_horizon = bisect_right(starts, horizon)
            events = [
                item for item in timestamped[from_origin:to_horizon]
                if item.hadm_id != index.hadm_id
            ]
            strict = [item for item in events if item.admittime > origin]
            if strict:
                first_observed_types[strict[0].admission_type or "(missing)"] += 1
                all_observed_types.update(item.admission_type or "(missing)" for item in strict)
            candidate_flow["index_with_any_start_after_discharge_within_720h"] += bool(strict)
            candidate_flow["index_with_known_non_observation_start_after_discharge_within_720h"] += any(
                item.admission_type and not _observation(item) for item in strict
            )
            candidate_flow["index_with_same_calendar_day_strict_start"] += any(
                item.admittime.date() == origin.date() for item in strict
            )
            candidate_flow["index_with_exact_discharge_time_start"] += any(
                item.admittime == origin for item in events
            )
            candidate_flow["index_with_possible_return_missing_or_invalid_discharge"] += any(
                item.dischtime is None or item.dischtime < item.admittime for item in strict
            )
            candidate_flow["index_with_acute_transfer_out_location"] += index.discharge_location in _ACUTE_TRANSFER
            candidate_flow["index_with_acute_transfer_in_location_within_24h"] += any(
                item.admittime <= origin + _TRANSITION_REVIEW and item.admission_location in _ACUTE_TRANSFER
                for item in events
            )
            index_type = index.admission_type or "(missing)"
            index_types[index_type] += 1
            stratum = (
                "observation_index" if _observation(index) else
                "non_observation_index" if index.admission_type else "unknown_type_index"
            )
            decisions = {}
            for name, keep_observation, edge_unknown, keep_same_day in _SCENARIOS:
                result, reason, chosen, flags = _decision(
                    index, events, death, edge, death_edge, keep_observation=keep_observation,
                    edge_unknown=edge_unknown, keep_same_day=keep_same_day,
                )
                out = scenarios[name]
                decisions[name] = result
                out["label_counts"][result] += 1
                out["decision_reasons"][reason] += 1
                out[stratum][result] += 1
                out["candidate_record_flags"] += flags
                if chosen is not None:
                    out["selected_return_types"][chosen.admission_type or "(missing)"] += 1
                    if strict and chosen.hadm_id != strict[0].hadm_id:
                        out["positive_event_position"]["later_than_first_strict_start"] += 1
                    else:
                        out["positive_event_position"]["first_strict_start"] += 1
            for name, result in decisions.items():
                if name != primary:
                    scenarios[name]["paired_changes_vs_recommended"][f"{decisions[primary]}_to_{result}"] += 1

    for out in scenarios.values():
        for key in ("label_counts", "observation_index", "non_observation_index", "unknown_type_index"):
            for status in _STATUSES:
                out[key].setdefault(status, 0)
        if sum(out["label_counts"].values()) != len(indexes):
            raise AssertionError("Scenario label counts did not reconcile to the index count.")

    return {
        "n_candidate_indexes": len(indexes),
        "n_candidate_people": len(by_index_subject),
        "recommended_scenario_for_protocol_review": primary,
        "index_admission_types": dict(index_types),
        "eligibility_flow": dict(candidate_flow),
        "first_observed_return_types_before_qualification": dict(first_observed_types),
        "all_observed_return_record_types_before_qualification": dict(all_observed_types),
        "scenarios": scenarios,
        "rules": {
            "index": "All S1-compatible live discharge candidates, with index observation strata.",
            "event": "Different admission ID for the same person, strictly after index discharge and no later than 720 hours. Missing or malformed return discharge time is held for review.",
            "transfer": "An exact discharge-time start or an acute location signal at a transition within 24 hours is unresolved. This is a review threshold, without time-only merging. The index transfer-out signal applies to the first observed successor. A later qualifying record resolves positivity only after the ambiguous accounts have a known end strictly before it.",
            "same_day": "Same calendar day with a strictly later timestamp is eligible absent transition ambiguity. One sensitivity removes these otherwise eligible events.",
            "death": "Exact dated death preceding all eligible returns within 720 hours is competing. Date-only ties and day 30 times are unresolved when they determine order or window status. Death without a date is not assumed.",
            "release_edge": "The edge-unknown scenarios mark otherwise event-free windows unresolved if the approximate nominal right-edge screen is uncertain. A known competing death remains unresolved if hospital-return coverage up to death is itself near the possible release edge. Observed positives are retained. Later contacts are never used as an eligibility or negative-label condition.",
            "interpretation": "No observed return is confined to this source. Observation and elective type are administrative, without CMS planned or cross-hospital ascertainment.",
        },
    }
