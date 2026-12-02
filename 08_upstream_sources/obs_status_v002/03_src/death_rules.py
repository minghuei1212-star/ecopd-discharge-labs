"""Provisional 30-day MIMIC-linked mortality rules and aggregate sensitivities."""

from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from coverage_core import _death_class, _death_evidence, _valid_stay


@dataclass(frozen=True, slots=True)
class DeathEvidence:
    exact: datetime | None
    dod: date | None
    conflict: bool
    expire_without_death_time: bool
    latest_valid_discharge: datetime | None
    patient_record_present: bool


@dataclass(frozen=True, slots=True)
class DeathClassification:
    status: str
    reason: str


def death_evidence(history, patient):
    exact, dod, conflict, _ = _death_evidence(history, patient)
    expire_signal = any(
        stay.hospital_expire_flag == 1 or stay.discharge_location in {"DIED", "DEAD", "EXPIRED"}
        for stay in history
    )
    untimed_expire = exact is None and dod is None and expire_signal
    undated_invalid_timestamp = (
        exact is None and dod is None and any(stay.deathtime is not None for stay in history)
    )
    return DeathEvidence(
        exact=exact,
        dod=dod,
        conflict=conflict or undated_invalid_timestamp,
        expire_without_death_time=untimed_expire,
        latest_valid_discharge=max(
            (stay.dischtime for stay in history if _valid_stay(stay)), default=None,
        ),
        patient_record_present=patient is not None,
    )


def classify_death(index, evidence, *, null_is_no_linked_death=True, day30_date_is_unknown=False):
    """Classify one index in memory. No identifiers or dates are returned in the label."""
    if not _valid_stay(index):
        return DeathClassification("unresolved", "invalid_index_admission_or_discharge")
    if index.hospital_expire_flag != 0 or index.discharge_location in {"DIED", "DEAD", "EXPIRED"}:
        return DeathClassification("unresolved", "index_discharge_alive_not_supported")
    patient_record = True if evidence.patient_record_present else None
    reason, value = _death_class(
        index, evidence.exact, evidence.dod, evidence.conflict, patient_record,
        evidence.expire_without_death_time, False,
    )
    if reason == "death_on_30th_calendar_day_date_only" and day30_date_is_unknown:
        return DeathClassification("unresolved", "day30_date_only_time_not_observed")
    if value == 1:
        return DeathClassification("positive", reason)
    if value == 0:
        return DeathClassification("no_linked_death", reason)
    if reason != "no_dod_no_direct_death_date":
        return DeathClassification("unresolved", reason)

    # A complete 30-day window after an eligible index is inside the nominal
    # one-year envelope when a valid latest discharge includes that index.
    last = evidence.latest_valid_discharge
    if last is None or last < index.dischtime:
        return DeathClassification("unresolved", "nominal_last_discharge_envelope_not_supported")
    if null_is_no_linked_death:
        return DeathClassification(
            "no_linked_death", "no_linked_death_date_within_nominal_release_envelope",
        )
    return DeathClassification("unresolved", "no_dod_no_direct_death_date")


def audit_death(by_subject, patients, indexes):
    """Return status, reason and paired scenario counts without patient-level output."""
    scenarios = {
        "linked_death_main": {},
        "direct_date_only_null_unresolved": {"null_is_no_linked_death": False},
        "date_only_day30_unresolved": {"day30_date_is_unknown": True},
        "both_stricter_rules": {"null_is_no_linked_death": False, "day30_date_is_unknown": True},
    }
    counts = {scenario: Counter() for scenario in scenarios}
    reasons = {scenario: Counter() for scenario in scenarios}
    transitions = {scenario: Counter() for scenario in list(scenarios)[1:]}
    evidence_by_subject = {}
    for index in indexes:
        subject = index.subject_id
        if subject not in evidence_by_subject:
            evidence_by_subject[subject] = death_evidence(
                by_subject.get(subject, ()), patients.get(subject),
            )
        evidence = evidence_by_subject[subject]
        baseline = classify_death(index, evidence)
        counts["linked_death_main"][baseline.status] += 1
        reasons["linked_death_main"][baseline.reason] += 1
        for scenario in list(scenarios)[1:]:
            result = classify_death(index, evidence, **scenarios[scenario])
            counts[scenario][result.status] += 1
            reasons[scenario][result.reason] += 1
            transitions[scenario][f"{baseline.status}_to_{result.status}"] += 1

    return {
        "scenarios": {
            scenario: {
                "status_counts": {
                    status: counts[scenario][status]
                    for status in ("positive", "no_linked_death", "unresolved")
                },
                "reason_counts": dict(reasons[scenario]),
                **(
                    {"paired_changes_vs_main": dict(transitions[scenario])}
                    if scenario in transitions else {}
                ),
            }
            for scenario in scenarios
        },
        "rules": {
            "source": "MIMIC-IV v3.1 linked death date and coherent exact hospital death time",
            "timestamp_window": "0 < deathtime minus index dischtime <= 720 hours",
            "date_window": "D+1 through D+30 inclusive for date-only DOD; D0 unresolved",
            "null_main": "No linked death when patient is present, the valid latest hospital discharge includes or follows index, and no undated contradictory death signal exists",
            "nominal_coverage": "Index+30 days lies within the documented one-year linkage envelope after a valid latest discharge. This is an operational no-linked-death category, without a claim of independently verified survival or complete vital registry capture.",
            "null_sensitivity": "Null DOD without a coherent exact death time stays unresolved",
            "day30_sensitivity": "Date-only day 30 stays unresolved because no within-day time establishes whether the 720-hour boundary was met",
        },
    }
