"""Wu et al. 2025 teaching reconstruction. This module uses no patient data."""

from calendar import monthrange
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timedelta
import math
import re
from typing import Iterable, Literal

ICDVersion = Literal[9, 10]
EventTime = date | datetime

COPD_PREFIX = {9: ("491", "492", "4932"), 10: ("J41", "J43", "J44")}
COPD_EXACT = {9: {"496"}, 10: {"J42"}}
COPD_EXCLUDE = {9: {"4910", "4911", "49120", "4920"}, 10: {"J410", "J411"}}
RESP_EXACT = {9: {"51881", "51882", "51884", "7991"}, 10: {"J80", "R092"}}
EXAC_SECONDARY = {9: {"49121", "49122", "49321", "49322"}, 10: {"J440", "J441"}}


def ecopd_branch(
    icd_version: ICDVersion,
    primary: str | None,
    secondary: Iterable[str] = (),
    *,
    include_j962: bool = True,
) -> str | None:
    """Supplement Figure S1 p.20. Set include_j962=False for supp methods p.2 sensitivity."""
    if icd_version not in (9, 10):
        raise ValueError("icd_version must be 9 or 10")
    if isinstance(secondary, str):
        raise TypeError("secondary must be a collection of diagnosis strings")

    def normalize(code: str | None) -> str:
        return "" if code is None else code.strip().upper().replace(".", "")

    principal = normalize(primary)
    pattern = r"[0-9]{3,5}" if icd_version == 9 else r"[A-Z][0-9][0-9A-Z]{1,5}"
    if not re.fullmatch(pattern, principal):
        return None
    if principal not in COPD_EXCLUDE[icd_version] and (
        principal.startswith(COPD_PREFIX[icd_version]) or principal in COPD_EXACT[icd_version]
    ):
        return "principal_copd"
    respiratory = principal in RESP_EXACT[icd_version]
    if icd_version == 10:
        prefixes = ("J960", "J969", "J962") if include_j962 else ("J960", "J969")
        respiratory = respiratory or principal.startswith(prefixes)
    if respiratory and EXAC_SECONDARY[icd_version].intersection(map(normalize, secondary)):
        return "principal_respiratory_failure_with_secondary_ecopd"
    return None


@dataclass(frozen=True)
class Stay:
    """One claim stay, with a clinician/audit-adjudicated incoming transfer link."""
    patient_id: str
    stay_id: str
    admit_at: datetime
    discharge_at: datetime
    icd_version: ICDVersion
    primary: str | None
    secondary: tuple[str, ...] = ()
    transfer_from_id: str | None = None


@dataclass(frozen=True)
class Episode:
    stays: tuple[Stay, ...]

    @property
    def episode_id(self) -> str:
        return self.stays[0].stay_id

    @property
    def patient_id(self) -> str:
        return self.stays[0].patient_id

    @property
    def admit_at(self) -> datetime:
        return self.stays[0].admit_at

    @property
    def discharge_at(self) -> datetime:
        return self.stays[-1].discharge_at

    def phenotype_branches(self, *, include_j962: bool = True) -> tuple[str, ...]:
        """Teaching choice: any qualifying component, with positions kept within that stay."""
        return tuple(
            branch
            for stay in self.stays
            if (branch := ecopd_branch(
                stay.icd_version, stay.primary, stay.secondary, include_j962=include_j962
            )) is not None
        )


def merge_transfers(stays: Iterable[Stay]) -> tuple[Episode, ...]:
    """Join audited transfer chains. Overlapping linked stays may extend their predecessor."""
    rows = list(stays)
    by_id = {row.stay_id: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate stay_id")
    following: dict[str, str] = {}
    for row in rows:
        if row.discharge_at < row.admit_at:
            raise ValueError(f"Negative length of stay for {row.stay_id}")
        prior_id = row.transfer_from_id
        if prior_id is None:
            continue
        if prior_id not in by_id:
            raise ValueError(f"Unresolved transfer predecessor for {row.stay_id}")
        prior = by_id[prior_id]
        if (
            row.patient_id != prior.patient_id
            or row.admit_at < prior.admit_at
            or row.discharge_at < prior.discharge_at
            or prior_id == row.stay_id
            or prior_id in following
        ):
            raise ValueError(f"Inconsistent transfer chain at {row.stay_id}")
        following[prior_id] = row.stay_id

    episodes = []
    seen: set[str] = set()
    roots = sorted(
        (row for row in rows if row.transfer_from_id is None),
        key=lambda row: (row.admit_at, row.stay_id),
    )
    for root in roots:
        chain = [root]
        while chain[-1].stay_id in following:
            chain.append(by_id[following[chain[-1].stay_id]])
        seen.update(stay.stay_id for stay in chain)
        episodes.append(Episode(tuple(chain)))
    if len(seen) != len(rows):
        raise ValueError("Cycle in transfer links")
    return tuple(episodes)


def index_exclusions(
    episode: Episode,
    *,
    age_at_discharge: int | None,
    in_hospital_death: bool | None,
    terminal_discharge: bool | None,
    reliable_readmissions: bool | None,
    lab_results_available: bool | None,
    include_j962: bool = True,
) -> tuple[str, ...]:
    """Missing discharge time must be audited before constructing a Stay."""
    discharge = episode.discharge_at.date()
    checks = (
        (age_at_discharge is None or age_at_discharge < 40, "age_missing_or_under_40"),
        (not (date(2015, 1, 1) <= discharge <= date(2019, 11, 30)), "outside_study_dates"),
        (not episode.phenotype_branches(include_j962=include_j962), "ecopd_not_identified"),
        (in_hospital_death is not False, "in_hospital_death_or_unknown"),
        (terminal_discharge is not False, "terminal_discharge_or_unknown"),
        (reliable_readmissions is not True, "readmissions_unreliable_or_unknown"),
        (lab_results_available is not True, "lab_results_unavailable_or_unknown"),
    )
    return tuple(reason for failed, reason in checks if failed)


def lookback_dates(
    anchor: date,
    *,
    days: int | None = None,
    months: int | None = None,
) -> tuple[date, date]:
    """Calendar interval [start, anchor); month shifts clip to month end."""
    if (days is None) == (months is None):
        raise ValueError("Choose exactly one positive lookback length")
    if days is not None:
        if days < 1:
            raise ValueError("days must be positive")
        return anchor - timedelta(days=days), anchor
    if months is None or months < 1:
        raise ValueError("months must be positive")
    month_index = anchor.year * 12 + anchor.month - 1 - months
    year, month_zero = divmod(month_index, 12)
    month = month_zero + 1
    day = min(anchor.day, monthrange(year, month)[1])
    return date(year, month, day), anchor


def window_count(
    event_days: Iterable[date],
    bounds: tuple[date, date],
    *,
    covered_from: date | None,
    covered_through: date | None,
) -> int | None:
    """Count pre-deduplicated events within a completely observed window."""
    start, stop = bounds
    if start >= stop:
        raise ValueError("Lookback bounds must have positive length")
    if covered_from is None or covered_from > start or covered_through is None:
        return None
    if covered_through < stop - timedelta(days=1):
        return None
    return sum(start <= event_day < stop for event_day in event_days)


def episode_los_days(episode: Episode) -> int:
    """Supplement Table S1D p.14: discharge date minus admission date plus 1."""
    return (episode.discharge_at.date() - episode.admit_at.date()).days + 1


@dataclass(frozen=True)
class LabSpec:
    unit: str
    direction: Literal["min", "max"]
    lower: float | None
    lower_inclusive: bool
    upper: float | None
    needs_arterial: bool = False


# Supplement Table S1B p.10. Hb 20.0 g/dL cutoff is a teaching assumption (missing sign).
LABS = {
    "wbc": LabSpec("k/uL", "max", 0, True, 150),
    "eos": LabSpec("%", "max", 0, True, 50),
    "crp": LabSpec("mg/dL", "max", 0, False, 300),
    "hb": LabSpec("g/dL", "min", 0, False, 20),
    "cre": LabSpec("mg/dL", "max", 0, False, 30),
    "bun": LabSpec("mg/dL", "max", 0, False, 300),
    "alt": LabSpec("U/L", "max", 0, False, 100000),
    "alb": LabSpec("g/dL", "min", 0, False, 7),
    "plt": LabSpec("k/uL", "min", 0, False, 1000),
    "nt_probnp": LabSpec("pg/mL", "max", 0, False, None),
    "blood_ph": LabSpec("pH", "min", 5, True, 8.5),
    "paco2": LabSpec("mmHg", "max", 0, False, 1000, True),
    "pao2": LabSpec("mmHg", "min", 0, False, None, True),
    "sao2": LabSpec("%", "min", 0, False, 100, True),
}


@dataclass(frozen=True)
class LabResult:
    analyte: str
    value: float | None
    unit: str
    collected_at: datetime
    available_at: datetime | None
    specimen: str | None = None


def aggregate_index_labs(
    rows: Iterable[LabResult],
    episode: Episode,
    *,
    prediction_at: datetime | None = None,
    hb_upper: float | None = 20,
) -> tuple[dict[str, float | None], dict[str, int]]:
    """Aggregate harmonised numeric values visible at prediction_at; discard flagged values."""
    cutoff = episode.discharge_at if prediction_at is None else prediction_at
    if not episode.admit_at <= cutoff <= episode.discharge_at:
        raise ValueError("prediction_at must fall inside the index episode")
    aggregate: dict[str, float | None] = {name: None for name in LABS}
    audit: Counter[str] = Counter()
    accepted: set[LabResult] = set()
    for row in rows:
        if row.analyte not in LABS:
            audit["unmapped_analyte"] += 1
            continue
        spec = LABS[row.analyte]
        if not episode.admit_at <= row.collected_at <= cutoff:
            audit["outside_collection_window"] += 1
            continue
        if row.available_at is None or not row.collected_at <= row.available_at <= cutoff:
            audit["unavailable_or_inconsistent_time"] += 1
            continue
        if row.unit != spec.unit:
            audit["unharmonised_unit"] += 1
            continue
        if spec.needs_arterial and (row.specimen or "").strip().lower() != "arterial":
            audit["nonarterial_or_unknown_specimen"] += 1
            continue
        if row.value is None or not math.isfinite(row.value):
            audit["nonnumeric_or_missing_value"] += 1
            continue
        value = row.value
        upper = hb_upper if row.analyte == "hb" else spec.upper
        below = spec.lower is not None and (
            value < spec.lower or (value == spec.lower and not spec.lower_inclusive)
        )
        if below or (upper is not None and value > upper):
            audit["extreme_outlier"] += 1
            continue
        if row in accepted:
            audit["duplicate_accepted_row"] += 1
            continue
        accepted.add(row)
        current = aggregate[row.analyte]
        if current is None:
            aggregate[row.analyte] = value
        else:
            combine = min if spec.direction == "min" else max
            aggregate[row.analyte] = combine(current, value)
        audit["accepted"] += 1
    return aggregate, dict(audit)


@dataclass(frozen=True)
class AdmissionEvent:
    """One consolidated future episode; planned status must be independently adjudicated."""
    episode_id: str
    admit_at: EventTime
    planned: bool | None


@dataclass(frozen=True)
class BinaryLabel:
    value: Literal[0, 1] | None
    reason: str
    event_day: date | None = None


@dataclass(frozen=True)
class Outcomes:
    readmission: BinaryLabel
    death: BinaryLabel
    audit: dict[str, int]


def _day(value: EventTime) -> date:
    return value.date() if isinstance(value, datetime) else value


def _compare(first: EventTime, second: EventTime) -> int | None:
    if isinstance(first, datetime) and isinstance(second, datetime):
        return (first > second) - (first < second)
    first_day, second_day = _day(first), _day(second)
    if first_day == second_day:
        return None
    return (first_day > second_day) - (first_day < second_day)


def outcome_labels(
    discharge_at: datetime,
    *,
    admissions: Iterable[AdmissionEvent],
    death_at: EventTime | None,
    readmissions_covered_through: date | None,
    deaths_covered_through: date | None,
    index_episode_id: str,
    same_day_readmission: Literal["include_confirmed", "exclude", "unknown"] = "include_confirmed",
    death_before_readmission: Literal["binary_zero_if_covered", "unclassified"] = "binary_zero_if_covered",
) -> Outcomes:
    """Two labels for days 0–30 inclusive, with day-0 and competing-event policies."""
    if same_day_readmission not in ("include_confirmed", "exclude", "unknown"):
        raise ValueError("Invalid same_day_readmission policy")
    if death_before_readmission not in ("binary_zero_if_covered", "unclassified"):
        raise ValueError("Invalid death_before_readmission policy")
    last_day = discharge_at.date() + timedelta(days=30)
    audit: Counter[str] = Counter()

    death_order = _compare(death_at, discharge_at) if death_at is not None else None
    death_day = _day(death_at) if death_at is not None else None
    death_in_window = (
        death_day is not None and death_day <= last_day and death_order == 1
    )
    if death_day is not None and death_order in (-1, 0):
        return Outcomes(
            BinaryLabel(None, "death_at_or_before_discharge"),
            BinaryLabel(None, "death_at_or_before_discharge"),
            {"inconsistent_index_death_time": 1},
        )
    death_uncertain_day_zero = death_day == discharge_at.date() and death_order is None
    if death_in_window:
        death = BinaryLabel(1, "observed_death", death_day)
    elif death_uncertain_day_zero:
        death = BinaryLabel(None, "death_same_day_without_time", death_day)
    elif (
        (death_day is not None and death_day > last_day)
        or (deaths_covered_through is not None and deaths_covered_through >= last_day)
    ):
        death = BinaryLabel(0, "no_death_in_window")
    else:
        death = BinaryLabel(None, "insufficient_death_followup")

    uncertain = False
    event_days: list[date] = []
    for event in admissions:
        if event.episode_id == index_episode_id:
            audit["index_or_merged_transfer"] += 1
            continue
        day = _day(event.admit_at)
        relation = _compare(event.admit_at, discharge_at)
        if day > last_day or relation in (-1, 0):
            continue
        exclude_day_zero = day == discharge_at.date() and same_day_readmission == "exclude"
        if death_at is not None and (death_in_window or death_uncertain_day_zero):
            relation_to_death = _compare(event.admit_at, death_at)
            if relation_to_death == 1:
                audit["admission_after_death_conflict"] += 1
            elif relation_to_death is None or relation_to_death == 0:
                audit["admission_death_order_unresolved"] += 1
            if relation_to_death != -1:
                if event.planned is True:
                    audit["known_planned"] += 1
                elif exclude_day_zero:
                    audit["same_day_excluded_by_policy"] += 1
                else:
                    uncertain = True
                continue
        if event.planned is True:
            audit["known_planned"] += 1
            continue
        if day == discharge_at.date():
            if exclude_day_zero:
                audit["same_day_excluded_by_policy"] += 1
                continue
            if same_day_readmission == "unknown" or relation is None:
                audit["uncertain_same_day_readmission"] += 1
                uncertain = True
                continue
        if event.planned is None:
            audit["unknown_planned_status"] += 1
            uncertain = True
            continue
        event_days.append(day)

    if event_days:
        readmission = BinaryLabel(1, "observed_unplanned_readmission", min(event_days))
    elif uncertain:
        readmission = BinaryLabel(None, "unresolved_readmission_event")
    elif death_uncertain_day_zero:
        readmission = BinaryLabel(None, "unresolved_same_day_death")
    elif death_in_window:
        audit["competing_death"] += 1
        if (
            death_before_readmission == "binary_zero_if_covered"
            and death_day is not None
            and readmissions_covered_through is not None
            and readmissions_covered_through >= death_day
        ):
            readmission = BinaryLabel(0, "death_before_any_readmission_with_coverage", death_day)
        else:
            readmission = BinaryLabel(None, "death_before_readmission_unclassified", death_day)
    elif readmissions_covered_through is not None and readmissions_covered_through >= last_day:
        readmission = BinaryLabel(0, "no_unplanned_readmission_in_window")
    else:
        readmission = BinaryLabel(None, "insufficient_readmission_followup")
    return Outcomes(readmission, death, dict(audit))
