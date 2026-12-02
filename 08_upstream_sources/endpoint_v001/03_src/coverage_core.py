"""Local aggregate coverage audit of MIMIC-IV S1-compatible admissions.

Raw rows are held locally in memory. Only aggregate audits are returned.
"""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import date, datetime, timedelta
import gzip
from pathlib import Path
import re
from sys import intern

from phenotyping import EXAC_SECONDARY, ecopd_branch


@dataclass(frozen=True, slots=True)
class Admission:
    subject_id: str
    hadm_id: str
    admittime: datetime | None
    dischtime: datetime | None
    deathtime: datetime | None
    admission_type: str
    admission_location: str
    discharge_location: str
    edregtime: datetime | None
    edouttime: datetime | None
    hospital_expire_flag: int | None


@dataclass(frozen=True, slots=True)
class Patient:
    anchor_age: int | None
    anchor_year: int | None
    anchor_year_group: tuple[int, int] | None
    dod: date | None


def csv_source(root, table):
    directory = Path(root) / "hosp"
    for extension in (".csv.gz", ".csv"):
        path = directory / (table + extension)
        if path.is_file():
            return path
    raise FileNotFoundError(f"Required MIMIC-IV table {table} missing from hosp.")


def _rows(root, table, columns):
    path = csv_source(root, table)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(columns).difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{table} missing columns: {', '.join(sorted(missing))}")
        yield from reader


def _integer(value):
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _timestamp(value, anomalies, field):
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        anomalies["invalid_" + field] += 1
        return None


def _date(value, anomalies):
    if not value:
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        anomalies["invalid_dod"] += 1
        return None


def _year_group(value):
    match = re.fullmatch(r"(\d{4})\s*[-–]\s*(\d{4})", value or "")
    if match:
        low, high = map(int, match.groups())
        if low <= high:
            return low, high
    return None


def _label(value):
    return intern((value or "").strip().upper())


def _admissions(root, anomalies):
    admissions = {}
    columns = (
        "subject_id", "hadm_id", "admittime", "dischtime", "deathtime",
        "admission_type", "admission_location", "discharge_location",
        "edregtime", "edouttime", "hospital_expire_flag",
    )
    for row in _rows(root, "admissions", columns):
        sid, hid = row["subject_id"], row["hadm_id"]
        if not sid or not hid:
            anomalies["admissions_missing_id"] += 1
            continue
        if hid in admissions:
            raise ValueError("Duplicate admission keys in MIMIC-IV admissions.")
        flag = _integer(row["hospital_expire_flag"])
        if flag not in (0, 1):
            anomalies["invalid_hospital_expire_flag"] += 1
            flag = None
        admissions[hid] = Admission(
            intern(sid), hid,
            _timestamp(row["admittime"], anomalies, "admittime"),
            _timestamp(row["dischtime"], anomalies, "dischtime"),
            _timestamp(row["deathtime"], anomalies, "deathtime"),
            _label(row["admission_type"]), _label(row["admission_location"]),
            _label(row["discharge_location"]),
            _timestamp(row["edregtime"], anomalies, "edregtime"),
            _timestamp(row["edouttime"], anomalies, "edouttime"),
            flag,
        )
    return admissions


def _patients(root, anomalies):
    patients = {}
    for row in _rows(root, "patients", ("subject_id", "anchor_age", "anchor_year", "anchor_year_group", "dod")):
        sid = row["subject_id"]
        if not sid:
            anomalies["patients_missing_id"] += 1
            continue
        if sid in patients:
            raise ValueError("Duplicate patient keys in MIMIC-IV patients.")
        group = _year_group(row["anchor_year_group"])
        if group is None:
            anomalies["invalid_anchor_year_group"] += 1
        patients[intern(sid)] = Patient(
            _integer(row["anchor_age"]), _integer(row["anchor_year"]), group, _date(row["dod"], anomalies),
        )
    return patients


def _diagnoses(root, admissions, anomalies):
    principal = {}
    ambiguous = set()
    secondaries = defaultdict(set)
    all_rank1 = set()
    columns = ("subject_id", "hadm_id", "seq_num", "icd_code", "icd_version")
    for row in _rows(root, "diagnoses_icd", columns):
        hid = row["hadm_id"]
        if hid not in admissions or admissions[hid].subject_id != row["subject_id"]:
            anomalies["diagnosis_admission_key_mismatch"] += 1
            continue
        sequence = row["seq_num"]
        if sequence == "1":
            if hid in all_rank1:
                ambiguous.add(hid)
            all_rank1.add(hid)
        version = _integer(row["icd_version"])
        if version not in (9, 10):
            anomalies["diagnosis_invalid_icd_version"] += 1
            continue
        code = _label(row["icd_code"]).replace(".", "")
        if sequence == "1":
            # Retain only primary diagnosis strings capable of qualifying in either branch.
            if ecopd_branch(version, code, EXAC_SECONDARY[version]):
                principal[hid] = version, intern(code)
        elif code in EXAC_SECONDARY[version]:
            order = _integer(sequence)
            if order is not None and order > 1:
                secondaries[hid].add((version, code))
    return principal, ambiguous, all_rank1, secondaries


def _valid_stay(admission):
    return (
        admission.admittime is not None and admission.dischtime is not None
        and admission.admittime <= admission.dischtime
    )


def _index_reason(admission, patient):
    if not _valid_stay(admission):
        return "invalid_index_admit_discharge_time"
    if admission.hospital_expire_flag == 1 or (
        admission.deathtime is not None and admission.deathtime <= admission.dischtime
    ):
        return "in_hospital_death_or_deathtime_at_or_before_discharge"
    if admission.discharge_location in {"DIED", "EXPIRED", "DEAD"}:
        return "death_disposition_without_documented_in_hospital_death"
    if admission.hospital_expire_flag != 0:
        return "unknown_index_discharge_survival_flag"
    if patient is None or patient.anchor_age is None or patient.anchor_year is None:
        return "unknown_discharge_age"
    if patient.anchor_age + admission.dischtime.year - patient.anchor_year < 40:
        return "estimated_discharge_age_under_40"
    return None


def load_core(root):
    """Return inpatient histories, patients, S1 screening indexes and aggregate audit."""
    anomalies = Counter()
    admissions = _admissions(root, anomalies)
    patients = _patients(root, anomalies)
    principal, ambiguous, all_rank1, secondaries = _diagnoses(root, admissions, anomalies)
    by_subject = defaultdict(list)
    indexes = []
    first_exclusions = Counter()
    branches = Counter()
    versions = Counter()
    matches_before_age_and_discharge = 0
    alternate_count = 0
    for hid, admission in admissions.items():
        by_subject[admission.subject_id].append(admission)
        if hid in ambiguous:
            first_exclusions["multiple_rank1_diagnoses"] += 1
            continue
        if hid not in all_rank1:
            first_exclusions["no_rank1_diagnosis"] += 1
            continue
        if hid not in principal:
            first_exclusions["primary_diagnosis_not_s1"] += 1
            continue
        version, primary = principal[hid]
        secondary = [code for icd, code in secondaries.get(hid, ()) if icd == version]
        branch = ecopd_branch(version, primary, secondary)
        if branch is None:
            first_exclusions["missing_required_same_version_secondary"] += 1
            continue
        matches_before_age_and_discharge += 1
        reason = _index_reason(admission, patients.get(admission.subject_id))
        if reason:
            first_exclusions[reason] += 1
            continue
        indexes.append(admission)
        branches[branch] += 1
        versions[str(version)] += 1
        alternate_count += ecopd_branch(version, primary, secondary, include_j962=False) is not None
    for history in by_subject.values():
        history.sort(key=lambda item: (item.admittime or datetime.max, item.hadm_id))
    if len(indexes) + sum(first_exclusions.values()) != len(admissions):
        raise AssertionError("Index screening dispositions did not reconcile.")
    audit = {
        "source_admissions_rows_usable_ids": len(admissions),
        "source_patients_rows_usable_ids": len(patients),
        "s1_matches_before_age_and_discharge_filters": matches_before_age_and_discharge,
        "s1_candidate_live_index_admissions": len(indexes),
        "s1_candidate_unique_patients": len({item.subject_id for item in indexes}),
        "s1_candidate_branches": dict(branches),
        "s1_candidate_icd_versions": dict(versions),
        "s1_candidate_admission_types": dict(Counter(item.admission_type or "(missing)" for item in indexes)),
        "s1_candidate_hospice_discharge_location": sum("HOSPICE" in item.discharge_location for item in indexes),
        "s1_candidate_without_j962": alternate_count,
        "s1_candidate_j962_additional": len(indexes) - alternate_count,
        "first_exclusions": dict(first_exclusions),
        "source_anomalies": dict(anomalies),
        "rules": {
            "phenotype": "Wu Supplement Figure S1, rank 1 as principal, ranks >1 on same admission and ICD version as secondary",
            "age": "anchor_age + year(dischtime) - anchor_year, estimated discharge age >= 40",
            "index_alive": "hospital_expire_flag 0 and no deathtime at or before index discharge",
            "scope": "Administrative S1-compatible candidate discharge admissions; Wu transfer consolidation and additional original-source exclusions not applied",
        },
    }
    return by_subject, patients, indexes, audit


_ELECTIVE_LIKE = {"ELECTIVE", "SURGICAL SAME DAY ADMISSION", "SAME DAY SURGERY"}
_ACUTE_TRANSFER = {"TRANSFER FROM HOSPITAL", "ACUTE HOSPITAL", "ACUTE CARE HOSPITAL"}


def _valid_death_times(history):
    return {
        item.deathtime
        for item in history
        if item.deathtime is not None and _valid_stay(item)
        and item.admittime <= item.deathtime <= item.dischtime
    }


def _death_evidence(history, patient):
    exact_times = _valid_death_times(history)
    dod = patient.dod if patient else None
    exact = next(iter(exact_times)) if len(exact_times) == 1 else None
    conflict = len(exact_times) > 1 or (
        exact is not None and dod is not None and exact.date() != dod
    )
    if exact is not None and any(item.admittime is not None and item.admittime > exact for item in history):
        conflict = True
    if dod is not None and any(item.admittime is not None and item.admittime.date() > dod for item in history):
        conflict = True
    if exact_times and dod is None:
        missing_dod_with_inpatient_timestamp = True
    else:
        missing_dod_with_inpatient_timestamp = False
    return exact, dod, conflict, missing_dod_with_inpatient_timestamp


def _death_class(index, exact, dod, conflict, patient, untimed_expire_flag, no_dod_survival_policy):
    origin = index.dischtime
    horizon = origin + timedelta(days=30)
    if conflict:
        return "death_source_conflict", None
    if exact is not None:
        if exact <= origin:
            return "death_at_or_before_index_discharge", None
        if exact <= horizon:
            return "death_within_30d_exact_timestamp", 1
        return "death_after_30d_exact_timestamp", 0
    if dod is not None:
        days = (dod - origin.date()).days
        if days < 0:
            return "death_at_or_before_index_discharge", None
        if days == 0:
            return "same_calendar_day_dod_time_unknown", None
        if days < 30:
            return "death_within_30d_date_only", 1
        if days == 30:
            return "death_on_30th_calendar_day_date_only", 1
        return "death_after_30d_date_only", 0
    if patient is None:
        return "patient_record_missing", None
    if untimed_expire_flag:
        return "hospital_expire_flag_without_dod_or_valid_deathtime", None
    if no_dod_survival_policy:
        return "no_dod_negative_under_documented_release_policy", 0
    return "no_dod_no_direct_death_date", None


def _death_before_return(exact, dod, conflict, returned):
    if conflict:
        return "death_source_conflict"
    if exact is not None:
        if exact == returned:
            return "same_exact_timestamp"
        return "death_before_return" if exact < returned else "return_before_death"
    if dod is not None:
        if dod == returned.date():
            return "same_calendar_day_order_unknown"
        return "death_before_return" if dod < returned.date() else "return_before_death"
    return "no_death_date"


def _approximate_release_edge(patient, timestamp):
    if patient is None or patient.anchor_year is None or patient.anchor_year_group is None:
        return "unknown_anchor_year"
    group_low, group_high = patient.anchor_year_group
    year_offset = timestamp.year - patient.anchor_year
    # Date shifts may cross one calendar-year boundary relative to the anchor.
    earliest = group_low + year_offset - 1
    latest = group_high + year_offset + 1
    if latest <= 2021:
        return "latest_possible_horizon_year_at_most_2021"
    if earliest > 2022:
        return "earliest_possible_horizon_year_after_2022"
    return "possible_horizon_year_2022_or_after"


def audit_followup(by_subject, patients, indexes, *, no_dod_survival_policy=False):
    """Summarize captured inpatient returns and death evidence without producing labels."""
    by_index_subject = defaultdict(list)
    for item in indexes:
        by_index_subject[item.subject_id].append(item)
    return_counts = Counter()
    return_type = Counter()
    return_order = Counter()
    return_support = Counter()
    release_edge = Counter()
    release_edge_without_return = Counter()
    death_counts = Counter()
    death_checks = Counter()
    candidate_death_balance = Counter()
    for sid, group in by_index_subject.items():
        history = by_subject.get(sid, ())
        patient = patients.get(sid)
        known = [item for item in history if item.admittime is not None]
        starts = [item.admittime for item in known]
        max_known_time = max(
            (value for item in known for value in (item.admittime, item.dischtime)
             if value is not None),
            default=datetime.min,
        )
        exact, dod, conflict, missing_dod_with_exact = _death_evidence(history, patient)
        untimed_expire_flag = any(item.hospital_expire_flag == 1 for item in history)
        for index in group:
            origin = index.dischtime
            horizon = origin + timedelta(days=30)
            edge = _approximate_release_edge(patient, horizon)
            release_edge[edge] += 1
            left = bisect_left(starts, origin)
            first = bisect_right(starts, origin)
            last = bisect_right(starts, horizon)
            candidates = [item for item in known[first:last] if item.hadm_id != index.hadm_id]
            if any(item.hadm_id != index.hadm_id for item in known[left:first]):
                return_counts["distinct_admission_start_equal_to_discharge"] += 1
            prior = bisect_left(starts, index.admittime)
            if any(item.hadm_id != index.hadm_id for item in known[prior:left]):
                return_counts["distinct_admission_starts_during_index_stay"] += 1
            death_class, candidate_death = _death_class(
                index, exact, dod, conflict, patient, untimed_expire_flag, no_dod_survival_policy,
            )
            death_counts[death_class] += 1
            candidate_death_balance[{0: "candidate_negative", 1: "candidate_positive"}.get(
                candidate_death, "candidate_unresolved"
            )] += 1
            if missing_dod_with_exact:
                death_checks["patient_dod_missing_with_inpatient_deathtime"] += 1
            if any(
                item.hospital_expire_flag == 1 and item.deathtime is None
                for item in known[first:last]
            ):
                death_checks["return_with_expire_flag_missing_deathtime"] += 1
            if not conflict and max_known_time >= horizon:
                return_support["same_patient_hospital_timestamp_at_or_after_30d"] += 1
            if not conflict and ((exact is not None and exact > horizon)
                                 or (dod is not None and dod > horizon.date())):
                return_support["recorded_death_after_30d_supports_survival_only"] += 1
            if candidates:
                earliest = candidates[0]
                return_counts["at_least_one_distinct_inpatient_start_within_720h"] += 1
                return_counts["distinct_inpatient_starts_within_720h"] += len(candidates)
                if any("OBSERVATION" not in item.admission_type and item.admission_type for item in candidates):
                    return_counts["at_least_one_non_observation_known_type_start_within_720h"] += 1
                if "OBSERVATION" in earliest.admission_type:
                    return_counts["first_start_observation_type"] += 1
                if earliest.admittime.date() == origin.date():
                    return_counts["first_start_same_calendar_day_after_discharge"] += 1
                if earliest.admittime == horizon:
                    return_counts["first_start_at_exact_720h"] += 1
                return_type[earliest.admission_type or "(missing)"] += 1
                if earliest.admission_type in _ELECTIVE_LIKE:
                    return_counts["first_start_elective_like_type"] += 1
                if (index.discharge_location in _ACUTE_TRANSFER
                        or earliest.admission_location in _ACUTE_TRANSFER):
                    return_counts["first_start_acute_transfer_location_signal"] += 1
                return_order[_death_before_return(exact, dod, conflict, earliest.admittime)] += 1
            else:
                return_counts["no_distinct_inpatient_start_observed_within_720h"] += 1
                release_edge_without_return[edge] += 1
                if not conflict and max_known_time >= horizon:
                    return_support["no_return_with_hospital_timestamp_at_or_after_30d"] += 1
                else:
                    return_support["no_return_without_hospital_timestamp_at_or_after_30d"] += 1
                if candidate_death == 1:
                    return_support["no_return_and_death_evidence_within_30d"] += 1
    return {
        "s1_candidate_index_admissions": len(indexes),
        "readmission": {
            "observations": dict(return_counts),
            "first_return_admission_type": dict(return_type),
            "first_return_and_death_order": dict(return_order),
            "other_followup_evidence_nonexclusive": dict(return_support),
            "nominal_release_edge_all_indexes": dict(release_edge),
            "nominal_release_edge_no_observed_return": dict(release_edge_without_return),
            "nominal_release_edge_rule": "Approximate horizon real-year interval = anchor_year_group plus shifted horizon year minus anchor_year, expanded by one year each way. Diagnostics reference nominal 2008–2022 coverage and cannot establish exact cutoff, complete within-hospital coverage, or individual follow-up.",
            "window": "Same subject, distinct inpatient admission, 0 < subsequent admittime - index dischtime <= 720 hours",
            "coverage": "Return starts captured in local MIMIC-IV admissions, including observation-type records. No-return rows and later same-patient hospital records do not establish continuous or outside-hospital capture.",
            "planned": "Elective-like types and acute transfer locations are descriptive signals. Planned/unplanned classification and transfer adjudication are not applied.",
        },
        "death": {
            "evidence_categories": dict(death_counts),
            "candidate_balance": dict(candidate_death_balance),
            "additional_checks": dict(death_checks),
            "date_window": "D+1 through D+30 inclusive for date-only patients.dod, same-day DOD unresolved; exact deathtime uses 0 < time from discharge <= 720 hours.",
            "no_dod_negative_under_documented_release_policy_enabled": no_dod_survival_policy,
            "additional_candidate_negatives_if_documented_no_dod_policy_enabled": death_counts["no_dod_no_direct_death_date"],
            "coverage": "Date-only DOD and coherent inpatient exact times summarized separately. Source conflicts remain unresolved; aggregate candidates are not final outcome labels.",
        },
    }
