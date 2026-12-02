"""Extract frozen MIMIC LACE-component inputs and fit patient-held-out baselines.

Patient-level features, labels, split assignments and predictions stay private
on GO16. Only aggregate reports are written outside run/private.
"""

import argparse
from calendar import monthrange
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter
from traceback import extract_tb
from uuid import uuid4

from audit_cohort_labels import additional_ed_metadata, digest, five_number, read_json, write_json
from audit_ed_discrepancies import verify_bridge
from cci_mapping import icd_flags, score_no_age
from coverage_core import _rows, _valid_stay, load_core
from coverage_ed import (_collect_transfers, _events_before_index, _merged_count,
                         _minus_six_months, _prior_ed_proxy, _table)
from death_rules import classify_death, death_evidence
from readmit_rules import audit_readmission
from run_obs_status import data_metadata, low_priority


VERSION = "lace_baseline_v001"
RETURN_SCENARIO = "non_observation_returns_edge_unknown"
COHORT_MAP = {"base_2749": "base_non_observation", "main_3556": "base_plus_supported",
              "all_4237": "all_s1_candidates"}
EXPECTED_COHORT = {"base_2749": (2749, 1607), "main_3556": (3556, 2031),
                   "all_4237": (4237, 2307)}
EXPECTED_TARGET_N = 874
ED_NONROUTE_TYPES = {"ELECTIVE", "SURGICAL SAME DAY ADMISSION", "DIRECT EMER.",
                     "DIRECT OBSERVATION", "AMBULATORY OBSERVATION"}
ADMIN_ACUTE_TYPES = {"EW EMER.", "URGENT", "DIRECT EMER."}
ADMIN_PLANNED_TYPES = {"ELECTIVE", "SURGICAL SAME DAY ADMISSION"}
FEATURES = ("L", "A", "A_admin", "C", "C_index", "E", "E_proxy")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def patient_split(subject_id):
    raw = hashlib.sha256(("ECOPD_LACE_v001|" + str(subject_id)).encode("utf-8")).digest()
    return "train" if int.from_bytes(raw[:8], "big") % 10000 < 8000 else "test"


def minus_months(stamp, months):
    if type(months) is not int or months < 0:
        raise ValueError("Calendar lookback must be a nonnegative integer")
    year, month_zero = divmod(stamp.year * 12 + stamp.month - 1 - months, 12)
    month = month_zero + 1
    return stamp.replace(year=year, month=month,
                         day=min(stamp.day, monthrange(year, month)[1]))


def acuity(index):
    """Return ED-route proxy, administrative sensitivity, and audit reason.

    ED-route zero denotes a coded non-ED route, never absence of acuity.
    Contradictory/missing ED evidence is not imputed as zero.
    """
    reg, out = index.edregtime, index.edouttime
    valid_ed = (reg is not None and out is not None and index.admittime is not None
                and index.dischtime is not None
                and reg <= index.admittime and reg <= out <= index.dischtime)
    if valid_ed:
        route, reason = 1, "valid_same_encounter_ed_chronology"
    elif reg is None and out is None and index.admission_type in ED_NONROUTE_TYPES:
        route, reason = 0, "coded_non_ed_route_without_ed_timestamps"
    else:
        route, reason = None, "missing_or_contradictory_ed_route_evidence"
    if index.admission_type in ADMIN_ACUTE_TYPES:
        administrative = 1
    elif index.admission_type in ADMIN_PLANNED_TYPES:
        administrative = 0
    elif "OBSERVATION" in index.admission_type and valid_ed:
        administrative = 1
    else:
        administrative = None
    return route, administrative, reason


def scan_diagnosis_flags(root, by_subject, candidate_subjects):
    """One read of diagnoses, retaining condition flags only for candidate people."""
    admissions = {a.hadm_id: a for sid in candidate_subjects
                  for a in by_subject.get(sid, ())}
    flags, code_counts = defaultdict(set), Counter()
    audit = Counter()
    for row in _rows(root, "diagnoses_icd", ("subject_id", "hadm_id", "icd_code", "icd_version")):
        audit["all_diagnosis_rows_scanned"] += 1
        subject, hadm = row["subject_id"], row["hadm_id"]
        if subject not in candidate_subjects and hadm not in admissions:
            continue
        if hadm not in admissions:
            raise ValueError("Candidate diagnosis admission is absent from loaded history")
        if admissions[hadm].subject_id != subject:
            raise ValueError("Candidate diagnosis admission and subject keys disagree")
        audit["selected_diagnosis_rows"] += 1
        try:
            version = int(row["icd_version"])
        except (ValueError, TypeError):
            raise ValueError("Invalid selected ICD version") from None
        if version not in (9, 10):
            raise ValueError("Unsupported selected ICD version")
        code = row["icd_code"]
        audit["selected_icd" + str(version) + "_rows"] += 1
        if "." in code:
            audit["selected_codes_with_decimal_point"] += 1
        observed = icd_flags(version, code)
        if code.strip():
            code_counts[hadm] += 1
        else:
            audit["selected_blank_code_rows"] += 1
        if observed:
            audit["selected_rows_with_at_least_one_condition"] += 1
        flags[hadm].update(observed)
    audit["selected_encounters_with_nonempty_codes"] = len(code_counts)
    audit["selected_encounters_with_condition_flags"] = sum(bool(v) for v in flags.values())
    return flags, code_counts, dict(audit)


def prior_cci(index, history, flags_by_hadm, code_counts):
    """OR flags across completed discharges in a 12-calendar-month lookback."""
    lower = minus_months(index.admittime, 12)
    prior = [a for a in history if a.hadm_id != index.hadm_id and _valid_stay(a)
             and lower <= a.dischtime < index.admittime]
    flags = set()
    for admission in prior:
        flags.update(flags_by_hadm.get(admission.hadm_id, ()))
    index_flags = set(flags_by_hadm.get(index.hadm_id, ()))
    observed_code_encounters = sum(code_counts.get(a.hadm_id, 0) > 0 for a in prior)
    quality = {
        "prior_completed_encounters": len(prior),
        "prior_encounters_with_nonempty_codes": observed_code_encounters,
        "no_observed_completed_prior_encounter": not prior,
        "no_observed_prior_nonempty_diagnosis_codes": observed_code_encounters == 0,
        "index_condition_flags_add_to_prior": bool(index_flags - flags),
        "prior_code_available_timestamp_independently_verified": False,
        "cci_availability_proxy": "Prior discharge before admission; not independently verified coding storetime",
    }
    return score_no_age(flags), score_no_age(flags | index_flags), quality


def one_labels(index, by_subject, patients, death_cache):
    report = audit_readmission(by_subject, patients, [index])["scenarios"][RETURN_SCENARIO]
    counts = report["label_counts"]
    if sum(counts.values()) != 1 or sum(value == 1 for value in counts.values()) != 1:
        raise ValueError("One-index return classification is not unique")
    read_status = next(key for key, value in counts.items() if value == 1)
    reasons = report["decision_reasons"]
    if sum(reasons.values()) != 1:
        raise ValueError("One-index return reason is not unique")
    read_reason = next(key for key, value in reasons.items() if value == 1)
    subject = index.subject_id
    if subject not in death_cache:
        death_cache[subject] = death_evidence(by_subject.get(subject, ()), patients.get(subject))
    death = classify_death(index, death_cache[subject])
    read_y = 1 if read_status == "positive" else 0 if read_status in {
        "no_observed_return", "competing_death"} else None
    death_y = 1 if death.status == "positive" else 0 if death.status == "no_linked_death" else None
    return {"readmission": read_y, "mortality": death_y}, {
        "readmission_status": read_status, "readmission_reason": read_reason,
        "mortality_status": death.status, "mortality_reason": death.reason}


def extract_rows(indexes, by_subject, patients, statuses, flags, code_counts, ed_events):
    rows, death_cache = [], {}
    for index in indexes:
        history = by_subject.get(index.subject_id, ())
        a, a_admin, a_reason = acuity(index)
        c, c_index, quality = prior_cci(index, history, flags, code_counts)
        lower = _minus_six_months(index.admittime)
        completed, ed_pairs = _events_before_index(ed_events.get(index.subject_id, ()), index, lower)
        proxy = _prior_ed_proxy(history, index, lower)
        labels, outcome_quality = one_labels(index, by_subject, patients, death_cache)
        base = bool(index.admission_type and "OBSERVATION" not in index.admission_type)
        supported = statuses.get(index.hadm_id) == "inpatient_order_supported"
        cohorts = ["all_4237"]
        if base:
            cohorts.append("base_2749")
        if base or supported:
            cohorts.append("main_3556")
        quality.update(outcome_quality)
        quality.update({"acuity_reason": a_reason, "ed_completed_raw": len(completed),
                        "ed_source_raw_below_proxy": len(completed) < proxy,
                        "ed_overlap_merge_changes_count": _merged_count(completed) != len(completed),
                        "ed_window_uncertainty_pairs": sum(ed_pairs[k] for k in (
                            "unknown_stop_pairs", "negative_duration_pairs", "overlaps_index_admission_pairs",
                            "unlinked_ends_at_index_admission_ambiguous_pairs"))})
        rows.append({"subject_id": index.subject_id, "hadm_id": index.hadm_id,
                     "split": patient_split(index.subject_id), "cohorts": cohorts,
                     "features": {"L": (index.dischtime.date() - index.admittime.date()).days + 1,
                                  "A": a, "A_admin": a_admin, "C": c, "C_index": c_index,
                                  "E": _merged_count(completed), "E_proxy": proxy},
                     "labels": labels, "quality": quality})
    return rows


def aggregate_rows(rows):
    result = {}
    for cohort in COHORT_MAP:
        group = [row for row in rows if cohort in row["cohorts"]]
        features = {}
        for name in FEATURES:
            values = [row["features"][name] for row in group if row["features"][name] is not None]
            features[name] = {"observed": len(values), "missing": len(group) - len(values),
                              "zero": sum(value == 0 for value in values), "summary": five_number(values)}
        read_status = Counter(row["quality"]["readmission_status"] for row in group)
        death_status = Counter(row["quality"]["mortality_status"] for row in group)
        result[cohort] = {
            "index_episodes": len(group), "unique_people": len({row["subject_id"] for row in group}),
            "readmission_status_counts": {key: read_status[key] for key in (
                "positive", "no_observed_return", "competing_death", "unresolved")},
            "mortality_status_counts": {key: death_status[key] for key in (
                "positive", "no_linked_death", "unresolved")},
            "binary_label_counts": {name: {"positive": sum(row["labels"][name] == 1 for row in group),
                "negative": sum(row["labels"][name] == 0 for row in group),
                "unresolved": sum(row["labels"][name] is None for row in group)}
                for name in ("readmission", "mortality")},
            "features": features,
            "quality_counts_nonexclusive": {key: sum(bool(row["quality"][key]) for row in group)
                for key in ("no_observed_completed_prior_encounter", "no_observed_prior_nonempty_diagnosis_codes",
                            "index_condition_flags_add_to_prior", "ed_source_raw_below_proxy",
                            "ed_overlap_merge_changes_count")},
            "acuity_reason_counts": dict(Counter(row["quality"]["acuity_reason"] for row in group)),
            "split_counts": {part: {"indexes": sum(row["split"] == part for row in group),
                "people": len({row["subject_id"] for row in group if row["split"] == part})}
                for part in ("train", "test")},
        }
    return result


def verify_aggregates(aggregate, bridge_run):
    for name, bridge_name in COHORT_MAP.items():
        row = aggregate[name]
        if (row["index_episodes"], row["unique_people"]) != EXPECTED_COHORT[name]:
            raise ValueError("Frozen candidate cohort size differs")
        prior = read_json(bridge_run / ("03_" + bridge_name + ".json"))
        expected_return = prior["readmission"]["scenarios"][RETURN_SCENARIO]["label_counts"]
        expected_death = prior["mortality"]["scenarios"]["linked_death_main"]["status_counts"]
        if row["readmission_status_counts"] != expected_return:
            raise ValueError("Return labels differ from completed bridge")
        if row["mortality_status_counts"] != expected_death:
            raise ValueError("Mortality labels differ from completed bridge")
        for outcome in row["binary_label_counts"].values():
            if sum(outcome.values()) != row["index_episodes"]:
                raise ValueError("Binary label counts do not reconcile")
    if aggregate["main_3556"]["quality_counts_nonexclusive"]["ed_source_raw_below_proxy"] != 12:
        raise ValueError("Main ED discrepancy index count differs from completed audit")


def write_private_rows(run_dir, rows):
    directory = run_dir / "private"
    directory.mkdir(exist_ok=True)
    path = directory / "feature_label_rows.jsonl"
    temporary = path.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)
    return {"relative_path": path.relative_to(run_dir).as_posix(), "rows": len(rows),
            "sha256": digest(path), "local_only": True, "export_allowed": False}


def run(root, bridge_run, output_root, spec_path):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output_root / ("lace_" + stamp + "_" + uuid4().hex[:8])
    run_dir.mkdir(parents=True, exist_ok=False)
    spec = read_json(spec_path)
    status = {"version": VERSION, "run_id": run_dir.name, "status": "running", "started_utc": now(),
              "python": platform.python_version(), "below_normal_priority": low_priority(), "steps": [],
              "aggregate_only_terminal": True, "poe_scanned": False, "models_trained": False,
              "private_features_written": False, "spec_sha256": digest(spec_path),
              "source_sha256": {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
              "reference_sha256": {p.name: digest(p) for p in sorted(
                  Path(__file__).parent.parent.joinpath("01_reference").glob("*")) if p.is_file()}}
    write_json(run_dir / "run_status.json", status)
    def stage(name, started, output_name):
        event = {"stage": name, "time_utc": now(), "elapsed_seconds": round(perf_counter()-started, 2),
                 "output": output_name}
        status["steps"].append(event)
        with (run_dir / "steps.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event) + "\n")
        write_json(run_dir / "run_status.json", status)
        print(name + " completed", flush=True)
    try:
        started = perf_counter()
        if spec.get("version") != VERSION or spec.get("fit", {}).get("predictor_count") != 4:
            raise ValueError("Unexpected or unfrozen baseline specification")
        before, extra_before = data_metadata(root, "full"), additional_ed_metadata(root)
        status["inputs"], status["additional_ed_inputs"] = before, extra_before
        prior_status, statuses, _ = verify_bridge(bridge_run, before, extra_before)
        status["prior_bridge_run"] = prior_status["run_id"]
        by_subject, patients, indexes, core = load_core(root)
        if (len(indexes), len({i.subject_id for i in indexes})) != EXPECTED_COHORT["all_4237"]:
            raise ValueError("S1 candidate cohort differs from frozen audit")
        target = [i for i in indexes if i.admission_type == "OBSERVATION ADMIT"]
        if len(target) != EXPECTED_TARGET_N or set(statuses) != {i.hadm_id for i in target}:
            raise ValueError("Observation checkpoint does not align with candidate cohort")
        stage("01_source_checkpoint_and_core", started, "run_status.json")
        started = perf_counter()
        subjects = {i.subject_id for i in indexes}
        flags, code_counts, diagnosis_audit = scan_diagnosis_flags(root, by_subject, subjects)
        write_json(run_dir / "01_cci_diagnosis_source_audit.json", diagnosis_audit)
        stage("02_cci_diagnosis_scan", started, "01_cci_diagnosis_source_audit.json")
        started = perf_counter()
        transfer_path = _table(root, "hosp", "transfers")
        if transfer_path is None:
            raise ValueError("ED transfers source is unavailable")
        admissions = {a.hadm_id: a for group in by_subject.values() for a in group}
        events, ed_audit = _collect_transfers(transfer_path, subjects, admissions)
        write_json(run_dir / "02_ed_source_audit.json", ed_audit)
        stage("03_ed_transfer_scan", started, "02_ed_source_audit.json")
        started = perf_counter()
        rows = extract_rows(indexes, by_subject, patients, statuses, flags, code_counts, events)
        aggregate = aggregate_rows(rows)
        verify_aggregates(aggregate, bridge_run)
        status["private_features"] = write_private_rows(run_dir, rows)
        status["private_features_written"] = True
        write_json(run_dir / "03_cohort_feature_label_audit.json", {
            "cohorts": aggregate, "all_frozen_counts_matched": True,
            "feature_predictor_whitelist": ["L", "A", "C", "E"],
            "cci_availability": "Prior completed-discharge proxy only; coding storetime not independently observed",
            "zero_observed_cci_note": "No qualifying observed prior diagnosis yields zero coded burden, not verified absence of disease",
            "C_index_scope": "Retrospective sensitivity only; never substituted into primary C",
            "patient_rows_exported": False})
        stage("04_features_labels_and_split", started, "03_cohort_feature_label_audit.json")
        started = perf_counter()
        from lace_modeling import run_models
        model_result = run_models(rows, run_dir, spec)
        write_json(run_dir / "04_model_results.json", model_result)
        fitted = model_result.get("model_status_counts", {}).get("fitted", 0)
        requested = model_result.get("n_models_requested", 0)
        status.update(models_trained=fitted > 0, models_fitted_count=fitted,
                      models_requested_count=requested,
                      model_status_counts=model_result.get("model_status_counts", {}),
                      all_models_fitted=model_result.get("all_models_fitted") is True,
                      all_estimable_models_converged=model_result.get("all_estimable_models_converged") is True)
        if not (status["all_models_fitted"] and status["all_estimable_models_converged"]
                and requested > 0 and fitted == requested):
            raise ValueError("Requested baseline models were not all fitted and converged")
        stage("05_frozen_four_component_models", started, "04_model_results.json")
        if data_metadata(root, "full") != before or additional_ed_metadata(root) != extra_before:
            raise ValueError("A source file size or modification time changed during baseline run")
        if digest(spec_path) != status["spec_sha256"]:
            raise ValueError("Baseline specification changed during run")
        status.update(status="completed", exit_code=0, source_metadata_unchanged=True,
                      spec_unchanged=True)
    except Exception as error:
        status.update(status="failed", exit_code=1, error_type=type(error).__name__,
                      error_sites=[{"file": Path(f.filename).name, "line": f.lineno,
                                    "function": f.name} for f in extract_tb(error.__traceback__)])
        print("Baseline failed; inspect sanitized run status", flush=True)
    finally:
        status["ended_utc"] = now()
        status["outputs_sha256"] = {p.relative_to(run_dir).as_posix(): digest(p)
            for p in sorted(run_dir.rglob("*")) if p.is_file() and p.name != "run_status.json"}
        write_json(run_dir / "run_status.json", status)
        print("run_id=" + run_dir.name + " status=" + status["status"], flush=True)
    return status["exit_code"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--bridge-run", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--spec", type=Path,
                        default=Path(__file__).resolve().parent.parent / "02_protocol" / "analysis_spec.json")
    args = parser.parse_args()
    raise SystemExit(run(args.root.resolve(), args.bridge_run.resolve(),
                         args.output_root.resolve(), args.spec.resolve()))
