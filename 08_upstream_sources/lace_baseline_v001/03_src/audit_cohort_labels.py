"""Bridge a verified POE full audit to cohort/label/time summaries.

Only aggregate results may leave GO16. The private status checkpoint contains
encounter keys and must stay on the authorized local device.
"""

import argparse
import os
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter
from traceback import extract_tb
from uuid import uuid4

from coverage_core import load_core
from coverage_ed import audit_ed
from death_rules import audit_death
from poe_orders import audit_poe
from readmit_rules import audit_readmission
from run_obs_status import data_metadata, low_priority


VERSION = "cohort_label_bridge_v001"
SCENARIO = "non_observation_returns_edge_unknown"
TARGET_TYPE = "OBSERVATION ADMIT"
LABELS = ("positive", "no_observed_return", "competing_death", "unresolved")
EXPECTED_CORE = (4237, 2307, 874, 650)
def read_expected_poe():
    """Read the fixed four-way order adjudication from the trusted private pin."""
    location = os.environ.get("ECOPD_POE_COUNTS")
    if not location:
        raise ValueError("Set ECOPD_POE_COUNTS to the independently frozen order-count JSON")
    values = json.loads(Path(location).read_text(encoding="utf-8-sig"))["status_counts"]
    categories = {"inpatient_order_supported", "confirmed_observation_only", "unknown", "conflict"}
    if set(values) != categories or any(type(n) is not int or n < 0 for n in values.values()):
        raise ValueError("Invalid fixed order-count JSON")
    if sum(values.values()) != EXPECTED_CORE[2]:
        raise ValueError("Fixed order-count total differs")
    return values


REQUIRED_FULL_FILES = ("01_target.json", "02_poe_evidence.json",
                       "03_supporting_evidence.json", "04_fixed_outcome_impact.json")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, payload):
    temporary = Path(path).with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2)
                         + "\n", encoding="utf-8")
    temporary.replace(path)


def additional_ed_metadata(root):
    """Record any optional standalone ED file accessed by audit_ed as well."""
    result = {}
    for suffix in (".csv.gz", ".csv"):
        path = root / "ed" / ("edstays" + suffix)
        if path.is_file():
            stat = path.stat()
            result["ed/" + path.name] = {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return result


def verify_prior(full_run, current_inputs):
    """Verify all committed original output bytes, with no patient row access."""
    status = read_json(full_run / "run_status.json")
    if not (status.get("status") == "completed" and status.get("exit_code") == 0
            and status.get("source_metadata_unchanged") is True
            and status.get("full_poe_scanned") is True and status.get("mode") == "full"):
        raise ValueError("Original full audit is not verified complete")
    if status.get("inputs") != current_inputs:
        raise ValueError("Current source metadata differs from original full audit")
    committed = status.get("outputs_sha256", {})
    if any(name not in committed for name in REQUIRED_FULL_FILES):
        raise ValueError("Original full audit is missing required committed outputs")
    for name, expected in committed.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Invalid original output path")
        if digest(full_run / relative) != expected:
            raise ValueError("Original full output hash mismatch")
    source = Path(__file__).resolve().parent
    for name, expected in status.get("source_sha256", {}).items():
        relative = Path(name)
        if relative.name != name or not (source / relative).is_file():
            raise ValueError("Original source module is unavailable for verification")
        if digest(source / relative) != expected:
            raise ValueError("Original source module hash mismatch")
    return status, {name: read_json(full_run / name) for name in REQUIRED_FULL_FILES}


def assert_counts(actual, expected, message):
    if {key: actual.get(key, 0) for key in LABELS} != {
            key: expected.get(key, 0) for key in LABELS}:
        raise ValueError(message)


def five_number(values):
    ordered = sorted(values)
    if not ordered:
        return {"n": 0, "min": None, "q25": None, "median": None, "q75": None, "max": None}
    def quantile(q):
        offset = (len(ordered) - 1) * q
        left = int(offset)
        right = min(left + 1, len(ordered) - 1)
        return ordered[left] + (ordered[right] - ordered[left]) * (offset - left)
    return {"n": len(ordered), "min": ordered[0], "q25": quantile(.25),
            "median": quantile(.5), "q75": quantile(.75), "max": ordered[-1]}


def audit_lace_time(indexes):
    flags = Counter()
    days, hours = [], []
    admission_types = Counter()
    for index in indexes:
        admission_types[index.admission_type or "(missing)"] += 1
        if index.admittime is None or index.dischtime is None or index.dischtime < index.admittime:
            flags["invalid_index_admission_or_discharge"] += 1
        else:
            days.append((index.dischtime.date() - index.admittime.date()).days + 1)
            hours.append((index.dischtime - index.admittime).total_seconds() / 3600)
        if index.edregtime is None:
            flags["edregtime_missing"] += 1
        else:
            flags["edregtime_present"] += 1
            if index.admittime is not None and index.edregtime > index.admittime:
                flags["edregtime_after_admittime"] += 1
            if index.dischtime is not None and index.edregtime > index.dischtime:
                flags["edregtime_after_dischtime"] += 1
        if index.edouttime is None:
            flags["edouttime_missing"] += 1
        else:
            flags["edouttime_present"] += 1
            if index.edregtime is None:
                flags["edouttime_present_without_edregtime"] += 1
            elif index.edouttime < index.edregtime:
                flags["edouttime_before_edregtime"] += 1
            if index.dischtime is not None and index.edouttime > index.dischtime:
                flags["edouttime_after_dischtime"] += 1
    return {
        "index_episodes": len(indexes),
        "L": {"inclusive_calendar_days": five_number(days), "elapsed_hours": five_number(hours),
              "anchor": "Original EHR admittime to dischtime; conversion-order time does not replace admittime."},
        "A": {"admission_type_counts": dict(admission_types), "ed_time_flags_nonexclusive": dict(flags),
              "binary_mapping": "Not performed. MIMIC admission_type and ED evidence require an explicit research mapping."},
        "C": {"real_cci_computed": False, "diagnosis_available_by_discharge_verified": False,
              "status": "True CCI algorithm, ICD mapping, prior-year window and availability evidence remain to be specified. No CCI values invented."},
        "E": {"status": "Separate aggregate source/history audit for base and supported-addback cohorts.",
              "availability_note": "Transfers have event times without an independent storetime; event timestamps alone do not establish prospective EHR availability or continuous institutional/cross-hospital history coverage. Source unavailability is not zero utilization.",
              "history_bucket_note": "coverage_ed's 2011-2019 approximate buckets describe a standalone ED release-window sensitivity, not precise transfers coverage and not an index exclusion rule."},
        "prediction_time": "index discharge",
    }


def write_private_checkpoint(run_dir, statuses):
    folder = run_dir / "private"
    folder.mkdir()
    path = folder / "observation_admit_status.csv"
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("hadm_id", "status"))
        writer.writerows(sorted(statuses.items()))
    temporary.replace(path)
    return {"relative_path": path.relative_to(run_dir).as_posix(), "rows": len(statuses),
            "sha256": digest(path), "local_only": True, "export_allowed": False,
            "reuse_requires_completed_unchanged_run": True,
            "columns": ["hadm_id", "status"]}


def run(root, full_run, output_root):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output_root / ("cohort_labels_" + stamp + "_" + uuid4().hex[:8])
    run_dir.mkdir(parents=True, exist_ok=False)
    status = {"version": VERSION, "run_id": run_dir.name, "status": "running",
              "started_utc": now(), "python": platform.python_version(), "steps": [],
              "below_normal_priority": low_priority(), "models_trained": False,
              "aggregate_only_terminal": True, "private_checkpoint_written": False,
              "source_sha256": {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))}}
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
        before = data_metadata(root, "full")
        status["inputs"] = before
        extra_before = additional_ed_metadata(root)
        status["additional_ed_inputs"] = extra_before
        prior_status, prior = verify_prior(full_run, before)
        status["prior_full_run"] = prior_status["run_id"]
        by_subject, patients, indexes, core = load_core(root)
        target = [i for i in indexes if i.admission_type == TARGET_TYPE]
        sizes = (len(indexes), len({i.subject_id for i in indexes}), len(target),
                 len({i.subject_id for i in target}))
        p = prior["01_target.json"]
        prior_sizes = (p["index_candidates"], p["index_people"], p["target_indexes"], p["target_people"])
        if sizes != EXPECTED_CORE or sizes != prior_sizes:
            raise ValueError("Core cohort alignment differs from original full audit")
        write_json(run_dir / "01_core_alignment.json", {"index_candidates": sizes[0],
                   "index_people": sizes[1], "target_indexes": sizes[2], "target_people": sizes[3],
                   "matches_original_full": True})
        stage("01_core_alignment", started, "01_core_alignment.json")
        started = perf_counter()
        statuses, poe = audit_poe(root, target)
        expected_poe = read_expected_poe()
        if poe["status_counts"] != expected_poe or poe["status_counts"] != prior["02_poe_evidence.json"]["status_counts"]:
            raise ValueError("POE status counts differ from original full audit")
        if set(statuses) != {i.hadm_id for i in target}:
            raise ValueError("POE checkpoint target alignment differs")
        observed_status_counts = Counter(statuses.values())
        if (set(observed_status_counts) - set(expected_poe)
                or any(observed_status_counts[key] != value for key, value in expected_poe.items())):
            raise ValueError("POE private checkpoint counts differ from aggregate")
        status["private_checkpoint"] = write_private_checkpoint(run_dir, statuses)
        status["private_checkpoint_written"] = True
        write_json(run_dir / "02_poe_checkpoint_audit.json", {"status_counts": poe["status_counts"],
                   "matches_original_full": True, "checkpoint": status["private_checkpoint"],
                   "evidence_scope": poe["scope"]})
        stage("02_poe_checkpoint", started, "02_poe_checkpoint_audit.json")
        base = [i for i in indexes if i.admission_type and "OBSERVATION" not in i.admission_type]
        supported = [i for i in target if statuses[i.hadm_id] == "inpatient_order_supported"]
        groups = {"base_non_observation": base, "base_plus_supported": base + supported,
                  "all_s1_candidates": indexes, "supported_observation_admit_only": supported}
        impact = prior["04_fixed_outcome_impact.json"]
        if impact["fixed_outcome_rule"] != SCENARIO:
            raise ValueError("Fixed return scenario differs")
        expected = {"base_non_observation": impact["base_non_observation_indexes"],
                    "base_plus_supported": impact["base_plus_target_with_documented_inpatient_order"],
                    "all_s1_candidates": impact["all_4237_index_sensitivity_from_previous_audit"],
                    "supported_observation_admit_only": impact["target_with_documented_inpatient_order"]}
        summaries = {}
        for name, group in groups.items():
            started = perf_counter()
            readmission = audit_readmission(by_subject, patients, group)
            fixed = readmission["scenarios"][SCENARIO]["label_counts"]
            assert_counts(fixed, expected[name], "Fixed return labels differ from original full audit")
            if sum(fixed.values()) != len(group):
                raise ValueError("Fixed return counts do not reconcile")
            deaths = audit_death(by_subject, patients, group)
            for scenario in deaths["scenarios"].values():
                if sum(scenario["status_counts"].values()) != len(group):
                    raise ValueError("Death counts do not reconcile")
            payload = {"cohort": name, "index_episodes": len(group),
                       "unique_people": len({i.subject_id for i in group}),
                       "fixed_return_scenario": SCENARIO, "matches_original_full_return_counts": True,
                       "readmission": readmission, "mortality": deaths,
                       "lace_availability": audit_lace_time(group)}
            filename = "03_" + name + ".json"
            write_json(run_dir / filename, payload)
            summaries[name] = {"index_episodes": len(group), "unique_people": payload["unique_people"],
                               "fixed_return_counts": dict(fixed),
                               "death_main_counts": deaths["scenarios"]["linked_death_main"]["status_counts"]}
            stage("03_labels_" + name, started, filename)
        for name in ("base_non_observation", "base_plus_supported"):
            started = perf_counter()
            ed = audit_ed(root, by_subject, patients, groups[name])
            if ed["index_history"]["index_episodes"] != len(groups[name]):
                raise ValueError("ED audit denominator mismatch")
            ed["bridge_notes"] = {
                "transfers_availability": "No independent storetime is available; event chronology does not by itself prove prospective EHR availability.",
                "standalone_window_buckets": "Hard-coded 2011-2019 approximate standalone-release sensitivity only. It is not a verified transfers observation window and does not exclude any index.",
                "missing_source_policy": "Unavailable source or uncertain chronology remains missing/unknown; never converted to zero observed utilization.",
                "continuous_coverage": "Earlier institutional contact is descriptive evidence, not proof of continuous or cross-hospital coverage."}
            filename = "04_ed_" + name + ".json"
            write_json(run_dir / filename, ed)
            stage("04_ed_" + name, started, filename)
        write_json(run_dir / "05_summary.json", {"cohorts": summaries,
                   "interpretation": "Observed institutional outcomes; no planned-readmission adjudication or complete vital-registry capture claim.",
                   "cci_ready": False, "models_trained": False,
                   "private_checkpoint": status["private_checkpoint"]})
        if data_metadata(root, "full") != before:
            raise ValueError("A source file size or modification time changed during the audit")
        if additional_ed_metadata(root) != extra_before:
            raise ValueError("An optional ED source file changed during the audit")
        status.update(status="completed", exit_code=0, source_metadata_unchanged=True)
    except Exception as error:
        status.update(status="failed", exit_code=1, error_type=type(error).__name__,
                      error_sites=[{"file": Path(f.filename).name, "line": f.lineno, "function": f.name}
                                   for f in extract_tb(error.__traceback__)])
        print("bridge failed; inspect sanitized run status", flush=True)
    finally:
        status["ended_utc"] = now()
        status["outputs_sha256"] = {p.relative_to(run_dir).as_posix(): digest(p)
                                    for p in sorted(run_dir.rglob("*"))
                                    if p.is_file() and p.name != "run_status.json"}
        write_json(run_dir / "run_status.json", status)
        print("run_id=" + run_dir.name + " status=" + status["status"], flush=True)
    return status["exit_code"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--full-run", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(run(args.root.resolve(), args.full_run.resolve(), args.output_root.resolve()))
