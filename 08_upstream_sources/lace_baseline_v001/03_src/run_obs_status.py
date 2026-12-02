"""Audit OBSERVATION ADMIT on GO16 with no encounter-level output."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import socket
from time import perf_counter
from traceback import extract_tb
from uuid import uuid4

from coverage_core import csv_source, load_core
from obs_evidence import audit_evidence
from poe_orders import _category_details, audit_poe
from readmit_rules import audit_readmission


VERSION = "obs_status_v002"
TARGET = "OBSERVATION ADMIT"
SCENARIO = "non_observation_returns_edge_unknown"
CORE = ("admissions", "patients", "diagnoses_icd")
PROXY = ("transfers", "drgcodes", "hcpcsevents")
COUNTS = ("positive", "no_observed_return", "competing_death", "unresolved")
SOURCES = (
    "https://mimic.mit.edu/docs/iv/modules/hosp/poe.html",
    "https://mimic.mit.edu/docs/iv/modules/hosp/poe_detail.html",
    "https://mimic.mit.edu/docs/iv/modules/hosp/transfers.html",
    "https://mimic.mit.edu/docs/iv/modules/hosp/drgcodes.html",
    "https://mimic.mit.edu/docs/iv/modules/hosp/hcpcsevents.html",
    "https://www.medicare.gov/coverage/inpatient-hospital-care/inpatient-outpatient-status",
)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, payload):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def low_priority():
    if platform.system() != "Windows":
        return False
    from ctypes import WinDLL, wintypes
    kernel = WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.SetPriorityClass.restype = wintypes.BOOL
    return bool(kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000))


def data_metadata(root, mode):
    names = [*CORE, *PROXY, "poe_detail"]
    if mode == "full":
        names.append("poe")
    metadata = {}
    for name in names:
        try:
            path = csv_source(root, name)
        except FileNotFoundError:
            if name in CORE:
                raise
            continue
        stat = path.stat()
        metadata[path.name] = {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return metadata


def baseline(path, metadata):
    status = read_json(path / "run_status.json")
    if status["status"] != "completed" or status["exit_code"] != 0 or not status["source_metadata_unchanged"]:
        raise ValueError("The selected endpoint baseline is not complete")
    for name in ("01_index_alignment.json", "02_readmission_sensitivity.json"):
        if hash_file(path / name) != status["outputs_sha256"][name]:
            raise ValueError("Endpoint baseline hash differs")
    if any(metadata.get(name) != entry for name, entry in status["inputs"].items()):
        raise ValueError("Core input size/time differs from the endpoint run")
    index = read_json(path / "01_index_alignment.json")
    sensitivity = read_json(path / "02_readmission_sensitivity.json")
    return status["run_id"], index, sensitivity["scenarios"][SCENARIO]


def detail_preflight(root, target):
    try:
        path = csv_source(root, "poe_detail")
    except FileNotFoundError:
        return {"status": "detail_source_unavailable", "linked_to_target_encounter": False}
    subjects = {index.subject_id for index in target}
    detail, counts = _category_details(path, subjects)
    return {
        "status": "target_subject_detail_probe_completed",
        "target_people": len(subjects),
        "target_people_with_any_admit_category": len({key[2] for key in detail}),
        "unique_order_keys_among_target_people": len(detail),
        "admit_category_rows_among_target_people": dict(counts),
        "linked_to_target_encounter": False,
        "interpretation": "Subject-level source signal; these orders may refer to other admissions. "
                          "POE order and encounter linkage is required before any adjudication.",
    }


def add_counts(left, right):
    return {key: left.get(key, 0) + right.get(key, 0) for key in COUNTS}


def outcome_comparison(by_subject, patients, target, prior, statuses=None):
    nonobs = prior["non_observation_index"]
    all_candidates = prior["label_counts"]
    target_counts = audit_readmission(by_subject, patients, target)["scenarios"][SCENARIO]["label_counts"]
    if sum(target_counts.values()) != len(target):
        raise AssertionError("Target outcome count mismatch")
    comparison = {
        "fixed_outcome_rule": SCENARIO,
        "base_non_observation_indexes": nonobs,
        "target_observation_admit_indexes": target_counts,
        "base_plus_all_target_indexes_sensitivity": add_counts(nonobs, target_counts),
        "all_4237_index_sensitivity_from_previous_audit": all_candidates,
    }
    if statuses is not None:
        confirmed = [item for item in target if statuses.get(item.hadm_id) == "inpatient_order_supported"]
        confirmed_counts = (
            audit_readmission(by_subject, patients, confirmed)["scenarios"][SCENARIO]["label_counts"]
            if confirmed else dict.fromkeys(COUNTS, 0)
        )
        comparison.update(
            target_with_documented_inpatient_order=confirmed_counts,
            base_plus_target_with_documented_inpatient_order=add_counts(nonobs, confirmed_counts),
        )
    return comparison


def run(root, prior_dir, output, mode):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output / f"obs_status_{mode}_{stamp}_{uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    status = {
        "version": VERSION, "mode": mode, "run_id": run_dir.name, "status": "running",
        "started_utc": now(), "host": socket.gethostname(), "python": platform.python_version(),
        "below_normal_priority": low_priority(), "steps": [], "source_references": SOURCES,
        "patient_rows_written": False, "models_trained": False, "protocol_locked": False,
        "full_poe_scanned": False, "source_sha256": {
            path.name: hash_file(path) for path in sorted(Path(__file__).resolve().parent.glob("*.py"))
        },
    }
    write_json(run_dir / "run_status.json", status)

    def stage(name, started, output_name):
        step = {"stage": name, "time_utc": now(), "elapsed_seconds": round(perf_counter()-started, 2),
                "output": output_name}
        status["steps"].append(step)
        with (run_dir / "steps.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(step, ensure_ascii=False) + "\n")
        print(f"{name} completed ({step['elapsed_seconds']} s)", flush=True)

    try:
        started = perf_counter()
        before = data_metadata(root, mode)
        status["inputs"] = before
        prior_id, prev, prev_rule = baseline(prior_dir, before)
        status["prior_endpoint_run"] = prior_id
        by_subject, patients, indexes, audit = load_core(root)
        target = [index for index in indexes if index.admission_type == TARGET]
        if (len(indexes), audit["s1_candidate_unique_patients"], len(target)) != (
            prev["n_index_admissions"], prev["n_people"], prev["index_admission_types"][TARGET]
        ):
            raise ValueError("Target source and prior cohort counts do not match")
        write_json(run_dir / "01_target.json", {
            "index_candidates": len(indexes), "index_people": audit["s1_candidate_unique_patients"],
            "target_admission_type": TARGET, "target_indexes": len(target),
            "target_people": len({item.subject_id for item in target}),
        })
        stage("01_target_alignment", started, "01_target.json")

        started = perf_counter()
        if mode == "full":
            print("02_linked_poe started", flush=True)
            statuses, order_result = audit_poe(root, target)
            status["full_poe_scanned"] = all(
                order_result.get("sources", {}).get(name, {}).get("available", False)
                for name in ("poe", "poe_detail")
            )
        else:
            statuses, order_result = None, detail_preflight(root, target)
        write_json(run_dir / "02_poe_evidence.json", order_result)
        stage("02_poe_evidence", started, "02_poe_evidence.json")

        started = perf_counter()
        proxies = audit_evidence(root, target, direct_status=statuses)
        if statuses is None:
            proxies.pop("adjudication_counts", None)
            proxies.pop("direct_evidence_conflicts_subset_of_unknown", None)
        proxies["direct_adjudication_performed"] = status["full_poe_scanned"]
        write_json(run_dir / "03_supporting_evidence.json", proxies)
        stage("03_supporting_evidence", started, "03_supporting_evidence.json")

        started = perf_counter()
        impact = outcome_comparison(by_subject, patients, target, prev_rule,
                                    statuses if status["full_poe_scanned"] else None)
        write_json(run_dir / "04_fixed_outcome_impact.json", impact)
        stage("04_fixed_outcome_impact", started, "04_fixed_outcome_impact.json")
        if data_metadata(root, mode) != before:
            raise ValueError("A source file size or modification time changed during the audit")
        status.update(status="completed", source_metadata_unchanged=True, exit_code=0)
    except Exception as error:
        status.update(status="failed", error_type=type(error).__name__, exit_code=1, error_sites=[
            {"file": Path(frame.filename).name, "line": frame.lineno, "function": frame.name}
            for frame in extract_tb(error.__traceback__)
        ])
        print(f"audit failed: {type(error).__name__}; inspect run status", flush=True)
    finally:
        status["ended_utc"] = now()
        status["outputs_sha256"] = {
            path.name: hash_file(path) for path in sorted(run_dir.iterdir())
            if path.is_file() and path.name != "run_status.json"
        }
        write_json(run_dir / "run_status.json", status)
        print(f"run_dir={run_dir} status={status['status']}", flush=True)
    return status["exit_code"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--endpoint-run", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--mode", choices=("preflight", "full"), default="preflight")
    args = parser.parse_args()
    raise SystemExit(run(args.root.resolve(), args.endpoint_run.resolve(), args.output_root.resolve(), args.mode))
