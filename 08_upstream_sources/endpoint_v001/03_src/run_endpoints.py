"""Run provisional ECOPD endpoint sensitivities on GO16 and write aggregates only."""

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


VERSION = "endpoint_v001"
TABLES = ("admissions.csv.gz", "patients.csv.gz", "diagnoses_icd.csv.gz")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    partial = path.with_suffix(".json.tmp")
    partial.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)


def files_metadata(paths):
    return {
        path.name: {"size_bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
        for path in paths
    }


def baseline_info(prior, current_metadata):
    status = read_json(prior / "run_status.json")
    if status["status"] != "completed" or status["exit_code"] != 0 or not status["source_metadata_unchanged"]:
        raise ValueError("The supplied coverage run did not pass.")
    for name in ("01_cohort.json", "02_followup.json", "03_ed_capture.json"):
        if sha(prior / name) != status["outputs_sha256"][name]:
            raise ValueError("Prior coverage artifact checksum mismatch.")
    baseline_metadata = {
        name.replace("\\", "/").split("/")[-1]: value for name, value in status["inputs"].items()
    }
    if any(current_metadata[name] != baseline_metadata.get(name) for name in TABLES):
        raise ValueError("Data source metadata differ from the prior coverage run.")
    cohort = read_json(prior / "01_cohort.json")
    return {
        "run_id": status["run_id"],
        "run_status_sha256": sha(prior / "run_status.json"),
        "reference_index_admissions": cohort["s1_candidate_live_index_admissions"],
        "reference_people": cohort["s1_candidate_unique_patients"],
        "source_metadata_matches": True,
        "source_artifact_sha256": {
            name: status["outputs_sha256"][name]
            for name in ("01_cohort.json", "02_followup.json", "03_ed_capture.json")
        },
    }


def run(source, output, prior):
    from coverage_core import load_core
    from death_rules import audit_death
    from readmit_rules import audit_readmission

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output / f"ecopd_endpoints_{stamp}_{uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    status = {
        "version": VERSION, "run_id": run_dir.name, "status": "running", "started_utc": now(),
        "host": socket.gethostname(), "python": platform.python_version(),
        "source_root": str(source), "previous_coverage_run_path": str(prior),
        "steps": [], "scope": "Provisional endpoint and follow-up sensitivity, not formally locked",
        "patient_rows_written": False, "formal_labels_written": False,
        "protocol_locked": False, "models_trained": False,
        "ed_source_rescanned": False,
        "source_sha256": {
            path.name: sha(path) for path in sorted(Path(__file__).resolve().parent.glob("*.py"))
        },
    }
    write_json(run_dir / "run_status.json", status)
    paths = [source / "hosp" / name for name in TABLES]

    def stage(name, start, filename):
        entry = {"stage": name, "time_utc": now(), "elapsed_seconds": round(perf_counter() - start, 2),
                 "status": "completed", "output": filename}
        status["steps"].append(entry)
        with (run_dir / "steps.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
        print(f"{name} completed ({entry['elapsed_seconds']} s)", flush=True)

    try:
        start = perf_counter()
        before = files_metadata(paths)
        status["inputs"] = before
        status["baseline"] = baseline_info(prior, before)
        stage("00_prior_integrity", start, None)

        start = perf_counter()
        print("01_index_alignment started", flush=True)
        by_subject, patients, indexes, audit = load_core(source)
        if (len(indexes) != status["baseline"]["reference_index_admissions"]
                or audit["s1_candidate_unique_patients"] != status["baseline"]["reference_people"]):
            raise ValueError("Index denominator differs from the prior coverage audit.")
        if audit["source_anomalies"].get("invalid_dod", 0):
            raise ValueError("Invalid DOD source strings require review before evaluating absent DOD.")
        write_json(run_dir / "01_index_alignment.json", {
            "n_index_admissions": len(indexes), "n_people": audit["s1_candidate_unique_patients"],
            "index_admission_types": audit["s1_candidate_admission_types"],
            "index_hospice_discharge_location": audit["s1_candidate_hospice_discharge_location"],
            "same_source_and_denominator": True, "source_anomalies": audit["source_anomalies"],
        })
        stage("01_index_alignment", start, "01_index_alignment.json")

        start = perf_counter()
        readmission = audit_readmission(by_subject, patients, indexes)
        write_json(run_dir / "02_readmission_sensitivity.json", readmission)
        stage("02_readmission_sensitivity", start, "02_readmission_sensitivity.json")

        start = perf_counter()
        death = audit_death(by_subject, patients, indexes)
        write_json(run_dir / "03_death_sensitivity.json", death)
        stage("03_death_sensitivity", start, "03_death_sensitivity.json")
        if before != files_metadata(paths):
            raise ValueError("A data source changed while scanning.")
        status.update(status="completed", exit_code=0, source_metadata_unchanged=True)
    except Exception as error:
        status.update(status="failed", exit_code=1, error_type=type(error).__name__,
                      error_sites=[
                          {"file": Path(frame.filename).name, "function": frame.name, "line": frame.lineno}
                          for frame in extract_tb(error.__traceback__)
                      ])
        print(f"endpoint audit failed: {type(error).__name__}; inspect run status", flush=True)
    finally:
        status["ended_utc"] = now()
        status["outputs_sha256"] = {
            path.name: sha(path) for path in sorted(run_dir.iterdir())
            if path.is_file() and path.name != "run_status.json"
        }
        write_json(run_dir / "run_status.json", status)
        print(f"run_dir={run_dir} status={status['status']}", flush=True)
    return status["exit_code"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--coverage-run", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(run(args.root.resolve(), args.output_root.resolve(), args.coverage_run.resolve()))
