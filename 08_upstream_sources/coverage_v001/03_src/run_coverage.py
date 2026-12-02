"""Audit ED and 30-day follow-up capture locally, writing aggregate artifacts only."""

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


VERSION = "coverage_v001"
INPUT_NAMES = ("admissions", "patients", "diagnoses_icd", "transfers")
SOURCE_REFERENCES = [
    "https://physionet.org/content/mimiciv/3.1/",
    "https://physionet.org/content/mimic-iv-ed/2.2/",
    "https://mimic.mit.edu/docs/iv/modules/hosp/transfers.html",
    "https://mimic.mit.edu/docs/iv/modules/hosp/admissions.html",
    "https://mimic.mit.edu/docs/iv/modules/hosp/patients/",
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC2845681/",
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC12067426/",
    "https://www.cms.gov/medicare/quality/value-based-programs/hospital-readmissions",
]


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path, data):
    part = path.with_suffix(".json.tmp")
    part.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    part.replace(path)


def find_table(root, module, name):
    paths = [root / module / (name + extension) for extension in (".csv.gz", ".csv")]
    found = [path for path in paths if path.is_file()]
    if len(found) != 1:
        raise ValueError(f"Expected exactly one local {module}/{name} table")
    return found[0]


def input_metadata(paths):
    return {
        str(path): {"size_bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
        for path in paths
    }


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root, out, edstays_path=None):
    from coverage_core import audit_followup, load_core
    from coverage_ed import audit_ed

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = out / f"ecopd_capture_{stamp}_{uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    files = [find_table(root, "hosp", name) for name in INPUT_NAMES]
    if edstays_path is None:
        candidates = [root / "ed" / f"edstays{suffix}" for suffix in (".csv.gz", ".csv")]
        found = [path for path in candidates if path.is_file()]
        if len(found) > 1:
            raise ValueError("Multiple local edstays tables; specify the intended one")
        if found:
            edstays_path = found[0]
    if edstays_path is not None:
        if not edstays_path.is_file():
            raise ValueError("Specified optional edstays file was not found")
        files.append(edstays_path)
    start_metadata = input_metadata(files)
    status = {
        "version": VERSION, "status": "running", "started_utc": now(),
        "run_id": run_dir.name, "host": socket.gethostname(), "python": platform.python_version(),
        "declared_source": "MIMIC-IV v3.1 (local release path; no patient-level export)",
        "source_root": str(root), "inputs": start_metadata,
        "source_references": SOURCE_REFERENCES, "optional_ed_module": edstays_path is not None,
        "models_trained": False, "formal_phenotype_or_labels_locked": False,
        "patient_rows_written": False, "steps": [],
        "source_code_sha256": {
            path.name: hash_file(path) for path in sorted(Path(__file__).resolve().parent.glob("*.py"))
        },
    }
    write_json(run_dir / "run_status.json", status)

    def event(stage, elapsed, file):
        row = {"stage": stage, "status": "completed", "time_utc": now(),
               "elapsed_seconds": round(perf_counter() - elapsed, 2), "artifact": file}
        status["steps"].append(row)
        with (run_dir / "steps.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{stage} completed ({row['elapsed_seconds']} s)", flush=True)

    try:
        start = perf_counter()
        print("01_cohort started", flush=True)
        by_subject, patients, indexes, cohort_audit = load_core(root)
        write_json(run_dir / "01_cohort.json", cohort_audit)
        event("01_cohort", start, "01_cohort.json")

        start = perf_counter()
        print("02_followup started", flush=True)
        followup = audit_followup(by_subject, patients, indexes)
        write_json(run_dir / "02_followup.json", followup)
        event("02_followup", start, "02_followup.json")

        start = perf_counter()
        print("03_ed_capture started", flush=True)
        ed = audit_ed(root, by_subject, patients, indexes, edstays_path=edstays_path)
        write_json(run_dir / "03_ed_capture.json", ed)
        event("03_ed_capture", start, "03_ed_capture.json")

        if input_metadata(files) != start_metadata:
            raise RuntimeError("One or more data sources changed while scanning")
        status.update(status="completed", exit_code=0, source_metadata_unchanged=True)
    except Exception as exc:
        status.update(status="failed", exit_code=1, error_type=type(exc).__name__, error_sites=[
            {"file": Path(frame.filename).name, "line": frame.lineno, "function": frame.name}
            for frame in extract_tb(exc.__traceback__)
        ])
        print(f"audit failed: {type(exc).__name__}; inspect last completed stage", flush=True)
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
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--edstays", type=Path)
    args = parser.parse_args()
    raise SystemExit(run(args.root.resolve(), args.output_root.resolve(), args.edstays))
