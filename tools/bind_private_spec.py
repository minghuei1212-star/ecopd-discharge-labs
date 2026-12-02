"""Bind the public analysis templates to a completed controlled enrichment run."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_new(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def bind(cohort_run, private_dir):
    private_dir = private_dir.resolve()
    if private_dir.is_relative_to(ROOT):
        raise ValueError("Choose an output directory outside the release tree.")
    status = read(cohort_run / "run_status.json")
    if status.get("status") != "completed" or status.get("exit_code") != 0:
        raise ValueError("The enrichment run did not complete successfully.")
    row_path = "private/enriched_training_rows.jsonl"
    fingerprint = digest(cohort_run / row_path)
    if (status["outputs_sha256"].get(row_path) != fingerprint
            or status.get("enriched_training_rows_sha256") != fingerprint):
        raise ValueError("Enriched input disagrees with its producing run manifest.")
    spec = read(ROOT / "02_protocol/publication_analysis_spec.template.json")
    if status.get("original_training_rows") != spec["expected_training_source_rows"]:
        raise ValueError("Unexpected source cohort size.")
    plan = read(ROOT / "06_release/reference_fit_plan.template.json")
    declared_sources = {p.name: digest(p) for p in (ROOT / "03_src").glob("*.py")}
    if plan["expected_analysis_source_sha256"] != declared_sources:
        raise ValueError("The tagged model code does not match the release source fingerprints.")
    spec["expected_enriched_training_sha256"] = fingerprint
    plan["expected_enriched_training_sha256"] = fingerprint
    private_dir.mkdir(parents=True, exist_ok=True)
    spec_path = private_dir / "publication_analysis_spec.json"
    plan_path = private_dir / "reference_fit_plan.json"
    if spec_path.exists() or plan_path.exists():
        raise FileExistsError("Use a new directory for the two private specifications.")
    write_new(spec_path, spec)
    plan["expected_analysis_spec_sha256"] = digest(spec_path)
    write_new(plan_path, plan)
    print("Bound the analysis and reference-model specifications to the controlled enrichment run.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-run", required=True, type=Path)
    parser.add_argument("--private-dir", required=True, type=Path)
    args = parser.parse_args()
    bind(args.cohort_run, args.private_dir)
