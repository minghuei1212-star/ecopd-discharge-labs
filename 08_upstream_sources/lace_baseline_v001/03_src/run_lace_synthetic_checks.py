"""Run fabricated-data LACE checks; no clinical data-root is accepted."""

from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import unittest


def main():
    source = Path(__file__).resolve().parent
    output = source.parent / "04_tests"
    output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suite = unittest.defaultTestLoader.discover(str(source), pattern="test_*.py")
    log = output / ("lace_synthetic_tests_" + stamp + ".txt")
    with log.open("w", encoding="utf-8") as stream:
        with redirect_stdout(stream), redirect_stderr(stream):
            result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    report = {
        "version": "lace_baseline_v001", "kind": "fabricated_data_only",
        "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(), "platform": platform.system(),
        "tests_run": result.testsRun, "failures": len(result.failures),
        "errors": len(result.errors), "successful": result.wasSuccessful(),
        "real_patient_sources_opened": False,
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(source.glob("*.py"))},
        "log": log.name,
    }
    (output / ("lace_synthetic_manifest_" + stamp + ".json")).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "source_sha256"}))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
