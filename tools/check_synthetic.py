"""Run the study's fabricated-data test suites, each in an isolated interpreter."""
import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    suites = sorted({path.parent for path in root.rglob("test_*.py") if ".venv" not in path.parts})
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
    for name in ("ECOPD_MIMIC_ROOT", "ECOPD_PUBLICATION_RUN", "ECOPD_SUPPLEMENT_DIR", "ECOPD_TAILS_CSV"):
        environment.pop(name, None)
    for suite in suites:
        print(f"Running {suite.relative_to(root)}", flush=True)
        subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "discover", "-s", str(suite), "-p", "test_*.py"],
            cwd=root, env=environment, check=True,
        )
    print(f"All {len(suites)} fabricated-data suites passed.")


if __name__ == "__main__":
    main()
