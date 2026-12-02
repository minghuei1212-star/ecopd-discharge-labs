"""Cross-platform captured unittest runner; never emits clinical rows."""
import argparse
import io
import json
from pathlib import Path
import unittest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(Path(__file__).parent), pattern='test_publication_cohort.py')
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'cohort_synthetic_tests.txt').write_text(stream.getvalue(), encoding='utf-8')
    manifest = {'data_source_kind': 'synthetic_only', 'tests_run': result.testsRun, 'failures': len(result.failures),
                'errors': len(result.errors), 'all_passed': result.wasSuccessful(), 'clinical_rows_used': False}
    (args.output / 'cohort_synthetic_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(manifest), flush=True)
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
