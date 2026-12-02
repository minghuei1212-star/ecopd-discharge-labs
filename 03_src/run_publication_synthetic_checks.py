"""Capture unittest output as UTF-8; safe stdout-only summary for Windows shells."""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import unittest

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(Path(__file__).parent), pattern='test_publication_validation.py')
    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    (args.output_dir/'publication_synthetic_tests.txt').write_text(log.getvalue(), encoding='utf-8')
    manifest = {'synthetic_only': True, 'tests_run': result.testsRun, 'failures': len(result.failures),
                'errors': len(result.errors), 'passed': result.wasSuccessful(),
                'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}}
    (args.output_dir/'publication_synthetic_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({key: manifest[key] for key in ['synthetic_only', 'tests_run', 'failures', 'errors', 'passed']}))
    raise SystemExit(0 if result.wasSuccessful() else 1)
