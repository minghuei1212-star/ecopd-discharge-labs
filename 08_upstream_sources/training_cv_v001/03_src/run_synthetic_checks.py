"""Capture meaningful unit/integration checks; no clinical source loaded."""
import contextlib,hashlib,io,json,platform,unittest
from datetime import datetime,timezone
from pathlib import Path

if __name__=='__main__':
    src=Path(__file__).resolve().parent;out=src.parent/'04_results';out.mkdir(exist_ok=True)
    suite=unittest.TestLoader().discover(str(src),pattern='test_cv*.py');stream=io.StringIO()
    with contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream):result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    text=stream.getvalue();(out/'synthetic_tests.txt').write_text(text,encoding='utf-8')
    manifest={'purpose':'synthetic_unit_and_integration_checks','status':'passed' if result.wasSuccessful() else 'failed','tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'skipped':len(result.skipped),'python':platform.python_version(),'time_utc':datetime.now(timezone.utc).isoformat(),'log_sha256':hashlib.sha256(text.encode()).hexdigest(),'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in src.glob('*.py')}}
    (out/'synthetic_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8');print(json.dumps({k:v for k,v in manifest.items() if k!='source_sha256'}))
    raise SystemExit(0 if result.wasSuccessful() else 1)
