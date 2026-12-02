"""Run synthetic suites with captured output and an explicit success record."""
import hashlib,io,json,platform,unittest
from datetime import datetime,timezone
from pathlib import Path

if __name__=='__main__':
    src=Path(__file__).resolve().parent;out=src.parent/'04_results';out.mkdir(exist_ok=True)
    suite=unittest.defaultTestLoader.discover(str(src),pattern='test_extension*.py')
    stream=io.StringIO();result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    text=stream.getvalue();(out/'synthetic_tests_20261128.txt').write_text(text,encoding='utf-8')
    manifest={'status':'passed' if result.wasSuccessful() else 'failed','tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'skipped':len(result.skipped),'python':platform.python_version(),'time_utc':datetime.now(timezone.utc).isoformat(),'log_sha256':hashlib.sha256(text.encode()).hexdigest(),'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in src.glob('*.py')}}
    (out/'synthetic_manifest_20261128.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in manifest.items() if k!='source_sha256'}))
    raise SystemExit(0 if result.wasSuccessful() else 1)
