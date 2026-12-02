"""Run original extraction plus medication parent/child synthetic checks."""
import hashlib,io,json,platform,unittest
from datetime import datetime,timezone
from pathlib import Path

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1];out=root/'04_results';out.mkdir(exist_ok=True)
    suite=unittest.TestSuite()
    suite.addTests(unittest.TestLoader().discover(str(root/'03_src'),pattern='test_extension*.py'))
    suite.addTests(unittest.TestLoader().discover(str(root/'07_med_review'),pattern='test*.py'))
    log=io.StringIO();result=unittest.TextTestRunner(stream=log,verbosity=2).run(suite);text=log.getvalue()
    (out/'refinement_synthetic_tests_20261128.txt').write_text(text,encoding='utf-8')
    manifest={'revision':'medication_refinement_v002','original_suite_included':True,'status':'passed' if result.wasSuccessful() else 'failed','tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'skipped':len(result.skipped),'python':platform.python_version(),'time_utc':datetime.now(timezone.utc).isoformat(),'log_sha256':hashlib.sha256(text.encode()).hexdigest(),'source_sha256':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for group in ['03_src','07_med_review'] for p in root.joinpath(group).glob('*.py')}}
    (out/'refinement_synthetic_manifest_20261128.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8');print(json.dumps({k:v for k,v in manifest.items() if k!='source_sha256'}))
    raise SystemExit(0 if result.wasSuccessful() else 1)
