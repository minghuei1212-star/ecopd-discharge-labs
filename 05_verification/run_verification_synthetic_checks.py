"""Run synthetic independent-verifier checks with captured UTF-8 log."""
import argparse,contextlib,io,json,unittest,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
stream=io.StringIO();suite=unittest.defaultTestLoader.discover(str(Path(__file__).parent),pattern='test_verify_publication_results.py')
with contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream):r=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
(a.output_dir/'verification_synthetic_tests.txt').write_text(stream.getvalue(),encoding='utf-8')
v={'synthetic_only':True,'tests_run':r.testsRun,'failures':len(r.failures),'errors':len(r.errors),'passed':r.wasSuccessful(),'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}}
(a.output_dir/'verification_synthetic_manifest.json').write_text(json.dumps(v,indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:v[k] for k in ['synthetic_only','tests_run','failures','errors','passed']}));raise SystemExit(0 if r.wasSuccessful() else 1)

