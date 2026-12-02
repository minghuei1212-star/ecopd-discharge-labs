"""Read metadata, headers and public item dictionaries only; export no patient rows."""
import argparse
import csv
import gzip
import importlib.util
import json
from pathlib import Path
import re
import sys

def inspect_sources(root, output):
    output.mkdir(parents=True,exist_ok=True)
    tables=['admissions','patients','transfers','diagnoses_icd','labevents','d_labitems','emar','emar_detail','prescriptions','pharmacy','chartevents','d_items','icustays','procedureevents','inputevents']
    result={'tables':{},'modules':{x:importlib.util.find_spec(x) is not None for x in ['duckdb','pandas','pyarrow']},'patient_rows_exported':False,'item_dictionary_candidates':{}}
    for name in tables:
        found=list(root.glob('*/'+name+'.csv.gz'))+list(root.glob('*/'+name+'.csv'))
        if len(found)>1:raise ValueError('Ambiguous table location: '+name)
        if not found:
            result['tables'][name]={'exists':False};continue
        path=found[0]
        opener=gzip.open if path.suffix=='.gz' else open
        with opener(path,'rt',encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f)
            result['tables'][name]={'exists':True,'path':path.relative_to(root).as_posix(),'size_bytes':path.stat().st_size,'mtime_ns':path.stat().st_mtime_ns,'columns':reader.fieldnames}
            if name=='d_labitems':
                labels={'Albumin','Creatinine','Urea Nitrogen','Sodium','Potassium','Bicarbonate','Hemoglobin','White Blood Cells','Platelet Count','pH','pCO2','pO2'}
                result['item_dictionary_candidates'][name]=[r for r in reader if r.get('label') in labels]
            if name=='d_items':
                rx=re.compile(r'(O2 Delivery Device|O2 Flow|Inspired O2 Fraction|Ventilator Mode|Non.?invasive|High Flow|HFNC|CPAP|BiPAP|Respiratory Rate|SpO2)',re.I)
                result['item_dictionary_candidates'][name]=[r for r in reader if rx.search(r.get('label',''))]
    result['python']=sys.version.split()[0]
    (output/'source_preflight.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Source preflight recorded in the private output directory.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--output-root', required=True, type=Path)
    args = parser.parse_args()
    inspect_sources(args.root, args.output_root)
