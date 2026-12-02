"""Post-fit aggregate diagnostics only; no refit or row-level export."""
import argparse
import csv
import json
import math
from pathlib import Path
from audit_cohort_labels import digest, read_json, write_json, five_number

def sigmoid(x):
    if x >= 0:
        return 1.0/(1.0+math.exp(-x))
    e=math.exp(x)
    return e/(1.0+e)

def run(folder, output):
    status=read_json(folder/"run_status.json")
    if status.get("status")!="completed" or not status.get("all_models_fitted"):
        raise ValueError("A completed baseline is required")
    for name,sha in status["outputs_sha256"].items():
        p=Path(name)
        if p.is_absolute() or ".." in p.parts or digest(folder/p)!=sha:
            raise ValueError("Committed baseline output differs")
    rows=[json.loads(line) for line in (folder/"private/feature_label_rows.jsonl").read_text(encoding="utf-8-sig").splitlines()]
    lookup={r["hadm_id"]:r for r in rows}
    models=read_json(folder/"model_metrics.json")["models"]
    result={"run_id":status["run_id"],"post_fit_descriptive_only":True,"models_refit":False,"cohort_or_predictions_changed":False,"outcomes":{}}
    for model in models:
        if model["scenario"]!="main_primary": continue
        outcome=model["outcome"]
        pred=next(a["relative_path"] for a in model["private_artifacts"] if a["relative_path"].endswith("_test_predictions.csv"))
        with (folder/pred).open(encoding="utf-8-sig",newline="") as f: scores=list(csv.DictReader(f))
        labels=[int(r["observed_label"]) for r in scores]
        probabilities=[float(r["probability"]) for r in scores]
        test=[lookup[r["hadm_id"]] for r in scores]
        train=[r for r in rows if "main_3556" in r["cohorts"] and r["split"]=="train" and r["labels"][outcome] is not None and all(r["features"][k] is not None for k in ("L","A","C","E"))]
        feature_ranges={}
        outside_any=[False]*len(test)
        for k in ("L","A","C","E"):
            t=[r["features"][k] for r in train]
            v=[r["features"][k] for r in test]
            lo,hi=min(t),max(t)
            outside=[x<lo or x>hi for x in v]
            outside_any=[a or b for a,b in zip(outside_any,outside)]
            feature_ranges[k]={"train_min":lo,"train_max":hi,"test_min":min(v),"test_max":max(v),"test_outside_training_range":sum(outside)}
        tail={}
        for threshold in (.1,.2,.5):
            positions=[i for i,p in enumerate(probabilities) if p>=threshold]
            tail[str(threshold)]={"n":len(positions),"observed_events":sum(labels[i] for i in positions),"sum_squared_error":math.fsum((probabilities[i]-labels[i])**2 for i in positions),"n_outside_any_train_feature_range":sum(outside_any[i] for i in positions)}
        cal=model["metrics"]["calibration"]
        logits=[math.log(min(max(p,1e-12),1-1e-12)/(1-min(max(p,1e-12),1-1e-12))) for p in probabilities]
        residual=[sigmoid(cal["intercept"]+cal["slope"]*x)-y for x,y in zip(logits,labels)] if cal["status"]=="estimated" else []
        scores_check={"intercept_score":math.fsum(residual) if residual else None,"slope_score":math.fsum(a*b for a,b in zip(residual,logits)) if residual else None}
        if residual and (abs(scores_check["intercept_score"])>1e-5 or abs(scores_check["slope_score"])>1e-5):
            raise ValueError("Calibration evaluation score equations do not reconcile")
        result["outcomes"][outcome]={"n_test":len(test),"events_test":sum(labels),"n_train":len(train),"probability_summary":five_number(probabilities),"threshold_tail_descriptive":tail,"feature_ranges":feature_ranges,"test_rows_outside_any_train_feature_range":sum(outside_any),"calibration_score_equations":scores_check,"brier_recomputed":math.fsum((p-y)**2 for p,y in zip(probabilities,labels))/len(labels)}
    write_json(output,result)
    print(json.dumps(result))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    run(a.run,a.output)
