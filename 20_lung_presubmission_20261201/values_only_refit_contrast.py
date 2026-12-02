"""One exploratory paired Brier contrast using the existing main return refit draws."""
import csv
import json
import math
from pathlib import Path

import numpy as np

from phenotype_performance import HERE, s6, sha, require


def main():
    s6.require_paths("ECOPD_PUBLICATION_RUN", "ECOPD_SUPPLEMENT_DIR")
    metrics = s6.OOF.with_name("readmission_bootstrap_metrics.jsonl")
    expected = json.loads((HERE/"phenotype_performance_aggregates.json").read_text(encoding="utf-8"))
    require(sha(s6.OOF) == expected["input_sha256"]["frozen_oof_readmission"], "Changed OOF file.")
    losses = []
    base_losses = []
    with s6.OOF.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            require(row["split"] == "train", "Unexpected split.")
            y, base, values = int(row["label"]), float(row["LACE"]), float(row["LACE_VALUES3"])
            require(y in (0,1) and 0 <= base <= 1 and 0 <= values <= 1, "Invalid predictions.")
            base_losses.append((base-y)**2)
            losses.append((values-y)**2)
    require(len(losses) == 2370, "Full sample mismatch.")
    base_point = math.fsum(base_losses)/len(losses)
    point = math.fsum(losses)/len(losses)
    control, estimates, seen = [], [], set()
    with metrics.open(encoding="utf-8-sig") as f:
        for line in f:
            draw = json.loads(line)
            n = draw["replicate"]
            require(n not in seen, "Duplicate refit identifier.")
            seen.add(n)
            if draw["status"] == "invalid":
                continue
            require(draw["status"] == "completed" and draw["original_test_scored"] is False and
                    draw["model_selection_performed"] is False, "Unexpected refit status.")
            m = draw["models"]
            b, c, v = (m[name]["brier"] for name in ("LACE", "LACE_LAB3", "LACE_VALUES3"))
            require(all(math.isfinite(x) and 0 <= x <= 1 for x in (b,c,v)), "Invalid Brier scores.")
            require(abs((c-b)-draw["pairs"]["LACE_LAB3__minus__LACE"]["brier"]) < 1e-12,
                    "Existing paired refit does not reconcile.")
            estimates.append(v-b)
            control.append(c-b)
    require(seen == set(range(500)) and len(estimates) == 499, "Refit census mismatch.")
    control_interval = np.percentile(control,[2.5,97.5],method="linear")
    require(tuple(round(float(x),6) for x in control_interval) == (-.001237,.001984),
            "Published primary interval is not reproduced.")
    output = dict(status="passed", analysis="one post hoc contrast, existing full-cohort refit draws",
                  endpoint="observed 30-day same-hospital return", model_contrast="numeric lab values plus baseline minus baseline",
                  discharges=2370,patients=1328,events=401,attempted_refits=len(seen),valid_paired_refits=len(estimates),
                  brier_baseline=base_point,brier_values_only=point,difference_values_minus_baseline=point-base_point,
                  paired_refit_difference_95pct_percentile_interval=np.percentile(estimates,[2.5,97.5],method="linear").tolist(),
                  verification_published_primary_refit_interval=control_interval.tolist(),
                  frozen_metrics_sha256=sha(metrics),frozen_oof_sha256=sha(s6.OOF))
    (HERE/"values_only_refit_contrast.json").write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k: v for k, v in output.items() if not k.endswith("_sha256")}))


if __name__ == "__main__":
    main()
