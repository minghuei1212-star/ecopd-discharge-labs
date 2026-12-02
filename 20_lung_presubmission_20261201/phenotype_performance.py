"""A post hoc sensitivity analysis of existing OOF predictions. Outputs are aggregate."""
import csv
import gzip
import hashlib
import importlib.util
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).resolve().parent
OLD_SCRIPT = SOURCE.parent / "12_lung_revision_v004_20261128" / "go16_phenotype_tail.py"
SEED, DRAWS = 20261201, 5000
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("frozen_s6_rules", OLD_SCRIPT)
s6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s6)
PREVIOUS = s6.OUT
HERE = s6.SUPPLEMENT / "s8" if s6.SUPPLEMENT else None


def require(value, message):
    if not value:
        raise RuntimeError(message)


def sha(path):
    obj = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            obj.update(chunk)
    return obj.hexdigest()


def read_models():
    rows = {}
    patient_folds = {}
    with s6.OOF.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key, person, fold = row["hadm_id"], row["subject_id"], int(row["fold"])
            require(key not in rows and row["split"] == "train", "Invalid primary sample or duplicate key.")
            require(fold in range(5) and fold == patient_folds.setdefault(person, fold), "Invalid fold grouping.")
            y = int(row["label"])
            p, q = float(row["LACE"]), float(row["LACE_LAB3"])
            require(y in (0, 1) and 0 <= p <= 1 and 0 <= q <= 1, "Invalid outcome or risk.")
            rows[key] = (person, y, (p-y)**2, (q-y)**2, fold)
    require(set(patient_folds.values()) == set(range(5)), "Missing fold.")
    require((len(rows), len(patient_folds), sum(v[1] for v in rows.values())) == (2370, 1328, 401), "Main census mismatch.")
    return rows


def select_explicit(rows):
    principal = {}
    ids = set()
    with gzip.open(s6.HOSP / "diagnoses_icd.csv.gz", "rt", newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        s, h, rank, c, v = [header.index(x) for x in ("subject_id", "hadm_id", "seq_num", "icd_code", "icd_version")]
        for row in reader:
            key = row[h]
            if key not in rows or row[rank] != "1":
                continue
            require(key not in principal and row[s] == rows[key][0], "Invalid principal diagnosis link.")
            version, code = row[v], row[c].strip().upper().replace(".", "")
            principal[key] = True
            if s6.copd(version, code) and code in s6.EXPLICIT[version]:
                ids.add(key)
    require(set(rows) == set(principal), "Missing principal diagnosis.")
    require((len(ids), sum(rows[k][1] for k in ids)) == (1813, 319), "S6 subgroup census mismatch.")
    return ids


def describe(rows, keys):
    a = [rows[k] for k in sorted(keys)]
    brier_base = math.fsum(x[2] for x in a)/len(a)
    brier_combined = math.fsum(x[3] for x in a)/len(a)
    return dict(discharges=len(a), patients=len({x[0] for x in a}), events=sum(x[1] for x in a),
                brier_baseline=brier_base, brier_combined=brier_combined,
                difference_combined_minus_baseline=brier_combined-brier_base)


def conditional_interval(rows, ids, expected):
    by_patient = defaultdict(list)
    for key in sorted(ids):
        person, _, low, high, _ = rows[key]
        by_patient[person].append(high-low)
    ordered = [by_patient[k] for k in sorted(by_patient)]
    counts = np.array([len(x) for x in ordered], dtype=np.int64)
    sums = np.array([math.fsum(x) for x in ordered])
    require(abs(expected-sums.sum()/counts.sum()) < 1e-12, "Pair/case weighting mismatch.")
    rng = np.random.Generator(np.random.PCG64(SEED))
    n = len(ordered)
    diffs = np.empty(DRAWS)
    for i in range(DRAWS):
        sampled = rng.integers(0, n, size=n)
        diffs[i] = sums[sampled].sum()/counts[sampled].sum()
    require(np.isfinite(diffs).all(), "Invalid bootstrap draw.")
    return [float(v) for v in np.percentile(diffs, [2.5, 97.5], method="linear")]


def check_first(rows):
    first_path = s6.OOF.with_name("main_first_interior__readmission_oof_predictions.csv")
    first = set()
    persons = set()
    with first_path.open(newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            k, person = r["hadm_id"], r["subject_id"]
            require(k in rows and k not in first and person not in persons and r["split"] == "train",
                    "First-index membership mismatch.")
            require((person, int(r["label"]), int(r["fold"])) == (rows[k][0], rows[k][1], rows[k][4]),
                    "First-index identity, fold or label mismatch.")
            first.add(k)
            persons.add(person)
    remainder = set(rows)-first
    result = {}
    for name, group in (("earliest_eligible_source_index_present_in_primary", first),
                        ("other_primary_discharges", remainder)):
        result[name] = dict(discharges=len(group), events=sum(rows[k][1] for k in group))
    require(result["earliest_eligible_source_index_present_in_primary"] == {"discharges":1319,"events":140},
            "First-index census mismatch.")
    return result, sha(first_path)


def main():
    s6.require_paths("ECOPD_MIMIC_ROOT", "ECOPD_PUBLICATION_RUN", "ECOPD_SUPPLEMENT_DIR")
    HERE.mkdir(parents=True, exist_ok=True)
    old = json.loads((PREVIOUS/"audit_checks.json").read_text(encoding="utf-8"))
    digests = {"frozen_oof_readmission":sha(s6.OOF),
               "diagnoses_icd_gzip":sha(s6.HOSP/"diagnoses_icd.csv.gz")}
    require(old["status"] == "passed" and all(d == old["input_sha256"][k] for k, d in digests.items()),
            "Frozen source changed.")
    rows = read_models()
    main_summary = describe(rows, rows)
    for k, expected in (("brier_baseline",.127561),("brier_combined",.127361),
                        ("difference_combined_minus_baseline",-.000201)):
        require(round(main_summary[k], 6) == expected, "Published primary Brier result differs.")
    ids = select_explicit(rows)
    summary = describe(rows, ids)
    summary["paired_difference_95pct_percentile_interval_fixed_predictions"] = conditional_interval(
        rows, ids, summary["difference_combined_minus_baseline"])
    first, digests["first_oof"] = check_first(rows)
    digests["original_s6_classification_script"] = sha(OLD_SCRIPT)
    result = dict(status="passed",analysis="post hoc, one prechosen phenotype sensitivity, existing fixed OOF risks",
                  endpoint="observed 30-day same-hospital return",model_contrast="LACE_LAB3 minus LACE",
                  model_training="original full amended main training cohort, patient-grouped fivefold CV",
                  interval="paired patient-cluster resampling of fixed predictions within the phenotype; admission-weighted Brier differences; no refits",
                  draws=DRAWS,seed=SEED,random_generator="NumPy PCG64",numpy_version=np.__version__,
                  full_cohort_reconciliation=main_summary,explicit_principal=summary,
                  corroboration_of_earliest_index_complement=first,input_sha256=digests)
    artifact = HERE/"phenotype_performance_aggregates.json"
    artifact.write_text(json.dumps(result, indent=2) + "\n",encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "input_sha256"}))


if __name__ == "__main__":
    main()
