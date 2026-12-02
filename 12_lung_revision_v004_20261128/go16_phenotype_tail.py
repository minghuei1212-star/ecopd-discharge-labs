"""Audit frozen MIMIC-IV results on GO16; emit aggregate tables only."""
import csv
import gzip
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

def configured_path(variable):
    value = os.environ.get(variable)
    return Path(value).expanduser().resolve() if value else None


RAW_ROOT = configured_path("ECOPD_MIMIC_ROOT")
RUN = configured_path("ECOPD_PUBLICATION_RUN")
SUPPLEMENT = configured_path("ECOPD_SUPPLEMENT_DIR")
HOSP = RAW_ROOT / "hosp" if RAW_ROOT else None
OOF = RUN / "private/main_interior__readmission_oof_predictions.csv" if RUN else None
TAIL = configured_path("ECOPD_TAILS_CSV")
OUT = SUPPLEMENT / "s6_s7" if SUPPLEMENT else None


def require_paths(*names):
    for name in names:
        if configured_path(name) is None:
            raise SystemExit(f"Set {name} to its path in the controlled workspace (see README).")


GROUPS = ("explicit_exacerbation_principal", "other_qualifying_COPD_principal",
          "respiratory_failure_principal_plus_ECOPD_secondary")
EXPLICIT = {"9": {"49121", "49322"}, "10": {"J441"}}
SECONDARY = {"9": {"49121", "49122", "49321", "49322"}, "10": {"J440", "J441"}}
MODELS = {"LACE", "LACE_MISSING3", "LACE_VALUES3", "LACE_LAB3"}


def copd(version, code):
    if version == "9":
        return ((code.startswith(("491", "492", "4932")) or code == "496")
                and code not in {"4910", "4911", "49120", "4920"})
    return (version == "10" and (code.startswith(("J41", "J43", "J44")) or code == "J42")
            and code not in {"J410", "J411"})


def respiratory_failure(version, code):
    if version == "9":
        return code in {"51881", "51882", "51884", "7991"}
    return version == "10" and (code in {"J80", "R092"} or code.startswith(("J960", "J962", "J969")))


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def write_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def phenotype():
    cohort = {}
    with OOF.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key = row["hadm_id"]
            check(key not in cohort, "Duplicate index in frozen source")
            event = int(row["label"])
            check(event in (0, 1), "Non-binary outcome")
            cohort[key] = (row["subject_id"], event)
    check(len(cohort) == 2370, "Cohort size differs")
    check(len({x[0] for x in cohort.values()}) == 1328, "Distinct persons differ")
    check(sum(x[1] for x in cohort.values()) == 401, "Readmission event total differs")
    principal = {}
    secondary = set()
    with gzip.open(HOSP / "diagnoses_icd.csv.gz", "rt", newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader)
        si, hi, qi, ci, vi = (header.index(k) for k in
                              ("subject_id", "hadm_id", "seq_num", "icd_code", "icd_version"))
        for row in reader:
            key = row[hi]
            if key not in cohort:
                continue
            check(row[si] == cohort[key][0], "Index-person link failed")
            v, code = row[vi], row[ci].strip().upper().replace(".", "")
            if row[qi] == "1":
                check(key not in principal, "Multiple principal diagnosis rows for an index")
                principal[key] = (v, code)
            elif row[qi].isdigit() and int(row[qi]) > 1 and code in SECONDARY.get(v, set()):
                secondary.add((key, v))
    check(principal.keys() == cohort.keys(), "Incomplete principal diagnosis linkage")
    n, events = Counter(), Counter()
    for key, (v, code) in principal.items():
        if copd(v, code):
            group = GROUPS[0] if code in EXPLICIT[v] else GROUPS[1]
        else:
            check(respiratory_failure(v, code) and (key, v) in secondary, "Index outside frozen S1 rule")
            group = GROUPS[2]
        n[group] += 1
        events[group] += cohort[key][1]
    check(sum(n.values()) == 2370 and sum(events.values()) == 401, "Partition reconciliation failed")
    # Suppress all cells in a column if a small count could be reconstructed by subtraction.
    hide_n = any(0 < n[g] <= 10 for g in GROUPS)
    hide_event = hide_n or any(0 < min(events[g], n[g] - events[g]) <= 10 for g in GROUPS)
    result = [{"phenotype": g, "n_indexes": "withheld" if hide_n else n[g],
               "readmissions_30d": "withheld" if hide_event else events[g],
               "observed_return_percent": "withheld" if hide_event else f"{100*events[g]/n[g]:.1f}"}
              for g in GROUPS]
    result.append({"phenotype": "all", "n_indexes": 2370, "readmissions_30d": 401,
                   "observed_return_percent": f"{100*401/2370:.1f}"})
    return result


def public_count(n):
    return "1-10" if 0 < n <= 10 else str(n)


def tails():
    result = []
    with TAIL.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["family"] != "main_interior":
                continue
            n, events = int(row["n_indexes"]), int(row["n_positive_labels"])
            endpoint = row["outcome"]
            check((n, events) == {"mortality": (2380, 64), "readmission": (2370, 401)}[endpoint],
                  "Frozen tail denominators do not reconcile")
            # Optional high-risk diagnostics. Rare tail cells are banded, extrema are omitted.
            for t in ("0.5", "0.9"):
                count = int(row[f"atleast_{t}_n_indexes"])
                pos = int(row[f"atleast_{t}_n_positive_labels"])
                check(0 <= pos <= count <= n and pos <= events, "Invalid tail counts")
                pos_public = public_count(pos)
                if 0 < count - pos <= 10 and count > 10 and pos > 10:
                    pos_public = "withheld"
                result.append({"outcome": endpoint, "model": row["model"], "n_indexes": n,
                               "n_positive_labels": events, "probability_at_least": t,
                               "n_above_threshold": public_count(count),
                               "n_positive_above_threshold": pos_public})
    check(len(result) == 16, "Unexpected endpoint/model/threshold row count")
    check({(r["outcome"], r["model"], r["probability_at_least"]) for r in result} ==
          {(e, m, t) for e in ("mortality", "readmission") for m in MODELS for t in ("0.5", "0.9")},
          "Endpoint/model/threshold coverage incomplete")
    return result


def main():
    require_paths("ECOPD_MIMIC_ROOT", "ECOPD_PUBLICATION_RUN", "ECOPD_TAILS_CSV", "ECOPD_SUPPLEMENT_DIR")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = phenotype()
    tail_rows = tails()
    write_csv("phenotype_readmission.csv", rows)
    write_csv("prediction_tails_public.csv", tail_rows)
    codes = []
    with gzip.open(HOSP / "d_icd_diagnoses.csv.gz", "rt", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["icd_code"] in SECONDARY.get(row["icd_version"], set()):
                codes.append({k: row[k] for k in ("icd_version", "icd_code", "long_title")})
    check(len(codes) == 6, "Unexpected dictionary code count")
    write_csv("code_descriptors.csv", codes)
    fingerprints = {name: digest(path) for name, path in
                    (("frozen_oof_readmission", OOF), ("existing_tail_diagnostics", TAIL),
                     ("diagnoses_icd_gzip", HOSP / "diagnoses_icd.csv.gz"),
                     ("d_icd_diagnoses_gzip", HOSP / "d_icd_diagnoses.csv.gz"))}
    with (OUT / "audit_checks.json").open("w", encoding="utf-8") as output:
        json.dump({"status": "passed", "index_rows": 2370, "unique_persons": 1328,
                   "observed_readmissions": 401, "missing_principal": 0, "duplicate_principal": 0,
                   "unassigned_indexes": 0, "tail_combinations": 16, "input_sha256": fingerprints},
                  output, indent=2)
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
