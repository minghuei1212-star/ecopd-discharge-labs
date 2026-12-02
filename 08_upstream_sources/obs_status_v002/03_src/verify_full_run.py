"""Verify aggregate ECOPD POE outputs without reading patient source tables."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


LABELS = ("positive", "no_observed_return", "competing_death", "unresolved")
SCENARIO = "non_observation_returns_edge_unknown"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify(run, output):
    status = read(run / "run_status.json")
    target = read(run / "01_target.json")
    poe = read(run / "02_poe_evidence.json")
    proxy = read(run / "03_supporting_evidence.json")
    impact = read(run / "04_fixed_outcome_impact.json")
    checks = []

    def check(name, condition):
        if not condition:
            raise ValueError("Aggregate verification failed: " + name)
        checks.append(name)

    def counts(key):
        row = impact[key]
        check("nonnegative_integer_counts:" + key,
              set(row) == set(LABELS) and all(type(row[k]) is int and row[k] >= 0 for k in LABELS))
        return row

    check("run_completed", status["status"] == "completed" and status["exit_code"] == 0)
    check("full_sources_scanned", status["mode"] == "full" and status["full_poe_scanned"] is True)
    check("source_size_time_unchanged", status["source_metadata_unchanged"] is True)
    for name, digest in status["outputs_sha256"].items():
        check("output_sha256:" + name,
              hashlib.sha256((run / name).read_bytes()).hexdigest() == digest)
    check("fixed_return_rule", impact["fixed_outcome_rule"] == SCENARIO)
    check("cohort_alignment", (target["index_candidates"], target["index_people"],
          target["target_indexes"], target["target_people"]) == (4237, 2307, 874, 650))
    sc = poe["status_counts"]
    check("poe_status_nonnegative", all(type(v) is int and v >= 0 for v in sc.values()))
    check("poe_status_total", sum(sc.values()) == target["target_indexes"])
    check("poe_reason_total", sum(poe["reason_counts"].values()) == target["target_indexes"])
    for group in ("target_episode_evidence_patterns", "target_episode_quality_flags"):
        check("nonexclusive_flag_bounds:" + group,
              all(0 <= n <= target["target_indexes"] for n in poe.get(group, {}).values()))
    check("proxy_adjudication_total", sum(proxy["adjudication_counts"].values()) == 874)
    check("proxy_supported_agrees", proxy["adjudication_counts"]["inpatient_order_supported"]
          == sc["inpatient_order_supported"])
    check("proxy_unknown_contains_conflict", proxy["adjudication_counts"]["unknown"]
          == sc["unknown"] + sc["conflict"])
    check("proxy_conflict_agrees", proxy["direct_evidence_conflicts_subset_of_unknown"] == sc["conflict"])
    base = counts("base_non_observation_indexes")
    obs = counts("target_observation_admit_indexes")
    add_all = counts("base_plus_all_target_indexes_sensitivity")
    full = counts("all_4237_index_sensitivity_from_previous_audit")
    supported = counts("target_with_documented_inpatient_order")
    add_supported = counts("base_plus_target_with_documented_inpatient_order")
    check("base_total_2749", sum(base.values()) == 2749)
    check("target_total_874", sum(obs.values()) == 874)
    check("full_total_4237", sum(full.values()) == 4237)
    check("supported_outcome_total", sum(supported.values()) == sc["inpatient_order_supported"])
    check("supported_is_target_subset", all(supported[k] <= obs[k] for k in LABELS))
    check("add_all_by_label", all(add_all[k] == base[k] + obs[k] for k in LABELS))
    check("add_supported_by_label", all(add_supported[k] == base[k] + supported[k] for k in LABELS))
    check("full_contains_add_all", all(full[k] >= add_all[k] for k in LABELS))
    check("other_observation_total_614", sum(full[k] - add_all[k] for k in LABELS) == 614)
    rows = []
    for name, row in (("base_non_observation", base), ("target_observation_admit", obs),
                      ("target_inpatient_order_supported", supported),
                      ("base_plus_order_supported", add_supported),
                      ("base_plus_all_target", add_all), ("all_s1_candidates", full)):
        total = sum(row.values())
        rows.append({"cohort": name, "n_index": total, **{k: row[k] for k in LABELS},
                     "positive_fraction_of_all_indexes": row["positive"] / total if total else None,
                     "unresolved_fraction": row["unresolved"] / total if total else None})
    result = {
        "verified_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_id": status["run_id"], "all_checks_passed": True, "checks": checks,
        "n_checks": len(checks), "fixed_return_rule": SCENARIO,
        "status_counts": sc, "reason_counts": poe["reason_counts"], "cohort_table": rows,
        "main_cohort_changed": False,
        "interpretation": "Recorded inpatient-order evidence, without final billing verification. "
                          "Same-hospital provisional return rule; planned status remains to be adjudicated. "
                          "Non-observed return is not verified 30-day event-free survival.",
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "aggregate_verification.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output / "cohort_comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"run_id": status["run_id"], "n_checks": len(checks),
                      "all_checks_passed": True, "status_counts": sc, "cohort_table": rows},
                     ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    verify(args.run.resolve(), args.output.resolve())
