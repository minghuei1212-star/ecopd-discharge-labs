"""Explain transfers-vs-admissions ED-count discrepancies without changing E.

No POE scan is performed. All encounter keys and dates in the new trace stay
inside run/private on the authorized device. Only aggregate outputs may leave.
"""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
from time import perf_counter
from traceback import extract_tb
from uuid import uuid4

from audit_cohort_labels import additional_ed_metadata, digest, read_expected_poe, read_json, write_json
from coverage_core import load_core
from coverage_ed import (_collect_transfers, _events_before_index, _minus_six_months,
                         _prior_ed_proxy, _table)
from run_obs_status import data_metadata, low_priority


VERSION = "ed_discrepancy_audit_v001"
COUNTER_KEYS = ("index_transfer_count_exceeds_inpatient_proxy",
                "index_transfer_count_equals_inpatient_proxy",
                "index_transfer_count_below_inpatient_proxy")
EXPECTED_COMPARISON = {"base_non_observation": (515, 2223, 11),
                       "base_plus_supported": (655, 2889, 12)}
EXPECTED_CORE = (4237, 2307, 874, 650)
CHECKPOINT = "private/observation_admit_status.csv"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def verify_bridge(bridge_run, current_inputs, extra_inputs):
    status = read_json(bridge_run / "run_status.json")
    if not (status.get("status") == "completed" and status.get("exit_code") == 0
            and status.get("source_metadata_unchanged") is True
            and status.get("private_checkpoint_written") is True):
        raise ValueError("Bridge run is not verified complete")
    if status.get("inputs") != current_inputs or status.get("additional_ed_inputs", {}) != extra_inputs:
        raise ValueError("Source metadata differs from bridge run")
    committed = status.get("outputs_sha256", {})
    required = (CHECKPOINT, "04_ed_base_non_observation.json", "04_ed_base_plus_supported.json")
    if any(name not in committed for name in required):
        raise ValueError("Bridge is missing required committed outputs")
    for name, expected in committed.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Invalid bridge output path")
        if digest(bridge_run / relative) != expected:
            raise ValueError("Bridge output hash mismatch")
    source = Path(__file__).resolve().parent
    for name, expected in status.get("source_sha256", {}).items():
        relative = Path(name)
        if relative.name != name or not (source / relative).is_file():
            raise ValueError("Bridge source module unavailable")
        if digest(source / relative) != expected:
            raise ValueError("Bridge source module hash mismatch")
    checkpoint = status.get("private_checkpoint", {})
    if (checkpoint.get("relative_path") != CHECKPOINT
            or checkpoint.get("sha256") != digest(bridge_run / CHECKPOINT)
            or checkpoint.get("rows") != 874 or checkpoint.get("local_only") is not True):
        raise ValueError("Bridge private checkpoint descriptor differs")
    statuses = {}
    with (bridge_run / CHECKPOINT).open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["hadm_id", "status"]:
            raise ValueError("Private checkpoint schema differs")
        for row in reader:
            if not row["hadm_id"] or row["hadm_id"] in statuses:
                raise ValueError("Private checkpoint key is missing or duplicated")
            statuses[row["hadm_id"]] = row["status"]
    observed = Counter(statuses.values())
    expected_poe = read_expected_poe()
    if len(statuses) != 874 or set(observed) - set(expected_poe) or any(
            observed[key] != value for key, value in expected_poe.items()):
        raise ValueError("Private checkpoint status counts differ")
    reports = {name: read_json(bridge_run / ("04_ed_" + name + ".json"))
               for name in EXPECTED_COMPARISON}
    return status, statuses, reports


def proxy_admissions(history, index, lower):
    """Reproduce the original admissions proxy predicate, without inventing visits."""
    selected = [a for a in history if str(a.hadm_id).strip() != str(index.hadm_id).strip()
                and a.edregtime is not None and a.admittime is not None
                and lower <= a.edregtime < index.admittime and a.admittime < index.admittime
                and (a.edouttime is None or a.edregtime <= a.edouttime <= index.admittime)]
    if len(selected) != _prior_ed_proxy(history, index, lower):
        raise ValueError("Detailed proxy predicate differs from original proxy")
    if len({a.hadm_id for a in selected}) != len(selected):
        raise ValueError("Proxy prior admission keys are duplicated")
    return selected


def transfer_reasons(event, index, lower):
    reasons = set()
    if not lower <= event.start < index.admittime:
        reasons.add("transfer_start_outside_six_month_window")
    if str(event.hadm_id).strip() == str(index.hadm_id).strip():
        reasons.add("transfer_is_index_hadm")
    if event.stop is None:
        reasons.add("transfer_stop_missing")
    elif event.stop < event.start:
        reasons.add("transfer_stop_before_start")
    elif event.stop > index.admittime:
        reasons.add("transfer_stop_after_index_admission")
    elif not str(event.hadm_id).strip() and event.stop == index.admittime:
        reasons.add("unlinked_transfer_ends_exactly_at_index_admission")
    return reasons


def gap_bucket(seconds):
    seconds = abs(seconds)
    if seconds == 0:
        return "exact"
    if seconds <= 300:
        return "positive_gap_at_most_5_minutes"
    if seconds <= 3600:
        return "gap_over_5_minutes_at_most_1_hour"
    if seconds <= 86400:
        return "gap_over_1_hour_at_most_24_hours"
    return "gap_over_24_hours"


def explain_one(index, history, events):
    lower = _minus_six_months(index.admittime)
    proxy = proxy_admissions(history, index, lower)
    strict, _ = _events_before_index(events, index, lower)
    if len(strict) >= len(proxy):
        raise ValueError("Detailed explanation requested for a non-low index")
    prior_keys = {str(a.hadm_id).strip() for a in proxy}
    strict_matching = [e for e in strict if str(e.hadm_id).strip() in prior_keys]
    represented = {str(e.hadm_id).strip() for e in strict_matching}
    pair_reasons, candidate_reasons, gaps, directions = Counter(), Counter(), Counter(), Counter()
    index_reasons = set()
    trace, missing_pairs = [], 0
    for prior in proxy:
        candidates = [e for e in events if str(e.hadm_id).strip() == str(prior.hadm_id).strip()]
        missing = str(prior.hadm_id).strip() not in represented
        reasons_for_prior = set()
        if missing:
            missing_pairs += 1
        if not candidates:
            reasons_for_prior.add("no_valid_start_linked_ed_transfer_for_proxy_prior")
            candidates = [None]
        for event in candidates:
            reasons = ({"no_valid_start_linked_ed_transfer_for_proxy_prior"} if event is None
                       else transfer_reasons(event, index, lower))
            if event is not None:
                delta = (event.start - prior.edregtime).total_seconds()
                gaps[gap_bucket(delta)] += 1
                directions["transfer_earlier" if delta < 0 else "transfer_later" if delta > 0 else "same_time"] += 1
                candidate_reasons.update(reasons)
            reasons_for_prior.update(reasons)
            trace.append({"subject_id": index.subject_id, "index_hadm_id": index.hadm_id,
                          "prior_hadm_id": prior.hadm_id, "index_admittime": index.admittime.isoformat(),
                          "window_start": lower.isoformat(), "proxy_edregtime": prior.edregtime.isoformat(),
                          "proxy_edouttime": prior.edouttime.isoformat() if prior.edouttime else "",
                          "transfer_start": event.start.isoformat() if event else "",
                          "transfer_stop": event.stop.isoformat() if event and event.stop else "",
                          "proxy_prior_unrepresented": int(missing),
                          "transfer_countable": int(event is not None and not reasons),
                          "transfer_exclusion_reasons": "|".join(sorted(reasons))})
        if missing:
            if not reasons_for_prior:
                raise ValueError("Unrepresented proxy prior lacks an exclusion reason")
            pair_reasons.update(reasons_for_prior)
            index_reasons.update(reasons_for_prior)
    extra_within_represented = len(strict_matching) - len(represented)
    other_strict = len(strict) - len(strict_matching)
    shortfall = len(proxy) - len(strict)
    if missing_pairs - extra_within_represented - other_strict != shortfall:
        raise ValueError("ED count discrepancy decomposition does not reconcile")
    return {"proxy_count": len(proxy), "transfer_count": len(strict), "shortfall": shortfall,
            "unrepresented_proxy_prior_pairs": missing_pairs,
            "extra_counted_transfer_events_within_represented_proxy_priors": extra_within_represented,
            "other_counted_transfer_events": other_strict,
            "index_reasons": index_reasons, "pair_reasons": pair_reasons,
            "candidate_reasons": candidate_reasons, "gap_buckets": gaps,
            "gap_directions": directions, "trace": trace}


def summarize_group(indexes, by_subject, events, explanations):
    comparison = Counter(dict.fromkeys(COUNTER_KEYS, 0))
    totals, index_reasons, pair_reasons, candidate_reasons = Counter(), Counter(), Counter(), Counter()
    gaps, directions = Counter(), Counter()
    for index in indexes:
        lower = _minus_six_months(index.admittime)
        history = by_subject.get(index.subject_id, ())
        prior = proxy_admissions(history, index, lower)
        strict, _ = _events_before_index(events.get(index.subject_id, ()), index, lower)
        key = COUNTER_KEYS[0 if len(strict) > len(prior) else 1 if len(strict) == len(prior) else 2]
        comparison[key] += 1
        if key != COUNTER_KEYS[2]:
            continue
        result = explanations[index.hadm_id]
        totals["low_count_indexes"] += 1
        totals["indexes_with_at_least_one_unrepresented_proxy_prior"] += bool(result["unrepresented_proxy_prior_pairs"])
        for metric in ("proxy_count", "transfer_count", "shortfall", "unrepresented_proxy_prior_pairs",
                       "extra_counted_transfer_events_within_represented_proxy_priors", "other_counted_transfer_events"):
            totals[metric] += result[metric]
        index_reasons.update(result["index_reasons"])
        pair_reasons.update(result["pair_reasons"])
        candidate_reasons.update(result["candidate_reasons"])
        gaps.update(result["gap_buckets"])
        directions.update(result["gap_directions"])
    return {"index_episodes": len(indexes), "unique_people": len({i.subject_id for i in indexes}),
            "transfers_vs_admissions_proxy": dict(comparison), "low_count_decomposition": dict(totals),
            "all_low_count_indexes_have_excluded_proxy_prior": totals["low_count_indexes"] == totals["indexes_with_at_least_one_unrepresented_proxy_prior"],
            "exclusion_reason_index_counts_nonexclusive": dict(index_reasons),
            "exclusion_reason_unrepresented_proxy_prior_pair_counts_nonexclusive": dict(pair_reasons),
            "linked_transfer_candidate_exclusion_pair_counts_nonexclusive": dict(candidate_reasons),
            "linked_transfer_vs_proxy_edregtime_absolute_gap_buckets": dict(gaps),
            "linked_transfer_vs_proxy_edregtime_direction_counts": dict(directions)}


def run(root, bridge_run, output_root):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output_root / ("ed_discrepancies_" + stamp + "_" + uuid4().hex[:8])
    run_dir.mkdir(parents=True, exist_ok=False)
    status = {"version": VERSION, "run_id": run_dir.name, "status": "running", "started_utc": now(),
              "steps": [], "python": platform.python_version(), "below_normal_priority": low_priority(),
              "poe_scanned": False, "models_trained": False, "e_definition_changed": False,
              "private_trace_written": False, "aggregate_only_terminal": True,
              "source_sha256": {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))}}
    write_json(run_dir / "run_status.json", status)
    def stage(name, started):
        event = {"stage": name, "time_utc": now(), "elapsed_seconds": round(perf_counter()-started, 2)}
        status["steps"].append(event)
        with (run_dir / "steps.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event) + "\n")
        write_json(run_dir / "run_status.json", status)
        print(name + " completed", flush=True)
    try:
        started = perf_counter()
        before, extra_before = data_metadata(root, "full"), additional_ed_metadata(root)
        status["inputs"], status["additional_ed_inputs"] = before, extra_before
        prior_status, statuses, reports = verify_bridge(bridge_run, before, extra_before)
        status["prior_bridge_run"] = prior_status["run_id"]
        by_subject, patients, indexes, core = load_core(root)
        target = [i for i in indexes if i.admission_type == "OBSERVATION ADMIT"]
        sizes = (len(indexes), len({i.subject_id for i in indexes}), len(target), len({i.subject_id for i in target}))
        if sizes != EXPECTED_CORE or set(statuses) != {i.hadm_id for i in target}:
            raise ValueError("Core cohort differs from bridge checkpoint")
        base = [i for i in indexes if i.admission_type and "OBSERVATION" not in i.admission_type]
        expanded = base + [i for i in target if statuses[i.hadm_id] == "inpatient_order_supported"]
        groups = {"base_non_observation": base, "base_plus_supported": expanded}
        stage("01_verified_bridge_and_core", started)
        started = perf_counter()
        transfer_path = _table(root, "hosp", "transfers")
        if transfer_path is None:
            raise ValueError("Transfers source is unavailable")
        admissions = {str(a.hadm_id).strip(): a for rows in by_subject.values() for a in rows if str(a.hadm_id).strip()}
        selected, source_report = _collect_transfers(transfer_path, {i.subject_id for i in expanded}, admissions)
        write_json(run_dir / "01_transfer_source.json", source_report)
        stage("02_single_transfers_scan", started)
        started = perf_counter()
        explanations, trace = {}, []
        for index in expanded:
            lower = _minus_six_months(index.admittime)
            history = by_subject.get(index.subject_id, ())
            strict, _ = _events_before_index(selected.get(index.subject_id, ()), index, lower)
            prior = proxy_admissions(history, index, lower)
            if len(strict) < len(prior):
                result = explain_one(index, history, selected.get(index.subject_id, ()))
                explanations[index.hadm_id] = result
                trace.extend(result["trace"])
        summaries = {}
        for name, group in groups.items():
            summary = summarize_group(group, by_subject, selected, explanations)
            observed = summary["transfers_vs_admissions_proxy"]
            expected = reports[name]["index_history"]["transfers_vs_admissions_proxy"]
            values = tuple(observed[key] for key in COUNTER_KEYS)
            if values != EXPECTED_COMPARISON[name] or any(observed[key] != expected[key] for key in COUNTER_KEYS):
                raise ValueError("ED comparison counts differ from bridge audit")
            if sum(values) != len(group):
                raise ValueError("ED comparison counts do not reconcile")
            summaries[name] = summary
            write_json(run_dir / ("02_" + name + ".json"), summary)
        folder = run_dir / "private"
        folder.mkdir()
        path = folder / "ed_discrepancy_trace.csv"
        temporary = path.with_suffix(".csv.tmp")
        fields = ("subject_id", "index_hadm_id", "prior_hadm_id", "index_admittime", "window_start",
                  "proxy_edregtime", "proxy_edouttime", "transfer_start", "transfer_stop",
                  "proxy_prior_unrepresented", "transfer_countable", "transfer_exclusion_reasons")
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(trace)
        temporary.replace(path)
        status["private_trace_written"] = True
        status["private_trace"] = {"relative_path": path.relative_to(run_dir).as_posix(),
                                   "rows": len(trace), "sha256": digest(path), "local_only": True,
                                   "export_allowed": False, "reuse_requires_completed_unchanged_run": True}
        write_json(run_dir / "03_summary.json", {"cohorts": summaries,
                   "private_trace": status["private_trace"], "e_definition_changed": False,
                   "interpretation": "Reasons explain divergence under the existing source-specific predicates. They do not validate continuous history coverage, select a superior source, or authorize unioning events.",
                   "pair_unit": "Index x proxy prior admission; candidate transfer exclusions additionally count index x prior x linked valid-start transfer. Counts and reason sets can overlap."})
        stage("03_discrepancies_explained", started)
        if data_metadata(root, "full") != before or additional_ed_metadata(root) != extra_before:
            raise ValueError("Source metadata changed during discrepancy audit")
        status.update(status="completed", exit_code=0, source_metadata_unchanged=True)
    except Exception as error:
        status.update(status="failed", exit_code=1, error_type=type(error).__name__,
                      error_sites=[{"file": Path(f.filename).name, "line": f.lineno, "function": f.name}
                                   for f in extract_tb(error.__traceback__)])
        print("ED discrepancy audit failed; inspect sanitized status", flush=True)
    finally:
        status["ended_utc"] = now()
        status["outputs_sha256"] = {p.relative_to(run_dir).as_posix(): digest(p)
                                    for p in sorted(run_dir.rglob("*"))
                                    if p.is_file() and p.name != "run_status.json"}
        write_json(run_dir / "run_status.json", status)
        print("run_id=" + run_dir.name + " status=" + status["status"], flush=True)
    return status["exit_code"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--bridge-run", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(run(args.root.resolve(), args.bridge_run.resolve(), args.output_root.resolve()))
