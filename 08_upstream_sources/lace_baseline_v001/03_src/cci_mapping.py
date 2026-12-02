"""Auditable Quan ICD flags and Charlson 1987 score, excluding age.

Adapted from MIT-LCP/mimic-code charlson.sql, commit
25f6c47ca99bb3b904b704aa4f072850cec6681b (MIT License).
Retain 01_reference/MIT_LCP_LICENSE with copies of this adaptation.

This is a stated MIMIC adaptation. It is not an implementation of the CDMF
algorithm cited by Wu 2025 and does not claim exact Wu CCI reproduction.
No data tables, encounter keys, dates or age are read by this module.
"""

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re


COMMIT = "25f6c47ca99bb3b904b704aa4f072850cec6681b"
SQL_SHA256 = "1a6d13edbef12fad4deec3748d5ac903357233fdcf2ca4bd183db257ca915fb2"
SOURCE_URL = ("https://github.com/MIT-LCP/mimic-code/blob/" + COMMIT
              + "/mimic-iv/concepts/comorbidity/charlson.sql")
FLAGS = (
    "myocardial_infarct", "congestive_heart_failure", "peripheral_vascular_disease",
    "cerebrovascular_disease", "dementia", "chronic_pulmonary_disease",
    "rheumatic_disease", "peptic_ulcer_disease", "mild_liver_disease",
    "diabetes_without_cc", "diabetes_with_cc", "paraplegia", "renal_disease",
    "malignant_cancer", "severe_liver_disease", "metastatic_solid_tumor", "aids",
)
ONE_POINT = frozenset(FLAGS[:8])
CASE_RE = re.compile(
    r"MAX\s*\(\s*CASE\s+WHEN\s+(.*?)\s+THEN\s+1\s+ELSE\s+0\s+END\s*\)"
    r"\s+AS\s+([a-z_]+)", re.I | re.S)
PREFIX_RE = re.compile(
    r"SUBSTR\s*\(\s*icd(9|10)_code\s*,\s*1\s*,\s*([1-9][0-9]*)\s*\)\s*(.*)",
    re.I | re.S)


def reference_directory():
    return Path(__file__).resolve().parent.parent / "01_reference"


def extract_case_expressions(sql):
    """Return the 17 original CASE predicates, rejecting missing/extra cases."""
    clean = re.sub(r"--[^\r\n]*", "", sql)
    part = re.search(r",\s*com\s+AS\s*\((.*?)\n\s*,\s*ag\s+AS\s*\(", clean, re.I | re.S)
    if part is None:
        raise ValueError("Expected Charlson com/age sections not found")
    cases = CASE_RE.findall(part.group(1))
    if (len(cases) != len(FLAGS) or len(re.findall(r"\bMAX\s*\(", part.group(1), re.I)) != len(FLAGS)
            or tuple(name.lower() for _, name in cases) != FLAGS):
        raise ValueError("Expected exactly the 17 pinned Charlson condition CASEs")
    return {name.lower(): expression.strip() for expression, name in cases}


def parse_sql(sql):
    """Parse only OR-connected SUBSTR IN, equals and lexical BETWEEN clauses.

    No SQL or Python eval is used. Every condition clause must fully match the
    allowlisted grammar. Python slicing deliberately retains SQL SUBSTR behavior
    on short codes, including lexical BETWEEN, without padding or truncation.
    """
    parsed = {}
    for name, expression in extract_case_expressions(sql).items():
        predicates = []
        for clause in re.split(r"\bOR\b", expression, flags=re.I):
            prefix = PREFIX_RE.fullmatch(clause.strip())
            if prefix is None:
                raise ValueError("Unsupported SQL condition grammar")
            version, length, tail = int(prefix.group(1)), int(prefix.group(2)), prefix.group(3).strip()
            if length > 7:
                raise ValueError("Unsupported ICD prefix length")
            rule = {"version": version, "prefix_length": length}
            inside = re.fullmatch(r"IN\s*\(\s*('[A-Z0-9]+'\s*(?:,\s*'[A-Z0-9]+'\s*)*)\)", tail, re.I)
            equal = re.fullmatch(r"=\s*'([A-Z0-9]+)'", tail, re.I)
            between = re.fullmatch(r"BETWEEN\s+'([A-Z0-9]+)'\s+AND\s+'([A-Z0-9]+)'", tail, re.I)
            if inside:
                values = re.findall(r"'([A-Z0-9]+)'", inside.group(1), re.I)
                rule.update(op="in", values=[value.upper() for value in values])
            elif equal:
                values = [equal.group(1)]
                rule.update(op="equals", value=values[0].upper())
            elif between:
                values = [between.group(1), between.group(2)]
                rule.update(op="between", lower=values[0].upper(), upper=values[1].upper())
            else:
                raise ValueError("Unsupported SQL comparison grammar")
            if any(len(value) != length for value in values):
                raise ValueError("ICD literal and SQL prefix lengths differ")
            predicates.append(rule)
        parsed[name] = predicates
    return parsed


def build_mapping(sql_path=None, output_path=None):
    directory = reference_directory()
    sql_path = Path(sql_path) if sql_path else directory / "MIT_LCP_charlson.sql"
    output_path = Path(output_path) if output_path else directory / "quan_mapping.json"
    raw = sql_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SQL_SHA256:
        raise ValueError("Pinned Charlson SQL SHA-256 differs")
    payload = {
        "schema_version": 1, "algorithm": "Quan ICD mapping with Charlson 1987 disease weights",
        "commit": COMMIT, "source_url": SOURCE_URL, "source_sql_sha256": SQL_SHA256,
        "license": "MIT; retain MIT_LCP_LICENSE", "age_adjusted": False,
        "wu_exact_replication": False, "conditions": parse_sql(raw.decode("utf-8")),
        "score_rules": {
            "one_point_independent": sorted(ONE_POINT),
            "exclusive_liver": {"mild_liver_disease": 1, "severe_liver_disease": 3},
            "exclusive_diabetes": {"diabetes_without_cc": 1, "diabetes_with_cc": 2},
            "exclusive_malignancy": {"malignant_cancer": 2, "metastatic_solid_tumor": 6},
            "independent": {"paraplegia": 2, "renal_disease": 2, "aids": 6},
        },
        "normalization": "Trim outer whitespace, uppercase and remove decimal points; preserve leading zeroes. No internal-space removal or numeric coercion.",
        "short_code_semantics": "Exact pinned SQL SUBSTR/lexical BETWEEN semantics; no padding, inferred extension or forced full prefix length.",
        "scope": "Only ICD condition flags and disease score. Timing, prior encounters and missing-history policy belong to the calling extractor.",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


@lru_cache(maxsize=1)
def load_mapping():
    directory = reference_directory()
    raw = (directory / "MIT_LCP_charlson.sql").read_bytes()
    if hashlib.sha256(raw).hexdigest() != SQL_SHA256:
        raise ValueError("Pinned Charlson SQL SHA-256 differs")
    payload = json.loads((directory / "quan_mapping.json").read_text(encoding="utf-8-sig"))
    if (payload.get("source_sql_sha256") != SQL_SHA256 or payload.get("commit") != COMMIT
            or payload.get("age_adjusted") is not False
            or payload.get("conditions") != parse_sql(raw.decode("utf-8"))):
        raise ValueError("Compiled Quan mapping differs from pinned SQL")
    return payload


def normalize_code(code):
    if code is None:
        return ""
    if not isinstance(code, str):
        raise ValueError("ICD code must be text to preserve leading zeroes")
    normalized = code.strip().upper().replace(".", "")
    if normalized and re.fullmatch(r"[A-Z0-9]+", normalized) is None:
        raise ValueError("ICD code contains unsupported characters")
    return normalized


def _predicate_matches(rule, version, code):
    if version != rule["version"]:
        return False
    prefix = code[:rule["prefix_length"]]
    if rule["op"] == "in":
        return prefix in rule["values"]
    if rule["op"] == "equals":
        return prefix == rule["value"]
    if rule["op"] == "between":
        return rule["lower"] <= prefix <= rule["upper"]
    raise ValueError("Unsupported compiled predicate")


@lru_cache(maxsize=65536)
def _flags_cached(version, code):
    return frozenset(name for name, rules in load_mapping()["conditions"].items()
                     if any(_predicate_matches(rule, version, code) for rule in rules))


def icd_flags(version, code):
    """Return immutable condition names for one ICD-9/10 code, without age.

    A blank/None code yields no observed flags. It does not prove absence of
    disease. Invalid versions or malformed nonblank codes raise sanitized errors.
    """
    if type(version) is int and version in (9, 10):
        v = version
    elif isinstance(version, str) and version.strip() in ("9", "10"):
        v = int(version.strip())
    else:
        raise ValueError("Unsupported ICD version")
    normalized = normalize_code(code)
    return _flags_cached(v, normalized) if normalized else frozenset()


def _checked_flags(flags):
    if isinstance(flags, dict):
        if set(flags) - set(FLAGS):
            raise ValueError("Unsupported Charlson condition name")
        if any(value not in (0, 1, False, True) for value in flags.values()):
            raise ValueError("Charlson condition flags must be binary")
        result = {name for name, present in flags.items() if present}
    else:
        if isinstance(flags, str):
            raise ValueError("Charlson flags must be a condition collection")
        result = set(flags)
    if result - set(FLAGS):
        raise ValueError("Unsupported Charlson condition name")
    return result


def score_no_age(flags):
    """Official SQL disease-only 1987 score with higher-severity suppression."""
    selected = _checked_flags(flags)
    present = lambda name: int(name in selected)
    return (len(selected & ONE_POINT)
            + max(present("mild_liver_disease"), 3 * present("severe_liver_disease"))
            + max(present("diabetes_without_cc"), 2 * present("diabetes_with_cc"))
            + max(2 * present("malignant_cancer"), 6 * present("metastatic_solid_tumor"))
            + 2 * present("paraplegia") + 2 * present("renal_disease") + 6 * present("aids"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Compile the pinned public SQL to auditable JSON")
    args = parser.parse_args()
    if not args.build:
        parser.error("Use --build; this module never reads patient sources")
    result = build_mapping()
    print(json.dumps({"conditions": len(result["conditions"]), "commit": COMMIT,
                      "sql_sha256": SQL_SHA256, "age_adjusted": False}))
