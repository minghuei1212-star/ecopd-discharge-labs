"""CCI mapping tests use the pinned public SQL and fabricated code strings only."""

from itertools import combinations
import json
from pathlib import Path
import random
import re
import shutil
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import cci_mapping as cci


def increment_ascii_code(code, delta):
    alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    number = 0
    for letter in code:
        number = number * len(alphabet) + alphabet.index(letter)
    number += delta
    if number < 0 or number >= len(alphabet) ** len(code):
        return None
    chars = []
    for _ in code:
        number, remainder = divmod(number, len(alphabet))
        chars.append(alphabet[remainder])
    return "".join(reversed(chars))


class CciMappingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = Path(__file__).resolve().parent.parent / "01_reference"
        cls.sql = (cls.directory / "MIT_LCP_charlson.sql").read_text(encoding="utf-8")
        cls.expressions = cci.extract_case_expressions(cls.sql)
        cls.connection = sqlite3.connect(":memory:")
        cls.oracle = "SELECT " + ",".join(
            "CASE WHEN " + cls.expressions[name] + " THEN 1 ELSE 0 END AS " + name
            for name in cci.FLAGS) + " FROM (SELECT ? AS icd9_code, ? AS icd10_code)"
        score = re.search(r",\s*age_score\s*(\+\s*myocardial_infarct.*?)\s+AS\s+charlson_comorbidity_index",
                          cls.sql, re.I | re.S)
        if score is None:
            raise AssertionError("Pinned original score expression missing")
        expression = score.group(1).strip().lstrip("+").strip()
        expression = re.sub(r"\bGREATEST\b", "MAX", expression, flags=re.I)
        cls.score_oracle = ("SELECT " + expression + " FROM (SELECT "
                            + ",".join("? AS " + name for name in cci.FLAGS) + ")")

    @classmethod
    def tearDownClass(cls):
        cls.connection.close()

    def assert_sql_equivalent(self, version, code):
        normalized = cci.normalize_code(code)
        row = self.connection.execute(self.oracle,
                                      (normalized, None) if version == 9 else (None, normalized)).fetchone()
        expected = frozenset(name for name, present in zip(cci.FLAGS, row) if present)
        self.assertEqual(cci.icd_flags(version, code), expected,
                         msg="ICD mapping diverges from pinned SQL for a fabricated test code")

    def test_all_rule_literals_extensions_ranges_and_short_codes_match_original_sql(self):
        probes = set()
        for rules in cci.load_mapping()["conditions"].values():
            for rule in rules:
                values = (rule["values"] if rule["op"] == "in" else
                          [rule["value"]] if rule["op"] == "equals" else
                          [rule["lower"], rule["upper"]])
                for value in values:
                    probes.update((rule["version"], code) for code in
                                  (value, value + "0", value + "9", value[:-1]) if code)
                    if rule["op"] == "between":
                        for delta in (-1, 1):
                            adjacent = increment_ascii_code(value, delta)
                            if adjacent:
                                probes.add((rule["version"], adjacent))
        self.assertGreater(len(probes), 500)
        for version, code in sorted(probes):
            with self.subTest(version=version, code=code):
                self.assert_sql_equivalent(version, code)

    def test_seeded_unmatched_and_mixed_prefixes_match_sql(self):
        randomizer = random.Random(20261127)
        for _ in range(600):
            version = randomizer.choice((9, 10))
            length = randomizer.randint(1, 7)
            alphabet = "0123456789" if version == 9 else "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            code = "".join(randomizer.choice(alphabet) for _ in range(length))
            self.assert_sql_equivalent(version, code)

    def test_decimal_case_zero_preservation_and_multiple_flags(self):
        self.assertEqual(cci.icd_flags(" 10 ", " j44.1 "), frozenset({"chronic_pulmonary_disease"}))
        self.assertIn("aids", cci.icd_flags(9, "042"))
        self.assertNotIn("aids", cci.icd_flags(9, "42"))
        self.assertEqual(cci.icd_flags(9, "404.03"),
                         frozenset({"congestive_heart_failure", "renal_disease"}))
        # Do not silently force every SQL prefix to full length. This is SQL's
        # lexical BETWEEN result for an incomplete fabricated category string.
        self.assertIn("malignant_cancer", cci.icd_flags(9, "195"))
        self.assert_sql_equivalent(9, "195")
        self.assert_sql_equivalent(9, "174")

    def test_score_uses_severity_maxima_without_age(self):
        for flags, expected in (
            (set(), 0), ({"chronic_pulmonary_disease"}, 1),
            ({"mild_liver_disease", "severe_liver_disease"}, 3),
            ({"diabetes_without_cc", "diabetes_with_cc"}, 2),
            ({"malignant_cancer", "metastatic_solid_tumor"}, 6),
            ({"congestive_heart_failure", "renal_disease"}, 3),
            (set(cci.FLAGS), 29),
        ):
            with self.subTest(flags=flags):
                self.assertEqual(cci.score_no_age(flags), expected)
                row = self.connection.execute(self.score_oracle,
                    tuple(int(name in flags) for name in cci.FLAGS)).fetchone()
                self.assertEqual(row[0], expected)
        self.assertFalse(cci.load_mapping()["age_adjusted"])

    def test_all_single_pair_and_seeded_flag_scores_match_sql(self):
        selections = [set(combo) for n in (0, 1, 2) for combo in combinations(cci.FLAGS, n)]
        randomizer = random.Random(27)
        selections.extend({name for name in cci.FLAGS if randomizer.random() < .5} for _ in range(400))
        for flags in selections:
            expected = self.connection.execute(self.score_oracle,
                tuple(int(name in flags) for name in cci.FLAGS)).fetchone()[0]
            self.assertEqual(cci.score_no_age(flags), expected)

    def test_invalid_input_and_unknown_flags_are_rejected_without_coercion(self):
        for version, code in ((9.0, "042"), (True, "042"), (11, "J441"),
                              (9, 42), (9, "04 2"), (10, "J44/1")):
            with self.subTest(version=version, code=code), self.assertRaises(ValueError):
                cci.icd_flags(version, code)
        self.assertEqual(cci.icd_flags(9, None), frozenset())
        self.assertEqual(cci.icd_flags(10, " "), frozenset())
        for flags in ({"age_score": 4}, {"renal_disease": 2}, {"invented_flag"}, "renal_disease"):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                cci.score_no_age(flags)

    def test_allowlist_parser_rejects_changed_unsupported_predicate(self):
        modified = self.sql.replace("SUBSTR(icd9_code, 1, 3) IN ('410', '412')",
                                    "COALESCE(icd9_code, '') = '410'", 1)
        with self.assertRaises(ValueError):
            cci.parse_sql(modified)
        with self.assertRaises(ValueError):
            cci.extract_case_expressions(self.sql.replace("AS aids", "AS unknown_flag", 1))

    def test_compiled_mapping_and_source_tampering_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            shutil.copyfile(self.directory / "MIT_LCP_charlson.sql", directory / "MIT_LCP_charlson.sql")
            mapping = json.loads((self.directory / "quan_mapping.json").read_text())
            mapping["conditions"]["myocardial_infarct"][0]["values"][0] = "999"
            (directory / "quan_mapping.json").write_text(json.dumps(mapping))
            cci.load_mapping.cache_clear()
            with patch.object(cci, "reference_directory", return_value=directory), self.assertRaises(ValueError):
                cci.load_mapping()
            cci.load_mapping.cache_clear()
            with (directory / "MIT_LCP_charlson.sql").open("a") as stream:
                stream.write("-- fabricated source mutation\n")
            with self.assertRaises(ValueError):
                cci.build_mapping(directory / "MIT_LCP_charlson.sql", directory / "new.json")
        cci.load_mapping.cache_clear()


if __name__ == "__main__":
    unittest.main()
