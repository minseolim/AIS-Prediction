"""Offline checks for the synthetic input example; no API or model weights."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from prepare_sample import COLUMNS, load_cases

ROOT = Path(__file__).resolve().parents[1]


class SampleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write_csv(self, rows):
        path = self.root / "input.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(COLUMNS)
            writer.writerows(rows)
        return path

    def test_public_sample(self):
        inputs, references, labeled_rows = load_cases(ROOT / "Sample_Data.csv")
        self.assertEqual(len(inputs), 20)
        self.assertEqual(sum(len(x["examinations"]) for x in inputs), 37)
        self.assertEqual(len({x["case_id"] for x in inputs}), 20)
        self.assertEqual(labeled_rows, 0)
        self.assertIsNone(references)
        self.assertTrue(all(set(x) == {"case_id", "examinations"} for x in inputs))

    def test_missing_references_are_not_empty_reference_sets(self):
        with self.assertRaisesRegex(ValueError, "Reference labels unavailable"):
            load_cases(ROOT / "Sample_Data.csv", require_references=True)

    def test_duplicate_case_region_is_rejected(self):
        path = self.write_csv([
            ["CASE_A", "Head", "Synthetic finding A", ""],
            ["CASE_A", "Head", "Synthetic finding B", ""],
        ])
        with self.assertRaisesRegex(ValueError, "Duplicate case/region"):
            load_cases(path)

    def test_blank_report_is_rejected(self):
        path = self.write_csv([["CASE_A", "Head", " ", ""]])
        with self.assertRaisesRegex(ValueError, "Missing case ID, region or report"):
            load_cases(path)

    def test_references_are_separate_and_deduplicated(self):
        path = self.write_csv([
            ["CASE_A", "Head", "Synthetic finding A", '["CODE_A"]'],
            ["CASE_A", "Chest", "Synthetic finding B", '["CODE_A", "CODE_B"]'],
        ])
        inputs, references, labeled_rows = load_cases(path, require_references=True)
        self.assertEqual(labeled_rows, 2)
        self.assertEqual(len(inputs), 1)
        self.assertNotIn("reference_ais_codes", inputs[0])
        self.assertEqual(references, [
            {"case_id": "CASE_A", "reference_ais_codes": ["CODE_A", "CODE_B"]}
        ])

    def test_cli_export_and_no_overwrite(self):
        out = self.root / "inputs.jsonl"
        cmd = [sys.executable, str(ROOT / "prepare_sample.py"),
               str(ROOT / "Sample_Data.csv"), "--output", str(out)]
        first = subprocess.run(cmd, capture_output=True, text=True, check=True)
        self.assertIn("Encounters: 20", first.stdout)
        original = out.read_text(encoding="utf-8")
        records = [json.loads(line) for line in original.splitlines()]
        self.assertEqual(len(records), 20)
        second = subprocess.run(cmd, capture_output=True, text=True)
        self.assertNotEqual(second.returncode, 0)
        self.assertEqual(out.read_text(encoding="utf-8"), original)


if __name__ == "__main__":
    unittest.main()
