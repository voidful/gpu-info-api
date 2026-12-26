import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from lookup import find_gpus
from update import record_key
from validators import compare_snapshots, validate_json_file, validate_output, ValidationError


class RecordTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / "test.json"

    def test_compare_classifies_changes_by_raw_key(self):
        old = self.file.parent / "old.json"
        old.write_text(json.dumps({"empty": {"Vendor": "AMD"}, "a": {"Model": "V1"}}))
        row = {"Vendor": "AMD", "Model": "V2"}
        self.file.write_text(json.dumps({"a": row, "b": row}))
        self.assertEqual(compare_snapshots(old, self.file), {
            "previous_count": 2, "current_count": 2, "added": ["b"],
            "removed": ["empty"], "changed": ["a"],
        })
        with self.assertRaises(ValidationError):
            compare_snapshots(self.file, old)
        old.write_text('{"key": {}, "key": {}}')
        with self.assertRaisesRegex(ValidationError, "Duplicate"):
            compare_snapshots(old, self.file)

    def test_small_valid_sample_and_full_output_have_different_limits(self):
        data = {"AMD_1": {"Vendor": "AMD", "Model": "Sample"}}
        self.file.write_text(json.dumps(data))
        self.assertTrue(validate_json_file(self.file))
        with self.assertRaisesRegex(ValidationError, "expected at least"):
            validate_output(data, self.file)

    def test_empty_records(self):
        for row in [None, "", [], {}, {"Vendor": ["AMD"], "Model": "name"},
                    {"Vendor": "Intel", "Model": "  "}, {"Vendor": "AMD", "Model": "nan"},
                    {"Vendor": "NVIDIA", "Code name": None}, {"Vendor": "   ", "Model": "test"}]:
            with self.subTest(row=row), self.assertRaisesRegex(ValidationError, "bad_gpu"):
                self.file.write_text(json.dumps({"bad_gpu": row}))
                validate_json_file(self.file)

    def test_duplicate_and_nonfinite_values(self):
        for text in ["{}", "[]", '{"gpu":{},"gpu":{}}',
                     '{"gpu":{"Vendor":"AMD","Model":"test","value":NaN}}']:
            self.file.write_text(text)
            with self.assertRaises(ValidationError):
                validate_json_file(self.file)

    def test_key_fallback_and_cross_snapshot_lookup(self):
        rows = {"a": {"Vendor": "AMD", "Model name": "nan", "Model": "Test 1", "Size (GB)": 1},
                "b": {"Model name": "Test 1", "Size (GiB)": 1},
                "c": {"Code name": "Test 123"}}
        self.assertEqual(record_key(rows["a"]), "AMD_Test_1")
        result = dict(find_gpus(rows, "test 1", exact=True))
        self.assertEqual(list(result), ["a", "b"])
        self.assertIn("Size (GB)", result["a"])
        self.assertIn("Size (GiB)", result["b"])
        self.assertEqual(len(list(find_gpus(rows, "Test 1"))), 3)

    def test_bundled_file(self):
        path = Path(__file__).resolve().parents[1] / "gpu.json"
        self.assertTrue(validate_json_file(path))
        rows = json.loads(path.read_text(encoding="utf-8"))
        self.assertTrue(list(find_gpus(rows, "GeForce RTX 4070", exact=True)))
