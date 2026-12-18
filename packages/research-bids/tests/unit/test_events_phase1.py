from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from research_platform.bids.events.writers import _serialize_timing, write_events_tsv


@unittest.skipUnless(importlib.util.find_spec("pandas") is not None, "pandas is not installed")
class PandasWriterContractTests(unittest.TestCase):
    def test_pandas_backend_preserves_onset_strings_and_normalizes_response_time(self) -> None:
        rows = [
            {"onset": "90.48271683300845", "duration": "3.0", "response_time": "1.7962680830387399"},
            {"onset": 509.14106433297275, "duration": "10.0", "response_time": "n/a"},
            {"onset": "0.1", "duration": "1.7962680830387399", "response_time": "1.79626808303874"},
            {"onset": "90.482716833008450", "duration": "1.00000000000000001", "response_time": "1.00000000000000002"},
            {"onset": 509.14106433297275, "duration": 1.2345678901234567, "response_time": "0.5372"},
            {"onset": "0.0", "duration": "3.000", "response_time": Decimal("0.123456789012345678900")},
            {"onset": "1.0", "duration": 10, "response_time": "2.5000e-3"},
            {"onset": "2.0", "duration": "-0.00", "response_time": -0.0},
            {"onset": "3.0", "duration": None, "response_time": "n/a"},
            {"onset": "4.0", "duration": "1_000", "response_time": "invalid"},
            {"onset": "5.0", "duration": float("nan"), "response_time": Decimal("NaN")},
            {"onset": "6.0", "duration": "inf", "response_time": "-Infinity"},
            {"onset": "7.0", "response_time": ""},
        ]
        columns = ["onset", "duration", "response_time"]

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "events.tsv"
            write_events_tsv(output_path, rows, columns, backend="pandas")
            result = output_path.read_bytes()

        self.assertEqual(
            result,
            b"onset\tduration\tresponse_time\n"
            b"90.48271683300845\t3.0\t1.7962680830387399\n"
            b"509.14106433297275\t10.0\tn/a\n"
            b"0.1\t1.7962680830387399\t1.79626808303874\n"
            b"90.482716833008450\t1.00000000000000001\t1.00000000000000002\n"
            b"509.14106433297275\t1.2345678901234567\t0.5372\n"
            b"0.0\t3.0\t0.1234567890123456789\n"
            b"1.0\t10.0\t0.0025\n"
            b"2.0\t-0.0\t-0.0\n"
            b"3.0\tn/a\tn/a\n"
            b"4.0\tn/a\tn/a\n"
            b"5.0\tn/a\tn/a\n"
            b"6.0\tinf\t-inf\n"
            b"7.0\tn/a\tn/a\n",
        )

    def test_pandas_backend_serializes_before_dtype_inference(self) -> None:
        rows = [
            {"duration": 9007199254740993, "response_time": 9007199254740993},
            {"duration": 1.2345678901234567, "response_time": None},
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "events.tsv"
            write_events_tsv(path, rows, ["response_time", "duration"], backend="pandas")
            self.assertEqual(
                path.read_bytes(),
                b"response_time\tduration\n"
                b"9007199254740993.0\t9007199254740993.0\n"
                b"n/a\t1.2345678901234567\n",
            )


class TimingSerializationTests(unittest.TestCase):
    def test_serializes_original_values_without_rounding(self) -> None:
        cases = [
            (Decimal("0.123456789012345678900"), "0.1234567890123456789"),
            (1e-5, "1e-05"),
            (" 3.000 ", "3.0"),
            ("2.5000e-3", "0.0025"),
            ("1e-5", "1e-05"),
            ("2.500e+1000000", "2.5e+1000000"),
            ("2.500e-1000000", "2.5e-1000000"),
            ("-0e-1000000", "-0.0"),
            (-0.0, "-0.0"),
            (None, "n/a"),
            ("n/a", "n/a"),
            ("", "n/a"),
            ("1_000", "n/a"),
            ("invalid", "n/a"),
            (float("nan"), "n/a"),
            (Decimal("sNaN"), "n/a"),
            ("+Infinity", "inf"),
            (float("-inf"), "-inf"),
        ]
        with localcontext() as context:
            context.prec = 3
            context.clear_flags()
            for value, expected in cases:
                with self.subTest(value=value):
                    self.assertEqual(_serialize_timing(value), expected)
            self.assertFalse(context.flags[InvalidOperation])


if __name__ == "__main__":
    unittest.main()
