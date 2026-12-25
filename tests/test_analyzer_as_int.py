import math
import runpy
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ANALYZER_PATH = PROJECT_ROOT / "experiments" / "analyze_v3c_v3d_three_policy.py"
AS_INT = runpy.run_path(str(ANALYZER_PATH))["as_int"]
SOURCE = Path("regression_test_input")


class TestAnalyzerAsInt(unittest.TestCase):

    def test_accepts_valid_integer_values(self):
        cases = [
            (0, 0),
            (-7, -7),
            (10**100, 10**100),
            (3.0, 3),
            (-2.0, -2),
            ("42", 42),
            (" 42 ", 42),
            ("1.0", 1),
            ("-3.000", -3),
            ("1e100", 10**100),
            (str(10**100), 10**100),
            ("9007199254740993.0", 9007199254740993),
        ]

        for value, expected in cases:
            with self.subTest(value=repr(value)):
                self.assertEqual(AS_INT(value, "test_field", SOURCE), expected)

    def test_rejects_fractional_values(self):
        cases = [1.5, -1.5, "1.5", "-2.25", "9007199254740993.5"]

        for value in cases:
            with self.subTest(value=repr(value)):
                with self.assertRaisesRegex(RuntimeError, "not an integer"):
                    AS_INT(value, "test_field", SOURCE)

    def test_rejects_booleans(self):
        for value in (True, False):
            with self.subTest(value=value):
                with self.assertRaisesRegex(RuntimeError, "not an integer"):
                    AS_INT(value, "test_field", SOURCE)

    def test_rejects_non_finite_values(self):
        cases = [
            math.inf,
            -math.inf,
            math.nan,
            "Infinity",
            "-Infinity",
            "NaN",
        ]

        for value in cases:
            with self.subTest(value=repr(value)):
                with self.assertRaisesRegex(RuntimeError, "not an integer"):
                    AS_INT(value, "test_field", SOURCE)

    def test_rejects_invalid_types_and_strings(self):
        cases = [None, [], {}, "abc", "", "   ", 1 + 2j]

        for value in cases:
            with self.subTest(value=repr(value)):
                with self.assertRaisesRegex(RuntimeError, "not an integer"):
                    AS_INT(value, "test_field", SOURCE)


if __name__ == "__main__":
    unittest.main()
