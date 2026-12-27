import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.open_world_causal_dqn_pilot_v3c import linear_epsilon


class V3CEpsilonScheduleTests(unittest.TestCase):

    def test_full_stream_start_value(self):
        self.assertEqual(
            linear_epsilon(0, 10015, 1.0, 0.05),
            1.0,
        )

    def test_full_stream_end_value(self):
        self.assertAlmostEqual(
            linear_epsilon(10014, 10015, 1.0, 0.05),
            0.05,
        )

    def test_first_40_steps_keep_full_stream_epsilon(self):
        value = linear_epsilon(39, 10015, 1.0, 0.05)
        self.assertAlmostEqual(value, 0.996301, places=5)
        self.assertGreater(value, 0.99)

    def test_40_step_full_horizon_reaches_end(self):
        self.assertAlmostEqual(
            linear_epsilon(39, 40, 1.0, 0.05),
            0.05,
        )

    def test_rejects_invalid_step_index(self):
        for step in (-1, 40, True, 1.5):
            with self.subTest(step=step):
                with self.assertRaises(ValueError):
                    linear_epsilon(step, 40, 1.0, 0.05)

    def test_rejects_invalid_total_steps(self):
        for total in (0, -1, True, 1.5):
            with self.subTest(total=total):
                with self.assertRaises(ValueError):
                    linear_epsilon(0, total, 1.0, 0.05)

    def test_rejects_invalid_epsilon_values(self):
        for start, end in (
            (-0.1, 0.05),
            (1.1, 0.05),
            (True, 0.05),
            (1.0, float("nan")),
        ):
            with self.subTest(start=start, end=end):
                with self.assertRaises(ValueError):
                    linear_epsilon(0, 40, start, end)


if __name__ == "__main__":
    unittest.main()
