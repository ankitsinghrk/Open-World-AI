import unittest

from src.state_builder import StateBuilder


class TestStateBuilderComputeBudget(unittest.TestCase):

    def test_default_budget_preserves_existing_behavior(self):
        builder = StateBuilder()

        self.assertEqual(builder.initial_compute_budget, 1000)
        self.assertEqual(
            builder.calculate_compute_remaining({"compute": 1000}),
            1.0,
        )
        self.assertEqual(
            builder.calculate_compute_remaining({"compute": 500}),
            0.5,
        )

    def test_four_credit_budget(self):
        builder = StateBuilder(initial_compute_budget=1000)
        self.assertEqual(
            builder.calculate_compute_remaining({"compute": 1000}),
            1.0,
        )

    def test_forty_credit_budget(self):
        builder = StateBuilder(initial_compute_budget=10000)

        self.assertEqual(
            builder.calculate_compute_remaining({"compute": 10000}),
            1.0,
        )
        self.assertEqual(
            builder.calculate_compute_remaining({"compute": 5000}),
            0.5,
        )

    def test_one_hundred_credit_budget(self):
        builder = StateBuilder(initial_compute_budget=25000)

        self.assertEqual(
            builder.calculate_compute_remaining({"compute": 25000}),
            1.0,
        )
        self.assertEqual(
            builder.calculate_compute_remaining({"compute": 12500}),
            0.5,
        )

    def test_zero_remaining_budget(self):
        builder = StateBuilder(initial_compute_budget=10000)
        self.assertEqual(
            builder.calculate_compute_remaining({"compute": 0}),
            0.0,
        )

    def test_rejects_invalid_initial_budgets(self):
        for value in (0, -1, True, 1.5, "1000", None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    StateBuilder(initial_compute_budget=value)

    def test_rejects_remaining_budget_above_initial(self):
        builder = StateBuilder(initial_compute_budget=10000)

        with self.assertRaises(ValueError):
            builder.calculate_compute_remaining({"compute": 10001})

    def test_rejects_negative_remaining_budget(self):
        builder = StateBuilder(initial_compute_budget=10000)

        with self.assertRaises(ValueError):
            builder.calculate_compute_remaining({"compute": -1})

    def test_rejects_invalid_remaining_budget_types(self):
        builder = StateBuilder(initial_compute_budget=10000)

        for value in (True, "100", None, float("inf"), float("nan")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    builder.calculate_compute_remaining({"compute": value})


if __name__ == "__main__":
    unittest.main()
