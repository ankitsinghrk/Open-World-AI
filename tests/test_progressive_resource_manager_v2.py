import unittest

from src.progressive_resource_manager import ProgressiveResourceManager


class TestProgressiveResourceManagerV2(unittest.TestCase):
    HORIZON = 10_015

    def test_initial_balances_are_zero_and_totals_are_preserved(self):
        manager = ProgressiveResourceManager(100, 25_000, self.HORIZON)

        self.assertEqual(manager.get_resources(), {"labels": 0, "compute": 0})
        self.assertEqual(manager.initial_label_budget, 100)
        self.assertEqual(manager.initial_compute_budget, 25_000)
        self.assertEqual(manager.get_accounting()["labels_unreleased"], 100)
        self.assertEqual(manager.get_accounting()["compute_unreleased"], 25_000)

    def test_rejects_invalid_constructor_values(self):
        invalid_values = (-1, 1.5, True, "10")
        for value in invalid_values:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    ProgressiveResourceManager(value, 1_000, self.HORIZON)
                with self.assertRaises(ValueError):
                    ProgressiveResourceManager(100, value, self.HORIZON)
                with self.assertRaises(ValueError):
                    ProgressiveResourceManager(100, 1_000, value)

        with self.assertRaises(ValueError):
            ProgressiveResourceManager(100, 1_000, 0)

    def test_first_label_is_released_at_step_101(self):
        manager = ProgressiveResourceManager(100, 1_000, self.HORIZON)

        for step in range(1, 101):
            manager.release_for_step(step)
        self.assertEqual(manager.label_budget, 0)

        released = manager.release_for_step(101)
        self.assertEqual(released["labels"], 1)
        self.assertEqual(manager.label_budget, 1)

    def test_first_tier_one_compute_availability_for_all_conditions(self):
        cases = (
            (1_000, 2_504),
            (10_000, 251),
            (25_000, 101),
        )
        for total_compute, expected_step in cases:
            with self.subTest(total_compute=total_compute):
                manager = ProgressiveResourceManager(
                    100, total_compute, self.HORIZON
                )
                for step in range(1, expected_step):
                    manager.release_for_step(step)
                    self.assertLess(manager.compute_budget, 250)
                manager.release_for_step(expected_step)
                self.assertGreaterEqual(manager.compute_budget, 250)

    def test_released_resources_carry_forward_when_unspent(self):
        manager = ProgressiveResourceManager(100, 10_000, self.HORIZON)
        for step in range(1, 252):
            manager.release_for_step(step)

        accounting = manager.get_accounting()
        self.assertEqual(accounting["labels_released"], 2)
        self.assertEqual(accounting["labels_available"], 2)
        self.assertEqual(accounting["compute_released"], 250)
        self.assertEqual(accounting["compute_available"], 250)
        self.assertEqual(accounting["labels_spent"], 0)
        self.assertEqual(accounting["compute_spent"], 0)

    def test_same_step_release_is_idempotent(self):
        manager = ProgressiveResourceManager(100, 25_000, self.HORIZON)
        first = manager.release_for_step(1)
        second = manager.release_for_step(1)

        self.assertEqual(second, {"labels": 0, "compute": 0})
        self.assertEqual(
            manager.get_accounting()["labels_released"],
            first["labels"],
        )
        self.assertEqual(
            manager.get_accounting()["compute_released"],
            first["compute"],
        )

    def test_release_must_be_sequential(self):
        manager = ProgressiveResourceManager(100, 1_000, self.HORIZON)
        with self.assertRaises(ValueError):
            manager.release_for_step(2)

        manager.release_for_step(1)
        with self.assertRaises(ValueError):
            manager.release_for_step(3)
        with self.assertRaises(ValueError):
            manager.release_for_step(0)

    def test_release_cannot_exceed_horizon(self):
        manager = ProgressiveResourceManager(100, 1_000, 2)
        manager.release_for_step(1)
        manager.release_for_step(2)
        with self.assertRaises(ValueError):
            manager.release_for_step(3)

    def test_final_step_releases_exact_total_budgets(self):
        manager = ProgressiveResourceManager(100, 25_000, self.HORIZON)
        for step in range(1, self.HORIZON + 1):
            manager.release_for_step(step)

        accounting = manager.get_accounting()
        self.assertEqual(accounting["labels_released"], 100)
        self.assertEqual(accounting["labels_available"], 100)
        self.assertEqual(accounting["compute_released"], 25_000)
        self.assertEqual(accounting["compute_available"], 25_000)
        self.assertEqual(accounting["labels_unreleased"], 0)
        self.assertEqual(accounting["compute_unreleased"], 0)

    def test_consumes_and_tracks_one_label(self):
        manager = ProgressiveResourceManager(100, 1_000, 100)
        manager.release_for_step(1)
        manager.consume_label()

        accounting = manager.get_accounting()
        self.assertEqual(manager.get_resources()["labels"], 0)
        self.assertEqual(accounting["labels_spent"], 1)
        self.assertEqual(accounting["labels_released"], 1)

    def test_rejects_label_consumption_without_available_release(self):
        manager = ProgressiveResourceManager(100, 1_000, 100)
        with self.assertRaises(ValueError):
            manager.consume_label()
        self.assertEqual(manager.get_accounting()["labels_spent"], 0)

    def test_consumes_compute_and_tracks_spending(self):
        manager = ProgressiveResourceManager(100, 1_000, 1)
        manager.release_for_step(1)
        manager.consume_compute(750)

        accounting = manager.get_accounting()
        self.assertEqual(manager.compute_budget, 250)
        self.assertEqual(accounting["compute_spent"], 750)
        self.assertEqual(accounting["compute_released"], 1_000)

    def test_rejects_compute_spending_beyond_available_balance(self):
        manager = ProgressiveResourceManager(100, 1_000, 1)
        manager.release_for_step(1)
        with self.assertRaises(ValueError):
            manager.consume_compute(1_001)
        self.assertEqual(manager.compute_budget, 1_000)
        self.assertEqual(manager.get_accounting()["compute_spent"], 0)

    def test_zero_compute_consumption_is_allowed(self):
        manager = ProgressiveResourceManager(100, 1_000, 1)
        manager.release_for_step(1)
        self.assertEqual(manager.consume_compute(0), 1_000)

    def test_rejects_invalid_compute_costs(self):
        manager = ProgressiveResourceManager(100, 1_000, 1)
        manager.release_for_step(1)
        for cost in (-1, 1.5, True, "250"):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    manager.consume_compute(cost)

    def test_restores_consumed_label_for_environment_rollback(self):
        manager = ProgressiveResourceManager(100, 1_000, 1)
        manager.release_for_step(1)
        manager.consume_label()
        manager.restore_label()

        accounting = manager.get_accounting()
        self.assertEqual(accounting["labels_available"], 100)
        self.assertEqual(accounting["labels_spent"], 0)
        self.assertEqual(accounting["labels_released"], 100)

    def test_restores_consumed_compute_for_environment_rollback(self):
        manager = ProgressiveResourceManager(100, 1_000, 1)
        manager.release_for_step(1)
        manager.consume_compute(500)
        manager.restore_compute(500)

        accounting = manager.get_accounting()
        self.assertEqual(accounting["compute_available"], 1_000)
        self.assertEqual(accounting["compute_spent"], 0)
        self.assertEqual(accounting["compute_released"], 1_000)

    def test_rejects_restore_without_prior_spending(self):
        manager = ProgressiveResourceManager(100, 1_000, 1)
        manager.release_for_step(1)
        with self.assertRaises(ValueError):
            manager.restore_label()
        with self.assertRaises(ValueError):
            manager.restore_compute(1)

    def test_restoration_cannot_exceed_spent_amount(self):
        manager = ProgressiveResourceManager(100, 1_000, 1)
        manager.release_for_step(1)
        manager.consume_compute(100)
        with self.assertRaises(ValueError):
            manager.restore_compute(101)
        self.assertEqual(manager.get_accounting()["compute_spent"], 100)

    def test_environment_compatible_attributes_and_methods(self):
        manager = ProgressiveResourceManager(100, 1_000, 1)
        manager.release_for_step(1)

        label_before = manager.label_budget
        compute_before = manager.compute_budget
        manager.consume_label()
        manager.consume_compute(250)
        manager.restore_label()
        manager.restore_compute(250)

        self.assertEqual(manager.label_budget, label_before)
        self.assertEqual(manager.compute_budget, compute_before)
        self.assertEqual(
            manager.get_resources(),
            {"labels": label_before, "compute": compute_before},
        )

    def test_accounting_invariants_hold_after_spend_release_and_rollback(self):
        manager = ProgressiveResourceManager(100, 25_000, self.HORIZON)
        for step in range(1, 102):
            manager.release_for_step(step)

        manager.consume_label()
        manager.consume_compute(250)
        manager.restore_label()
        manager.restore_compute(250)

        accounting = manager.get_accounting()
        self.assertEqual(
            accounting["labels_released"],
            accounting["labels_available"] + accounting["labels_spent"],
        )
        self.assertEqual(
            accounting["compute_released"],
            accounting["compute_available"] + accounting["compute_spent"],
        )
        self.assertEqual(
            accounting["labels_total"],
            accounting["labels_released"] + accounting["labels_unreleased"],
        )
        self.assertEqual(
            accounting["compute_total"],
            accounting["compute_released"] + accounting["compute_unreleased"],
        )


if __name__ == "__main__":
    unittest.main()
