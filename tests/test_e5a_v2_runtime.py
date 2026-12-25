import unittest

from src.action_manager import ActionManager
from src.progressive_resource_manager import ProgressiveResourceManager
from src.e5a_v2_runtime import (
    build_e5a_v2_runtime_action_mask,
    release_resources_for_decision,
    resource_accounting_snapshot,
    validate_selected_action_index,
)


COMPUTE_COSTS = {0: 0, 1: 250, 2: 500, 3: 1000}
LABEL_COST = 1
MEMORY_CAPACITY = 10


class FakeMemory:
    def __init__(self, used=0, capacity=MEMORY_CAPACITY):
        self.used = used
        self.capacity = capacity

    def get_memory_status(self):
        return {"used": self.used, "capacity": self.capacity}


class FakeEnvironment:
    def __init__(self, resource_manager, action_manager, memory_manager):
        self.resources = resource_manager
        self.actions = action_manager
        self.memory = memory_manager

    def build_action_mask(self):
        resources = self.resources.get_resources()
        memory = self.memory.get_memory_status()
        feasible = self.actions.get_feasible_actions(
            label_budget=resources["labels"],
            compute_budget=resources["compute"],
            memory_used=memory["used"],
            memory_capacity=memory["capacity"],
            compute_costs=COMPUTE_COSTS,
            label_cost=LABEL_COST,
        )
        return self.actions.get_feasible_mask(feasible)


class TestE5AV2Runtime(unittest.TestCase):
    def make_components(self, *, labels=10, compute=300, total_steps=4,
                        memory_used=0):
        resources = ProgressiveResourceManager(
            label_budget=labels,
            compute_budget=compute,
            total_steps=total_steps,
        )
        actions = ActionManager()
        memory = FakeMemory(memory_used)
        environment = FakeEnvironment(resources, actions, memory)
        return resources, actions, memory, environment

    def mask(self, resources, actions, memory, environment):
        return build_e5a_v2_runtime_action_mask(
            environment=environment,
            action_manager=actions,
            memory_manager=memory,
            resource_manager=resources,
            compute_costs=COMPUTE_COSTS,
        )

    def test_release_for_current_decision_precedes_mask_construction(self):
        resources, actions, memory, env = self.make_components(
            labels=100, compute=1000, total_steps=4
        )
        released = release_resources_for_decision(resources, 1)
        self.assertEqual(released, {"labels": 25, "compute": 250})
        mask = self.mask(resources, actions, memory, env)
        # Label + DISCARD + tier 1 is action ID 14 (index 13).
        self.assertTrue(mask[13])

    def test_same_step_release_is_idempotent_for_next_loop_entry(self):
        resources, _, _, _ = self.make_components(compute=1000, total_steps=4)
        first = release_resources_for_decision(resources, 1)
        repeated = release_resources_for_decision(resources, 1)
        self.assertEqual(first, {"labels": 2, "compute": 250})
        self.assertEqual(repeated, {"labels": 0, "compute": 0})
        self.assertEqual(resources.get_resources(), {"labels": 2, "compute": 250})

    def test_label_only_store_allowed_when_remaining_pool_can_fund_tier_one(self):
        resources, actions, memory, env = self.make_components(
            labels=10, compute=250, total_steps=2
        )
        release_resources_for_decision(resources, 1)
        mask = self.mask(resources, actions, memory, env)
        self.assertTrue(mask[16])  # Action ID 17: label + STORE + tier 0.

    def test_label_only_store_blocked_when_total_remaining_compute_is_below_tier_one(self):
        resources, actions, memory, env = self.make_components(
            labels=10, compute=249, total_steps=2
        )
        release_resources_for_decision(resources, 1)
        mask = self.mask(resources, actions, memory, env)
        self.assertFalse(mask[16])

    def test_available_and_unreleased_compute_are_combined_for_future_viability(self):
        resources, actions, memory, env = self.make_components(
            labels=10, compute=250, total_steps=2
        )
        # Release 125 credits at step 1, then spend none. The pool is 125
        # available + 125 unreleased = 250, enough for a later tier-1 update.
        release_resources_for_decision(resources, 1)
        mask = self.mask(resources, actions, memory, env)
        self.assertTrue(mask[16])

    def test_label_only_store_blocked_when_no_future_decision_remains(self):
        resources, actions, memory, env = self.make_components(
            labels=10, compute=1000, total_steps=1
        )
        release_resources_for_decision(resources, 1)
        mask = self.mask(resources, actions, memory, env)
        self.assertFalse(mask[16])

    def test_currently_unaffordable_compute_action_remains_blocked_by_base_mask(self):
        resources, actions, memory, env = self.make_components(
            labels=10, compute=1000, total_steps=10
        )
        release_resources_for_decision(resources, 1)
        mask = self.mask(resources, actions, memory, env)
        # At step 1, 100 compute credits are released (< tier-1 cost 250).
        self.assertFalse(mask[13])  # ID 14: labelled DISCARD + tier 1.

    def test_unlabelled_store_remains_blocked(self):
        resources, actions, memory, env = self.make_components(
            labels=10, compute=1000, total_steps=4, memory_used=1
        )
        release_resources_for_decision(resources, 1)
        mask = self.mask(resources, actions, memory, env)
        for index, action in enumerate(actions.generate_actions()):
            if action["label"] == 0 and action["memory"] in ("STORE", "REPLACE"):
                self.assertFalse(mask[index])

    def test_abstain_available_with_zero_initial_release(self):
        resources, actions, memory, env = self.make_components(
            labels=100, compute=1000, total_steps=10015
        )
        release_resources_for_decision(resources, 1)
        mask = self.mask(resources, actions, memory, env)
        self.assertTrue(mask[0])

    def test_abstain_available_after_budgets_are_exhausted(self):
        resources, actions, memory, env = self.make_components(
            labels=1, compute=1, total_steps=1
        )
        release_resources_for_decision(resources, 1)
        resources.consume_label()
        resources.consume_compute(1)
        mask = self.mask(resources, actions, memory, env)
        self.assertTrue(mask[0])
        self.assertEqual(sum(mask), 1)

    def test_runtime_mask_never_reenables_base_infeasible_actions(self):
        resources, actions, memory, env = self.make_components(
            labels=0, compute=0, total_steps=4
        )
        release_resources_for_decision(resources, 1)
        base = env.build_action_mask()
        mask = self.mask(resources, actions, memory, env)
        for index, allowed in enumerate(base):
            if not allowed:
                self.assertFalse(mask[index])

    def test_selected_action_guard_accepts_feasible_index(self):
        mask = [False] * 24
        mask[0] = True
        validate_selected_action_index(0, mask)

    def test_selected_action_guard_rejects_infeasible_index(self):
        mask = [False] * 24
        mask[0] = True
        with self.assertRaises(ValueError):
            validate_selected_action_index(1, mask)

    def test_selected_action_guard_rejects_invalid_index(self):
        with self.assertRaises(ValueError):
            validate_selected_action_index(24, [True] + [False] * 23)

    def test_accounting_snapshot_checks_both_resource_invariants(self):
        resources, _, _, _ = self.make_components(
            labels=100, compute=1000, total_steps=4
        )
        release_resources_for_decision(resources, 1)
        resources.consume_label()
        resources.consume_compute(250)
        snapshot = resource_accounting_snapshot(resources)
        self.assertEqual(snapshot["labels_total"], 100)
        self.assertEqual(snapshot["labels_released"], 25)
        self.assertEqual(snapshot["labels_spent"], 1)
        self.assertEqual(snapshot["labels_available"], 24)
        self.assertEqual(snapshot["labels_unreleased"], 75)
        self.assertEqual(snapshot["compute_total"], 1000)
        self.assertEqual(snapshot["compute_released"], 250)
        self.assertEqual(snapshot["compute_spent"], 250)
        self.assertEqual(snapshot["compute_available"], 0)
        self.assertEqual(snapshot["compute_unreleased"], 750)

    def test_accounting_snapshot_rejects_inconsistent_manager_output(self):
        class BrokenResources:
            def get_accounting(self):
                data = ProgressiveResourceManager(10, 100, 2).get_accounting()
                data["compute_released"] = 1
                return data

        with self.assertRaises(RuntimeError):
            resource_accounting_snapshot(BrokenResources())


if __name__ == "__main__":
    unittest.main()
