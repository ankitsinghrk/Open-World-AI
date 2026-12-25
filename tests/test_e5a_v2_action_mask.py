import unittest

from src.e5a_v2_action_mask import build_e5a_v2_action_mask


def canonical_actions():
    actions = []
    for label in (0, 1):
        for memory_index, operation in enumerate(("DISCARD", "STORE", "REPLACE")):
            for compute in (0, 1, 2, 3):
                actions.append({
                    "id": 12 * label + 4 * memory_index + compute + 1,
                    "label": label,
                    "memory": operation,
                    "compute": compute,
                })
    return actions


class TestE5AV2ActionMask(unittest.TestCase):
    def setUp(self):
        self.actions = canonical_actions()
        self.compute_costs = {0: 0, 1: 250, 2: 500, 3: 1000}

    def base_mask(self, labels=10, compute=1000, memory_used=0, capacity=10):
        # This is a deliberately permissive synthetic base mask. Tests here
        # isolate the V2 overlay; the existing ActionManager has its own suite.
        mask = [True] * 24
        for index, action in enumerate(self.actions):
            if action["label"] == 1 and labels < 1:
                mask[index] = False
            if self.compute_costs[action["compute"]] > compute:
                mask[index] = False
            if action["memory"] == "STORE" and memory_used >= capacity:
                mask[index] = False
            if action["memory"] == "REPLACE" and memory_used <= 0:
                mask[index] = False
        return mask

    def build(self, *, labels=10, compute=1000, memory_used=0,
              future_compute=1000, capacity=10, base_mask=None):
        if base_mask is None:
            base_mask = self.base_mask(
                labels=labels,
                compute=compute,
                memory_used=memory_used,
                capacity=capacity,
            )
        return build_e5a_v2_action_mask(
            base_mask=base_mask,
            actions=self.actions,
            memory_used=memory_used,
            future_compute_remaining=future_compute,
        )

    def test_abstain_action_one_is_available_with_empty_memory_and_zero_budgets(self):
        mask = self.build(labels=0, compute=0, memory_used=0, future_compute=0)
        self.assertTrue(mask[0])
        self.assertEqual(sum(mask), 1)

    def test_abstain_remains_available_when_all_future_compute_is_released(self):
        mask = self.build(labels=0, compute=0, memory_used=0, future_compute=0)
        self.assertTrue(mask[0])

    def test_unlabelled_store_and_replace_are_always_blocked(self):
        mask = self.build(memory_used=1)
        for index, action in enumerate(self.actions):
            if action["label"] == 0 and action["memory"] in ("STORE", "REPLACE"):
                self.assertFalse(mask[index], action)

    def test_unlabelled_positive_compute_is_blocked_when_memory_is_empty(self):
        mask = self.build(memory_used=0)
        for index, action in enumerate(self.actions):
            if action["label"] == 0 and action["compute"] > 0:
                self.assertFalse(mask[index], action)

    def test_unlabelled_positive_compute_is_allowed_with_existing_memory(self):
        mask = self.build(memory_used=1)
        self.assertTrue(mask[3])  # ID 4: no label, DISCARD, tier 3

    def test_labelled_discard_with_positive_compute_is_allowed_on_empty_memory(self):
        mask = self.build(memory_used=0)
        # IDs 14, 15, 16 are label + DISCARD + compute tiers 1, 2, 3.
        self.assertTrue(mask[13])
        self.assertTrue(mask[14])
        self.assertTrue(mask[15])

    def test_labelled_discard_with_zero_compute_is_blocked(self):
        mask = self.build(memory_used=0)
        self.assertFalse(mask[12])  # ID 13

    def test_label_only_store_is_allowed_while_future_compute_remains(self):
        mask = self.build(memory_used=0, future_compute=250)
        self.assertTrue(mask[16])  # ID 17: label + STORE + tier 0

    def test_label_only_store_is_blocked_after_future_compute_is_exhausted(self):
        mask = self.build(memory_used=0, future_compute=0)
        self.assertFalse(mask[16])  # ID 17

    def test_label_only_replace_is_allowed_with_memory_and_future_compute(self):
        mask = self.build(memory_used=1, future_compute=250)
        self.assertTrue(mask[20])  # ID 21: label + REPLACE + tier 0

    def test_label_only_replace_is_blocked_without_future_compute(self):
        mask = self.build(memory_used=1, future_compute=0)
        self.assertFalse(mask[20])  # ID 21

    def test_labelled_store_with_positive_compute_is_allowed_without_future_release(self):
        mask = self.build(memory_used=0, future_compute=0)
        self.assertTrue(mask[17])  # ID 18: label + STORE + tier 1

    def test_base_resource_constraints_are_never_overridden(self):
        base = self.base_mask(labels=0, compute=0, memory_used=0)
        mask = self.build(
            labels=0,
            compute=0,
            memory_used=0,
            future_compute=1000,
            base_mask=base,
        )
        for index, feasible in enumerate(base):
            if not feasible:
                self.assertFalse(mask[index])

    def test_mask_is_never_empty(self):
        for labels, compute, used, future in (
            (0, 0, 0, 0),
            (0, 0, 1, 0),
            (1, 0, 0, 0),
            (1, 250, 0, 0),
            (1, 0, 0, 250),
        ):
            mask = self.build(
                labels=labels,
                compute=compute,
                memory_used=used,
                future_compute=future,
            )
            self.assertTrue(any(mask))
            self.assertTrue(mask[0])

    def test_rejects_wrong_mask_length(self):
        with self.assertRaises(ValueError):
            self.build(base_mask=[True] * 23)

    def test_rejects_non_boolean_mask_values(self):
        base = self.base_mask()
        base[1] = 1
        with self.assertRaises(ValueError):
            self.build(base_mask=base)

    def test_rejects_noncanonical_action_order(self):
        actions = list(self.actions)
        actions[0], actions[1] = actions[1], actions[0]
        with self.assertRaises(ValueError):
            build_e5a_v2_action_mask(
                self.base_mask(), actions, memory_used=0,
                future_compute_remaining=100,
            )

    def test_rejects_base_mask_that_blocks_abstain(self):
        base = self.base_mask()
        base[0] = False
        with self.assertRaises(RuntimeError):
            self.build(base_mask=base)

    def test_rejects_invalid_memory_usage(self):
        with self.assertRaises(ValueError):
            self.build(memory_used=-1)

    def test_rejects_invalid_future_compute_amount(self):
        with self.assertRaises(ValueError):
            self.build(future_compute=-1)

    def test_rejects_boolean_future_compute_amount(self):
        with self.assertRaises(ValueError):
            self.build(future_compute=True)


if __name__ == "__main__":
    unittest.main()
