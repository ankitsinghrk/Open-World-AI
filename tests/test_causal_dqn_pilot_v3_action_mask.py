
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXP = ROOT / "experiments"
if str(EXP) not in sys.path:
    sys.path.insert(0, str(EXP))

from src.action_manager import ActionManager
from src.memory_manager import MemoryManager
from experiments.open_world_causal_dqn_pilot_v3 import (
    build_pilot_action_mask,
)


class FakeEnvironment:
    def __init__(self, mask):
        self.mask = list(mask)

    def build_action_mask(self):
        return list(self.mask)


class CausalDqnPilotV3ActionMaskTests(unittest.TestCase):

    def setUp(self):
        self.actions = ActionManager()
        self.base_mask = [True] * len(
            self.actions.generate_actions()
        )

    def is_action_allowed(
        self,
        mask,
        label,
        memory_operation,
        compute,
    ):
        matches = [
            mask[index]
            for index, action in enumerate(
                self.actions.generate_actions()
            )
            if (
                action["label"] == label
                and action["memory"] == memory_operation
                and action["compute"] == compute
            )
        ]

        self.assertEqual(len(matches), 1)
        return matches[0]

    def test_empty_memory_blocks_unlabelled_positive_compute(self):
        memory = MemoryManager(capacity=10)

        mask = build_pilot_action_mask(
            FakeEnvironment(self.base_mask),
            self.actions,
            memory,
        )

        self.assertFalse(
            self.is_action_allowed(mask, 0, "STORE", 1)
        )

    def test_unlabelled_only_memory_blocks_positive_compute(self):
        memory = MemoryManager(capacity=10)
        memory.store({"features": [0.1, 0.2]})

        mask = build_pilot_action_mask(
            FakeEnvironment(self.base_mask),
            self.actions,
            memory,
        )

        self.assertFalse(
            self.is_action_allowed(mask, 0, "STORE", 1)
        )

    def test_labelled_replay_allows_positive_compute(self):
        memory = MemoryManager(capacity=10)
        memory.store({
            "features": [0.1, 0.2],
            "label": 1,
        })

        mask = build_pilot_action_mask(
            FakeEnvironment(self.base_mask),
            self.actions,
            memory,
        )

        self.assertTrue(
            self.is_action_allowed(mask, 0, "STORE", 1)
        )

    def test_invalid_class_label_does_not_enable_positive_compute(self):
        memory = MemoryManager(capacity=10)
        memory.store({
            "features": [0.1, 0.2],
            "label": 0,
        })

        mask = build_pilot_action_mask(
            FakeEnvironment(self.base_mask),
            self.actions,
            memory,
        )

        self.assertFalse(
            self.is_action_allowed(mask, 0, "STORE", 1)
        )

    def test_new_label_allows_positive_compute_without_old_replay(self):
        memory = MemoryManager(capacity=10)

        mask = build_pilot_action_mask(
            FakeEnvironment(self.base_mask),
            self.actions,
            memory,
        )

        self.assertTrue(
            self.is_action_allowed(mask, 1, "STORE", 1)
        )

    def test_empty_memory_allows_new_label_discard_with_positive_compute(self):
        memory = MemoryManager(capacity=10)

        mask = build_pilot_action_mask(
            FakeEnvironment(self.base_mask),
            self.actions,
            memory,
        )

        self.assertTrue(
            self.is_action_allowed(mask, 1, "DISCARD", 1)
        )

    def test_zero_compute_is_not_blocked_by_new_constraint(self):
        memory = MemoryManager(capacity=10)

        mask = build_pilot_action_mask(
            FakeEnvironment(self.base_mask),
            self.actions,
            memory,
        )

        self.assertTrue(
            self.is_action_allowed(mask, 0, "STORE", 0)
        )

    def test_environment_infeasibility_is_preserved(self):
        memory = MemoryManager(capacity=10)

        base_mask = list(self.base_mask)

        target_index = next(
            index
            for index, action in enumerate(
                self.actions.generate_actions()
            )
            if (
                action["label"] == 1
                and action["memory"] == "STORE"
                and action["compute"] == 1
            )
        )

        base_mask[target_index] = False

        mask = build_pilot_action_mask(
            FakeEnvironment(base_mask),
            self.actions,
            memory,
        )

        self.assertFalse(mask[target_index])


if __name__ == "__main__":
    unittest.main()
