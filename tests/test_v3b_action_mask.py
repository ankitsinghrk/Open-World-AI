import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.action_manager import ActionManager
from src.memory_manager import MemoryManager
from experiments.open_world_causal_dqn_pilot_v3b import (
    build_pilot_action_mask,
)


class FakeEnvironment:
    def __init__(self, mask=None):
        self.mask = list(mask) if mask is not None else [True] * 24

    def build_action_mask(self):
        return list(self.mask)


class V3BPilotActionMaskTests(unittest.TestCase):

    def setUp(self):
        self.actions = ActionManager()
        self.memory = MemoryManager(capacity=10)
        self.environment = FakeEnvironment()

    def test_unlabelled_store_and_replace_are_blocked(self):
        mask = build_pilot_action_mask(
            self.environment, self.actions, self.memory
        )

        for index, action in enumerate(self.actions.generate_actions()):
            if (
                action["label"] == 0
                and action["memory"] in ("STORE", "REPLACE")
            ):
                with self.subTest(action=action):
                    self.assertFalse(mask[index])

    def test_unlabelled_storage_blocked_at_every_compute_tier(self):
        mask = build_pilot_action_mask(
            self.environment, self.actions, self.memory
        )

        for index, action in enumerate(self.actions.generate_actions()):
            if (
                action["label"] == 0
                and action["memory"] in ("STORE", "REPLACE")
            ):
                self.assertFalse(mask[index])

    def test_newly_labelled_store_remains_available(self):
        mask = build_pilot_action_mask(
            self.environment, self.actions, self.memory
        )

        for index, action in enumerate(self.actions.generate_actions()):
            if action["label"] == 1 and action["memory"] == "STORE":
                with self.subTest(action=action):
                    self.assertTrue(mask[index])

    def test_newly_labelled_replace_remains_available(self):
        mask = build_pilot_action_mask(
            self.environment, self.actions, self.memory
        )

        for index, action in enumerate(self.actions.generate_actions()):
            if action["label"] == 1 and action["memory"] == "REPLACE":
                with self.subTest(action=action):
                    self.assertTrue(mask[index])

    def test_unlabelled_compute_requires_labelled_replay(self):
        mask = build_pilot_action_mask(
            self.environment, self.actions, self.memory
        )

        for index, action in enumerate(self.actions.generate_actions()):
            if action["label"] == 0 and action["compute"] > 0:
                self.assertFalse(mask[index])

    def test_labelled_replay_allows_compute_without_new_label(self):
        self.memory.store({
            "features": [0.1, 0.2],
            "label": 1,
        })

        mask = build_pilot_action_mask(
            self.environment, self.actions, self.memory
        )

        for index, action in enumerate(self.actions.generate_actions()):
            if (
                action["label"] == 0
                and action["memory"] == "DISCARD"
                and action["compute"] > 0
            ):
                self.assertTrue(mask[index])

    def test_label_discard_without_compute_remains_blocked(self):
        mask = build_pilot_action_mask(
            self.environment, self.actions, self.memory
        )

        for index, action in enumerate(self.actions.generate_actions()):
            if (
                action["label"] == 1
                and action["memory"] == "DISCARD"
                and action["compute"] == 0
            ):
                self.assertFalse(mask[index])

    def test_mask_is_nonempty(self):
        mask = build_pilot_action_mask(
            self.environment, self.actions, self.memory
        )

        self.assertEqual(len(mask), 24)
        self.assertTrue(any(mask))

    def test_invalid_base_mask_is_rejected(self):
        environment = FakeEnvironment([True] * 23)

        with self.assertRaises(RuntimeError):
            build_pilot_action_mask(
                environment, self.actions, self.memory
            )

    def test_non_boolean_base_mask_is_rejected(self):
        invalid = [True] * 23 + [1]
        environment = FakeEnvironment(invalid)

        with self.assertRaises(RuntimeError):
            build_pilot_action_mask(
                environment, self.actions, self.memory
            )


if __name__ == "__main__":
    unittest.main()
