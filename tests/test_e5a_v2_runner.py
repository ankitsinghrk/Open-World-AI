from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import torch

from config import COMPUTE_COSTS, INITIAL_LABEL_BUDGET, MEMORY_CAPACITY
from experiments import open_world_progress_state_e5a_v2 as runner
from src.action_manager import ActionManager
from src.dqn_agent import DQNNetworks
from src.memory_manager import MemoryManager
from src.progressive_resource_manager import ProgressiveResourceManager
from src.state_builder import StateBuilder


class FakeEnvironment:
    """Small adapter implementing the Environment methods used by context construction."""

    def __init__(self, resources, memory, actions):
        self.resource_manager = resources
        self.memory_manager = memory
        self.action_manager = actions
        self.mask_resource_snapshot = None

    def build_action_mask(self):
        resources = self.resource_manager.get_resources()
        self.mask_resource_snapshot = dict(resources)
        memory_status = self.memory_manager.get_memory_status()
        feasible = self.action_manager.get_feasible_actions(
            label_budget=resources["labels"],
            compute_budget=resources["compute"],
            memory_used=memory_status["used"],
            memory_capacity=memory_status["capacity"],
            compute_costs=COMPUTE_COSTS,
        )
        return self.action_manager.get_feasible_mask(feasible)


class TestE5AV2Runner(unittest.TestCase):
    def setUp(self):
        self.actions = ActionManager()
        self.memory = MemoryManager(capacity=MEMORY_CAPACITY)
        self.resources = ProgressiveResourceManager(
            label_budget=INITIAL_LABEL_BUDGET,
            compute_budget=1_000,
            total_steps=4,
        )
        self.environment = FakeEnvironment(
            self.resources, self.memory, self.actions
        )
        self.sample = {
            "raw": np.zeros(runner.pilot_v2.N_FEATURES, dtype=np.float64),
            "scaled": np.zeros(runner.pilot_v2.N_FEATURES, dtype=np.float32),
            "sample_id": "b1_r0",
            "batch": 1,
        }

    def _fake_base_state(self, **kwargs):
        self.state_resource_snapshot = dict(kwargs["resources"])
        return [0.0] * (
            runner.pilot_v2.N_FEATURES
            + runner.pilot_v2.N_CLASSES
            + runner.pilot_v2.HISTORY_SIZE
        )

    def test_decision_context_releases_before_state_and_mask(self):
        with patch.object(runner.pilot_v2, "build_pilot_state", side_effect=self._fake_base_state):
            context = runner.build_decision_context(
                step_index=0,
                sample=self.sample,
                full_stream_length=4,
                state_mode="baseline",
                environment=self.environment,
                action_manager=self.actions,
                memory=self.memory,
                resources=self.resources,
                history=[],
            )

        self.assertEqual(context["release_delta"], {"labels": 25, "compute": 250})
        self.assertEqual(context["accounting"]["last_released_step"], 1)
        self.assertEqual(self.state_resource_snapshot, {"labels": 25, "compute": 250})
        self.assertEqual(self.environment.mask_resource_snapshot, self.state_resource_snapshot)
        self.assertEqual(context["resources"], self.state_resource_snapshot)
        self.assertEqual(len(context["state"]), 139)
        self.assertTrue(context["mask"][0])
        self.assertTrue(any(context["mask"]))

    def test_next_decision_context_uses_next_release_for_both_state_and_mask(self):
        with patch.object(runner.pilot_v2, "build_pilot_state", side_effect=self._fake_base_state):
            first = runner.build_decision_context(
                step_index=0,
                sample=self.sample,
                full_stream_length=4,
                state_mode="baseline",
                environment=self.environment,
                action_manager=self.actions,
                memory=self.memory,
                resources=self.resources,
                history=[],
            )
            second = runner.build_decision_context(
                step_index=1,
                sample=self.sample,
                full_stream_length=4,
                state_mode="baseline",
                environment=self.environment,
                action_manager=self.actions,
                memory=self.memory,
                resources=self.resources,
                history=[0.1],
            )

        self.assertEqual(first["accounting"]["last_released_step"], 1)
        self.assertEqual(second["accounting"]["last_released_step"], 2)
        self.assertEqual(second["release_delta"], {"labels": 25, "compute": 250})
        self.assertEqual(self.state_resource_snapshot, {"labels": 50, "compute": 500})
        self.assertEqual(self.environment.mask_resource_snapshot, self.state_resource_snapshot)

    def test_repeated_context_release_is_idempotent(self):
        with patch.object(runner.pilot_v2, "build_pilot_state", side_effect=self._fake_base_state):
            runner.build_decision_context(
                step_index=0,
                sample=self.sample,
                full_stream_length=4,
                state_mode="baseline",
                environment=self.environment,
                action_manager=self.actions,
                memory=self.memory,
                resources=self.resources,
                history=[],
            )
            repeated = runner.build_decision_context(
                step_index=0,
                sample=self.sample,
                full_stream_length=4,
                state_mode="baseline",
                environment=self.environment,
                action_manager=self.actions,
                memory=self.memory,
                resources=self.resources,
                history=[],
            )

        self.assertEqual(repeated["release_delta"], {"labels": 0, "compute": 0})
        self.assertEqual(repeated["accounting"]["last_released_step"], 1)
        self.assertEqual(repeated["accounting"]["labels_released"], 25)
        self.assertEqual(repeated["accounting"]["compute_released"], 250)

    def test_progress_mode_appends_full_stream_progress(self):
        self.resources.release_for_step(1)
        self.resources.release_for_step(2)
        with patch.object(runner.pilot_v2, "build_pilot_state", side_effect=self._fake_base_state):
            context = runner.build_decision_context(
                step_index=2,
                sample=self.sample,
                full_stream_length=4,
                state_mode="progress",
                environment=self.environment,
                action_manager=self.actions,
                memory=self.memory,
                resources=self.resources,
                history=[],
            )
        self.assertEqual(len(context["state"]), 140)
        self.assertAlmostEqual(context["state"][-1], 2.0 / 3.0)

    def test_condition_specific_compute_normalization(self):
        for budget in (1_000, 10_000, 25_000):
            builder = StateBuilder(initial_compute_budget=budget)
            self.assertEqual(
                builder.calculate_compute_remaining({"compute": budget // 2}),
                0.5,
            )

    def test_epsilon_schedule_uses_full_stream_not_smoke_prefix(self):
        epsilon = runner._epsilon_for_step(39, 10_015, 1.0, 0.05)
        self.assertGreater(epsilon, 0.99)
        self.assertAlmostEqual(
            runner._epsilon_for_step(10_014, 10_015, 1.0, 0.05),
            0.05,
        )

    def test_smoke_prefix_boundary_is_not_true_terminal(self):
        self.assertFalse(runner._is_true_terminal(39, 10_015))
        self.assertFalse(runner._is_true_terminal(39, 40_000))
        self.assertTrue(runner._is_true_terminal(10_014, 10_015))

    def test_invalid_terminal_horizon_rejected(self):
        with self.assertRaises(ValueError):
            runner._is_true_terminal(10, 10)
        with self.assertRaises(ValueError):
            runner._is_true_terminal(0, 0)

    def test_paired_controller_initialization_matches_at_zero_progress(self):
        baseline, baseline_info = runner.e5a_helpers.build_paired_dqn_controller(
            base_state_dim=139, state_mode="baseline", seed=52
        )
        progress, progress_info = runner.e5a_helpers.build_paired_dqn_controller(
            base_state_dim=139, state_mode="progress", seed=52
        )
        self.assertTrue(baseline_info["shared_weight_equivalence"])
        self.assertTrue(progress_info["shared_weight_equivalence"])
        self.assertTrue(progress_info["progress_input_weights_zero_at_initialization"])
        state = torch.zeros(139, dtype=torch.float32)
        progress_state = torch.cat([state, torch.zeros(1)])
        with torch.no_grad():
            q_base = baseline.online_network(state)
            q_progress = progress.online_network(progress_state)
        self.assertTrue(torch.equal(q_base, q_progress))

    def test_runtime_mask_preserves_abstain_at_zero_resource(self):
        zero_resources = ProgressiveResourceManager(
            label_budget=0,
            compute_budget=0,
            total_steps=4,
        )
        zero_memory = MemoryManager(capacity=MEMORY_CAPACITY)
        fake_environment = FakeEnvironment(zero_resources, zero_memory, self.actions)
        # Zero total budgets leave no label/compute resources available at
        # any release step; only the zero-cost ABSTAIN fallback remains.
        from src.e5a_v2_runtime import build_e5a_v2_runtime_action_mask
        zero_resources.release_for_step(1)
        mask = build_e5a_v2_runtime_action_mask(
            fake_environment, self.actions, zero_memory, zero_resources, COMPUTE_COSTS
        )
        self.assertTrue(mask[0])

    def test_terminal_dqn_transition_accepts_all_false_next_mask(self):
        agent = DQNNetworks(state_dim=4, action_dim=24, hidden_dim=8)
        experience = (
            [0.0, 0.0, 0.0, 0.0],
            0,
            0.25,
            [0.1, 0.0, 0.0, 0.0],
            True,
            [False] * 24,
        )
        loss = agent.train_step([experience], gamma=0.99)
        self.assertTrue(np.isfinite(loss))

    def test_action_id_and_network_index_mapping_is_inverse(self):
        for action_id in range(1, 25):
            index = self.actions.get_network_index(action_id)
            self.assertEqual(index, action_id - 1)
            self.assertEqual(self.actions.get_action_id(index), action_id)

    def test_resource_accounting_is_conserved(self):
        self.resources.release_for_step(1)
        self.resources.consume_compute(100)
        accounting = runner.resource_accounting_snapshot(self.resources)
        self.assertEqual(
            accounting["compute_total"],
            accounting["compute_available"]
            + accounting["compute_spent"]
            + accounting["compute_unreleased"],
        )
        self.assertEqual(
            accounting["labels_total"],
            accounting["labels_available"]
            + accounting["labels_spent"]
            + accounting["labels_unreleased"],
        )


if __name__ == "__main__":
    unittest.main()
