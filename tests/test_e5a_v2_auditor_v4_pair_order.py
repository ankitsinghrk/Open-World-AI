from pathlib import Path
import unittest
from unittest.mock import patch

from experiments import e5a_v2_independent_artifact_auditor_v4 as auditor


class TestE5AV4PairScheduleOrder(unittest.TestCase):

    def make_summaries(self):
        common_fields = [
            "initial_task_model_sha256",
            "split_manifest_sha256",
            "full_stream_sample_ids_sha256",
            "processed_prefix_sample_ids_sha256",
            "dataset_batch_sha256",
            "prediction_checkpoint_sha256",
            "frozen_pilot_source_sha256",
            "parent_runner_helper_source_sha256",
            "runtime_adapter_source_sha256",
            "action_mask_source_sha256",
            "progressive_resource_manager_source_sha256",
            "core_source_sha256",
            "historical_v2_runner_source_sha256",
            "confirmatory_runner_source_sha256",
            "confirmatory_lock_source_sha256",
            "trace_module_source_sha256",
        ]

        shared_pairing = {
            field: "a" * 64 for field in common_fields
        }

        shared_controller = {
            "controller_init_seed": 123,
            "base_controller_initial_sha256": "b" * 64,
            "projected_controller_initial_sha256": "c" * 64,
            "shared_weight_equivalence": True,
        }

        shared_rng = {
            "controller_seed": 123,
            "action_rng_seed": 456,
            "replay_rng_seed": 789,
            "action_and_replay_rngs_are_independent": True,
        }

        baseline = {
            "experiment_id": "isolated-pair-order-test",
            "state_representation": {
                "actual_dimension": 139,
                "progress_feature_appended": False,
            },
            "compute_budget_initial": 1000,
            "label_budget_initial": 100,
            "memory_capacity_examples": 10,
            "same_seed_pairing": dict(shared_pairing),
            "controller_initialization": dict(shared_controller),
            "random_number_protocol": dict(shared_rng),
            "heldout_test": {
                "pooled": {
                    "macro_f1_fixed_six": 0.50,
                    "samples": 20,
                }
            },
        }

        progress_controller = dict(shared_controller)
        progress_controller["progress_input_weights_zero_at_initialization"] = True

        progress = {
            "experiment_id": "isolated-pair-order-test",
            "state_representation": {
                "actual_dimension": 140,
                "progress_feature_appended": True,
            },
            "compute_budget_initial": 1000,
            "label_budget_initial": 100,
            "memory_capacity_examples": 10,
            "same_seed_pairing": dict(shared_pairing),
            "controller_initialization": progress_controller,
            "random_number_protocol": dict(shared_rng),
            "heldout_test": {
                "pooled": {
                    "macro_f1_fixed_six": 0.52,
                    "samples": 20,
                }
            },
        }

        return {"baseline": baseline, "progress": progress}

    def run_pair_case(
        self,
        baseline_order,
        progress_order,
        baseline_first_mode="baseline",
        progress_first_mode="baseline",
    ):
        rows = [
            {
                "pair_index": 1,
                "pair_id": "TEST_PAIR_01",
                "seed": 53,
                "budget": 1000,
                "state_mode": "baseline",
                "within_pair_order": baseline_order,
                "first_mode": baseline_first_mode,
            },
            {
                "pair_index": 1,
                "pair_id": "TEST_PAIR_01",
                "seed": 53,
                "budget": 1000,
                "state_mode": "progress",
                "within_pair_order": progress_order,
                "first_mode": progress_first_mode,
            },
        ]

        summaries = self.make_summaries()

        def fake_audit_single(root, row, frozen):
            individual_audit = auditor.Audit(
                f"Mock individual audit: {row['state_mode']}"
            )
            return (
                individual_audit,
                summaries[row["state_mode"]],
                [],
            )

        # Isolate pair-order validation. Empty mocked traces are used only
        # to avoid loading experiment artifacts in this unit test.
        with (
            patch.object(auditor, "audit_single", side_effect=fake_audit_single),
            patch.object(auditor, "EXPECTED_STEPS", 0),
        ):
            return auditor.audit_pair(
                Path.cwd(),
                1,
                rows,
                {},
            )

    def assert_order_result(self, audit, expected_status, expected_failures):
        order_messages = [
            message
            for message in audit.messages
            if message["check"] == "Pair schedule order metadata agrees"
        ]

        self.assertEqual(len(order_messages), 1)
        self.assertEqual(order_messages[0]["status"], expected_status)
        self.assertEqual(audit.failed, expected_failures)

    def test_baseline_first_is_accepted(self):
        audit = self.run_pair_case(
            baseline_order=1,
            progress_order=2,
            baseline_first_mode="baseline",
            progress_first_mode="baseline",
        )
        self.assert_order_result(audit, "PASS", 0)

    def test_progress_first_is_accepted(self):
        audit = self.run_pair_case(
            baseline_order=2,
            progress_order=1,
            baseline_first_mode="progress",
            progress_first_mode="progress",
        )
        self.assert_order_result(audit, "PASS", 0)

    def test_invalid_first_mode_is_rejected(self):
        audit = self.run_pair_case(
            baseline_order=1,
            progress_order=2,
            baseline_first_mode="invalid",
            progress_first_mode="invalid",
        )
        self.assert_order_result(audit, "FAIL", 1)

    def test_inconsistent_first_mode_metadata_is_rejected(self):
        audit = self.run_pair_case(
            baseline_order=2,
            progress_order=1,
            baseline_first_mode="progress",
            progress_first_mode="baseline",
        )
        self.assert_order_result(audit, "FAIL", 1)

    def test_wrong_order_for_baseline_first_is_rejected(self):
        audit = self.run_pair_case(
            baseline_order=2,
            progress_order=1,
            baseline_first_mode="baseline",
            progress_first_mode="baseline",
        )
        self.assert_order_result(audit, "FAIL", 1)

    def test_nonconsecutive_order_is_rejected(self):
        audit = self.run_pair_case(
            baseline_order=1,
            progress_order=3,
            baseline_first_mode="baseline",
            progress_first_mode="baseline",
        )
        self.assert_order_result(audit, "FAIL", 1)


if __name__ == "__main__":
    unittest.main()
