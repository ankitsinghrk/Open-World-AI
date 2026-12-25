from __future__ import annotations

import csv
import unittest
from pathlib import Path

from experiments import e5a_v2_confirmatory_lock as lock


class TestE5AV2ConfirmatorySchedule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.rows = lock.load_schedule_bundle()

    def fresh_rows(self):
        return [dict(row) for row in self.rows]

    def test_frozen_schedule_passes_all_checks(self):
        rows = lock.validate_schedule_rows(self.fresh_rows())
        self.assertEqual(len(rows), 60)

    def test_duplicate_run_number_is_rejected(self):
        rows = self.fresh_rows()
        rows[1]["run_number"] = rows[0]["run_number"]

        with self.assertRaises(ValueError):
            lock.validate_schedule_rows(rows)

    def test_missing_pair_arm_is_rejected(self):
        rows = self.fresh_rows()[:-1]

        with self.assertRaises(ValueError):
            lock.validate_schedule_rows(rows)

    def test_pair_order_must_be_consecutive(self):
        rows = self.fresh_rows()
        rows[1]["run_number"] = "3"

        with self.assertRaises(ValueError):
            lock.validate_schedule_rows(rows)

    def test_pair_must_contain_both_state_modes(self):
        rows = self.fresh_rows()
        rows[1]["state_mode"] = rows[0]["state_mode"]

        with self.assertRaises(ValueError):
            lock.validate_schedule_rows(rows)

    def test_first_mode_must_match_first_scheduled_arm(self):
        rows = self.fresh_rows()
        rows[0]["first_mode"] = (
            "baseline" if rows[0]["state_mode"] == "progress" else "progress"
        )
        rows[1]["first_mode"] = rows[0]["first_mode"]

        with self.assertRaises(ValueError):
            lock.validate_schedule_rows(rows)

    def test_duplicate_output_directory_is_rejected(self):
        rows = self.fresh_rows()
        rows[1]["output_directory"] = rows[0]["output_directory"]

        with self.assertRaises(ValueError):
            lock.validate_schedule_rows(rows)

    def test_unbalanced_order_is_rejected(self):
        rows = self.fresh_rows()

        pair = [row for row in rows if row["pair_index"] == "1"]
        new_first = "baseline" if pair[0]["state_mode"] == "progress" else "progress"

        for row in pair:
            row["first_mode"] = new_first

        pair.sort(key=lambda item: int(item["run_number"]))
        pair[0]["state_mode"] = new_first
        pair[1]["state_mode"] = "baseline" if new_first == "progress" else "progress"

        with self.assertRaises(ValueError):
            lock.validate_schedule_rows(rows)



import argparse


class TestE5AV2ConfirmatoryConfiguration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.rows = lock.load_schedule_bundle()

    def make_args(self, row):
        return argparse.Namespace(
            policy="dqn",
            run_role="confirmatory",
            max_steps=0,
            epsilon_start=1.0,
            epsilon_end=0.05,
            gamma=0.99,
            learning_rate=0.001,
            dqn_batch_size=32,
            dqn_replay_capacity=5000,
            target_update_frequency=100,
            label_cost_weight=0.01,
            compute_cost_weight=0.0001,
            memory_cost_weight=0.001,
            data_dir="data/raw/gas_sensor_array_drift/Dataset",
            prediction_checkpoint=(
                "experiments/results/static_baseline_100_seed42/model_and_scaler.pt"
            ),
            seed=int(row["seed"]),
            compute_budget=int(row["budget"]),
            state_mode=row["state_mode"],
            output_dir=row["output_directory"],
        )

    def test_frozen_configuration_matches_first_schedule_row(self):
        row = self.rows[0]
        args = self.make_args(row)

        lock.validate_frozen_configuration(args, row)

    def test_changed_gamma_is_rejected(self):
        row = self.rows[0]
        args = self.make_args(row)
        args.gamma = 0.98

        with self.assertRaises(ValueError):
            lock.validate_frozen_configuration(args, row)

    def test_changed_epsilon_is_rejected(self):
        row = self.rows[0]
        args = self.make_args(row)
        args.epsilon_end = 0.10

        with self.assertRaises(ValueError):
            lock.validate_frozen_configuration(args, row)

    def test_wrong_seed_is_rejected(self):
        row = self.rows[0]
        args = self.make_args(row)
        args.seed += 1

        with self.assertRaises(ValueError):
            lock.validate_frozen_configuration(args, row)

    def test_wrong_compute_budget_is_rejected(self):
        row = self.rows[0]
        args = self.make_args(row)
        args.compute_budget = 10000 if args.compute_budget != 10000 else 25000

        with self.assertRaises(ValueError):
            lock.validate_frozen_configuration(args, row)

    def test_wrong_state_mode_is_rejected(self):
        row = self.rows[0]
        args = self.make_args(row)
        args.state_mode = "baseline" if args.state_mode == "progress" else "progress"

        with self.assertRaises(ValueError):
            lock.validate_frozen_configuration(args, row)

    def test_wrong_output_directory_is_rejected(self):
        row = self.rows[0]
        args = self.make_args(row)
        args.output_dir = str(lock.PROJECT_ROOT / "wrong_output_directory")

        with self.assertRaises(ValueError):
            lock.validate_frozen_configuration(args, row)

    def test_wrong_checkpoint_path_is_rejected(self):
        row = self.rows[0]
        args = self.make_args(row)
        args.prediction_checkpoint = "wrong_checkpoint.pt"

        with self.assertRaises(ValueError):
            lock.validate_frozen_configuration(args, row)



import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace


class TestE5AV2ConfirmatoryFailClosed(unittest.TestCase):

    def copy_protocol_bundle(self, root):
        protocol_dir = root / "research" / "protocols"
        protocol_dir.mkdir(parents=True)

        for relative in (
            lock.PROTOCOL_REL,
            lock.SCHEDULE_REL,
            lock.SCHEDULE_MANIFEST_REL,
        ):
            shutil.copy2(
                lock.PROJECT_ROOT / relative,
                root / relative,
            )

        return protocol_dir

    def test_missing_execution_lock_blocks_confirmatory_invocation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            with self.assertRaisesRegex(FileNotFoundError, "execution lock is missing"):
                lock.validate_confirmatory_invocation(
                    SimpleNamespace(),
                    root / "experiments" / "runner.py",
                    root,
                )

    def test_modified_protocol_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.copy_protocol_bundle(root)

            protocol = root / lock.PROTOCOL_REL
            protocol.write_text(
                protocol.read_text(encoding="utf-8") + "\nTAMPERED\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(RuntimeError, "protocol SHA-256"):
                lock.load_schedule_bundle(root)

    def test_modified_schedule_csv_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.copy_protocol_bundle(root)

            schedule = root / lock.SCHEDULE_REL
            schedule.write_text(
                schedule.read_text(encoding="utf-8") + "\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(RuntimeError, "schedule CSV SHA-256"):
                lock.load_schedule_bundle(root)

    def test_dataset_hash_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            data_dir.mkdir()

            expected = {}

            for index in range(1, 11):
                filename = f"batch{index}.dat"
                path = data_dir / filename
                path.write_text(f"original batch {index}", encoding="utf-8")
                expected[filename] = lock.sha256_file(path)

            checkpoint = root / "checkpoint.pt"
            checkpoint.write_bytes(b"frozen checkpoint")

            args = SimpleNamespace(
                data_dir="data",
                prediction_checkpoint="checkpoint.pt",
            )

            manifest = {
                "dataset_batch_sha256": expected,
                "prediction_checkpoint_sha256": lock.sha256_file(checkpoint),
            }

            lock._verify_data_and_checkpoint(args, manifest, root)

            (data_dir / "batch1.dat").write_text(
                "modified batch",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(RuntimeError, "batch1.dat"):
                lock._verify_data_and_checkpoint(args, manifest, root)

    def test_incomplete_previous_run_blocks_next_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            previous_dir = root / "run_01"

            rows = [
                {
                    "run_number": "1",
                    "pair_index": "1",
                    "pair_id": "TEST_PAIR",
                    "budget": "1000",
                    "seed": "54",
                    "state_mode": "progress",
                    "within_pair_order": "1",
                    "first_mode": "progress",
                    "output_directory": str(previous_dir),
                },
                {
                    "run_number": "2",
                    "pair_index": "1",
                    "pair_id": "TEST_PAIR",
                    "budget": "1000",
                    "seed": "54",
                    "state_mode": "baseline",
                    "within_pair_order": "2",
                    "first_mode": "progress",
                    "output_directory": str(root / "run_02"),
                },
            ]

            with self.assertRaisesRegex(RuntimeError, "summary is missing"):
                lock._validate_previous_runs(
                    rows=rows,
                    current_run_number=2,
                    project_root=root,
                    protocol_hash="protocol-hash",
                    schedule_hash="schedule-hash",
                    lock_hash="lock-hash",
                )

class TestE5AV2ConfirmatoryAttemptLease(unittest.TestCase):

    def test_failed_attempt_is_preserved_and_retry_gets_new_directory(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            final_dir = root / "results" / "scheduled_run"

            first = lock.begin_confirmatory_attempt(
                final_dir,
                {"run_number": 1},
                root,
            )
            first_dir = first.attempt_dir

            first.fail(RuntimeError("synthetic test failure"))
            first.release()

            self.assertTrue((first_dir / "failure.json").is_file())
            self.assertFalse(final_dir.exists())

            second = lock.begin_confirmatory_attempt(
                final_dir,
                {"run_number": 1},
                root,
            )

            try:
                self.assertEqual(second.attempt_number, 2)
                self.assertNotEqual(first.attempt_dir, second.attempt_dir)
                self.assertTrue((first_dir / "failure.json").is_file())
            finally:
                second.fail(RuntimeError("cleanup of synthetic attempt"))
                second.release()

    def test_parallel_reservation_is_rejected(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            final_dir = root / "results" / "scheduled_run"

            first = lock.begin_confirmatory_attempt(
                final_dir,
                {"run_number": 1},
                root,
            )

            try:
                with self.assertRaisesRegex(FileExistsError, "Another process"):
                    lock.begin_confirmatory_attempt(
                        final_dir,
                        {"run_number": 1},
                        root,
                    )
            finally:
                first.fail(RuntimeError("synthetic cleanup"))
                first.release()

    def test_commit_publishes_attempt_without_overwriting(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            final_dir = root / "results" / "scheduled_run"

            lease = lock.begin_confirmatory_attempt(
                final_dir,
                {"run_number": 1},
                root,
            )

            try:
                (lease.attempt_dir / "summary.json").write_text(
                    '{"status":"completed"}',
                    encoding="utf-8",
                )
                committed = lease.commit()

                self.assertTrue(committed.samefile(final_dir))
                self.assertTrue((final_dir / "summary.json").is_file())
                self.assertFalse(lease.attempt_dir.exists())

                with self.assertRaises(FileExistsError):
                    lock.begin_confirmatory_attempt(
                        final_dir,
                        {"run_number": 1},
                        root,
                    )
            finally:
                lease.release()

    def test_reservation_release_is_idempotent(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            final_dir = root / "results" / "scheduled_run"

            lease = lock.begin_confirmatory_attempt(
                final_dir,
                {"run_number": 1},
                root,
            )

            lease.fail(RuntimeError("synthetic cleanup"))
            lease.release()
            lease.release()

            self.assertFalse(lease.reservation_path.exists())
            self.assertTrue((lease.attempt_dir / "failure.json").is_file())

if __name__ == "__main__":
    unittest.main()

class TestE5AV2SourceDependencyManifest(unittest.TestCase):

    def test_all_28_runtime_dependencies_are_fingerprinted(self):
        manifest = lock.build_source_hash_manifest()

        self.assertEqual(len(lock.SOURCE_DEPENDENCIES), 28)
        self.assertEqual(set(manifest), set(lock.SOURCE_DEPENDENCIES))

        for digest in manifest.values():
            self.assertEqual(len(digest), 64)
            self.assertTrue(all(c in "0123456789abcdef" for c in digest))

        lock.verify_source_hash_manifest(manifest)

    def test_incomplete_source_manifest_is_rejected(self):
        manifest = lock.build_source_hash_manifest()
        manifest.pop("config.py")

        with self.assertRaisesRegex(ValueError, "Source dependency manifest mismatch"):
            lock.verify_source_hash_manifest(manifest)

    def test_modified_source_hash_is_rejected(self):
        manifest = lock.build_source_hash_manifest()
        manifest["config.py"] = "0" * 64

        with self.assertRaisesRegex(RuntimeError, "config.py"):
            lock.verify_source_hash_manifest(manifest)
