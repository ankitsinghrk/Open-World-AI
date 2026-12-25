from __future__ import annotations

import unittest
from argparse import Namespace
from unittest.mock import patch

from experiments import (
    e5a_v2_confirmatory_lock as lock,
    open_world_progress_state_e5a_confirmatory_v1 as runner,
)


class FakeLease:
    def __init__(self, metadata):
        self.metadata = dict(metadata)
        self.attempt_number = 2
        self.commit_called = False
        self.release_called = False
        self.failure = None
        self.committed = False

    def commit(self):
        self.commit_called = True
        self.committed = True
        return None

    def fail(self, exc):
        self.failure = exc

    def release(self):
        self.release_called = True


class TestConfirmatoryRunnerIntegration(unittest.TestCase):

    def make_args(self, run_role="confirmatory"):
        values = dict(lock.FROZEN_CONFIGURATION)
        values.update({
            "state_mode": "progress",
            "compute_budget": 1000,
            "seed": 54,
            "output_dir": "scheduled_test_output",
            "run_number": 1,
        })
        values["run_role"] = run_role
        return Namespace(**values)

    def test_successful_run_commits_and_releases_lease(self):
        args = self.make_args()
        metadata = {"run_number": 1, "pair_id": "B1000_S54"}
        lease = FakeLease(metadata)
        result_expected = {"status": "test-success"}

        with (
            patch.object(
                runner.confirmatory_lock,
                "validate_confirmatory_invocation",
                return_value=metadata,
            ) as validate,
            patch.object(
                runner.confirmatory_lock,
                "begin_confirmatory_attempt",
                return_value=lease,
            ) as begin,
            patch.object(
                runner,
                "_run_one_impl",
                return_value=result_expected,
            ) as impl,
        ):
            result = runner.run_one(args)

        self.assertEqual(result, result_expected)
        self.assertTrue(lease.commit_called)
        self.assertTrue(lease.release_called)
        self.assertIsNone(lease.failure)
        validate.assert_called_once()
        begin.assert_called_once_with(args.output_dir, metadata)
        impl.assert_called_once_with(args, attempt_lease=lease)

    def test_failed_run_records_failure_and_releases_lease(self):
        args = self.make_args()
        metadata = {"run_number": 1, "pair_id": "B1000_S54"}
        lease = FakeLease(metadata)
        expected_error = RuntimeError("synthetic runner failure")

        with (
            patch.object(
                runner.confirmatory_lock,
                "validate_confirmatory_invocation",
                return_value=metadata,
            ),
            patch.object(
                runner.confirmatory_lock,
                "begin_confirmatory_attempt",
                return_value=lease,
            ),
            patch.object(
                runner,
                "_run_one_impl",
                side_effect=expected_error,
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "synthetic runner failure"):
                runner.run_one(args)

        self.assertIs(lease.failure, expected_error)
        self.assertFalse(lease.commit_called)
        self.assertTrue(lease.release_called)

    def test_validation_failure_does_not_reserve_attempt(self):
        args = self.make_args()

        with (
            patch.object(
                runner.confirmatory_lock,
                "validate_confirmatory_invocation",
                side_effect=RuntimeError("synthetic validation rejection"),
            ),
            patch.object(
                runner.confirmatory_lock,
                "begin_confirmatory_attempt",
            ) as begin,
            patch.object(runner, "_run_one_impl") as impl,
        ):
            with self.assertRaisesRegex(
                RuntimeError, "synthetic validation rejection"
            ):
                runner.run_one(args)

        begin.assert_not_called()
        impl.assert_not_called()

    def test_development_path_bypasses_confirmatory_lock(self):
        args = self.make_args(run_role="development")
        expected = {"status": "development-test"}

        with (
            patch.object(
                runner.confirmatory_lock,
                "validate_confirmatory_invocation",
            ) as validate,
            patch.object(
                runner.confirmatory_lock,
                "begin_confirmatory_attempt",
            ) as begin,
            patch.object(
                runner,
                "_run_one_impl",
                return_value=expected,
            ) as impl,
        ):
            result = runner.run_one(args)

        self.assertEqual(result, expected)
        validate.assert_not_called()
        begin.assert_not_called()
        impl.assert_called_once_with(args)




class TestConfirmatoryRunnerRealLeaseIntegration(unittest.TestCase):

    def make_args(self, final_dir):
        values = dict(lock.FROZEN_CONFIGURATION)
        values.update({
            "state_mode": "progress",
            "compute_budget": 1000,
            "seed": 54,
            "output_dir": str(final_dir),
            "run_number": 1,
        })
        return Namespace(**values)

    def test_real_lease_publishes_successful_run_and_releases_reservation(self):
        import tempfile
        from pathlib import Path

        metadata = {"run_number": 1, "pair_id": "B1000_S54"}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            final_dir = root / "results" / "scheduled_run"
            args = self.make_args(final_dir)

            def fake_success(args, attempt_lease):
                (attempt_lease.attempt_dir / "summary.json").write_text(
                    '{"status":"synthetic-success"}',
                    encoding="utf-8",
                )
                return {"status": "synthetic-success"}

            with (
                patch.object(
                    runner.confirmatory_lock,
                    "validate_confirmatory_invocation",
                    return_value=metadata,
                ),
                patch.object(
                    runner,
                    "_run_one_impl",
                    side_effect=fake_success,
                ),
            ):
                result = runner.run_one(args)

            self.assertEqual(result["status"], "synthetic-success")
            self.assertTrue((final_dir / "summary.json").is_file())

            attempt_status = __import__("json").loads(
                (final_dir / "attempt.json").read_text(encoding="utf-8")
            )
            self.assertEqual(attempt_status["status"], "completed")
            self.assertEqual(attempt_status["attempt_number"], 1)

            reservation = final_dir.parent / ".scheduled_run.execution.lock"
            self.assertFalse(reservation.exists())
            self.assertFalse((final_dir.parent / ".scheduled_run.attempts" / "attempt_0001").exists())

    def test_real_lease_preserves_failed_attempt_and_retries_successfully(self):
        import json
        import tempfile
        from pathlib import Path

        metadata = {"run_number": 1, "pair_id": "B1000_S54"}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            final_dir = root / "results" / "scheduled_run"
            args = self.make_args(final_dir)

            def fake_run(args, attempt_lease):
                if attempt_lease.attempt_number == 1:
                    raise RuntimeError("synthetic first-attempt failure")

                (attempt_lease.attempt_dir / "summary.json").write_text(
                    '{"status":"synthetic-success"}',
                    encoding="utf-8",
                )
                return {"status": "synthetic-success"}

            with (
                patch.object(
                    runner.confirmatory_lock,
                    "validate_confirmatory_invocation",
                    return_value=metadata,
                ),
                patch.object(
                    runner,
                    "_run_one_impl",
                    side_effect=fake_run,
                ),
            ):
                with self.assertRaisesRegex(
                    RuntimeError, "synthetic first-attempt failure"
                ):
                    runner.run_one(args)

                attempt_root = final_dir.parent / ".scheduled_run.attempts"
                first_attempt = attempt_root / "attempt_0001"

                self.assertTrue((first_attempt / "failure.json").is_file())
                self.assertFalse(final_dir.exists())

                result = runner.run_one(args)

            self.assertEqual(result["status"], "synthetic-success")
            self.assertTrue((first_attempt / "failure.json").is_file())
            self.assertTrue((final_dir / "summary.json").is_file())

            status = json.loads(
                (final_dir / "attempt.json").read_text(encoding="utf-8")
            )
            self.assertEqual(status["status"], "completed")
            self.assertEqual(status["attempt_number"], 2)

            reservation = final_dir.parent / ".scheduled_run.execution.lock"
            self.assertFalse(reservation.exists())

    def test_real_lease_rejects_existing_final_output(self):
        import tempfile
        from pathlib import Path

        metadata = {"run_number": 1, "pair_id": "B1000_S54"}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            final_dir = root / "results" / "scheduled_run"
            args = self.make_args(final_dir)

            def fake_success(args, attempt_lease):
                (attempt_lease.attempt_dir / "summary.json").write_text(
                    '{"status":"synthetic-success"}',
                    encoding="utf-8",
                )
                return {"status": "synthetic-success"}

            with (
                patch.object(
                    runner.confirmatory_lock,
                    "validate_confirmatory_invocation",
                    return_value=metadata,
                ),
                patch.object(
                    runner,
                    "_run_one_impl",
                    side_effect=fake_success,
                ),
            ):
                runner.run_one(args)

                with self.assertRaises(FileExistsError):
                    runner.run_one(args)

            self.assertTrue((final_dir / "summary.json").is_file())



if __name__ == "__main__":
    unittest.main()
