"""Synthetic-data tests for the E5A V2 confirmatory statistical analyzer."""

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

from experiments.e5a_v2_confirmatory_lock import SOURCE_DEPENDENCIES

from experiments.analyze_e5a_v2_confirmatory import (
    AnalysisError,
    EXPECTED_PROTOCOL_SHA256,
    EXPECTED_SCHEDULE_SHA256,
    load_and_validate_run,
    EXPECTED_BUDGETS,
    EXPECTED_SEEDS,
    CONFIRMATORY_OUTPUT_ROOT,
    descriptive_stats,
    exact_paired_sign_flip,
    exact_wilcoxon_signed_rank,
    holm_adjust,
    load_and_validate_schedule,
    build_analysis,
    paired_t_test,
    regularized_beta,
    student_t_cdf,
    t_critical_two_sided,
    validate_frozen_manifest,
    validate_state_representation,
)


class StatisticalRoutineTests(unittest.TestCase):
    def test_descriptive_statistics(self):
        result = descriptive_stats([1, 2, 3, 4])
        self.assertEqual(result["n"], 4)
        self.assertAlmostEqual(result["mean"], 2.5)
        self.assertAlmostEqual(result["sample_sd"], math.sqrt(5 / 3))
        self.assertAlmostEqual(result["median"], 2.5)
        self.assertEqual(result["minimum"], 1)
        self.assertEqual(result["maximum"], 4)

    def test_student_t_distribution_symmetry(self):
        self.assertAlmostEqual(student_t_cdf(0.0, 9), 0.5, places=14)
        self.assertAlmostEqual(student_t_cdf(-2.0, 9), 1.0 - student_t_cdf(2.0, 9), places=13)
        self.assertAlmostEqual(regularized_beta(0.5, 1.0, 1.0), 0.5, places=13)

    def test_t_critical_95_percent_df9(self):
        # Reference value is approximately 2.262157.
        self.assertAlmostEqual(t_critical_two_sided(0.95, 9), 2.2621571627, places=8)

    def test_paired_t_test_positive_constant_difference(self):
        result = paired_t_test([0.2] * 10)
        self.assertEqual(result["p_value_two_sided"], 0.0)
        self.assertEqual(result["confidence_interval"], [0.2, 0.2])
        self.assertIsNone(result["cohens_dz"])

    def test_paired_t_test_zero_differences(self):
        result = paired_t_test([0.0] * 10)
        self.assertEqual(result["p_value_two_sided"], 1.0)
        self.assertEqual(result["confidence_interval"], [0.0, 0.0])

    def test_exact_sign_flip_enumerates_2_to_n(self):
        result = exact_paired_sign_flip([1.0, 2.0, 3.0])
        self.assertEqual(result["enumerated_sign_assignments"], 8)
        self.assertAlmostEqual(result["p_value_two_sided"], 0.25)

    def test_exact_wilcoxon_all_positive(self):
        result = exact_wilcoxon_signed_rank([1.0, 2.0, 3.0])
        self.assertEqual(result["n_nonzero"], 3)
        self.assertAlmostEqual(result["p_value_two_sided"], 0.25)

    def test_exact_wilcoxon_omits_zeros_and_handles_ties(self):
        result = exact_wilcoxon_signed_rank([1.0, -1.0, 0.0, 2.0])
        self.assertEqual(result["n_nonzero"], 3)
        self.assertEqual(result["zero_differences_omitted"], 1)
        self.assertGreaterEqual(result["p_value_two_sided"], 0.0)
        self.assertLessEqual(result["p_value_two_sided"], 1.0)

    def test_holm_adjustment_is_monotone_in_sorted_order(self):
        raw = [0.03, 0.001, 0.02]
        adjusted = holm_adjust(raw)
        self.assertAlmostEqual(adjusted[1], 0.003)
        self.assertAlmostEqual(adjusted[2], 0.04)
        self.assertAlmostEqual(adjusted[0], 0.04)

    def test_holm_rejects_invalid_p_values(self):
        with self.assertRaises(ValueError):
            holm_adjust([0.2, 1.1])


class ScheduleValidationTests(unittest.TestCase):
    def _write_schedule(self, root: Path, mutate=None) -> Path:
        rows = []
        run_number = 1
        pair_index = 1
        for budget in EXPECTED_BUDGETS:
            for seed in EXPECTED_SEEDS:
                pair_id = f"B{budget}_S{seed}"
                # Alternate pair order to provide the required 5/5 balance per budget.
                first_mode = "baseline" if (seed - EXPECTED_SEEDS[0]) % 2 == 0 else "progress"
                modes = [first_mode, "progress" if first_mode == "baseline" else "baseline"]
                for order, mode in enumerate(modes, start=1):
                    output = CONFIRMATORY_OUTPUT_ROOT / f"budget_{budget}" / mode / f"seed_{seed}"
                    rows.append({
                        "run_number": run_number,
                        "pair_index": pair_index,
                        "pair_id": pair_id,
                        "budget": budget,
                        "seed": seed,
                        "state_mode": mode,
                        "within_pair_order": order,
                        "first_mode": first_mode,
                        "output_directory": str((root / output).resolve()),
                    })
                    run_number += 1
                pair_index += 1
        if mutate is not None:
            mutate(rows)
        path = root / "schedule.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_valid_frozen_shape_schedule(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            schedule = self._write_schedule(root)
            rows = load_and_validate_schedule(schedule, root)
            self.assertEqual(len(rows), 60)
            self.assertEqual(len({row["pair_id"] for row in rows}), 30)

    def test_schedule_rejects_duplicate_output_directory(self):
        def mutate(rows):
            rows[1]["output_directory"] = rows[0]["output_directory"]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            schedule = self._write_schedule(root, mutate)
            with self.assertRaises(AnalysisError):
                load_and_validate_schedule(schedule, root)

    def test_schedule_rejects_wrong_pair_id(self):
        def mutate(rows):
            rows[0]["pair_id"] = "wrong-pair"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            schedule = self._write_schedule(root, mutate)
            with self.assertRaises(AnalysisError):
                load_and_validate_schedule(schedule, root)

    def test_schedule_rejects_missing_run_row(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            schedule = self._write_schedule(root)
            with schedule.open("r", encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            with schedule.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows[:-1])
            with self.assertRaises(AnalysisError):
                load_and_validate_schedule(schedule, root)

    def test_full_synthetic_confirmatory_analysis_aggregates_at_seed_level(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            schedule = self._write_schedule(root)
            with schedule.open("r", encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))

            source_hashes = {
                relative: f"{index:064x}"
                for index, relative in enumerate(SOURCE_DEPENDENCIES, start=1)
            }
            dataset_hashes = {f"batch{index}.dat": f"{index + 100:064x}" for index in range(1, 11)}
            execution_lock_info = {
                "manifest_sha256": "e" * 64,
                "source_sha256": source_hashes,
                "dataset_batch_sha256": dataset_hashes,
                "prediction_checkpoint_sha256": "f" * 64,
            }

            for row in rows:
                budget = int(row["budget"])
                seed = int(row["seed"])
                mode = row["state_mode"]
                output_dir = Path(row["output_directory"])
                output_dir.mkdir(parents=True, exist_ok=True)
                budget_index = EXPECTED_BUDGETS.index(budget)
                baseline_metric = 0.20 + (seed - 53) * 0.001 + budget_index * 0.005
                treatment_delta = 0.01 + (seed - 57) * 0.0002 + budget_index * 0.001
                metric = baseline_metric if mode == "baseline" else baseline_metric + treatment_delta
                summary = {
                    "run_role": "confirmatory",
                    "status": "completed_full_stream_single_seed",
                    "seed": seed,
                    "compute_budget_initial": budget,
                    "full_stream_evaluated": True,
                    "full_stream_steps": 10015,
                    "steps_processed": 10015,
                    "confirmatory_schedule": {
                        "run_number": int(row["run_number"]),
                        "pair_index": int(row["pair_index"]),
                        "pair_id": row["pair_id"],
                        "budget": budget,
                        "seed": seed,
                        "state_mode": mode,
                        "within_pair_order": int(row["within_pair_order"]),
                        "first_mode": row["first_mode"],
                        "output_directory": str(output_dir.resolve()),
                        "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
                        "schedule_sha256": EXPECTED_SCHEDULE_SHA256,
                        "execution_lock_manifest_sha256": execution_lock_info["manifest_sha256"],
                        "source_sha256": source_hashes,
                        "attempt_number": 1,
                    },
                    "command_line": ["synthetic-confirmatory-test"],
                    "run_configuration": {"synthetic": True},
                    "same_seed_pairing": {
                        "dataset_batch_sha256": dataset_hashes,
                        "prediction_checkpoint_sha256": execution_lock_info["prediction_checkpoint_sha256"],
                        "confirmatory_runner_source_sha256": source_hashes["experiments/open_world_progress_state_e5a_confirmatory_v1.py"],
                        "confirmatory_lock_source_sha256": source_hashes["experiments/e5a_v2_confirmatory_lock.py"],
                        "trace_module_source_sha256": source_hashes["src/e5a_v2_trace.py"],
                    },
                    "state_representation": {
                        "mode": mode,
                        "base_dimension": 139,
                        "actual_dimension": 140 if mode == "progress" else 139,
                        "progress_feature_appended": mode == "progress",
                        "progress_definition": "zero-based step_index/(T-1) for T>1; 0 for T=1",
                        "progress_horizon": "full learning-stream length, including smoke-prefix runs",
                        "compute_normalization_denominator": budget,
                    },
                    "heldout_test": {
                        "pooled": {
                            "samples": 2785,
                            "macro_f1_fixed_six": metric,
                        }
                    },
                }
                (output_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

            report = build_analysis(schedule, root, execution_lock_info=execution_lock_info)
            primary = report["primary_endpoint"]
            self.assertEqual(report["schedule"]["scheduled_runs"], 60)
            self.assertEqual(len(report["budget_level_paired_differences"]), 30)
            self.assertEqual(primary["n_independent_seed_level_values"], 10)
            self.assertAlmostEqual(primary["paired_t_test"]["mean"], 0.0111, places=12)
            self.assertEqual(primary["paired_t_test"]["n"], 10)
            self.assertEqual(
                report["secondary_budget_specific_paired_t_tests"]["1000"]["n"], 10
            )
            self.assertIn("p_value_holm_adjusted", report["secondary_budget_specific_paired_t_tests"]["25000"])


class FrozenIntegrityAndStateTests(unittest.TestCase):
    def test_manifest_validation_rejects_non_frozen_schedule_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            schedule_dir = root / "research" / "protocols"
            schedule_dir.mkdir(parents=True)
            schedule = schedule_dir / "E5A_V2_CONFIRMATORY_RUN_SCHEDULE_v1.csv"
            schedule.write_text("not,the,frozen,schedule\n", encoding="utf-8")
            manifest = schedule.with_suffix(".json")
            manifest.write_text(json.dumps({"schedule_sha256": "0" * 64}), encoding="utf-8")
            with self.assertRaisesRegex(AnalysisError, "schedule CSV SHA-256 mismatch"):
                validate_frozen_manifest(schedule, root)

    def test_manifest_validation_rejects_missing_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            schedule = root / "E5A_V2_CONFIRMATORY_RUN_SCHEDULE_v1.csv"
            schedule.write_text("placeholder", encoding="utf-8")
            with self.assertRaisesRegex(AnalysisError, "manifest not found"):
                validate_frozen_manifest(schedule, root)

    def test_state_representation_accepts_both_frozen_modes(self):
        base = {
            "base_dimension": 139,
            "progress_definition": "zero-based step_index/(T-1) for T>1; 0 for T=1",
            "progress_horizon": "full learning-stream length, including smoke-prefix runs",
            "compute_normalization_denominator": 10000,
        }
        for mode, dimension, appended in (("baseline", 139, False), ("progress", 140, True)):
            state = {
                **base, "mode": mode, "actual_dimension": dimension,
                "progress_feature_appended": appended,
            }
            validate_state_representation(
                {"state_representation": state},
                {"state_mode": mode, "budget": 10000},
                Path(f"{mode}/summary.json"),
            )

    def test_state_representation_rejects_wrong_dimension(self):
        state = {
            "mode": "progress",
            "base_dimension": 139,
            "actual_dimension": 139,
            "progress_feature_appended": True,
            "progress_definition": "zero-based step_index/(T-1) for T>1; 0 for T=1",
            "progress_horizon": "full learning-stream length, including smoke-prefix runs",
            "compute_normalization_denominator": 10000,
        }
        with self.assertRaisesRegex(AnalysisError, "actual_dimension"):
            validate_state_representation(
                {"state_representation": state},
                {"state_mode": "progress", "budget": 10000},
                Path("progress/summary.json"),
            )


class RunArtifactProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output_dir = self.root / "run_output"
        self.output_dir.mkdir()
        self.row = {
            "run_number": 1,
            "pair_index": 1,
            "pair_id": "B1000_S53",
            "budget": 1000,
            "seed": 53,
            "state_mode": "baseline",
            "within_pair_order": 1,
            "first_mode": "baseline",
            "output_directory": self.output_dir,
        }
        self.source_hashes = {
            relative: f"{index:064x}"
            for index, relative in enumerate(SOURCE_DEPENDENCIES, start=1)
        }
        self.dataset_hashes = {
            f"batch{index}.dat": f"{index + 100:064x}" for index in range(1, 11)
        }
        self.execution_lock_info = {
            "manifest_sha256": "e" * 64,
            "source_sha256": self.source_hashes,
            "dataset_batch_sha256": self.dataset_hashes,
            "prediction_checkpoint_sha256": "f" * 64,
        }

    def _summary(self):
        return {
            "run_role": "confirmatory",
            "status": "completed_full_stream_single_seed",
            "seed": 53,
            "compute_budget_initial": 1000,
            "full_stream_evaluated": True,
            "full_stream_steps": 10015,
            "steps_processed": 10015,
            "state_representation": {
                "mode": "baseline",
                "base_dimension": 139,
                "actual_dimension": 139,
                "progress_feature_appended": False,
                "progress_definition": "zero-based step_index/(T-1) for T>1; 0 for T=1",
                "progress_horizon": "full learning-stream length, including smoke-prefix runs",
                "compute_normalization_denominator": self.row["budget"],
            },
            "heldout_test": {"pooled": {"samples": 2785, "macro_f1_fixed_six": 0.25}},
            "confirmatory_schedule": {
                "run_number": 1,
                "pair_index": 1,
                "pair_id": "B1000_S53",
                "budget": 1000,
                "seed": 53,
                "state_mode": "baseline",
                "within_pair_order": 1,
                "first_mode": "baseline",
                "output_directory": str(self.output_dir.resolve()),
                "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
                "schedule_sha256": EXPECTED_SCHEDULE_SHA256,
                "execution_lock_manifest_sha256": self.execution_lock_info["manifest_sha256"],
                "source_sha256": dict(self.source_hashes),
                "attempt_number": 1,
            },
            "command_line": ["synthetic-test"],
            "run_configuration": {"synthetic": True},
            "same_seed_pairing": {
                "dataset_batch_sha256": dict(self.dataset_hashes),
                "prediction_checkpoint_sha256": self.execution_lock_info["prediction_checkpoint_sha256"],
                "confirmatory_runner_source_sha256": self.source_hashes["experiments/open_world_progress_state_e5a_confirmatory_v1.py"],
                "confirmatory_lock_source_sha256": self.source_hashes["experiments/e5a_v2_confirmatory_lock.py"],
                "trace_module_source_sha256": self.source_hashes["src/e5a_v2_trace.py"],
            },
        }

    def _assert_rejected(self, mutate):
        summary = self._summary()
        mutate(summary)
        summary_path = self.output_dir / "summary.json"
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        with self.assertRaises(AnalysisError):
            load_and_validate_run(self.row, self.execution_lock_info)

    def test_valid_full_stream_provenance_is_accepted(self):
        summary_path = self.output_dir / "summary.json"
        summary_path.write_text(json.dumps(self._summary()), encoding="utf-8")
        result = load_and_validate_run(self.row, self.execution_lock_info)
        self.assertAlmostEqual(result["metric"], 0.25)

    def test_rejects_smoke_prefix_status(self):
        self._assert_rejected(lambda item: item.update(status="completed_smoke_prefix"))

    def test_rejects_missing_confirmatory_schedule_metadata(self):
        self._assert_rejected(lambda item: item.pop("confirmatory_schedule"))

    def test_rejects_mismatched_pair_identity(self):
        self._assert_rejected(lambda item: item["confirmatory_schedule"].update(pair_id="wrong"))

    def test_rejects_mismatched_execution_lock_hash(self):
        self._assert_rejected(
            lambda item: item["confirmatory_schedule"].update(execution_lock_manifest_sha256="0" * 64)
        )

    def test_rejects_modified_source_manifest(self):
        self._assert_rejected(
            lambda item: item["confirmatory_schedule"]["source_sha256"].update(
                {"src/action_manager.py": "0" * 64}
            )
        )

    def test_rejects_dataset_batch_hash_mismatch(self):
        self._assert_rejected(
            lambda item: item["same_seed_pairing"]["dataset_batch_sha256"].update(
                {"batch1.dat": "0" * 64}
            )
        )

    def test_rejects_checkpoint_hash_mismatch(self):
        self._assert_rejected(
            lambda item: item["same_seed_pairing"].update(
                prediction_checkpoint_sha256="0" * 64
            )
        )

    def test_rejects_nonpositive_attempt_number(self):
        self._assert_rejected(
            lambda item: item["confirmatory_schedule"].update(attempt_number=0)
        )

    def test_rejects_runner_source_hash_mirror_mismatch(self):
        self._assert_rejected(
            lambda item: item["same_seed_pairing"].update(
                confirmatory_runner_source_sha256="0" * 64
            )
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
