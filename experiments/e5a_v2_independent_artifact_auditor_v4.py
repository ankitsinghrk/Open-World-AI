#!/usr/bin/env python3
"""Independent read-only artifact and paired-trace auditor v2 for E5A V2 confirmatory runs.

This auditor does not modify experiment outputs. It validates frozen provenance,
per-run trace/resource/evaluation artifacts, and paired common-randomness conditions.
Python standard library only. V2 adds trace-transition, replay-index, full stage-row,
resource-snapshot-to-trace, and core-source-map consistency checks.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

EXPECTED_PROTOCOL_SHA256 = "7dae8af1db851f1267d4c1138f42e2e2fefaf228fd48bd43c57efe95bdcec87b"
EXPECTED_SCHEDULE_SHA256 = "35d9d2acb32107c33bf31297ef32b69ce3a454ada2fe6adafa28c01c4cd56295"
EXPECTED_LOCK_SHA256 = "c1fe1f6c16fb95806c5d0b6847122013f65c10cb5d7ece6a1c4b2f72c287a783"
EXPECTED_RUNNER_SHA256 = "2917783bf6a8198155c6f1839af16c71852eb7e714d0e5c7537ca0d464edb5ee"
EXPECTED_LOCK_MODULE_SHA256 = "2817a05dcd83a6c2bc8330f5a2f9487f1eac3dfaffd36de16838473d6dc5ebab"
EXPECTED_STEPS = 10015
EXPECTED_BASE_DIM = 139
EXPECTED_TRACE_SCHEMA = "e5a-v2-trace-v1"
EXPECTED_DATASET_BATCHES = 10
SCHEDULE_REL = Path("research/protocols/E5A_V2_CONFIRMATORY_RUN_SCHEDULE_v1.csv")
PROTOCOL_REL = Path("research/protocols/E5A_V2_CONFIRMATORY_PROTOCOL.md")
LOCK_REL = Path("research/protocols/E5A_V2_CONFIRMATORY_EXECUTION_LOCK_v1.json")
RUNNER_REL = Path("experiments/open_world_progress_state_e5a_confirmatory_v1.py")
LOCK_MODULE_REL = Path("experiments/e5a_v2_confirmatory_lock.py")
DATA_REL = Path("data/raw/gas_sensor_array_drift/Dataset")
CHECKPOINT_REL = Path("experiments/results/static_baseline_100_seed42/model_and_scaler.pt")
RESULTS_REL = Path("experiments/results/progress_state_e5a_v2_confirmatory_v1")

REQUIRED_TRACE_COLUMNS = {
    "trace_schema_version", "current_state_sha256_f64le",
    "current_policy_input_sha256_f32le", "current_mask_sha256",
    "action_selection_type", "action_rng_before_sha256", "action_rng_after_sha256",
    "next_state_sha256_f64le", "next_policy_input_sha256_f32le", "next_mask_sha256",
    "replay_rng_before_sha256", "replay_rng_after_sha256", "replay_sample_performed",
    "replay_sample_indices_json", "replay_sample_indices_sha256", "step", "policy",
    "state_mode", "state_dimension", "stream_progress", "epsilon", "batch", "sample_id",
    "action_id", "network_action_index", "current_mask_feasible_action_count",
    "current_mask_bits", "label_action", "memory_operation", "compute_tier",
    "acquired_label", "utility_before_macro_f1", "utility_after_macro_f1", "utility_delta",
    "reward", "task_optimizer_updates", "task_mean_loss", "dqn_loss", "memory_used",
    "labels_available_after_action", "labels_spent_total", "labels_unreleased_after_action",
    "compute_available_after_action", "compute_spent_total", "compute_unreleased_after_action",
    "decision_release_labels", "decision_release_compute", "next_decision_release_labels",
    "next_decision_release_compute", "next_mask_feasible_action_count", "next_mask_bits",
    "resource_decision_step", "terminal", "truncated_prefix_boundary", "replay_buffer_size",
    "policy_selection_seconds", "action_execution_seconds", "task_training_seconds",
    "validation_seconds_step",
}
HASH_RE = re.compile(r"^[0-9a-f]{64}$")
SCHEDULE_REQUIRED_COLUMNS = {
    "run_number", "pair_index", "pair_id", "budget", "seed", "state_mode",
    "within_pair_order", "first_mode", "output_directory",
}


class Audit:
    def __init__(self, label: str):
        self.label = label
        self.passed = 0
        self.failed = 0
        self.messages: list[dict[str, str]] = []

    def check(self, name: str, condition: bool, detail: str = "") -> bool:
        ok = bool(condition)
        if ok:
            self.passed += 1
            status = "PASS"
        else:
            self.failed += 1
            status = "FAIL"
        msg = f"[{status}] {name}" + (f" — {detail}" if detail else "")
        print(msg)
        self.messages.append({"status": status, "check": name, "detail": detail})
        return ok

    def summary(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "checks_passed": self.passed,
            "checks_failed": self.failed,
            "checks_total": self.passed + self.failed,
            "status": "PASS" if self.failed == 0 else "FAIL",
            "messages": self.messages,
        }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def as_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, not bool")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and re.fullmatch(r"-?\d+", value.strip()):
        return int(value)
    raise ValueError(f"{name} is not an integer: {value!r}")


def as_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric, not bool")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def parse_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        return value.strip().lower() == "true"
    raise ValueError(f"{name} is not a boolean: {value!r}")


def close(a: float, b: float, tol: float = 1e-11) -> bool:
    return abs(a - b) <= tol


def read_schedule(root: Path, audit: Audit) -> list[dict[str, Any]]:
    path = root / SCHEDULE_REL
    audit.check("Frozen schedule file exists", path.is_file(), str(path))
    if not path.is_file():
        raise FileNotFoundError(path)
    audit.check("Frozen schedule SHA-256", sha256_file(path) == EXPECTED_SCHEDULE_SHA256,
                sha256_file(path))
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or [])
        audit.check("Schedule required columns", SCHEDULE_REQUIRED_COLUMNS.issubset(fields),
                    f"missing={sorted(SCHEDULE_REQUIRED_COLUMNS-fields)}")
        raw = list(reader)
    audit.check("Frozen schedule has exactly 60 rows", len(raw) == 60, f"rows={len(raw)}")
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(raw, 1):
        try:
            parsed = {
                "run_number": as_int(row["run_number"], "run_number"),
                "pair_index": as_int(row["pair_index"], "pair_index"),
                "pair_id": row["pair_id"].strip(),
                "budget": as_int(row["budget"], "budget"),
                "seed": as_int(row["seed"], "seed"),
                "state_mode": row["state_mode"].strip(),
                "within_pair_order": as_int(row["within_pair_order"], "within_pair_order"),
                "first_mode": row["first_mode"].strip(),
                "output_directory_raw": row["output_directory"].strip(),
            }
            rows.append(parsed)
            audit.check(f"Schedule row {index} run number", parsed["run_number"] == index)
            audit.check(f"Schedule row {index} valid state mode", parsed["state_mode"] in {"baseline", "progress"})
            audit.check(f"Schedule row {index} valid budget", parsed["budget"] in {1000, 10000, 25000})
            audit.check(f"Schedule row {index} pair ID", parsed["pair_id"] == f"B{parsed['budget']}_S{parsed['seed']}")
        except Exception as exc:
            audit.check(f"Schedule row {index} parses", False, str(exc))
            raise
    audit.check("Run numbers exactly 1..60", [r["run_number"] for r in rows] == list(range(1, 61)))
    audit.check("30 distinct pair IDs", len({r["pair_id"] for r in rows}) == 30)
    audit.check("Pair indices exactly 1..30", {r["pair_index"] for r in rows} == set(range(1, 31)))
    audit.check("Scheduled seeds exactly 53..62", {r["seed"] for r in rows} == set(range(53, 63)))
    audit.check("All 30 budget-seed combinations unique", len({(r["budget"], r["seed"]) for r in rows}) == 30)
    audit.check("All budget-seed combinations covered", {(r["budget"], r["seed"]) for r in rows} ==
                {(b, seed) for b in (1000, 10000, 25000) for seed in range(53, 63)})
    pair_order_counts = {b: {"baseline": 0, "progress": 0} for b in (1000, 10000, 25000)}
    for pair_idx in range(1, 31):
        pair = sorted([r for r in rows if r["pair_index"] == pair_idx], key=lambda x: x["run_number"])
        valid = (len(pair) == 2 and pair[0]["run_number"] + 1 == pair[1]["run_number"]
                 and {x["state_mode"] for x in pair} == {"baseline", "progress"}
                 and [x["within_pair_order"] for x in pair] == [1, 2]
                 and pair[0]["pair_id"] == pair[1]["pair_id"]
                 and pair[0]["first_mode"] == pair[0]["state_mode"]
                 and pair[1]["first_mode"] == pair[0]["state_mode"])
        audit.check(f"Schedule pair {pair_idx} has two consecutive balanced arms", valid)
        if len(pair) == 2:
            pair_order_counts[pair[0]["budget"]][pair[0]["first_mode"]] += 1
            expected_dirs = [canonical_schedule_dir(root, r) for r in pair]
            actual_dirs = []
            for r in pair:
                try:
                    actual_dirs.append((root / Path(r["output_directory_raw"])).resolve()
                                       if not Path(r["output_directory_raw"]).is_absolute()
                                       else Path(r["output_directory_raw"]).resolve())
                except Exception:
                    actual_dirs.append(None)
            for arm, actual, expected in zip(pair, actual_dirs, expected_dirs):
                audit.check(f"Schedule output directory matches frozen layout: run {arm['run_number']}",
                            actual == expected, f"actual={actual}, expected={expected}")
    for budget, counts in pair_order_counts.items():
        audit.check(f"Budget {budget} has 5 pairs in each order", counts == {"baseline": 5, "progress": 5}, str(counts))
    return rows


def canonical_schedule_dir(root: Path, row: dict[str, Any]) -> Path:
    return (root / RESULTS_REL / f"budget_{row['budget']}" / row["state_mode"] / f"seed_{row['seed']}").resolve()


def audit_frozen(root: Path, audit: Audit) -> dict[str, Any]:
    protocol = root / PROTOCOL_REL
    schedule = root / SCHEDULE_REL
    lock_path = root / LOCK_REL
    audit.check("Frozen protocol exists", protocol.is_file(), str(protocol))
    audit.check("Frozen execution lock exists", lock_path.is_file(), str(lock_path))
    if not (protocol.is_file() and schedule.is_file() and lock_path.is_file()):
        raise FileNotFoundError("One or more frozen protocol files are missing")
    protocol_hash = sha256_file(protocol)
    lock_hash = sha256_file(lock_path)
    audit.check("Protocol SHA-256 matches frozen value", protocol_hash == EXPECTED_PROTOCOL_SHA256, protocol_hash)
    audit.check("Schedule SHA-256 matches frozen value", sha256_file(schedule) == EXPECTED_SCHEDULE_SHA256)
    audit.check("Execution-lock SHA-256 matches frozen value", lock_hash == EXPECTED_LOCK_SHA256, lock_hash)
    lock = read_json(lock_path)
    manifest_path = schedule.with_suffix(".json")
    audit.check("Frozen schedule JSON manifest exists", manifest_path.is_file(), str(manifest_path))
    manifest = read_json(manifest_path) if manifest_path.is_file() else {}
    audit.check("Schedule manifest protocol hash", manifest.get("protocol_sha256") == EXPECTED_PROTOCOL_SHA256)
    audit.check("Schedule manifest CSV hash", manifest.get("schedule_sha256") == EXPECTED_SCHEDULE_SHA256)
    audit.check("Schedule manifest run count", manifest.get("total_runs") == 60)
    audit.check("Schedule manifest pair count", manifest.get("total_pairs") == 30)
    audit.check("Schedule manifest budget set", manifest.get("budgets") == [1000, 10000, 25000])
    audit.check("Schedule manifest seed set", manifest.get("seeds") == list(range(53, 63)))
    audit.check("Execution lock protocol hash", lock.get("protocol_sha256") == EXPECTED_PROTOCOL_SHA256)
    audit.check("Execution lock schedule hash", lock.get("schedule_sha256") == EXPECTED_SCHEDULE_SHA256)
    source_hashes = lock.get("source_sha256")
    audit.check("Exactly 28 source hashes declared", isinstance(source_hashes, dict) and len(source_hashes) == 28,
                f"count={len(source_hashes) if isinstance(source_hashes, dict) else 'invalid'}")
    source_results = {}
    if isinstance(source_hashes, dict):
        for relative, expected in source_hashes.items():
            path = root / Path(relative)
            actual = sha256_file(path) if path.is_file() else None
            ok = actual == expected
            source_results[relative] = ok
            audit.check(f"Source fingerprint: {relative}", ok,
                        "missing" if actual is None else ("hash mismatch" if not ok else ""))
    audit.check("Runner frozen hash", source_hashes.get(RUNNER_REL.as_posix()) == EXPECTED_RUNNER_SHA256)
    audit.check("Lock module frozen hash", source_hashes.get(LOCK_MODULE_REL.as_posix()) == EXPECTED_LOCK_MODULE_SHA256)

    data_dir = root / DATA_REL
    expected_batches = lock.get("dataset_batch_sha256")
    audit.check("Ten dataset batch hashes in lock", isinstance(expected_batches, dict) and len(expected_batches) == EXPECTED_DATASET_BATCHES)
    if not isinstance(expected_batches, dict):
        expected_batches = {}
    actual_batch_files = {p.name for p in data_dir.glob("batch*.dat")} if data_dir.is_dir() else set()
    audit.check("Dataset batch file set matches lock", actual_batch_files == set(expected_batches),
                f"actual={sorted(actual_batch_files)}")
    for name, expected in expected_batches.items():
        p = data_dir / name
        actual = sha256_file(p) if p.is_file() else None
        audit.check(f"Dataset hash {name}", actual == expected)
    checkpoint = root / CHECKPOINT_REL
    expected_checkpoint = lock.get("prediction_checkpoint_sha256")
    actual_checkpoint = sha256_file(checkpoint) if checkpoint.is_file() else None
    audit.check("Prediction checkpoint exists", checkpoint.is_file())
    audit.check("Prediction checkpoint SHA-256", actual_checkpoint == expected_checkpoint)
    return {"lock": lock, "source_sha256": source_hashes, "dataset_batch_sha256": expected_batches,
            "prediction_checkpoint_sha256": expected_checkpoint, "manifest_sha256": lock_hash}


def load_trace(path: Path, audit: Audit, prefix: str) -> tuple[list[dict[str, str]], list[str]]:
    audit.check(f"{prefix} steps.csv exists", path.is_file(), str(path))
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        columns = list(reader.fieldnames or [])
        missing = REQUIRED_TRACE_COLUMNS - set(columns)
        audit.check(f"{prefix} required trace columns", not missing, f"missing={sorted(missing)}")
        rows = list(reader)
    audit.check(f"{prefix} trace rows exactly {EXPECTED_STEPS}", len(rows) == EXPECTED_STEPS, f"rows={len(rows)}")
    return rows, columns


def audit_single(root: Path, row: dict[str, Any], frozen: dict[str, Any]) -> tuple[Audit, dict[str, Any], list[dict[str, str]]]:
    audit = Audit(f"Run {row['run_number']} individual artifact audit")
    run_dir = canonical_schedule_dir(root, row)
    audit.check("Run directory exists", run_dir.is_dir(), str(run_dir))
    if not run_dir.is_dir():
        return audit, {}, []

    expected_files = ["summary.json", "steps.csv", "stage_validation_trajectory.csv",
                      "resource_accounting.json", "task_model_final.pt", "dqn_controller_final.pt", "attempt.json"]
    for name in expected_files:
        p = run_dir / name
        audit.check(f"Artifact present: {name}", p.is_file() and (p.stat().st_size > 0 if p.is_file() else False))
    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        return audit, {}, []
    summary = read_json(summary_path)
    audit.check("Summary root is object", isinstance(summary, dict))

    # Schedule provenance and output identity.
    metadata = summary.get("confirmatory_schedule", {})
    expected_meta = {
        "run_number": row["run_number"], "pair_index": row["pair_index"], "pair_id": row["pair_id"],
        "budget": row["budget"], "seed": row["seed"], "state_mode": row["state_mode"],
        "within_pair_order": row["within_pair_order"], "first_mode": row["first_mode"],
        "protocol_sha256": EXPECTED_PROTOCOL_SHA256, "schedule_sha256": EXPECTED_SCHEDULE_SHA256,
        "execution_lock_manifest_sha256": frozen["manifest_sha256"],
    }
    for key, expected in expected_meta.items():
        audit.check(f"Schedule metadata: {key}", metadata.get(key) == expected,
                    f"actual={metadata.get(key)!r}, expected={expected!r}" if metadata.get(key) != expected else "")
    out_raw = metadata.get("output_directory")
    try:
        out_ok = Path(str(out_raw)).resolve() == run_dir
    except Exception:
        out_ok = False
    audit.check("Schedule output directory provenance", out_ok, str(out_raw))
    audit.check("Schedule source fingerprints match lock", metadata.get("source_sha256") == frozen["source_sha256"])
    attempt_number = metadata.get("attempt_number")
    audit.check("Attempt number positive integer", isinstance(attempt_number, int) and not isinstance(attempt_number, bool) and attempt_number >= 1)

    # Completed run metadata and frozen run configuration.
    audit.check("Experiment ID is present", isinstance(summary.get("experiment_id"), str) and bool(summary.get("experiment_id", "").strip()))
    audit.check("Confirmatory role", summary.get("run_role") == "confirmatory")
    audit.check("Completed full-stream status", summary.get("status") == "completed_full_stream_single_seed")
    audit.check("Policy is DQN", summary.get("policy") == "dqn")
    audit.check("Seed matches schedule", summary.get("seed") == row["seed"])
    audit.check("Full stream evaluated", summary.get("full_stream_evaluated") is True)
    audit.check("Steps processed equals full stream", summary.get("steps_processed") == EXPECTED_STEPS and summary.get("full_stream_steps") == EXPECTED_STEPS)
    audit.check("Run configuration object present", isinstance(summary.get("run_configuration"), dict))
    cfg = summary.get("run_configuration", {})
    expected_cfg = {
        "policy": "dqn", "state_mode": row["state_mode"], "compute_budget": row["budget"],
        "seed": row["seed"], "run_role": "confirmatory", "run_number": row["run_number"],
        "max_steps": 0, "epsilon_start": 1.0, "epsilon_end": 0.05, "gamma": 0.99,
        "learning_rate": 0.001, "dqn_batch_size": 32, "dqn_replay_capacity": 5000,
        "target_update_frequency": 100, "label_cost_weight": 0.01,
        "compute_cost_weight": 0.0001, "memory_cost_weight": 0.001,
        "data_dir": "data/raw/gas_sensor_array_drift/Dataset",
        "prediction_checkpoint": "experiments/results/static_baseline_100_seed42/model_and_scaler.pt",
        "output_dir": (Path("experiments") / "results" / RESULTS_REL.name /
                       f"budget_{row['budget']}" / row["state_mode"] / f"seed_{row['seed']}").as_posix(),
    }
    for key, expected in expected_cfg.items():
        actual = cfg.get(key)
        if key == "output_dir":
            try:
                if not isinstance(actual, str) or not actual.strip():
                    raise ValueError("Invalid output_dir")

                actual_path = Path(actual.strip())
                expected_path = Path(str(expected).strip())

                if not actual_path.is_absolute():
                    actual_path = root / actual_path

                if not expected_path.is_absolute():
                    expected_path = root / expected_path

                actual_normalized = (
                    str(actual_path.resolve())
                    .replace("\\", "/").rstrip("/").casefold()
                )
                expected_normalized = (
                    str(expected_path.resolve())
                    .replace("\\", "/").rstrip("/").casefold()
                )

                ok = actual_normalized == expected_normalized

            except (OSError, RuntimeError, TypeError, ValueError):
                ok = False
        elif isinstance(expected, float):
            try: ok = close(float(actual), expected, 1e-14)
            except Exception: ok = False
        else:
            ok = actual == expected
        audit.check(f"Run configuration: {key}", ok, f"actual={actual!r}, expected={expected!r}" if not ok else "")

    # State representation.
    state = summary.get("state_representation", {})
    mode = row["state_mode"]
    dim = EXPECTED_BASE_DIM + (1 if mode == "progress" else 0)
    expected_state = {
        "mode": mode, "base_dimension": EXPECTED_BASE_DIM, "actual_dimension": dim,
        "progress_feature_appended": mode == "progress",
        "progress_definition": "zero-based step_index/(T-1) for T>1; 0 for T=1",
        "progress_horizon": "full learning-stream length, including smoke-prefix runs",
        "compute_normalization_denominator": row["budget"],
    }
    for key, expected in expected_state.items():
        audit.check(f"State representation: {key}", state.get(key) == expected,
                    f"actual={state.get(key)!r}, expected={expected!r}" if state.get(key) != expected else "")

    # Controller and RNG initialization.
    controller = summary.get("controller_initialization", {})
    audit.check("Controller init seed is valid", isinstance(controller.get("controller_init_seed"), int))
    base_hash = controller.get("base_controller_initial_sha256")
    projected_hash = controller.get("projected_controller_initial_sha256")
    audit.check("Base controller initialization hash valid", isinstance(base_hash, str) and HASH_RE.fullmatch(base_hash) is not None)
    audit.check("Projected controller initialization hash valid", isinstance(projected_hash, str) and HASH_RE.fullmatch(projected_hash) is not None)
    audit.check("Shared controller weight equivalence", controller.get("shared_weight_equivalence") is True)
    if mode == "baseline":
        audit.check("Baseline progress-weight metadata null", controller.get("progress_input_weights_zero_at_initialization") is None)
    else:
        audit.check("Progress input weights initially zero", controller.get("progress_input_weights_zero_at_initialization") is True)
    rng = summary.get("random_number_protocol", {})
    for key in ("controller_seed", "action_rng_seed", "replay_rng_seed"):
        audit.check(f"Random protocol {key} is integer", isinstance(rng.get(key), int) and not isinstance(rng.get(key), bool))
    audit.check("Action/replay RNG streams independent", rng.get("action_and_replay_rngs_are_independent") is True)

    # Data/checkpoint/source provenance reflected in summary.
    pairing = summary.get("same_seed_pairing", {})
    lock = frozen["lock"]
    expected_pair_fields = {
        "dataset_batch_sha256": frozen["dataset_batch_sha256"],
        "prediction_checkpoint_sha256": frozen["prediction_checkpoint_sha256"],
        "confirmatory_runner_source_sha256": EXPECTED_RUNNER_SHA256,
        "confirmatory_lock_source_sha256": EXPECTED_LOCK_MODULE_SHA256,
        "trace_module_source_sha256": frozen["source_sha256"].get("src/e5a_v2_trace.py"),
    }
    for key, expected in expected_pair_fields.items():
        audit.check(f"Pairing provenance: {key}", pairing.get(key) == expected)
    for key in ("initial_task_model_sha256", "split_manifest_sha256", "full_stream_sample_ids_sha256",
                "processed_prefix_sample_ids_sha256", "frozen_pilot_source_sha256",
                "historical_v2_runner_source_sha256", "parent_runner_helper_source_sha256", "runtime_adapter_source_sha256",
                "action_mask_source_sha256", "progressive_resource_manager_source_sha256"):
        value = pairing.get(key)
        audit.check(f"Pairing provenance hash: {key}", isinstance(value, str) and HASH_RE.fullmatch(value) is not None)
    core_source = pairing.get("core_source_sha256", {})
    audit.check("Core source hash map has seven entries", isinstance(core_source, dict) and len(core_source) == 7)
    core_source_paths = {
        "environment": "src/environment/environment.py",
        "action_manager": "src/action_manager.py",
        "decision_functions": "src/decision_functions.py",
        "dqn_agent": "src/dqn_agent.py",
        "dqn_trainer": "src/dqn_trainer.py",
        "state_builder": "src/state_builder.py",
        "state_encoder": "src/state_encoder.py",
    }
    for short_name, relative_path in core_source_paths.items():
        expected_core_hash = frozen["source_sha256"].get(relative_path)
        audit.check(
            f"Core source fingerprint matches frozen lock: {short_name}",
            isinstance(core_source, dict) and core_source.get(short_name) == expected_core_hash,
        )

    # Summary resource settings and accounting JSON.
    horizon = summary.get("progressive_resource_release", {})
    label_total = as_int(summary.get("label_budget_initial"), "label_budget_initial")
    compute_total = as_int(summary.get("compute_budget_initial"), "compute_budget_initial")
    audit.check("Resource release formula", horizon.get("formula") == "floor(total_budget * one_based_decision_step / full_stream_steps)")
    audit.check("Resource horizon equals full stream", horizon.get("resource_horizon") == EXPECTED_STEPS)
    audit.check("One-based resource decisions", horizon.get("decision_steps_are_one_based") is True)
    audit.check("Released resources carry forward", horizon.get("unspent_released_resources_carry_forward") is True)
    audit.check("Progressive compute total matches scheduled budget", horizon.get("compute_budget_total") == compute_total == row["budget"])
    audit.check("Progressive label total matches summary", horizon.get("label_budget_total") == label_total)
    audit.check("Memory capacity equals 10", summary.get("memory_capacity_examples") == 10)
    audit.check("Final memory use within capacity", isinstance(summary.get("memory_final_used"), int) and 0 <= summary.get("memory_final_used") <= 10)
    audit.check("Compute update mapping is frozen pilot mapping", summary.get("compute_update_mapping") == {"0": 0, "1": 1, "2": 2, "3": 4})
    audit.check("Compute mapping limitation retained", "provisional pilot mapping" in str(summary.get("compute_update_mapping_status", "")))

    accounting_path = run_dir / "resource_accounting.json"
    accounting = read_json(accounting_path) if accounting_path.is_file() else {}
    for snap_name in ("final_after_bootstrap_context", "after_last_processed_action"):
        snap = accounting.get(snap_name, {})
        summary_snap = horizon.get("accounting_after_final_bootstrap_context" if snap_name == "final_after_bootstrap_context" else "accounting_after_final_processed_action", {})
        for key in ("total_steps", "last_released_step", "labels_total", "labels_released", "labels_available", "labels_spent", "labels_unreleased", "compute_total", "compute_released", "compute_available", "compute_spent", "compute_unreleased"):
            audit.check(f"Accounting {snap_name}.{key} matches summary", snap.get(key) == summary_snap.get(key))
        audit.check(f"Accounting {snap_name} total steps", snap.get("total_steps") == EXPECTED_STEPS)
        audit.check(f"Accounting {snap_name} labels conserved", snap.get("labels_total") == snap.get("labels_released", -1) + snap.get("labels_unreleased", -2) and snap.get("labels_released", -1) == snap.get("labels_spent", -2) + snap.get("labels_available", -3))
        audit.check(f"Accounting {snap_name} compute conserved", snap.get("compute_total") == snap.get("compute_released", -1) + snap.get("compute_unreleased", -2) and snap.get("compute_released", -1) == snap.get("compute_spent", -2) + snap.get("compute_available", -3))
    audit.check("Both accounting snapshots agree", accounting.get("final_after_bootstrap_context") == accounting.get("after_last_processed_action"))
    # Artifacts must point to the scheduled run directory and exist.
    artifact_map = summary.get("artifacts", {})
    expected_artifact_names = {
        "steps_csv": "steps.csv", "stage_validation_csv": "stage_validation_trajectory.csv",
        "task_model": "task_model_final.pt", "dqn_controller": "dqn_controller_final.pt",
        "resource_accounting": "resource_accounting.json",
    }
    for key, filename in expected_artifact_names.items():
        raw = artifact_map.get(key)
        try:
            actual_path = Path(str(raw)).resolve()
            expected_path = (run_dir / filename).resolve()
            ok = actual_path == expected_path and actual_path.is_file() and actual_path.stat().st_size > 0
        except Exception:
            ok = False
        audit.check(f"Artifact path and file: {key}", ok, str(raw))

    # Full trace validation.
    trace, columns = load_trace(run_dir / "steps.csv", audit, f"Run {row['run_number']}")
    if not trace:
        return audit, summary, trace

    # The post-action accounting snapshot must also agree with the final trace row.
    final_trace = trace[-1]
    final_snapshot = accounting.get("after_last_processed_action", {})
    trace_snapshot_matches = (
        final_snapshot.get("total_steps") == EXPECTED_STEPS and
        final_snapshot.get("last_released_step") == EXPECTED_STEPS and
        final_snapshot.get("labels_total") == label_total and
        final_snapshot.get("labels_released") == label_total - as_int(final_trace["labels_unreleased_after_action"], "final labels unreleased") and
        final_snapshot.get("labels_available") == as_int(final_trace["labels_available_after_action"], "final labels available") and
        final_snapshot.get("labels_spent") == as_int(final_trace["labels_spent_total"], "final labels spent") and
        final_snapshot.get("labels_unreleased") == as_int(final_trace["labels_unreleased_after_action"], "final labels unreleased") and
        final_snapshot.get("compute_total") == compute_total and
        final_snapshot.get("compute_released") == compute_total - as_int(final_trace["compute_unreleased_after_action"], "final compute unreleased") and
        final_snapshot.get("compute_available") == as_int(final_trace["compute_available_after_action"], "final compute available") and
        final_snapshot.get("compute_spent") == as_int(final_trace["compute_spent_total"], "final compute spent") and
        final_snapshot.get("compute_unreleased") == as_int(final_trace["compute_unreleased_after_action"], "final compute unreleased")
    )
    audit.check("Final resource accounting snapshot agrees with final trace row", trace_snapshot_matches)
    audit.check("Trace schema version matches", all(r.get("trace_schema_version") == EXPECTED_TRACE_SCHEMA for r in trace))
    audit.check("Step sequence exactly 1..10015", [as_int(r["step"], "step") for r in trace] == list(range(1, EXPECTED_STEPS + 1)))
    audit.check("All trace rows use DQN", all(r.get("policy") == "dqn" for r in trace))
    audit.check("All trace rows use scheduled state mode", all(r.get("state_mode") == mode for r in trace))
    audit.check("All trace rows use scheduled state dimension", all(as_int(r["state_dimension"], "state_dimension") == dim for r in trace))
    audit.check("All trace sample IDs nonempty", all(bool(r.get("sample_id", "").strip()) for r in trace))
    sample_ids = [r["sample_id"] for r in trace]
    audit.check("All trace sample IDs unique", len(set(sample_ids)) == len(sample_ids))
    audit.check("All batches in 1..10", all(1 <= as_int(r["batch"], "batch") <= 10 for r in trace))

    hash_columns = ["current_state_sha256_f64le", "current_policy_input_sha256_f32le", "current_mask_sha256",
                    "action_rng_before_sha256", "action_rng_after_sha256", "next_state_sha256_f64le",
                    "next_policy_input_sha256_f32le", "next_mask_sha256", "replay_rng_before_sha256",
                    "replay_rng_after_sha256"]
    for col in hash_columns:
        audit.check(f"Trace fingerprints valid SHA-256: {col}", all(HASH_RE.fullmatch(r.get(col, "")) is not None for r in trace))

    # Time progression and terminal semantics.
    progress_values = [as_float(r["stream_progress"], "stream_progress") for r in trace]
    expected_progress = [(i - 1) / (EXPECTED_STEPS - 1) for i in range(1, EXPECTED_STEPS + 1)]
    audit.check("Stream progress follows zero-based normalization", all(close(a, b, 1e-12) for a, b in zip(progress_values, expected_progress)))
    audit.check("First stream progress equals zero", close(progress_values[0], 0.0))
    audit.check("Last stream progress equals one", close(progress_values[-1], 1.0))
    terminal = [parse_bool(r["terminal"], "terminal") for r in trace]
    truncated = [parse_bool(r["truncated_prefix_boundary"], "truncated_prefix_boundary") for r in trace]
    audit.check("Final row is terminal", terminal[-1] is True)
    audit.check("No earlier row terminal", not any(terminal[:-1]))
    audit.check("No truncated-prefix boundary", not any(truncated))

    # Consecutive trace rows must describe one continuous state/mask trajectory.
    state_continuity = all(
        trace[i]["next_state_sha256_f64le"] == trace[i + 1]["current_state_sha256_f64le"]
        for i in range(len(trace) - 1)
    )
    policy_input_continuity = all(
        trace[i]["next_policy_input_sha256_f32le"] == trace[i + 1]["current_policy_input_sha256_f32le"]
        for i in range(len(trace) - 1)
    )
    mask_continuity = all(
        trace[i]["next_mask_sha256"] == trace[i + 1]["current_mask_sha256"]
        for i in range(len(trace) - 1)
    )
    audit.check("State fingerprints continuous between consecutive steps", state_continuity)
    audit.check("Policy-input fingerprints continuous between consecutive steps", policy_input_continuity)
    audit.check("Action-mask fingerprints continuous between consecutive steps", mask_continuity)

    # Action-mask consistency.
    mask_ok = True
    mask_count_ok = True
    action_ok = True
    for r in trace:
        aid = as_int(r["action_id"], "action_id")
        idx = as_int(r["network_action_index"], "network_action_index")
        bits = r["current_mask_bits"]
        count = as_int(r["current_mask_feasible_action_count"], "current_mask_feasible_action_count")
        if not (1 <= aid <= 24 and 0 <= idx <= 23 and aid == idx + 1):
            action_ok = False
        if len(bits) != 24 or set(bits) - {"0", "1"}:
            mask_ok = False
        elif bits.count("1") != count:
            mask_count_ok = False
        elif bits[idx] != "1":
            action_ok = False
        next_bits = r["next_mask_bits"]
        next_count = as_int(r["next_mask_feasible_action_count"], "next_mask_feasible_action_count")
        if len(next_bits) != 24 or set(next_bits) - {"0", "1"} or next_bits.count("1") != next_count:
            mask_count_ok = False
    audit.check("Action IDs 1..24 and network indices 0..23 are consistent", action_ok)
    audit.check("Current and next masks are 24-bit binary masks with matching feasible counts", mask_ok and mask_count_ok)

    # Action, memory, compute, and optimizer trace consistency.
    operations = Counter(r["memory_operation"] for r in trace)
    summary_operations = summary.get("memory_operations", {})
    audit.check("Memory operation values limited to DISCARD/STORE/REPLACE", set(operations).issubset({"DISCARD", "STORE", "REPLACE"}))
    audit.check("Memory operation counts match summary", dict(operations) == summary_operations,
                f"trace={dict(operations)} summary={summary_operations}")
    audit.check("Memory operations sum to all steps", sum(operations.values()) == EXPECTED_STEPS)
    memory_used = [as_int(r["memory_used"], "memory_used") for r in trace]
    audit.check("Memory never exceeds capacity", max(memory_used) <= as_int(summary.get("memory_capacity_examples"), "memory_capacity_examples"))
    audit.check("Final memory use matches summary", memory_used[-1] == summary.get("memory_final_used"))
    updates = [as_int(r["task_optimizer_updates"], "task_optimizer_updates") for r in trace]
    audit.check("Trace optimizer updates sum to summary", sum(updates) == summary.get("task_optimizer_updates"))
    replay_flags = [parse_bool(r["replay_sample_performed"], "replay_sample_performed") for r in trace]
    audit.check("DQN training steps match replay-sampling events", sum(replay_flags) == summary.get("dqn_training_steps"))
    audit.check("DQN training-step count is a valid nonnegative integer",
                isinstance(summary.get("dqn_training_steps"), int) and
                0 <= summary.get("dqn_training_steps") <= EXPECTED_STEPS)
    batch_size = as_int(cfg.get("dqn_batch_size"), "dqn_batch_size")
    replay_payload_ok = True
    for row_trace, sampled in zip(trace, replay_flags):
        raw_indices = row_trace.get("replay_sample_indices_json", "")
        raw_digest = row_trace.get("replay_sample_indices_sha256", "")
        if sampled:
            try:
                indices = json.loads(raw_indices)
                buffer_size = as_int(row_trace["replay_buffer_size"], "replay_buffer_size")
                if (not isinstance(indices, list) or len(indices) != batch_size or
                        any(isinstance(x, bool) or not isinstance(x, int) or x < 0 or x >= buffer_size for x in indices) or
                        HASH_RE.fullmatch(raw_digest) is None):
                    replay_payload_ok = False
            except Exception:
                replay_payload_ok = False
        elif raw_indices or raw_digest:
            replay_payload_ok = False
    audit.check("Replay sample indices and fingerprints have valid structure", replay_payload_ok)
    compute_mapping = summary.get("compute_update_mapping", {})
    update_mapping_ok = isinstance(compute_mapping, dict) and all(
        str(as_int(r["compute_tier"], "compute_tier")) in compute_mapping and
        as_int(r["task_optimizer_updates"], "task_optimizer_updates") ==
        as_int(compute_mapping[str(as_int(r["compute_tier"], "compute_tier"))], "mapped optimizer updates")
        for r in trace
    )
    audit.check("Per-step optimizer updates match compute-tier mapping", update_mapping_ok)
    audit.check("Compute tiers are in 0..3", all(0 <= as_int(r["compute_tier"], "compute_tier") <= 3 for r in trace))
    audit.check("Label actions are binary", all(as_int(r["label_action"], "label_action") in {0, 1} for r in trace))
    acquired = sum(1 for r in trace if r.get("acquired_label", "").strip() != "")
    audit.check("Acquired-label events match summary labels acquired", acquired == summary.get("labels_acquired"))

    # Per-step progressive-resource release and conservation.
    released_labels = 0
    released_compute = 0
    prev_label_spent = -1
    prev_compute_spent = -1
    label_spend_monotonic = True
    compute_spend_monotonic = True
    label_conservation = True
    compute_conservation = True
    resource_step_ok = True
    for i, r in enumerate(trace, 1):
        dl = as_int(r["decision_release_labels"], "decision_release_labels")
        dc = as_int(r["decision_release_compute"], "decision_release_compute")
        expected_lr = (label_total * i) // EXPECTED_STEPS
        expected_lprev = (label_total * (i - 1)) // EXPECTED_STEPS
        expected_cr = (compute_total * i) // EXPECTED_STEPS
        expected_cprev = (compute_total * (i - 1)) // EXPECTED_STEPS
        if dl != expected_lr - expected_lprev or dc != expected_cr - expected_cprev:
            resource_step_ok = False
        released_labels += dl
        released_compute += dc
        lav = as_int(r["labels_available_after_action"], "labels_available_after_action")
        lsp = as_int(r["labels_spent_total"], "labels_spent_total")
        lun = as_int(r["labels_unreleased_after_action"], "labels_unreleased_after_action")
        cav = as_int(r["compute_available_after_action"], "compute_available_after_action")
        csp = as_int(r["compute_spent_total"], "compute_spent_total")
        cun = as_int(r["compute_unreleased_after_action"], "compute_unreleased_after_action")
        if lsp < prev_label_spent: label_spend_monotonic = False
        if csp < prev_compute_spent: compute_spend_monotonic = False
        prev_label_spent, prev_compute_spent = lsp, csp
        if lsp + lav != released_labels or lun != label_total - released_labels or released_labels + lun != label_total:
            label_conservation = False
        if csp + cav != released_compute or cun != compute_total - released_compute or released_compute + cun != compute_total:
            compute_conservation = False
        if as_int(r["resource_decision_step"], "resource_decision_step") != i:
            resource_step_ok = False
    audit.check("Per-step resource release matches frozen floor formula", resource_step_ok)
    audit.check("Label accounting conserved every step", label_conservation)
    audit.check("Compute accounting conserved every step", compute_conservation)
    audit.check("Label spend monotonic", label_spend_monotonic)
    audit.check("Compute spend monotonic", compute_spend_monotonic)
    audit.check("Final label release equals budget", released_labels == label_total)
    audit.check("Final compute release equals budget", released_compute == compute_total)
    final_label_available = as_int(
        trace[-1]["labels_available_after_action"],
        "final labels available",
    )
    final_label_unreleased = as_int(
        trace[-1]["labels_unreleased_after_action"],
        "final labels unreleased",
    )
    final_compute_available = as_int(
        trace[-1]["compute_available_after_action"],
        "final compute available",
    )
    final_compute_unreleased = as_int(
        trace[-1]["compute_unreleased_after_action"],
        "final compute unreleased",
    )

    audit.check(
        "Final label spending plus available balance equals budget",
        prev_label_spent + final_label_available == label_total
        and prev_label_spent == summary.get("labels_spent")
        and final_label_available == summary.get("labels_available_final"),
    )
    audit.check(
        "Final compute spending plus available balance equals budget",
        prev_compute_spent + final_compute_available == compute_total
        and prev_compute_spent == summary.get("compute_budget_spent")
        and final_compute_available == summary.get("compute_budget_available_final"),
    )
    audit.check(
        "Final label unreleased balance is zero",
        final_label_unreleased == 0
        and final_label_unreleased == summary.get("labels_unreleased_final"),
    )
    audit.check(
        "Final compute unreleased balance is zero",
        final_compute_unreleased == 0
        and final_compute_unreleased == summary.get("compute_budget_unreleased_final"),
    )

    # Metrics and stage validation.
    heldout = summary.get("heldout_test", {})
    pooled = heldout.get("pooled", {})
    samples = as_int(pooled.get("samples"), "heldout pooled samples")
    f1 = as_float(pooled.get("macro_f1_fixed_six"), "heldout macro F1")
    accuracy = as_float(pooled.get("accuracy"), "heldout accuracy")
    audit.check("Held-out pooled sample count positive", samples > 0)
    audit.check("Held-out Macro-F1 in [0,1]", 0.0 <= f1 <= 1.0)
    audit.check("Held-out accuracy in [0,1]", 0.0 <= accuracy <= 1.0)
    per_batch = heldout.get("per_batch", {})
    per_batch_samples = sum(as_int(v.get("samples"), "per-batch samples") for v in per_batch.values())
    audit.check("Ten held-out batch metric records", len(per_batch) == 10)
    audit.check("Per-batch held-out samples sum to pooled count", per_batch_samples == samples)
    stage_path = run_dir / "stage_validation_trajectory.csv"
    with stage_path.open("r", encoding="utf-8-sig", newline="") as f:
        stage_reader = csv.DictReader(f)
        stage_rows = list(stage_reader)
        stage_columns = set(stage_reader.fieldnames or [])
    audit.check("Stage validation required columns", {"after_batch", "batch", "accuracy", "macro_f1_fixed_six"}.issubset(stage_columns))
    audit.check("Stage validation trajectory has 55 rows", len(stage_rows) == 55)
    stage_inline = summary.get("stage_validation_trajectory", [])
    audit.check("Summary stage trajectory has 55 rows", isinstance(stage_inline, list) and len(stage_inline) == 55)
    stage_metrics_valid = True
    for sr in stage_rows:
        if not (0.0 <= as_float(sr["accuracy"], "stage accuracy") <= 1.0 and
                0.0 <= as_float(sr["macro_f1_fixed_six"], "stage macro F1") <= 1.0):
            stage_metrics_valid = False
    audit.check("Stage validation metrics lie within [0,1]", stage_metrics_valid)
    if stage_rows and stage_inline:
        last_csv = stage_rows[-1]
        last_inline = stage_inline[-1]
        final_match = (as_int(last_csv["batch"], "stage batch") == as_int(last_inline.get("batch"), "inline batch") and
                       close(as_float(last_csv["macro_f1_fixed_six"], "stage f1"),
                             as_float(last_inline.get("macro_f1_fixed_six"), "inline f1")))
        audit.check("Final stage trajectory agrees between CSV and summary", final_match)
        all_stage_rows_match = True
        for csv_row, inline_row in zip(stage_rows, stage_inline):
            try:
                if (as_int(csv_row["after_batch"], "CSV after_batch") != as_int(inline_row.get("after_batch"), "summary after_batch") or
                    as_int(csv_row["batch"], "CSV batch") != as_int(inline_row.get("batch"), "summary batch") or
                    not close(as_float(csv_row["accuracy"], "CSV stage accuracy"), as_float(inline_row.get("accuracy"), "summary stage accuracy")) or
                    not close(as_float(csv_row["macro_f1_fixed_six"], "CSV stage F1"), as_float(inline_row.get("macro_f1_fixed_six"), "summary stage F1"))):
                    all_stage_rows_match = False
                    break
            except Exception:
                all_stage_rows_match = False
                break
        audit.check("All 55 stage-validation CSV rows match summary trajectory", all_stage_rows_match)

    # Attempt marker and final summary consistency.
    attempt = read_json(run_dir / "attempt.json")
    audit.check("Attempt status completed", attempt.get("status") == "completed")
    audit.check("Attempt number matches summary provenance", attempt.get("attempt_number") == attempt_number)
    audit.check("Attempt schedule run number", attempt.get("schedule", {}).get("run_number") == row["run_number"])
    audit.check("Attempt final output directory", Path(attempt.get("final_output_directory", "")).resolve() == run_dir)

    return audit, summary, trace


def audit_pair(root: Path, pair_index: int, rows: list[dict[str, Any]], frozen: dict[str, Any]) -> Audit:
    pair_rows = sorted([r for r in rows if r["pair_index"] == pair_index], key=lambda x: x["within_pair_order"])
    audit = Audit(f"Pair {pair_index} paired artifact audit")
    audit.check("Pair has exactly two scheduled rows", len(pair_rows) == 2)
    if len(pair_rows) != 2:
        return audit
    base_row = next((r for r in pair_rows if r["state_mode"] == "baseline"), None)
    prog_row = next((r for r in pair_rows if r["state_mode"] == "progress"), None)
    audit.check("Pair contains baseline and progress arms", base_row is not None and prog_row is not None)
    if base_row is None or prog_row is None:
        return audit
    audit.check("Pair ID and seed/budget agree", base_row["pair_id"] == prog_row["pair_id"] and base_row["seed"] == prog_row["seed"] and base_row["budget"] == prog_row["budget"])
    first_mode = base_row["first_mode"]
    valid_first_mode = first_mode in {"baseline", "progress"}

    expected_baseline_order = (
        1 if first_mode == "baseline" else 2
    )
    expected_progress_order = (
        1 if first_mode == "progress" else 2
    )

    order_metadata_ok = (
        valid_first_mode
        and base_row["first_mode"] == prog_row["first_mode"]
        and base_row["within_pair_order"] == expected_baseline_order
        and prog_row["within_pair_order"] == expected_progress_order
    )

    audit.check(
        "Pair schedule order metadata agrees",
        order_metadata_ok,
    )
    base_audit, base_summary, base_trace = audit_single(root, base_row, frozen)
    prog_audit, prog_summary, prog_trace = audit_single(root, prog_row, frozen)
    audit.check("Baseline individual audit passed", base_audit.failed == 0, f"passed={base_audit.passed}, failed={base_audit.failed}")
    audit.check("Progress individual audit passed", prog_audit.failed == 0, f"passed={prog_audit.passed}, failed={prog_audit.failed}")
    if base_audit.failed or prog_audit.failed or not base_summary or not prog_summary:
        return audit

    audit.check("Experiment identifiers agree across paired arms", base_summary.get("experiment_id") == prog_summary.get("experiment_id"))
    audit.check("Baseline dimension is 139", base_summary.get("state_representation", {}).get("actual_dimension") == 139)
    audit.check("Progress dimension is 140", prog_summary.get("state_representation", {}).get("actual_dimension") == 140)
    audit.check("Only progress arm appends progress feature", base_summary.get("state_representation", {}).get("progress_feature_appended") is False and prog_summary.get("state_representation", {}).get("progress_feature_appended") is True)
    audit.check("Paired compute budgets equal scheduled budget", base_summary.get("compute_budget_initial") == prog_summary.get("compute_budget_initial") == base_row["budget"])
    audit.check("Paired label budgets are identical", base_summary.get("label_budget_initial") == prog_summary.get("label_budget_initial"))
    audit.check("Paired memory capacities are identical", base_summary.get("memory_capacity_examples") == prog_summary.get("memory_capacity_examples") == 10)

    bp = base_summary.get("same_seed_pairing", {})
    pp = prog_summary.get("same_seed_pairing", {})
    common_fields = [
        "initial_task_model_sha256", "split_manifest_sha256", "full_stream_sample_ids_sha256",
        "processed_prefix_sample_ids_sha256", "dataset_batch_sha256", "prediction_checkpoint_sha256",
        "frozen_pilot_source_sha256", "parent_runner_helper_source_sha256",
        "runtime_adapter_source_sha256", "action_mask_source_sha256",
        "progressive_resource_manager_source_sha256", "core_source_sha256",
        "historical_v2_runner_source_sha256", "confirmatory_runner_source_sha256",
        "confirmatory_lock_source_sha256", "trace_module_source_sha256",
    ]
    for field in common_fields:
        audit.check(f"Paired initial condition identical: {field}", bp.get(field) == pp.get(field),
                    "mismatch" if bp.get(field) != pp.get(field) else "")
    bc = base_summary.get("controller_initialization", {})
    pc = prog_summary.get("controller_initialization", {})
    for field in ("controller_init_seed", "base_controller_initial_sha256", "projected_controller_initial_sha256"):
        audit.check(f"Paired controller initialization identical: {field}", bc.get(field) == pc.get(field))
    audit.check("Both arms have shared initial controller weights", bc.get("shared_weight_equivalence") is True and pc.get("shared_weight_equivalence") is True)
    audit.check("Progress arm's appended input weights initialized zero", pc.get("progress_input_weights_zero_at_initialization") is True)
    br = base_summary.get("random_number_protocol", {})
    pr = prog_summary.get("random_number_protocol", {})
    for field in ("controller_seed", "action_rng_seed", "replay_rng_seed"):
        audit.check(f"Paired RNG seed identical: {field}", br.get(field) == pr.get(field))
    audit.check("Both arms use independent action/replay RNG streams", br.get("action_and_replay_rngs_are_independent") is True and pr.get("action_and_replay_rngs_are_independent") is True)

    # Same stream and externally scheduled resource releases; policy decisions may diverge.
    audit.check("Paired trace lengths equal", len(base_trace) == len(prog_trace) == EXPECTED_STEPS)
    if len(base_trace) == len(prog_trace) == EXPECTED_STEPS:
        same_sample = all(a["sample_id"] == b["sample_id"] for a, b in zip(base_trace, prog_trace))
        audit.check("Sample IDs identical at every stream step", same_sample)
        same_batch = all(a["batch"] == b["batch"] for a, b in zip(base_trace, prog_trace))
        audit.check("Batch sequence identical at every stream step", same_batch)
        same_step = all(a["step"] == b["step"] for a, b in zip(base_trace, prog_trace))
        audit.check("Step sequence paired row-by-row", same_step)
        same_progress = all(close(as_float(a["stream_progress"], "baseline progress"),
                                  as_float(b["stream_progress"], "progress progress"))
                            for a, b in zip(base_trace, prog_trace))
        audit.check("Temporal stream progress identical across arms", same_progress)
        same_release = all(a["decision_release_labels"] == b["decision_release_labels"] and
                           a["decision_release_compute"] == b["decision_release_compute"]
                           for a, b in zip(base_trace, prog_trace))
        audit.check("Exogenous label/compute release schedule identical", same_release)
        # Distinguish intentional policy/state divergence from pairing corruption.
        action_diff = sum(a["action_id"] != b["action_id"] for a, b in zip(base_trace, prog_trace))
        label_diff = sum(a["label_action"] != b["label_action"] for a, b in zip(base_trace, prog_trace))
        memory_diff = sum(a["memory_operation"] != b["memory_operation"] for a, b in zip(base_trace, prog_trace))
        compute_diff = sum(a["compute_tier"] != b["compute_tier"] for a, b in zip(base_trace, prog_trace))
        audit.check("Paired divergence counts computable", min(action_diff, label_diff, memory_diff, compute_diff) >= 0,
                    f"action={action_diff}, label={label_diff}, memory={memory_diff}, compute={compute_diff}")
        audit.messages.append({"status": "INFO", "check": "Observed policy divergences",
                               "detail": f"action={action_diff}, label={label_diff}, memory={memory_diff}, compute={compute_diff}"})
    else:
        audit.check("Paired trace lengths equal", False)

    bmetric = as_float(base_summary["heldout_test"]["pooled"]["macro_f1_fixed_six"], "baseline macro f1")
    pmetric = as_float(prog_summary["heldout_test"]["pooled"]["macro_f1_fixed_six"], "progress macro f1")
    bsamples = as_int(base_summary["heldout_test"]["pooled"]["samples"], "baseline heldout samples")
    psamples = as_int(prog_summary["heldout_test"]["pooled"]["samples"], "progress heldout samples")
    audit.check("Paired held-out sample counts equal", bsamples == psamples, f"baseline={bsamples}, progress={psamples}")
    audit.messages.append({"status": "INFO", "check": "Paired held-out Macro-F1 difference",
                           "detail": f"baseline={bmetric:.12f}, progress={pmetric:.12f}, delta={pmetric-bmetric:+.12f}"})
    return audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-number", type=int)
    group.add_argument("--pair-index", type=int)
    parser.add_argument("--json-report", type=Path, default=None,
                        help="Optional path for a machine-readable audit report. No experiment outputs are modified.")
    args = parser.parse_args(argv)
    root = args.project_root.resolve()
    global_audit = Audit("Frozen E5A provenance")
    try:
        rows = read_schedule(root, global_audit)
        frozen = audit_frozen(root, global_audit)
        if global_audit.failed:
            result = global_audit.summary()
            print(f"\nFROZEN PROVENANCE AUDIT: FAIL ({global_audit.failed} failures)")
            final = {"frozen_audit": result, "target_audit": None, "status": "FAIL"}
            if args.json_report:
                args.json_report.parent.mkdir(parents=True, exist_ok=True)
                args.json_report.write_text(json.dumps(final, indent=2), encoding="utf-8")
            return 2

        if args.run_number is not None:
            if not 1 <= args.run_number <= 60:
                parser.error("--run-number must be 1..60")
            row = rows[args.run_number - 1]
            target_audit, _, _ = audit_single(root, row, frozen)
        else:
            if not 1 <= args.pair_index <= 30:
                parser.error("--pair-index must be 1..30")
            target_audit = audit_pair(root, args.pair_index, rows, frozen)

        print("\n" + "=" * 76)
        print(f"FROZEN PROVENANCE: {global_audit.passed} PASS / {global_audit.failed} FAIL")
        print(f"TARGET AUDIT: {target_audit.passed} PASS / {target_audit.failed} FAIL")
        status = "PASS" if global_audit.failed == 0 and target_audit.failed == 0 else "FAIL"
        print(f"OVERALL AUDIT: {status}")
        print("READ-ONLY AUDIT — NO EXPERIMENT OUTPUTS MODIFIED")
        final = {"frozen_audit": global_audit.summary(), "target_audit": target_audit.summary(), "status": status}
        if args.json_report:
            args.json_report.parent.mkdir(parents=True, exist_ok=True)
            args.json_report.write_text(json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8")
        return 0 if status == "PASS" else 2
    except Exception as exc:
        print(f"AUDIT ABORTED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
