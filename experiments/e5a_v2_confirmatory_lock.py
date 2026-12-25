from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROTOCOL_REL = Path("research/protocols/E5A_V2_CONFIRMATORY_PROTOCOL.md")
SCHEDULE_REL = Path("research/protocols/E5A_V2_CONFIRMATORY_RUN_SCHEDULE_v1.csv")
SCHEDULE_MANIFEST_REL = Path(
    "research/protocols/E5A_V2_CONFIRMATORY_RUN_SCHEDULE_v1.json"
)
EXECUTION_LOCK_REL = Path(
    "research/protocols/E5A_V2_CONFIRMATORY_EXECUTION_LOCK_v1.json"
)

EXPECTED_BUDGETS = (1000, 10000, 25000)
EXPECTED_SEEDS = tuple(range(53, 63))
EXPECTED_RUNS = 60
EXPECTED_PAIRS = 30
FULL_STREAM_STEPS = 10015

FROZEN_CONFIGURATION = {
    "policy": "dqn",
    "run_role": "confirmatory",
    "max_steps": 0,
    "epsilon_start": 1.0,
    "epsilon_end": 0.05,
    "gamma": 0.99,
    "learning_rate": 0.001,
    "dqn_batch_size": 32,
    "dqn_replay_capacity": 5000,
    "target_update_frequency": 100,
    "label_cost_weight": 0.01,
    "compute_cost_weight": 0.0001,
    "memory_cost_weight": 0.001,
    "data_dir": "data/raw/gas_sensor_array_drift/Dataset",
    "prediction_checkpoint": (
        "experiments/results/static_baseline_100_seed42/model_and_scaler.pt"
    ),
}

REQUIRED_SCHEDULE_COLUMNS = {
    "run_number",
    "pair_index",
    "pair_id",
    "budget",
    "seed",
    "state_mode",
    "within_pair_order",
    "first_mode",
    "output_directory",
}



SOURCE_DEPENDENCIES = (
    "config.py",
    "experiments/e5a_v2_confirmatory_lock.py",
    "experiments/open_world_causal_dqn_pilot_v2.py",
    "experiments/open_world_e2_temporal_baseline.py",
    "experiments/open_world_progress_state_e5a.py",
    "experiments/open_world_progress_state_e5a_confirmatory_v1.py",
    "experiments/open_world_static_100_baseline_v2.py",
    "src/action_manager.py",
    "src/decision_functions.py",
    "src/dqn_agent.py",
    "src/dqn_trainer.py",
    "src/dqn_training_loop.py",
    "src/e5a_v2_action_mask.py",
    "src/e5a_v2_runtime.py",
    "src/e5a_v2_trace.py",
    "src/environment/__init__.py",
    "src/environment/environment.py",
    "src/feature_extractor.py",
    "src/hybrid_batch_trainer.py",
    "src/memory_manager.py",
    "src/prediction_provider.py",
    "src/progressive_resource_manager.py",
    "src/replay_buffer.py",
    "src/resource_manager.py",
    "src/reward_calculator.py",
    "src/state_builder.py",
    "src/state_encoder.py",
    "src/uncertainty.py",
)


def build_source_hash_manifest(
    project_root: Path = PROJECT_ROOT,
) -> dict[str, str]:
    """Hash the complete runtime-imported project-local source dependency set."""
    root = project_root.resolve()
    missing = [
        relative
        for relative in SOURCE_DEPENDENCIES
        if not (root / relative).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing frozen source dependencies: " + ", ".join(missing)
        )

    return {
        relative: sha256_file(root / relative)
        for relative in SOURCE_DEPENDENCIES
    }


def verify_source_hash_manifest(
    source_hashes: Mapping[str, str],
    project_root: Path = PROJECT_ROOT,
) -> None:
    """Reject incomplete, unexpected or modified source dependency manifests."""
    expected = set(SOURCE_DEPENDENCIES)
    actual = set(source_hashes)

    if actual != expected:
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)
        raise ValueError(
            f"Source dependency manifest mismatch. Missing={missing}; "
            f"unexpected={unexpected}"
        )

    root = project_root.resolve()
    for relative in SOURCE_DEPENDENCIES:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(
                f"Frozen source dependency is missing: {relative}"
            )
        if sha256_file(path) != source_hashes[relative]:
            raise RuntimeError(
                f"Frozen source dependency SHA-256 mismatch: {relative}"
            )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _as_int(value: Any, field: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid integer in schedule field {field}: {value!r}") from exc


def _resolved_path(value: str | Path, root: Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    return path.resolve()


def _same_path(left: str | Path, right: str | Path, root: Path) -> bool:
    return os.path.normcase(str(_resolved_path(left, root))) == os.path.normcase(
        str(_resolved_path(right, root))
    )


def reserve_output_directory(
    value: str | Path,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    """Atomically claim a scheduled output directory before training starts."""
    output_dir = _resolved_path(value, project_root)
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(
            f"Scheduled output directory already exists; refusing to claim it: "
            f"{output_dir}"
        ) from exc
    return output_dir


def validate_schedule_rows(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    """Validate all 60 frozen rows and the 30 paired execution assignments."""
    if len(rows) != EXPECTED_RUNS:
        raise ValueError(
            f"Schedule must contain exactly {EXPECTED_RUNS} rows; got {len(rows)}"
        )

    normalized: list[dict[str, str]] = []
    run_numbers: list[int] = []
    output_paths: set[str] = set()
    groups: dict[str, list[dict[str, str]]] = {}
    combinations: set[tuple[int, int]] = set()

    for index, raw in enumerate(rows, start=1):
        row = {str(key): str(value).strip() for key, value in raw.items()}

        missing = REQUIRED_SCHEDULE_COLUMNS - set(row)
        if missing:
            raise ValueError(f"Schedule row {index} is missing columns: {sorted(missing)}")

        if any(not row[column] for column in REQUIRED_SCHEDULE_COLUMNS):
            raise ValueError(f"Schedule row {index} contains an empty required field")

        run_number = _as_int(row["run_number"], "run_number")
        pair_index = _as_int(row["pair_index"], "pair_index")
        budget = _as_int(row["budget"], "budget")
        seed = _as_int(row["seed"], "seed")
        within_order = _as_int(row["within_pair_order"], "within_pair_order")

        if run_number != index:
            raise ValueError(
                "Schedule rows must be stored in exact run_number order; "
                f"row {index} declares run_number {run_number}"
            )

        if pair_index < 1 or pair_index > EXPECTED_PAIRS:
            raise ValueError(f"Invalid pair_index in run {run_number}")

        if budget not in EXPECTED_BUDGETS:
            raise ValueError(f"Unexpected compute budget in run {run_number}")

        if seed not in EXPECTED_SEEDS:
            raise ValueError(f"Unexpected seed in run {run_number}")

        if row["state_mode"] not in ("baseline", "progress"):
            raise ValueError(f"Invalid state_mode in run {run_number}")

        expected_pair_id = f"B{budget}_S{seed}"
        if row["pair_id"] != expected_pair_id:
            raise ValueError(
                f"Unexpected pair_id in run {run_number}: "
                f"expected {expected_pair_id}"
            )

        expected_output = (
            PROJECT_ROOT
            / "experiments"
            / "results"
            / "progress_state_e5a_v2_confirmatory_v1"
            / f"budget_{budget}"
            / row["state_mode"]
            / f"seed_{seed}"
        )
        if not _same_path(row["output_directory"], expected_output, PROJECT_ROOT):
            raise ValueError(
                f"Output directory does not match the frozen run identity "
                f"in run {run_number}"
            )

        if within_order not in (1, 2):
            raise ValueError(f"Invalid within_pair_order in run {run_number}")

        if row["first_mode"] not in ("baseline", "progress"):
            raise ValueError(f"Invalid first_mode in run {run_number}")

        combo = (budget, seed)
        if combo in combinations and row["pair_id"] not in groups:
            raise ValueError(f"Duplicate budget-seed assignment in run {run_number}")
        combinations.add(combo)

        output_key = os.path.normcase(
            str(Path(row["output_directory"]).resolve())
        )
        if output_key in output_paths:
            raise ValueError("Schedule contains duplicate output directories")
        output_paths.add(output_key)

        run_numbers.append(run_number)
        normalized.append(row)
        groups.setdefault(row["pair_id"], []).append(row)

    if run_numbers != list(range(1, EXPECTED_RUNS + 1)):
        raise ValueError("Run numbers are not exactly 1 through 60")

    if len(groups) != EXPECTED_PAIRS:
        raise ValueError(
            f"Expected {EXPECTED_PAIRS} unique pairs; found {len(groups)}"
        )

    if len(combinations) != EXPECTED_PAIRS:
        raise ValueError("Schedule does not contain 30 unique budget-seed pairs")

    pair_indices: set[int] = set()
    order_counts = {
        budget: {"baseline_first": 0, "progress_first": 0}
        for budget in EXPECTED_BUDGETS
    }

    seen_combinations: set[tuple[int, int]] = set()

    for pair_id, pair_rows in groups.items():
        if len(pair_rows) != 2:
            raise ValueError(f"Pair {pair_id} does not contain exactly two rows")

        pair_rows = sorted(pair_rows, key=lambda item: _as_int(item["run_number"], "run_number"))
        first, second = pair_rows

        first_run = _as_int(first["run_number"], "run_number")
        second_run = _as_int(second["run_number"], "run_number")

        if second_run != first_run + 1:
            raise ValueError(f"Pair {pair_id} is not scheduled consecutively")

        if first["pair_id"] != second["pair_id"]:
            raise ValueError(f"Pair ID mismatch in {pair_id}")

        for field in ("pair_index", "budget", "seed", "first_mode"):
            if first[field] != second[field]:
                raise ValueError(f"Pair {pair_id} has inconsistent {field}")

        if (
            _as_int(first["within_pair_order"], "within_pair_order") != 1
            or _as_int(second["within_pair_order"], "within_pair_order") != 2
        ):
            raise ValueError(f"Pair {pair_id} has invalid within-pair ordering")

        if {first["state_mode"], second["state_mode"]} != {"baseline", "progress"}:
            raise ValueError(f"Pair {pair_id} does not contain both state modes")

        if first["state_mode"] != first["first_mode"]:
            raise ValueError(f"Pair {pair_id} first_mode does not match its first row")

        pair_index = _as_int(first["pair_index"], "pair_index")
        budget = _as_int(first["budget"], "budget")
        seed = _as_int(first["seed"], "seed")
        combo = (budget, seed)

        if pair_index in pair_indices:
            raise ValueError(f"Duplicate pair_index: {pair_index}")
        if combo in seen_combinations:
            raise ValueError(f"Duplicate budget-seed pair: {combo}")

        pair_indices.add(pair_index)
        seen_combinations.add(combo)

        key = "baseline_first" if first["state_mode"] == "baseline" else "progress_first"
        order_counts[budget][key] += 1

    if pair_indices != set(range(1, EXPECTED_PAIRS + 1)):
        raise ValueError("Pair indices are not exactly 1 through 30")

    expected_combinations = {
        (budget, seed)
        for budget in EXPECTED_BUDGETS
        for seed in EXPECTED_SEEDS
    }
    if seen_combinations != expected_combinations:
        raise ValueError("Schedule does not cover every required budget-seed combination")

    for budget, counts in order_counts.items():
        if counts != {"baseline_first": 5, "progress_first": 5}:
            raise ValueError(
                f"Pair order is not balanced for budget {budget}: {counts}"
            )

    return normalized


def load_schedule_bundle(
    project_root: Path = PROJECT_ROOT,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    root = project_root.resolve()
    protocol_path = root / PROTOCOL_REL
    schedule_path = root / SCHEDULE_REL
    manifest_path = root / SCHEDULE_MANIFEST_REL

    for path in (protocol_path, schedule_path, manifest_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required frozen protocol file is missing: {path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    actual_protocol_hash = sha256_file(protocol_path)
    actual_schedule_hash = sha256_file(schedule_path)

    if actual_protocol_hash != manifest.get("protocol_sha256"):
        raise RuntimeError("Frozen protocol SHA-256 does not match schedule manifest")

    if actual_schedule_hash != manifest.get("schedule_sha256"):
        raise RuntimeError("Frozen schedule CSV SHA-256 does not match schedule manifest")

    manifest_schedule_file = str(manifest.get("schedule_file", "")).replace("\\", "/")
    if manifest_schedule_file != SCHEDULE_REL.as_posix():
        raise RuntimeError("Schedule manifest points to an unexpected CSV file")

    if manifest.get("protocol_id") != "E5A-V2-CONFIRMATORY-01":
        raise RuntimeError("Unexpected protocol ID")

    if manifest.get("protocol_version") != "1.0":
        raise RuntimeError("Unexpected protocol version")

    if manifest.get("budgets") != list(EXPECTED_BUDGETS):
        raise RuntimeError("Schedule manifest budgets do not match the frozen design")

    if manifest.get("seeds") != list(EXPECTED_SEEDS):
        raise RuntimeError("Schedule manifest seeds do not match the frozen design")

    if manifest.get("total_pairs") != EXPECTED_PAIRS:
        raise RuntimeError("Schedule manifest pair count is incorrect")

    if manifest.get("total_runs") != EXPECTED_RUNS:
        raise RuntimeError("Schedule manifest run count is incorrect")

    with schedule_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = validate_schedule_rows(list(reader))

    return manifest, rows


def validate_frozen_configuration(
    args: Any,
    row: Mapping[str, str],
    project_root: Path = PROJECT_ROOT,
) -> None:
    root = project_root.resolve()

    for name, expected in FROZEN_CONFIGURATION.items():
        actual = getattr(args, name, None)

        if name in ("data_dir", "prediction_checkpoint"):
            if actual is None or not _same_path(actual, expected, root):
                raise ValueError(f"Confirmatory configuration mismatch: {name}")
            continue

        if isinstance(expected, float):
            if (
                isinstance(actual, bool)
                or not isinstance(actual, (float, int))
                or not math.isclose(float(actual), expected, rel_tol=0.0, abs_tol=1e-12)
            ):
                raise ValueError(
                    f"Confirmatory configuration mismatch: {name}; "
                    f"expected {expected}, got {actual}"
                )
        elif actual != expected:
            raise ValueError(
                f"Confirmatory configuration mismatch: {name}; "
                f"expected {expected!r}, got {actual!r}"
            )

    row_expectations = {
        "seed": _as_int(row["seed"], "seed"),
        "compute_budget": _as_int(row["budget"], "budget"),
        "state_mode": row["state_mode"],
    }

    for name, expected in row_expectations.items():
        if getattr(args, name, None) != expected:
            raise ValueError(
                f"Invocation does not match scheduled {name}: "
                f"expected {expected!r}, got {getattr(args, name, None)!r}"
            )

    if not _same_path(args.output_dir, row["output_directory"], root):
        raise ValueError("Invocation output directory does not match the scheduled path")


def _verify_data_and_checkpoint(
    args: Any,
    lock_manifest: Mapping[str, Any],
    project_root: Path,
) -> None:
    root = project_root.resolve()
    data_dir = _resolved_path(args.data_dir, root)
    checkpoint = _resolved_path(args.prediction_checkpoint, root)

    expected_dataset = lock_manifest.get("dataset_batch_sha256")
    if not isinstance(expected_dataset, dict) or len(expected_dataset) != 10:
        raise RuntimeError("Execution lock lacks the ten frozen dataset batch hashes")

    actual_batch_names = {path.name for path in data_dir.glob("batch*.dat")}
    if actual_batch_names != set(expected_dataset):
        raise RuntimeError("Dataset batch file set does not match the frozen manifest")

    for filename, expected_hash in expected_dataset.items():
        path = data_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Dataset batch is missing: {path}")
        if sha256_file(path) != expected_hash:
            raise RuntimeError(f"Dataset batch SHA-256 mismatch: {filename}")

    if not checkpoint.is_file():
        raise FileNotFoundError(f"Prediction checkpoint is missing: {checkpoint}")

    expected_checkpoint = lock_manifest.get("prediction_checkpoint_sha256")
    if not expected_checkpoint or sha256_file(checkpoint) != expected_checkpoint:
        raise RuntimeError("Prediction checkpoint SHA-256 mismatch")


def _validate_previous_runs(
    rows: Sequence[Mapping[str, str]],
    current_run_number: int,
    project_root: Path,
    protocol_hash: str,
    schedule_hash: str,
    lock_hash: str,
) -> None:
    root = project_root.resolve()

    for previous_row in rows[: current_run_number - 1]:
        previous_run = _as_int(previous_row["run_number"], "run_number")
        previous_dir = _resolved_path(previous_row["output_directory"], root)
        summary_path = previous_dir / "summary.json"

        if not summary_path.is_file():
            raise RuntimeError(
                f"Scheduled run {previous_run} is not complete; "
                f"its summary is missing: {summary_path}"
            )

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        metadata = summary.get("confirmatory_schedule")

        if not isinstance(metadata, dict):
            raise RuntimeError(
                f"Scheduled run {previous_run} lacks confirmatory schedule provenance"
            )

        expected = {
            "run_number": previous_run,
            "pair_index": _as_int(previous_row["pair_index"], "pair_index"),
            "pair_id": previous_row["pair_id"],
            "budget": _as_int(previous_row["budget"], "budget"),
            "seed": _as_int(previous_row["seed"], "seed"),
            "state_mode": previous_row["state_mode"],
            "within_pair_order": _as_int(
                previous_row["within_pair_order"], "within_pair_order"
            ),
            "first_mode": previous_row["first_mode"],
            "output_directory": str(previous_dir),
            "protocol_sha256": protocol_hash,
            "schedule_sha256": schedule_hash,
            "execution_lock_manifest_sha256": lock_hash,
        }

        for key, value in expected.items():
            if metadata.get(key) != value:
                raise RuntimeError(
                    f"Previous run {previous_run} has mismatched schedule provenance: {key}"
                )

        if summary.get("run_role") != "confirmatory":
            raise RuntimeError(f"Previous run {previous_run} is not confirmatory")

        if summary.get("status") != "completed_full_stream_single_seed":
            raise RuntimeError(f"Previous run {previous_run} did not complete the full stream")

        if summary.get("steps_processed") != FULL_STREAM_STEPS:
            raise RuntimeError(f"Previous run {previous_run} has an incomplete stream")

        if summary.get("full_stream_evaluated") is not True:
            raise RuntimeError(f"Previous run {previous_run} lacks full-stream evaluation")

        if not isinstance(summary.get("heldout_test"), dict):
            raise RuntimeError(f"Previous run {previous_run} lacks held-out test metrics")

        expected_seed = _as_int(previous_row["seed"], "seed")
        expected_budget = _as_int(previous_row["budget"], "budget")
        expected_mode = previous_row["state_mode"]

        if summary.get("seed") != expected_seed:
            raise RuntimeError(f"Previous run {previous_run} has the wrong seed")

        if summary.get("compute_budget_initial") != expected_budget:
            raise RuntimeError(f"Previous run {previous_run} has the wrong compute budget")

        if summary.get("state_representation", {}).get("mode") != expected_mode:
            raise RuntimeError(f"Previous run {previous_run} has the wrong state mode")

        pooled_metrics = summary.get("heldout_test", {}).get("pooled", {})
        primary_score = pooled_metrics.get("macro_f1_fixed_six")
        if (
            isinstance(primary_score, bool)
            or not isinstance(primary_score, (int, float))
            or not math.isfinite(float(primary_score))
        ):
            raise RuntimeError(
                f"Previous run {previous_run} lacks a finite primary held-out Macro-F1"
            )


def validate_confirmatory_invocation(
    args: Any,
    runner_path: Path,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Enforce the frozen schedule, configuration, hashes and sequential order."""
    root = project_root.resolve()
    lock_path = root / EXECUTION_LOCK_REL

    if not lock_path.is_file():
        raise FileNotFoundError(
            "Confirmatory execution lock is missing. Confirmatory runs are blocked."
        )

    lock_manifest = json.loads(lock_path.read_text(encoding="utf-8"))
    lock_hash = sha256_file(lock_path)

    schedule_manifest, rows = load_schedule_bundle(root)

    protocol_hash = schedule_manifest["protocol_sha256"]
    schedule_hash = schedule_manifest["schedule_sha256"]

    if lock_manifest.get("protocol_sha256") != protocol_hash:
        raise RuntimeError("Execution lock protocol hash does not match the frozen protocol")

    if lock_manifest.get("schedule_sha256") != schedule_hash:
        raise RuntimeError("Execution lock schedule hash does not match the frozen schedule")

    source_hashes = lock_manifest.get("source_sha256")
    if not isinstance(source_hashes, dict) or not source_hashes:
        raise RuntimeError("Execution lock has no source dependency fingerprints")

    runner_relative = Path(runner_path.resolve()).relative_to(root).as_posix()
    lock_module_relative = Path(__file__).resolve().relative_to(root).as_posix()

    if runner_relative not in source_hashes:
        raise RuntimeError("Execution lock does not fingerprint the confirmatory runner")

    if lock_module_relative not in source_hashes:
        raise RuntimeError("Execution lock does not fingerprint the execution-lock module")

    verify_source_hash_manifest(source_hashes, root)

    run_number = getattr(args, "run_number", None)
    if (
        not isinstance(run_number, int)
        or isinstance(run_number, bool)
        or not 1 <= run_number <= EXPECTED_RUNS
    ):
        raise ValueError("--run-number must be an integer from 1 through 60")

    row = rows[run_number - 1]
    if _as_int(row["run_number"], "run_number") != run_number:
        raise RuntimeError("Requested run number does not match its schedule row")

    validate_frozen_configuration(args, row, root)
    _verify_data_and_checkpoint(args, lock_manifest, root)

    output_dir = _resolved_path(args.output_dir, root)
    if output_dir.exists():
        raise FileExistsError(
            f"Scheduled output directory already exists: {output_dir}"
        )

    _validate_previous_runs(
        rows=rows,
        current_run_number=run_number,
        project_root=root,
        protocol_hash=protocol_hash,
        schedule_hash=schedule_hash,
        lock_hash=lock_hash,
    )

    return {
        "run_number": run_number,
        "pair_index": _as_int(row["pair_index"], "pair_index"),
        "pair_id": row["pair_id"],
        "budget": _as_int(row["budget"], "budget"),
        "seed": _as_int(row["seed"], "seed"),
        "state_mode": row["state_mode"],
        "within_pair_order": _as_int(
            row["within_pair_order"], "within_pair_order"
        ),
        "first_mode": row["first_mode"],
        "output_directory": str(output_dir),
        "protocol_sha256": protocol_hash,
        "schedule_sha256": schedule_hash,
        "execution_lock_manifest_sha256": lock_hash,
        "source_sha256": source_hashes,
    }


class ConfirmatoryAttemptLease:
    """Own one isolated attempt for a scheduled confirmatory run."""

    def __init__(
        self,
        final_dir: Path,
        attempt_root: Path,
        attempt_dir: Path,
        reservation_path: Path,
        token: str,
        metadata: Mapping[str, Any],
        attempt_number: int,
    ) -> None:
        self.final_dir = final_dir
        self.attempt_root = attempt_root
        self.attempt_dir = attempt_dir
        self.reservation_path = reservation_path
        self.token = token
        self.metadata = dict(metadata)
        self.attempt_number = attempt_number
        self.committed = False
        self.released = False

    def _write_attempt_status(self, status: str, extra: Mapping[str, Any] | None = None):
        from datetime import datetime, timezone

        record = {
            "status": status,
            "attempt_number": self.attempt_number,
            "attempt_directory": str(self.attempt_dir),
            "final_output_directory": str(self.final_dir),
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "schedule": self.metadata,
        }
        if extra:
            record.update(dict(extra))

        path = self.attempt_dir / "attempt.json"
        path.write_text(
            json.dumps(record, indent=2, allow_nan=False),
            encoding="utf-8",
        )

    def fail(self, exc: BaseException) -> None:
        import traceback
        from datetime import datetime, timezone

        if self.committed:
            raise RuntimeError("Cannot mark a committed attempt as failed")

        failure = {
            "status": "failed",
            "attempt_number": self.attempt_number,
            "failed_at_utc": datetime.now(timezone.utc).isoformat(),
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "traceback": "".join(
                traceback.format_exception(type(exc), exc, exc.__traceback__)
            ),
            "schedule": self.metadata,
        }

        (self.attempt_dir / "failure.json").write_text(
            json.dumps(failure, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        self._write_attempt_status("failed", {
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        })

    def commit(self) -> Path:
        """Publish a completed attempt at the frozen final output path."""
        if self.committed:
            raise RuntimeError("Attempt has already been committed")

        if self.final_dir.exists():
            raise FileExistsError(
                f"Cannot publish attempt; final output already exists: {self.final_dir}"
            )

        self._write_attempt_status("completed")
        os.replace(self.attempt_dir, self.final_dir)
        self.committed = True
        return self.final_dir

    def release(self) -> None:
        """Release only the reservation owned by this attempt."""
        if self.released:
            return

        if self.reservation_path.is_file():
            try:
                record = json.loads(
                    self.reservation_path.read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError):
                raise RuntimeError(
                    "Reservation file cannot be verified; refusing to remove it"
                )

            if record.get("token") != self.token:
                raise RuntimeError(
                    "Reservation token changed; refusing to remove another process's lock"
                )

            self.reservation_path.unlink()

        self.released = True


def begin_confirmatory_attempt(
    value: str | Path,
    metadata: Mapping[str, Any],
    project_root: Path = PROJECT_ROOT,
) -> ConfirmatoryAttemptLease:
    """Atomically reserve a scheduled run and create a fresh attempt directory."""
    import re
    import uuid
    from datetime import datetime, timezone

    final_dir = _resolved_path(value, project_root)

    if final_dir.exists():
        raise FileExistsError(
            f"Final scheduled output already exists: {final_dir}"
        )

    final_dir.parent.mkdir(parents=True, exist_ok=True)

    reservation_path = final_dir.parent / (
        f".{final_dir.name}.execution.lock"
    )
    token = uuid.uuid4().hex

    reservation = {
        "token": token,
        "pid": os.getpid(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "final_output_directory": str(final_dir),
        "schedule": dict(metadata),
    }

    try:
        with reservation_path.open("x", encoding="utf-8") as handle:
            json.dump(reservation, handle, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        raise FileExistsError(
            f"Another process owns this scheduled run, or a stale reservation "
            f"needs manual review: {reservation_path}"
        ) from exc

    try:
        attempt_root = final_dir.parent / (
            f".{final_dir.name}.attempts"
        )
        attempt_root.mkdir(parents=True, exist_ok=True)

        existing_numbers = []
        for child in attempt_root.iterdir():
            match = re.fullmatch(r"attempt_(\d{4,})", child.name)
            if match and child.is_dir():
                existing_numbers.append(int(match.group(1)))

        attempt_number = max(existing_numbers, default=0) + 1
        attempt_dir = attempt_root / f"attempt_{attempt_number:04d}"
        attempt_dir.mkdir(parents=False, exist_ok=False)

        lease = ConfirmatoryAttemptLease(
            final_dir=final_dir,
            attempt_root=attempt_root,
            attempt_dir=attempt_dir,
            reservation_path=reservation_path,
            token=token,
            metadata=metadata,
            attempt_number=attempt_number,
        )
        lease._write_attempt_status("running", {
            "pid": os.getpid(),
        })
        return lease

    except BaseException:
        try:
            current = json.loads(
                reservation_path.read_text(encoding="utf-8")
            )
            if current.get("token") == token:
                reservation_path.unlink()
        except (OSError, json.JSONDecodeError):
            pass
        raise
