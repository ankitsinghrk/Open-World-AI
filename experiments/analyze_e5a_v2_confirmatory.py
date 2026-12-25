"""Statistical analysis for the frozen E5A V2 confirmatory experiment.

This script intentionally uses only the Python standard library. It validates
all 60 scheduled run artifacts before computing any inferential statistics.
The primary unit of analysis is the seed (n=10), not the 30 seed-budget pairs.

Run from the project root:
    python experiments/analyze_e5a_v2_confirmatory.py

Optional paths:
    python experiments/analyze_e5a_v2_confirmatory.py --project-root . \
        --schedule research/protocols/E5A_V2_CONFIRMATORY_RUN_SCHEDULE_v1.csv \
        --output-dir experiments/analysis/e5a_v2_confirmatory
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
import math
import statistics
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Iterable

PROTOCOL_ID = "E5A-V2-CONFIRMATORY-01"
PROTOCOL_VERSION = "1.0"
EXPECTED_PROTOCOL_SHA256 = "7dae8af1db851f1267d4c1138f42e2e2fefaf228fd48bd43c57efe95bdcec87b"
EXPECTED_SCHEDULE_SHA256 = "35d9d2acb32107c33bf31297ef32b69ce3a454ada2fe6adafa28c01c4cd56295"
EXPECTED_ASSIGNMENT_SEED = 20261223
EXPECTED_PAIR_ORDER_SEED = 20261224
EXPECTED_PROGRESS_DEFINITION = "zero-based step_index/(T-1) for T>1; 0 for T=1"
EXPECTED_PROGRESS_HORIZON = "full learning-stream length, including smoke-prefix runs"
EXPECTED_BASE_STATE_DIMENSION = 139
EXPECTED_COMPUTE_NORMALIZATION_DENOMINATOR = 10000
EXPECTED_RUNS = 60
EXPECTED_PAIRS = 30
EXPECTED_SEEDS = tuple(range(53, 63))
EXPECTED_BUDGETS = (1000, 10000, 25000)
EXPECTED_STEPS = 10015
EXPECTED_MODES = {"baseline", "progress"}
METRIC_PATH = ("heldout_test", "pooled", "macro_f1_fixed_six")
SCHEDULE_NAME = "E5A_V2_CONFIRMATORY_RUN_SCHEDULE_v1.csv"
CONFIRMATORY_OUTPUT_ROOT = Path(
    "experiments/results/progress_state_e5a_v2_confirmatory_v1"
)


class AnalysisError(RuntimeError):
    """Raised when the schedule or run artifacts fail validation."""


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AnalysisError(f"{label} must be numeric; got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise AnalysisError(f"{label} must be finite; got {value!r}")
    return result


def _validate_sha256_value(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdefABCDEF" for character in value)
    ):
        raise AnalysisError(f"{label} must be a 64-character SHA-256 hex digest")
    return value.lower()


def load_execution_lock(project_root: Path) -> dict[str, Any]:
    """Load the frozen execution lock and verify its source fingerprints."""
    root = project_root.resolve()
    lock_path = root / "research" / "protocols" / "E5A_V2_CONFIRMATORY_EXECUTION_LOCK_v1.json"
    protocol_path = root / "research" / "protocols" / "E5A_V2_CONFIRMATORY_PROTOCOL.md"
    schedule_path = root / "research" / "protocols" / SCHEDULE_NAME
    lock_module_path = root / "experiments" / "e5a_v2_confirmatory_lock.py"

    for path in (lock_path, protocol_path, schedule_path, lock_module_path):
        if not path.is_file():
            raise AnalysisError(f"Required confirmatory execution-lock file is missing: {path}")

    try:
        with lock_path.open("r", encoding="utf-8-sig") as stream:
            manifest = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise AnalysisError(f"Could not read execution-lock manifest {lock_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise AnalysisError("Execution-lock manifest root must be a JSON object")

    actual_protocol_hash = sha256_file(protocol_path)
    actual_schedule_hash = sha256_file(schedule_path)
    if actual_protocol_hash != EXPECTED_PROTOCOL_SHA256:
        raise AnalysisError("Current protocol SHA-256 does not match the frozen expected hash")
    if actual_schedule_hash != EXPECTED_SCHEDULE_SHA256:
        raise AnalysisError("Current schedule SHA-256 does not match the frozen expected hash")
    if manifest.get("protocol_sha256") != actual_protocol_hash:
        raise AnalysisError("Execution-lock protocol SHA-256 does not match the frozen protocol")
    if manifest.get("schedule_sha256") != actual_schedule_hash:
        raise AnalysisError("Execution-lock schedule SHA-256 does not match the frozen schedule")

    source_hashes = manifest.get("source_sha256")
    if not isinstance(source_hashes, dict) or not source_hashes:
        raise AnalysisError("Execution-lock manifest has no source_sha256 dependency map")
    for relative, digest in source_hashes.items():
        _validate_sha256_value(digest, f"source_sha256[{relative!r}]")

    # Reuse the lock module's canonical dependency inventory and verifier instead
    # of duplicating its 28-file list in the statistical analyzer.
    spec = importlib.util.spec_from_file_location(
        "_e5a_v2_confirmatory_lock_for_analysis", lock_module_path
    )
    if spec is None or spec.loader is None:
        raise AnalysisError("Could not load the confirmatory lock verifier module")
    lock_module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(lock_module)
        lock_module.verify_source_hash_manifest(source_hashes, root)
    except Exception as exc:
        raise AnalysisError(f"Execution-lock source dependency verification failed: {exc}") from exc

    dataset_hashes = manifest.get("dataset_batch_sha256")
    if not isinstance(dataset_hashes, dict) or len(dataset_hashes) != 10:
        raise AnalysisError("Execution-lock manifest must contain exactly ten dataset batch hashes")
    for filename, digest in dataset_hashes.items():
        if not isinstance(filename, str) or not filename:
            raise AnalysisError("Execution-lock dataset hash map contains an invalid filename")
        _validate_sha256_value(digest, f"dataset_batch_sha256[{filename!r}]")

    checkpoint_hash = _validate_sha256_value(
        manifest.get("prediction_checkpoint_sha256"),
        "prediction_checkpoint_sha256",
    )

    return {
        "manifest": manifest,
        "manifest_sha256": sha256_file(lock_path),
        "source_sha256": source_hashes,
        "dataset_batch_sha256": dataset_hashes,
        "prediction_checkpoint_sha256": checkpoint_hash,
    }


def _as_int(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise AnalysisError(f"{label} must be an integer; got {value!r}")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise AnalysisError(f"{label} must be an integer; got {value!r}") from exc
    if str(result) != str(value).strip() and not isinstance(value, int):
        # Accept values like "1000.0" only if they are mathematically integral.
        try:
            if float(value) != result:
                raise AnalysisError(f"{label} must be an integer; got {value!r}")
        except (TypeError, ValueError):
            raise AnalysisError(f"{label} must be an integer; got {value!r}")
    return result


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Statistical distributions and tests (standard-library implementation)
# ---------------------------------------------------------------------------

def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    max_iter = 300
    eps = 3e-14
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_beta(x: float, a: float, b: float) -> float:
    if not (a > 0.0 and b > 0.0):
        raise ValueError("Beta shape parameters must be positive")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _beta_continued_fraction(a, b, x) / a
    return 1.0 - bt * _beta_continued_fraction(b, a, 1.0 - x) / b


def student_t_cdf(t_value: float, df: int) -> float:
    if df < 1:
        raise ValueError("Degrees of freedom must be >= 1")
    if math.isinf(t_value):
        return 1.0 if t_value > 0 else 0.0
    if t_value == 0.0:
        return 0.5
    x = df / (df + t_value * t_value)
    tail = 0.5 * regularized_beta(x, df / 2.0, 0.5)
    return 1.0 - tail if t_value > 0 else tail


def two_sided_t_pvalue(t_stat: float, df: int) -> float:
    if math.isinf(t_stat):
        return 0.0
    # Direct upper-tail expression avoids cancellation in 2 * (1 - CDF).
    x = df / (df + t_stat * t_stat)
    return min(1.0, max(0.0, regularized_beta(x, df / 2.0, 0.5)))


def t_critical_two_sided(confidence_level: float, df: int) -> float:
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between 0 and 1")
    target = (1.0 + confidence_level) / 2.0
    low, high = 0.0, 1.0
    while student_t_cdf(high, df) < target:
        high *= 2.0
        if high > 1e6:
            raise ArithmeticError("Could not bracket Student-t critical value")
    for _ in range(120):
        mid = (low + high) / 2.0
        if student_t_cdf(mid, df) < target:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def descriptive_stats(values: Iterable[float]) -> dict[str, float | int]:
    items = [float(value) for value in values]
    if not items:
        raise ValueError("At least one observation is required")
    return {
        "n": len(items),
        "mean": statistics.fmean(items),
        "sample_sd": statistics.stdev(items) if len(items) > 1 else 0.0,
        "median": statistics.median(items),
        "minimum": min(items),
        "maximum": max(items),
    }


def paired_t_test(differences: Iterable[float], confidence_level: float = 0.95) -> dict[str, Any]:
    values = [float(value) for value in differences]
    if len(values) < 2:
        raise ValueError("Paired t-test requires at least two paired differences")
    desc = descriptive_stats(values)
    n = len(values)
    mean = float(desc["mean"])
    sd = float(desc["sample_sd"])
    df = n - 1
    if sd == 0.0:
        if mean == 0.0:
            t_stat: float | str = 0.0
            p_value = 1.0
        else:
            # JSON has no standard representation for IEEE infinity.
            t_stat = "Infinity" if mean > 0.0 else "-Infinity"
            p_value = 0.0
        ci_low = ci_high = mean
        cohens_dz = None
        dz_note = "Undefined because the sample standard deviation is zero."
    else:
        standard_error = sd / math.sqrt(n)
        t_stat = mean / standard_error
        p_value = two_sided_t_pvalue(t_stat, df)
        margin = t_critical_two_sided(confidence_level, df) * standard_error
        ci_low, ci_high = mean - margin, mean + margin
        cohens_dz = mean / sd
        dz_note = None
    return {
        **desc,
        "df": df,
        "t_statistic": t_stat,
        "p_value_two_sided": p_value,
        "confidence_level": confidence_level,
        "confidence_interval": [ci_low, ci_high],
        "cohens_dz": cohens_dz,
        "cohens_dz_note": dz_note,
    }


def exact_wilcoxon_signed_rank(differences: Iterable[float]) -> dict[str, Any]:
    """Two-sided exact signed-rank test; average ranks for ties, zeros omitted."""
    all_values = [float(value) for value in differences]
    nonzero = [value for value in all_values if value != 0.0]
    n = len(nonzero)
    if n == 0:
        return {"n_nonzero": 0, "positive_rank_sum": 0.0, "p_value_two_sided": 1.0}

    ordered = sorted((abs(value), value) for value in nonzero)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and math.isclose(ordered[j][0], ordered[i][0], rel_tol=1e-12, abs_tol=1e-15):
            j += 1
        average_rank = ((i + 1) + j) / 2.0
        for k in range(i, j):
            ranks[k] = average_rank
        i = j

    observed_positive = math.fsum(ranks[k] for k in range(n) if ordered[k][1] > 0.0)
    total_rank = math.fsum(ranks)
    observed_deviation = abs(2.0 * observed_positive - total_rank)
    extreme = 0
    total = 1 << n
    for mask in range(total):
        positive_rank = math.fsum(ranks[k] for k in range(n) if mask & (1 << k))
        deviation = abs(2.0 * positive_rank - total_rank)
        if deviation >= observed_deviation - 1e-10:
            extreme += 1
    return {
        "n_nonzero": n,
        "positive_rank_sum": observed_positive,
        "p_value_two_sided": extreme / total,
        "enumerated_sign_assignments": total,
        "zero_differences_omitted": len(all_values) - n,
    }


def exact_paired_sign_flip(differences: Iterable[float]) -> dict[str, Any]:
    """Two-sided exact sign-flip test on the absolute seed-level mean."""
    values = [float(value) for value in differences]
    if not values:
        raise ValueError("At least one difference is required")
    observed = abs(math.fsum(values))
    n = len(values)
    extreme = 0
    total = 1 << n
    tolerance = 1e-12 * max(1.0, observed)
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        permuted = abs(math.fsum(sign * value for sign, value in zip(signs, values)))
        if permuted >= observed - tolerance:
            extreme += 1
    return {
        "statistic_absolute_sum": observed,
        "equivalent_absolute_mean": observed / n,
        "p_value_two_sided": extreme / total,
        "enumerated_sign_assignments": total,
        "assumption": "Seed-level differences are sign-symmetric under the null.",
    }


def holm_adjust(p_values: Iterable[float]) -> list[float]:
    values = [float(value) for value in p_values]
    if any(not 0.0 <= value <= 1.0 for value in values):
        raise ValueError("p-values must lie in [0, 1]")
    m = len(values)
    order = sorted(range(m), key=lambda index: values[index])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, index in enumerate(order):
        candidate = (m - rank) * values[index]
        running_max = max(running_max, candidate)
        adjusted[index] = min(1.0, running_max)
    return adjusted


# ---------------------------------------------------------------------------
# Frozen schedule and run-artifact validation
# ---------------------------------------------------------------------------

def _canonical_schedule_output(raw_path: str, project_root: Path, budget: int, mode: str, seed: int) -> Path:
    """Rebase the schedule's absolute Windows path onto this project root."""
    win_parts = list(PureWindowsPath(raw_path).parts)
    posix_parts = list(PurePosixPath(raw_path.replace("\\", "/")).parts)
    parts = win_parts if any(":" in part for part in win_parts[:1]) else posix_parts
    lower_parts = [part.lower() for part in parts]
    try:
        idx = lower_parts.index("experiments")
    except ValueError as exc:
        raise AnalysisError(f"Schedule output_directory lacks an 'experiments' path component: {raw_path}") from exc
    relative = Path(*parts[idx:])
    expected = CONFIRMATORY_OUTPUT_ROOT / f"budget_{budget}" / mode / f"seed_{seed}"
    if relative.as_posix().lower() != expected.as_posix().lower():
        raise AnalysisError(
            "Schedule output_directory does not match the frozen layout for "
            f"budget={budget}, mode={mode}, seed={seed}: {raw_path!r}"
        )
    return (project_root / relative).resolve()


def validate_frozen_manifest(schedule_path: Path, project_root: Path) -> dict[str, Any]:
    """Verify the schedule CSV and protocol against the separately frozen manifest."""
    manifest_path = schedule_path.with_suffix(".json")
    if not manifest_path.is_file():
        raise AnalysisError(f"Frozen schedule manifest not found: {manifest_path}")
    try:
        with manifest_path.open("r", encoding="utf-8-sig") as stream:
            manifest = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise AnalysisError(f"Could not read valid schedule manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise AnalysisError("Frozen schedule manifest root must be a JSON object")

    actual_schedule_hash = sha256_file(schedule_path)
    if actual_schedule_hash.lower() != EXPECTED_SCHEDULE_SHA256:
        raise AnalysisError(
            "Frozen schedule CSV SHA-256 mismatch: "
            f"expected {EXPECTED_SCHEDULE_SHA256}, got {actual_schedule_hash}"
        )
    if str(manifest.get("schedule_sha256", "")).lower() != actual_schedule_hash.lower():
        raise AnalysisError("Manifest schedule_sha256 does not match the actual schedule CSV")

    protocol_path = project_root / "research" / "protocols" / "E5A_V2_CONFIRMATORY_PROTOCOL.md"
    if not protocol_path.is_file():
        raise AnalysisError(f"Frozen protocol file not found: {protocol_path}")
    actual_protocol_hash = sha256_file(protocol_path)
    if actual_protocol_hash.lower() != EXPECTED_PROTOCOL_SHA256:
        raise AnalysisError(
            "Frozen protocol SHA-256 mismatch: "
            f"expected {EXPECTED_PROTOCOL_SHA256}, got {actual_protocol_hash}"
        )
    if str(manifest.get("protocol_sha256", "")).lower() != actual_protocol_hash.lower():
        raise AnalysisError("Manifest protocol_sha256 does not match the actual protocol file")

    expected_manifest_values = {
        "protocol_id": PROTOCOL_ID,
        "protocol_version": PROTOCOL_VERSION,
        "assignment_randomization_seed": EXPECTED_ASSIGNMENT_SEED,
        "pair_order_randomization_seed": EXPECTED_PAIR_ORDER_SEED,
        "budgets": list(EXPECTED_BUDGETS),
        "seeds": list(EXPECTED_SEEDS),
        "total_pairs": EXPECTED_PAIRS,
        "total_runs": EXPECTED_RUNS,
        "pair_order_counts_by_budget": {
            str(budget): {"baseline_first": 5, "progress_first": 5}
            for budget in EXPECTED_BUDGETS
        },
    }
    for field, expected in expected_manifest_values.items():
        if manifest.get(field) != expected:
            raise AnalysisError(
                f"Frozen schedule manifest field {field!r} mismatch: "
                f"expected {expected!r}, got {manifest.get(field)!r}"
            )

    expected_schedule_rel = (Path("research") / "protocols" / SCHEDULE_NAME).as_posix()
    manifest_schedule_rel = str(manifest.get("schedule_file", "")).replace("\\", "/")
    if manifest_schedule_rel != expected_schedule_rel:
        raise AnalysisError(
            f"Manifest schedule_file must be {expected_schedule_rel!r}; got {manifest_schedule_rel!r}"
        )
    if schedule_path.name != SCHEDULE_NAME:
        raise AnalysisError(f"Expected frozen schedule filename {SCHEDULE_NAME}; got {schedule_path.name}")
    return {
        "manifest_path": str(manifest_path.resolve()),
        "manifest_validated": True,
        "protocol_sha256": actual_protocol_hash,
        "schedule_sha256": actual_schedule_hash,
    }


def validate_state_representation(summary: dict[str, Any], row: dict[str, Any], summary_path: Path) -> None:
    state = summary.get("state_representation")
    if not isinstance(state, dict):
        raise AnalysisError(f"{summary_path}: state_representation metadata is missing or invalid")
    mode = row["state_mode"]
    expected = {
        "mode": mode,
        "base_dimension": EXPECTED_BASE_STATE_DIMENSION,
        "actual_dimension": EXPECTED_BASE_STATE_DIMENSION + (1 if mode == "progress" else 0),
        "progress_feature_appended": mode == "progress",
        "progress_definition": EXPECTED_PROGRESS_DEFINITION,
        "progress_horizon": EXPECTED_PROGRESS_HORIZON,
        "compute_normalization_denominator": EXPECTED_COMPUTE_NORMALIZATION_DENOMINATOR,
    }
    for field, expected_value in expected.items():
        if state.get(field) != expected_value:
            raise AnalysisError(
                f"{summary_path}: state_representation.{field}="
                f"{state.get(field)!r}; expected {expected_value!r}"
            )


def load_and_validate_schedule(schedule_path: Path, project_root: Path) -> list[dict[str, Any]]:
    if not schedule_path.is_file():
        raise AnalysisError(f"Schedule CSV not found: {schedule_path}")
    with schedule_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {
            "run_number", "pair_index", "pair_id", "budget", "seed", "state_mode",
            "within_pair_order", "first_mode", "output_directory",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise AnalysisError(f"Schedule is missing required columns: {sorted(missing)}")
        rows = list(reader)

    errors: list[str] = []
    if len(rows) != EXPECTED_RUNS:
        errors.append(f"Expected {EXPECTED_RUNS} schedule rows; found {len(rows)}")

    parsed: list[dict[str, Any]] = []
    for line_number, row in enumerate(rows, start=2):
        try:
            run_number = _as_int(row["run_number"], f"row {line_number} run_number")
            pair_index = _as_int(row["pair_index"], f"row {line_number} pair_index")
            budget = _as_int(row["budget"], f"row {line_number} budget")
            seed = _as_int(row["seed"], f"row {line_number} seed")
            within_order = _as_int(row["within_pair_order"], f"row {line_number} within_pair_order")
            mode = row["state_mode"].strip().lower()
            first_mode = row["first_mode"].strip().lower()
            pair_id = row["pair_id"].strip()
            if mode not in EXPECTED_MODES:
                raise AnalysisError(f"row {line_number}: invalid state_mode {mode!r}")
            if first_mode not in EXPECTED_MODES:
                raise AnalysisError(f"row {line_number}: invalid first_mode {first_mode!r}")
            if budget not in EXPECTED_BUDGETS:
                raise AnalysisError(f"row {line_number}: unexpected budget {budget}")
            if seed not in EXPECTED_SEEDS:
                raise AnalysisError(f"row {line_number}: unexpected seed {seed}")
            expected_pair_id = f"B{budget}_S{seed}"
            if pair_id != expected_pair_id:
                raise AnalysisError(f"row {line_number}: pair_id {pair_id!r} != {expected_pair_id!r}")
            if within_order not in (1, 2):
                raise AnalysisError(f"row {line_number}: within_pair_order must be 1 or 2")
            if (within_order == 1) != (mode == first_mode):
                raise AnalysisError(f"row {line_number}: mode/order conflicts with first_mode")
            output_dir = _canonical_schedule_output(row["output_directory"].strip(), project_root, budget, mode, seed)
            parsed.append({
                "run_number": run_number,
                "pair_index": pair_index,
                "pair_id": pair_id,
                "budget": budget,
                "seed": seed,
                "state_mode": mode,
                "within_pair_order": within_order,
                "first_mode": first_mode,
                "output_directory": output_dir,
            })
        except (AnalysisError, KeyError) as exc:
            errors.append(str(exc))

    if len(parsed) == EXPECTED_RUNS:
        if sorted(item["run_number"] for item in parsed) != list(range(1, EXPECTED_RUNS + 1)):
            errors.append("run_number values must be exactly 1..60")
        if len({item["output_directory"] for item in parsed}) != EXPECTED_RUNS:
            errors.append("Schedule output_directory values are not all unique")
        pair_groups: dict[str, list[dict[str, Any]]] = {}
        for item in parsed:
            pair_groups.setdefault(item["pair_id"], []).append(item)
        if len(pair_groups) != EXPECTED_PAIRS:
            errors.append(f"Expected {EXPECTED_PAIRS} unique pairs; found {len(pair_groups)}")
        pair_indices: dict[int, str] = {}
        order_counts = {budget: {"baseline": 0, "progress": 0} for budget in EXPECTED_BUDGETS}
        for pair_id, group in pair_groups.items():
            if len(group) != 2:
                errors.append(f"Pair {pair_id} must contain exactly two rows")
                continue
            group = sorted(group, key=lambda item: item["within_pair_order"])
            if {item["state_mode"] for item in group} != EXPECTED_MODES:
                errors.append(f"Pair {pair_id} must contain one baseline and one progress row")
            if len({item["seed"] for item in group}) != 1 or len({item["budget"] for item in group}) != 1:
                errors.append(f"Pair {pair_id} has mismatched seed or budget")
            if group[1]["run_number"] != group[0]["run_number"] + 1:
                errors.append(f"Pair {pair_id} rows must be consecutive in the schedule")
            idx = group[0]["pair_index"]
            if any(item["pair_index"] != idx for item in group):
                errors.append(f"Pair {pair_id} has inconsistent pair_index")
            if idx in pair_indices and pair_indices[idx] != pair_id:
                errors.append(f"pair_index {idx} is assigned to multiple pair IDs")
            pair_indices[idx] = pair_id
            order_counts[group[0]["budget"]][group[0]["first_mode"]] += 1
        if sorted(pair_indices) != list(range(1, EXPECTED_PAIRS + 1)):
            errors.append("pair_index values must be exactly 1..30")
        for budget in EXPECTED_BUDGETS:
            for mode in EXPECTED_MODES:
                count = sum(1 for item in parsed if item["budget"] == budget and item["state_mode"] == mode)
                if count != len(EXPECTED_SEEDS):
                    errors.append(f"Budget {budget} must have 10 {mode} runs; found {count}")
            if order_counts[budget] != {"baseline": 5, "progress": 5}:
                errors.append(f"Budget {budget} order must be balanced 5/5; found {order_counts[budget]}")
        expected_cells = {(budget, seed, mode) for budget in EXPECTED_BUDGETS for seed in EXPECTED_SEEDS for mode in EXPECTED_MODES}
        actual_cells = {(item["budget"], item["seed"], item["state_mode"]) for item in parsed}
        if actual_cells != expected_cells:
            errors.append("Schedule does not contain exactly every budget × seed × mode combination")

    if errors:
        raise AnalysisError("Schedule validation failed:\n- " + "\n- ".join(errors))
    return sorted(parsed, key=lambda item: item["run_number"])


def _get_nested(mapping: dict[str, Any], path: tuple[str, ...], label: str) -> Any:
    current: Any = mapping
    for key in path:
        if not isinstance(current, dict) or key not in current:
            raise AnalysisError(f"{label} is missing field path: {'.'.join(path)}")
        current = current[key]
    return current


def _validate_run_provenance(
    summary: dict[str, Any],
    row: dict[str, Any],
    summary_path: Path,
    execution_lock_info: dict[str, Any],
) -> None:
    metadata = summary.get("confirmatory_schedule")
    if not isinstance(metadata, dict):
        raise AnalysisError(f"{summary_path}: confirmatory_schedule provenance is missing or invalid")

    expected_fields = {
        "run_number": row["run_number"],
        "pair_index": row["pair_index"],
        "pair_id": row["pair_id"],
        "budget": row["budget"],
        "seed": row["seed"],
        "state_mode": row["state_mode"],
        "within_pair_order": row["within_pair_order"],
        "first_mode": row["first_mode"],
        "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
        "schedule_sha256": EXPECTED_SCHEDULE_SHA256,
        "execution_lock_manifest_sha256": execution_lock_info["manifest_sha256"],
    }
    integer_fields = {
        "run_number", "pair_index", "budget", "seed", "within_pair_order"
    }
    for field, expected in expected_fields.items():
        actual = metadata.get(field)
        if field in integer_fields:
            if isinstance(actual, bool) or not isinstance(actual, int) or actual != expected:
                raise AnalysisError(
                    f"{summary_path}: confirmatory_schedule.{field}={actual!r}; expected {expected!r}"
                )
        elif actual != expected:
            raise AnalysisError(
                f"{summary_path}: confirmatory_schedule.{field}={actual!r}; expected {expected!r}"
            )

    actual_output = metadata.get("output_directory")
    try:
        actual_output_path = Path(str(actual_output)).resolve()
        expected_output_path = Path(row["output_directory"]).resolve()
    except (OSError, TypeError, ValueError) as exc:
        raise AnalysisError(f"{summary_path}: invalid confirmatory output_directory provenance") from exc
    if str(actual_output_path).casefold() != str(expected_output_path).casefold():
        raise AnalysisError(
            f"{summary_path}: confirmatory output_directory does not match its frozen schedule row"
        )

    attempt_number = metadata.get("attempt_number")
    if (
        isinstance(attempt_number, bool)
        or not isinstance(attempt_number, int)
        or attempt_number < 1
    ):
        raise AnalysisError(f"{summary_path}: confirmatory_schedule.attempt_number must be a positive integer")

    expected_sources = execution_lock_info["source_sha256"]
    actual_sources = metadata.get("source_sha256")
    if not isinstance(actual_sources, dict) or actual_sources != expected_sources:
        raise AnalysisError(
            f"{summary_path}: confirmatory source_sha256 does not match the frozen execution lock"
        )
    if not isinstance(summary.get("command_line"), list):
        raise AnalysisError(f"{summary_path}: command_line provenance is missing or invalid")
    if not isinstance(summary.get("run_configuration"), dict):
        raise AnalysisError(f"{summary_path}: run_configuration provenance is missing or invalid")

    pairing = summary.get("same_seed_pairing")
    if not isinstance(pairing, dict):
        raise AnalysisError(f"{summary_path}: same_seed_pairing provenance is missing or invalid")
    if pairing.get("dataset_batch_sha256") != execution_lock_info["dataset_batch_sha256"]:
        raise AnalysisError(f"{summary_path}: dataset batch hashes do not match the execution lock")
    if pairing.get("prediction_checkpoint_sha256") != execution_lock_info["prediction_checkpoint_sha256"]:
        raise AnalysisError(f"{summary_path}: prediction checkpoint hash does not match the execution lock")

    mirrored_source_fields = {
        "experiments/open_world_progress_state_e5a_confirmatory_v1.py": "confirmatory_runner_source_sha256",
        "experiments/e5a_v2_confirmatory_lock.py": "confirmatory_lock_source_sha256",
        "src/e5a_v2_trace.py": "trace_module_source_sha256",
    }
    for relative, summary_field in mirrored_source_fields.items():
        expected_hash = expected_sources.get(relative)
        if expected_hash is None or pairing.get(summary_field) != expected_hash:
            raise AnalysisError(
                f"{summary_path}: same_seed_pairing.{summary_field} does not match frozen source {relative}"
            )


def load_and_validate_run(
    row: dict[str, Any], execution_lock_info: dict[str, Any]
) -> dict[str, Any]:
    summary_path = row["output_directory"] / "summary.json"
    if not summary_path.is_file():
        raise AnalysisError(f"Missing summary.json for run {row['run_number']}: {summary_path}")
    try:
        with summary_path.open("r", encoding="utf-8-sig") as stream:
            summary = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise AnalysisError(f"Could not read valid JSON from {summary_path}: {exc}") from exc
    if not isinstance(summary, dict):
        raise AnalysisError(f"Summary root must be a JSON object: {summary_path}")
    validate_state_representation(summary, row, summary_path)
    _validate_run_provenance(summary, row, summary_path, execution_lock_info)

    checks = {
        "seed": row["seed"],
        "compute_budget_initial": row["budget"],
    }
    for field, expected in checks.items():
        actual = _as_int(summary.get(field), f"{summary_path} field {field}")
        if actual != expected:
            raise AnalysisError(f"{summary_path}: {field}={actual}, expected {expected}")

    role = str(summary.get("run_role", "")).strip().lower()
    if role != "confirmatory":
        raise AnalysisError(f"{summary_path}: run_role must be 'confirmatory', got {role!r}")
    if summary.get("status") != "completed_full_stream_single_seed":
        raise AnalysisError(
            f"{summary_path}: status must be 'completed_full_stream_single_seed'; got {summary.get('status')!r}"
        )
    if summary.get("full_stream_evaluated") is not True:
        raise AnalysisError(f"{summary_path}: full_stream_evaluated must be true")
    full_steps = _as_int(summary.get("full_stream_steps"), f"{summary_path} full_stream_steps")
    processed_steps = _as_int(summary.get("steps_processed"), f"{summary_path} steps_processed")
    if full_steps != EXPECTED_STEPS or processed_steps != EXPECTED_STEPS:
        raise AnalysisError(
            f"{summary_path}: expected full_stream_steps=steps_processed={EXPECTED_STEPS}; "
            f"got {full_steps} and {processed_steps}"
        )

    metric = _finite_number(_get_nested(summary, METRIC_PATH, str(summary_path)), f"{summary_path} pooled fixed-six Macro-F1")
    if not 0.0 <= metric <= 1.0:
        raise AnalysisError(f"{summary_path}: Macro-F1 must lie in [0,1], got {metric}")
    samples = _as_int(_get_nested(summary, ("heldout_test", "pooled", "samples"), str(summary_path)), f"{summary_path} heldout sample count")
    if samples <= 0:
        raise AnalysisError(f"{summary_path}: heldout sample count must be positive")
    return {
        "metric": metric,
        "heldout_samples": samples,
        "summary_path": summary_path,
        "summary_sha256": sha256_file(summary_path),
    }


def load_confirmatory_metrics(
    schedule_rows: list[dict[str, Any]], execution_lock_info: dict[str, Any]
) -> tuple[dict[tuple[int, int, str], dict[str, Any]], list[dict[str, Any]]]:
    metrics: dict[tuple[int, int, str], dict[str, Any]] = {}
    errors: list[str] = []
    for row in schedule_rows:
        key = (row["budget"], row["seed"], row["state_mode"])
        try:
            if key in metrics:
                raise AnalysisError(f"Duplicate run artifact identity in schedule: {key}")
            metrics[key] = load_and_validate_run(row, execution_lock_info)
        except AnalysisError as exc:
            errors.append(str(exc))
    if errors:
        raise AnalysisError(
            f"Run-artifact validation failed for {len(errors)} of {len(schedule_rows)} scheduled runs:\n- "
            + "\n- ".join(errors)
        )

    pairs: list[dict[str, Any]] = []
    for budget in EXPECTED_BUDGETS:
        for seed in EXPECTED_SEEDS:
            baseline = metrics[(budget, seed, "baseline")]
            progress = metrics[(budget, seed, "progress")]
            if baseline["heldout_samples"] != progress["heldout_samples"]:
                raise AnalysisError(
                    f"Held-out sample count mismatch for budget={budget}, seed={seed}: "
                    f"baseline={baseline['heldout_samples']}, progress={progress['heldout_samples']}"
                )
            pairs.append({
                "budget": budget,
                "seed": seed,
                "baseline_macro_f1": baseline["metric"],
                "progress_macro_f1": progress["metric"],
                "delta_progress_minus_baseline": progress["metric"] - baseline["metric"],
                "heldout_samples": baseline["heldout_samples"],
                "baseline_summary_sha256": baseline["summary_sha256"],
                "progress_summary_sha256": progress["summary_sha256"],
            })
    return metrics, pairs


# ---------------------------------------------------------------------------
# Complete protocol-specified analysis and reporting
# ---------------------------------------------------------------------------

def build_analysis(
    schedule_path: Path,
    project_root: Path,
    manifest_info: dict[str, Any] | None = None,
    execution_lock_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    schedule_rows = load_and_validate_schedule(schedule_path, project_root)
    if execution_lock_info is None:
        execution_lock_info = load_execution_lock(project_root)
    _, budget_pairs = load_confirmatory_metrics(schedule_rows, execution_lock_info)

    by_seed: dict[int, dict[int, float]] = {seed: {} for seed in EXPECTED_SEEDS}
    for row in budget_pairs:
        by_seed[row["seed"]][row["budget"]] = row["delta_progress_minus_baseline"]

    seed_level = []
    for seed in EXPECTED_SEEDS:
        if set(by_seed[seed]) != set(EXPECTED_BUDGETS):
            raise AnalysisError(f"Seed {seed} does not have exactly all three budget differences")
        components = [by_seed[seed][budget] for budget in EXPECTED_BUDGETS]
        seed_level.append({
            "seed": seed,
            "delta_budget_1000": by_seed[seed][1000],
            "delta_budget_10000": by_seed[seed][10000],
            "delta_budget_25000": by_seed[seed][25000],
            "primary_seed_delta_equal_weight_mean": statistics.fmean(components),
        })

    primary_values = [row["primary_seed_delta_equal_weight_mean"] for row in seed_level]
    primary_t = paired_t_test(primary_values, confidence_level=0.95)
    primary_wilcoxon = exact_wilcoxon_signed_rank(primary_values)
    primary_sign_flip = exact_paired_sign_flip(primary_values)

    budget_tests: dict[str, Any] = {}
    raw_budget_p = []
    for budget in EXPECTED_BUDGETS:
        differences = [row["delta_progress_minus_baseline"] for row in budget_pairs if row["budget"] == budget]
        result = paired_t_test(differences, confidence_level=0.95)
        budget_tests[str(budget)] = result
        raw_budget_p.append(result["p_value_two_sided"])
    adjusted = holm_adjust(raw_budget_p)
    for budget, adjusted_p in zip(EXPECTED_BUDGETS, adjusted):
        budget_tests[str(budget)]["p_value_holm_adjusted"] = adjusted_p

    return {
        "protocol_id": PROTOCOL_ID,
        "analysis_name": "E5A V2 confirmatory paired analysis",
        "metric": "heldout_test.pooled.macro_f1_fixed_six",
        "effect_direction": "progress minus baseline; positive values favor progress",
        "schedule": {
            "path": str(schedule_path.resolve()),
            "sha256": sha256_file(schedule_path),
            "manifest_verified": bool(manifest_info and manifest_info.get("manifest_validated")),
            "manifest_path": manifest_info.get("manifest_path") if manifest_info else None,
            "protocol_sha256": manifest_info.get("protocol_sha256") if manifest_info else None,
            "scheduled_runs": len(schedule_rows),
            "paired_comparisons": len(budget_pairs),
            "seeds": list(EXPECTED_SEEDS),
            "budgets": list(EXPECTED_BUDGETS),
            "rows_validated": True,
        },
        "validation": {
            "all_run_summaries_validated": True,
            "all_runs_confirmatory": True,
            "all_runs_full_stream": True,
            "full_stream_steps_required": EXPECTED_STEPS,
            "paired_heldout_sample_counts_match": True,
        },
        "primary_endpoint": {
            "unit_of_analysis": "seed",
            "n_independent_seed_level_values": len(primary_values),
            "aggregation": "unweighted arithmetic mean of the three within-seed budget deltas",
            "budget_weights": {str(budget): 1.0 / len(EXPECTED_BUDGETS) for budget in EXPECTED_BUDGETS},
            "seed_level_values": seed_level,
            "paired_t_test": primary_t,
            "sensitivity_exact_wilcoxon_signed_rank": primary_wilcoxon,
            "sensitivity_exact_paired_sign_flip": primary_sign_flip,
        },
        "secondary_budget_specific_paired_t_tests": budget_tests,
        "budget_level_paired_differences": budget_pairs,
        "interpretation_constraints": [
            "The primary inferential sample size is 10 independent seed-level values, not 30 budget pairs.",
            "Budget-specific tests are secondary and their three p-values are Holm-adjusted.",
            "The exact sign-flip test relies on sign-symmetry of seed-level differences under the null.",
            "A non-significant result does not establish equivalence or absence of an effect.",
            "The tested intervention is the addition of the normalized stream-progress state input under this protocol; broader open-world or universal-optimality claims are not supported by this experiment alone.",
        ],
    }


def write_reports(report: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "e5a_v2_confirmatory_analysis.json"
    with json_path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")

    seed_csv = output_dir / "e5a_v2_seed_level_primary.csv"
    seed_fields = [
        "seed", "delta_budget_1000", "delta_budget_10000", "delta_budget_25000",
        "primary_seed_delta_equal_weight_mean",
    ]
    with seed_csv.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=seed_fields)
        writer.writeheader()
        writer.writerows(report["primary_endpoint"]["seed_level_values"])

    budget_csv = output_dir / "e5a_v2_budget_level_paired_differences.csv"
    budget_fields = [
        "budget", "seed", "baseline_macro_f1", "progress_macro_f1",
        "delta_progress_minus_baseline", "heldout_samples",
        "baseline_summary_sha256", "progress_summary_sha256",
    ]
    with budget_csv.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=budget_fields)
        writer.writeheader()
        writer.writerows(report["budget_level_paired_differences"])

    primary = report["primary_endpoint"]["paired_t_test"]
    wilcoxon = report["primary_endpoint"]["sensitivity_exact_wilcoxon_signed_rank"]
    sign_flip = report["primary_endpoint"]["sensitivity_exact_paired_sign_flip"]
    ci = primary["confidence_interval"]
    lines = [
        "# E5A V2 Confirmatory Statistical Analysis",
        "",
        f"- Protocol: `{report['protocol_id']}`",
        f"- Metric: `{report['metric']}`",
        f"- Schedule SHA-256: `{report['schedule']['sha256']}`",
        f"- Validated runs: {report['schedule']['scheduled_runs']} / {EXPECTED_RUNS}",
        f"- Paired comparisons: {report['schedule']['paired_comparisons']} / {EXPECTED_PAIRS}",
        "",
        "## Primary endpoint",
        "",
        "The unit of analysis is the seed. For each seed, the three budget-specific "
        "progress-minus-baseline differences are averaged with equal weights.",
        "",
        f"- n: {primary['n']}",
        f"- Mean seed-level difference: {primary['mean']:.10g}",
        f"- Sample SD: {primary['sample_sd']:.10g}",
        f"- Median: {primary['median']:.10g}",
        f"- Range: [{primary['minimum']:.10g}, {primary['maximum']:.10g}]",
        f"- Paired t statistic: {primary['t_statistic']}",
        f"- Degrees of freedom: {primary['df']}",
        f"- Two-sided p-value: {primary['p_value_two_sided']:.10g}",
        f"- 95% CI: [{ci[0]:.10g}, {ci[1]:.10g}]",
        f"- Cohen's dz: {primary['cohens_dz']}",
        "",
        "## Sensitivity analyses",
        "",
        f"- Exact two-sided Wilcoxon signed-rank p-value: {wilcoxon['p_value_two_sided']:.10g} "
        f"(nonzero n={wilcoxon['n_nonzero']})",
        f"- Exact two-sided sign-flip p-value: {sign_flip['p_value_two_sided']:.10g} "
        f"(enumerated {sign_flip['enumerated_sign_assignments']} assignments)",
        "",
        "## Secondary budget-specific paired tests",
        "",
        "| Budget | Mean paired difference | t | Raw p | Holm-adjusted p |",
        "|---:|---:|---:|---:|---:|",
    ]
    for budget in EXPECTED_BUDGETS:
        item = report["secondary_budget_specific_paired_t_tests"][str(budget)]
        lines.append(
            f"| {budget} | {item['mean']:.10g} | {item['t_statistic']} | "
            f"{item['p_value_two_sided']:.10g} | {item['p_value_holm_adjusted']:.10g} |"
        )
    lines.extend([
        "",
        "## Interpretation constraints",
        "",
        *[f"- {item}" for item in report["interpretation_constraints"]],
        "",
        "Per-seed primary values and all 30 budget-level paired differences are provided "
        "in the accompanying CSV files.",
        "",
    ])
    (output_dir / "e5a_v2_confirmatory_analysis.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=default_root)
    parser.add_argument("--schedule", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--validate-schedule-only",
        action="store_true",
        help="Validate the frozen 60-row schedule without requiring run outputs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    project_root = args.project_root.resolve()
    schedule_path = (args.schedule or (project_root / "research" / "protocols" / SCHEDULE_NAME)).resolve()
    output_dir = (args.output_dir or (project_root / "experiments" / "analysis" / "e5a_v2_confirmatory")).resolve()
    try:
        frozen_manifest_info = validate_frozen_manifest(schedule_path, project_root)
        if args.validate_schedule_only:
            rows = load_and_validate_schedule(schedule_path, project_root)
            print("E5A V2 frozen schedule validation PASS.")
            print(f"Validated schedule rows: {len(rows)}/60")
            print(f"Unique paired comparisons: {len({row['pair_id'] for row in rows})}/30")
            print(f"Schedule SHA-256: {sha256_file(schedule_path)}")
            print(f"Protocol SHA-256: {frozen_manifest_info['protocol_sha256']}")
            print("Protocol/schedule manifest verification: PASS")
            return 0
        report = build_analysis(schedule_path, project_root, manifest_info=frozen_manifest_info)
        write_reports(report, output_dir)
    except (AnalysisError, OSError, ValueError, ArithmeticError) as exc:
        print(f"E5A V2 analysis NOT GENERATED: {exc}", file=sys.stderr)
        return 2

    primary = report["primary_endpoint"]["paired_t_test"]
    print("E5A V2 confirmatory analysis completed successfully.")
    print(f"Validated scheduled runs: {report['schedule']['scheduled_runs']}/60")
    print(f"Primary seed-level n: {primary['n']}")
    print(f"Mean progress-baseline difference: {primary['mean']:.10g}")
    print(f"95% CI: [{primary['confidence_interval'][0]:.10g}, {primary['confidence_interval'][1]:.10g}]")
    print(f"Two-sided paired t-test p: {primary['p_value_two_sided']:.10g}")
    print(f"Reports written to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
