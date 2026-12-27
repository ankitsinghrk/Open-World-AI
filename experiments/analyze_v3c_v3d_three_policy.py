#!/usr/bin/env python3
"""Audit and paired analysis of the V3C DQN/fixed and V3D-RANDOM runs.

Reads experiment outputs only. It does not modify source code or raw run outputs.
Uses the Python standard library only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics
from decimal import Decimal, InvalidOperation
import sys
from pathlib import Path
from typing import Any

SEEDS = list(range(42, 52))
CREDITS = [4, 40, 100]
POLICIES = ["dqn", "fixed_reference", "random_feasible"]
POLICY_PAIRS = [
    ("dqn", "fixed_reference"),
    ("dqn", "random_feasible"),
    ("fixed_reference", "random_feasible"),
]
EXPECTED_STEPS = 10015
EXPECTED_LABELS = 100
T_CRIT_95_DF9 = 2.2621571627409915


def fail(message: str) -> None:
    raise RuntimeError(message)


def as_int(value: Any, field: str, source: Path) -> int:
    message = f"{source}: {field} is not an integer: {value!r}"

    # bool is a subclass of int in Python, so reject it explicitly.
    if isinstance(value, bool):
        fail(message)

    # Preserve arbitrary-precision integers without converting them to float.
    if isinstance(value, int):
        return value

    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            fail(message)
        return int(value)

    # CSV values arrive as strings. Accept exact integer strings and
    # strings representing finite, mathematically integral numbers.
    if isinstance(value, str):
        text_value = value.strip()

        try:
            return int(text_value)
        except ValueError:
            try:
                numeric = Decimal(text_value)
            except (InvalidOperation, ValueError):
                fail(message)

            if not numeric.is_finite() or numeric != numeric.to_integral_value():
                fail(message)

            return int(numeric)

    fail(message)


def as_float(value: Any, field: str, source: Path) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        fail(f"{source}: {field} is not numeric: {value!r}")
    if not math.isfinite(number):
        fail(f"{source}: {field} is not finite: {value!r}")
    return number


def normalize_policy(policy: Any, source: Path) -> str:
    value = str(policy).strip().lower()
    if value not in POLICIES:
        fail(f"{source}: unexpected policy {policy!r}")
    return value


def load_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except Exception as exc:
        fail(f"Could not read JSON {path}: {exc}")
    if not isinstance(value, dict):
        fail(f"{path}: expected a JSON object")
    return value


def acquired_label_event(value: Any, source: Path, csv_row: int) -> int:
    """Return 1 when a class label was acquired, otherwise 0.

    In these pilot CSVs, `acquired_label` stores the acquired class ID (1..6),
    not a Boolean flag. A blank/null cell means no label was acquired on that
    step. Treating class ID 6 as a Boolean was the validator bug fixed here.
    """
    text = "" if value is None else str(value).strip().lower()
    if text in {"", "none", "null", "nan"}:
        return 0
    label = as_int(text, "acquired_label class ID", source)
    if label not in range(1, 7):
        fail(
            f"{source}: CSV row {csv_row}: acquired_label must be blank/null "
            f"or a class ID in 1..6, got {value!r}"
        )
    return 1


def check_csv(path: Path, summary: dict[str, Any], policy: str, credits: int) -> dict[str, Any]:
    required = {
        "policy", "compute_credits", "step", "acquired_label",
        "task_optimizer_updates", "labels_remaining", "compute_remaining",
    }
    try:
        handle = path.open("r", encoding="utf-8-sig", newline="")
    except OSError as exc:
        fail(f"Cannot open CSV {path}: {exc}")

    rows = 0
    label_events = 0
    optimizer_updates_sum = 0
    optimizer_updates_nonzero_rows = 0
    optimizer_updates_max_per_step = 0
    first_step = None
    previous_step = None
    last: dict[str, str] | None = None
    with handle:
        reader = csv.DictReader(handle)
        headers = set(reader.fieldnames or [])
        missing = sorted(required - headers)
        if missing:
            fail(f"{path}: missing CSV columns: {missing}")
        for row in reader:
            rows += 1
            row_policy = str(row["policy"]).strip().lower()
            if row_policy != policy:
                fail(f"{path}: row {rows} policy={row_policy!r}, expected {policy!r}")
            row_credits = as_int(row["compute_credits"], "compute_credits", path)
            if row_credits != credits:
                fail(f"{path}: row {rows} credits={row_credits}, expected {credits}")
            step = as_int(row["step"], "step", path)
            if first_step is None:
                first_step = step
            if previous_step is not None and step != previous_step + 1:
                fail(f"{path}: non-consecutive step at CSV row {rows}: {previous_step} -> {step}")
            previous_step = step
            label_events += acquired_label_event(row["acquired_label"], path, rows + 1)
            # This CSV column is a per-step increment, not a cumulative counter.
            # Sum all step-level increments to recover the run total in the JSON.
            step_updates = as_int(row["task_optimizer_updates"], "task_optimizer_updates", path)
            if step_updates < 0:
                fail(f"{path}: CSV row {rows + 1}: task_optimizer_updates cannot be negative")
            optimizer_updates_sum += step_updates
            optimizer_updates_nonzero_rows += int(step_updates > 0)
            optimizer_updates_max_per_step = max(optimizer_updates_max_per_step, step_updates)
            last = row

    if rows != EXPECTED_STEPS:
        fail(f"{path}: {rows} data rows, expected {EXPECTED_STEPS}")
    if first_step != 1 or previous_step != EXPECTED_STEPS:
        fail(f"{path}: step range {first_step}..{previous_step}, expected 1..{EXPECTED_STEPS}")
    if label_events != as_int(summary.get("labels_acquired"), "labels_acquired", path):
        fail(f"{path}: acquired_label sum={label_events}, summary says {summary.get('labels_acquired')}")
    if last is None:
        fail(f"{path}: no data rows")

    summary_updates = as_int(summary.get("task_optimizer_updates"), "task_optimizer_updates", path)
    if optimizer_updates_sum != summary_updates:
        fail(
            f"{path}: sum of per-step task_optimizer_updates={optimizer_updates_sum}, "
            f"summary says {summary_updates}"
        )

    final_labels_remaining = as_int(last["labels_remaining"], "final labels_remaining", path)
    summary_labels_remaining = as_int(summary.get("label_budget_remaining"), "label_budget_remaining", path)
    if final_labels_remaining != summary_labels_remaining:
        fail(f"{path}: final CSV labels_remaining={final_labels_remaining}, summary says {summary_labels_remaining}")

    final_compute_remaining = as_int(last["compute_remaining"], "final compute_remaining", path)
    summary_compute_remaining = as_int(summary.get("compute_budget_remaining"), "compute_budget_remaining", path)
    if final_compute_remaining != summary_compute_remaining:
        fail(f"{path}: final CSV compute_remaining={final_compute_remaining}, summary says {summary_compute_remaining}")

    return {
        "csv_rows": rows,
        "csv_first_step": first_step,
        "csv_last_step": previous_step,
        "csv_label_events": label_events,
        "csv_optimizer_updates_sum": optimizer_updates_sum,
        "csv_optimizer_updates_nonzero_rows": optimizer_updates_nonzero_rows,
        "csv_optimizer_updates_max_per_step": optimizer_updates_max_per_step,
        "csv_final_step_optimizer_updates": as_int(last["task_optimizer_updates"], "final-step task_optimizer_updates", path),
        "csv_final_labels_remaining": final_labels_remaining,
        "csv_final_compute_remaining": final_compute_remaining,
    }


def discover_runs(project_root: Path, skip_csv_audit: bool) -> dict[tuple[str, int, int], dict[str, Any]]:
    roots = {
        "v3c_multiseed": project_root / "experiments/results/v3c_paired_multiseed_43_51",
        "v3c_seed42_budget": project_root / "experiments/results/v3c_fullstream_budget_sweep_seed42",
        "v3c_seed42_40": project_root / "experiments/results/v3c_fullstream_paired_seed42_credits40",
        "v3d_random": project_root / "experiments/results/v3d_random_fullstream_validation",
    }
    for label, root in roots.items():
        if not root.is_dir():
            fail(f"Required result directory not found ({label}): {root}")

    found: dict[tuple[str, int, int], dict[str, Any]] = {}
    summary_paths: list[Path] = []
    for root in roots.values():
        summary_paths.extend(root.rglob("pilot_summary.json"))

    for summary_path in sorted(set(summary_paths)):
        summary = load_json(summary_path)
        policy = normalize_policy(summary.get("policy"), summary_path)
        seed = as_int(summary.get("seed"), "seed", summary_path)
        credits = as_int(summary.get("compute_credits_requested"), "compute_credits_requested", summary_path)
        key = (policy, seed, credits)
        if key in found:
            fail(f"Duplicate run for {key}: {found[key]['summary_path']} and {summary_path}")
        if seed not in SEEDS or credits not in CREDITS:
            fail(f"Unexpected seed/budget in {summary_path}: seed={seed}, credits={credits}")

        expected_pilot = "CDQN-PILOT-01-V3D-RANDOM" if policy == "random_feasible" else "CDQN-PILOT-01-V3C"
        if summary.get("pilot_id") != expected_pilot:
            fail(f"{summary_path}: pilot_id={summary.get('pilot_id')!r}; expected {expected_pilot!r}")
        if summary.get("status") != "completed_single_seed_exploratory_run":
            fail(f"{summary_path}: unexpected status {summary.get('status')!r}")
        if as_int(summary.get("steps"), "steps", summary_path) != EXPECTED_STEPS:
            fail(f"{summary_path}: expected {EXPECTED_STEPS} steps")
        if as_int(summary.get("labels_acquired"), "labels_acquired", summary_path) != EXPECTED_LABELS:
            fail(f"{summary_path}: expected {EXPECTED_LABELS} acquired labels")
        if as_int(summary.get("task_optimizer_updates"), "task_optimizer_updates", summary_path) != credits:
            fail(f"{summary_path}: optimizer updates do not match requested credits")
        if as_int(summary.get("compute_credits_spent"), "compute_credits_spent", summary_path) != credits:
            fail(f"{summary_path}: compute credits spent do not match requested credits")
        expected_budget_units = credits * 250
        if as_int(summary.get("compute_budget_initial"), "compute_budget_initial", summary_path) != expected_budget_units:
            fail(f"{summary_path}: initial compute budget does not equal credits × 250")
        if as_int(summary.get("compute_budget_spent"), "compute_budget_spent", summary_path) != expected_budget_units:
            fail(f"{summary_path}: compute budget spent does not equal credits × 250")
        if as_int(summary.get("label_budget_remaining"), "label_budget_remaining", summary_path) != 0:
            fail(f"{summary_path}: label budget should be exhausted in these completed runs")
        if as_int(summary.get("compute_budget_remaining"), "compute_budget_remaining", summary_path) != 0:
            fail(f"{summary_path}: compute budget should be exhausted in these completed runs")

        config = summary.get("run_configuration") or {}
        if normalize_policy(config.get("policy"), summary_path) != policy:
            fail(f"{summary_path}: run_configuration.policy mismatch")
        if as_int(config.get("seed"), "run_configuration.seed", summary_path) != seed:
            fail(f"{summary_path}: run_configuration.seed mismatch")
        if as_int(config.get("compute_credits"), "run_configuration.compute_credits", summary_path) != credits:
            fail(f"{summary_path}: run_configuration.compute_credits mismatch")

        model_hash = str(summary.get("task_model_initial_state_sha256", "")).strip().lower()
        source_hash = str(summary.get("source_sha256", "")).strip().lower()
        if len(model_hash) != 64 or len(source_hash) != 64:
            fail(f"{summary_path}: missing/invalid SHA-256 field")

        metrics = summary.get("held_out_test_pooled_metrics") or {}
        accuracy = as_float(metrics.get("accuracy"), "held_out_test_pooled_metrics.accuracy", summary_path)
        macro_f1 = as_float(metrics.get("macro_f1_fixed_six"), "held_out_test_pooled_metrics.macro_f1_fixed_six", summary_path)
        if not (0.0 <= accuracy <= 1.0 and 0.0 <= macro_f1 <= 1.0):
            fail(f"{summary_path}: held-out metrics outside [0,1]")

        csv_path = summary_path.parent / "pilot_steps.csv"
        if not csv_path.is_file():
            fail(f"Missing pilot_steps.csv beside {summary_path}")
        csv_audit = {} if skip_csv_audit else check_csv(csv_path, summary, policy, credits)

        found[key] = {
            "policy": policy,
            "seed": seed,
            "credits": credits,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "labels_acquired": EXPECTED_LABELS,
            "optimizer_updates": credits,
            "initial_model_hash": model_hash,
            "source_hash": source_hash,
            "dependency_hashes": summary.get("selected_dependency_sha256"),
            "test_protocol": summary.get("test_protocol"),
            "held_out_test_protocol": summary.get("held_out_test_protocol"),
            "scaler_protocol": summary.get("scaler_protocol"),
            "data_directory": summary.get("data_directory"),
            "summary_path": str(summary_path.relative_to(project_root)),
            "csv_path": str(csv_path.relative_to(project_root)),
            **csv_audit,
        }

    expected = {
        (policy, seed, credits)
        for policy in POLICIES for seed in SEEDS for credits in CREDITS
    }
    actual = set(found)
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        fail(f"90-run grid mismatch. Missing={missing}; unexpected={unexpected}; found={len(found)}")
    if len(found) != 90:
        fail(f"Expected exactly 90 runs, found {len(found)}")

    # Paired comparisons require identical starting task-model states across
    # policies and budgets for each seed.
    for seed in SEEDS:
        hashes = {found[(policy, seed, credits)]["initial_model_hash"]
                  for policy in POLICIES for credits in CREDITS}
        if len(hashes) != 1:
            fail(f"Initial model hash mismatch across policies/budgets at seed={seed}: {sorted(hashes)}")

    # Source code must be stable within each policy; dependency and evaluation
    # protocol metadata must be common across all 90 runs.
    for policy in POLICIES:
        policy_sources = {found[(policy, seed, credits)]["source_hash"]
                          for seed in SEEDS for credits in CREDITS}
        if len(policy_sources) != 1:
            fail(f"More than one source SHA-256 found for policy={policy}: {sorted(policy_sources)}")

    dependency_signatures = {
        json.dumps(found[(policy, seed, credits)]["dependency_hashes"], sort_keys=True)
        for policy in POLICIES for seed in SEEDS for credits in CREDITS
    }
    if len(dependency_signatures) != 1:
        fail("Selected dependency SHA-256 manifests differ across runs; inspect before pooled comparison.")

    for field in ("test_protocol", "held_out_test_protocol", "scaler_protocol", "data_directory"):
        signatures = {
            json.dumps(found[(policy, seed, credits)][field], sort_keys=True)
            for policy in POLICIES for seed in SEEDS for credits in CREDITS
        }
        if len(signatures) != 1:
            fail(f"The {field} metadata differs across runs; inspect before comparing pooled metrics.")

    return found


def mean_sd(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def beta_continued_fraction(a: float, b: float, x: float) -> float:
    max_iter = 300
    eps = 3.0e-14
    fpmin = 1.0e-300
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
            return h
    fail("Incomplete-beta continued fraction did not converge")


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * beta_continued_fraction(a, b, x) / a
    return 1.0 - front * beta_continued_fraction(b, a, 1.0 - x) / b


def paired_t_pvalue(differences: list[float]) -> float:
    n = len(differences)
    if n < 2:
        return float("nan")
    sd = statistics.stdev(differences)
    if sd == 0.0:
        return 1.0 if statistics.mean(differences) == 0.0 else 0.0
    t_value = abs(statistics.mean(differences)) / (sd / math.sqrt(n))
    df = n - 1
    x = df / (df + t_value * t_value)
    return regularized_incomplete_beta(x, df / 2.0, 0.5)


def average_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: abs(values[i]))
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and math.isclose(abs(values[order[j]]), abs(values[order[i]]), rel_tol=1e-12, abs_tol=1e-15):
            j += 1
        average_rank = ((i + 1) + j) / 2.0
        for k in range(i, j):
            ranks[order[k]] = average_rank
        i = j
    return ranks


def wilcoxon_exact_two_sided(differences: list[float]) -> float:
    nonzero = [x for x in differences if not math.isclose(x, 0.0, rel_tol=0.0, abs_tol=1e-15)]
    n = len(nonzero)
    if n == 0:
        return 1.0
    if n > 20:
        fail(f"Exact Wilcoxon implementation supports at most 20 nonzero pairs, got {n}")
    ranks = average_ranks(nonzero)
    observed = abs(sum(math.copysign(rank, value) for rank, value in zip(ranks, nonzero)))
    extreme = 0
    total = 1 << n
    for mask in range(total):
        signed_sum = 0.0
        for i, rank in enumerate(ranks):
            signed_sum += rank if (mask >> i) & 1 else -rank
        if abs(signed_sum) >= observed - 1e-12:
            extreme += 1
    return extreme / total


def holm_adjust(pvalues: list[float]) -> list[float]:
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [1.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        candidate = (m - rank) * pvalues[index]
        running = max(running, candidate)
        adjusted[index] = min(1.0, running)
    return adjusted


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd(), help="Open-World-AI project root (default: current directory)")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory (default: experiments/analysis/v3c_v3d_three_policy_90run)")
    parser.add_argument("--skip-csv-audit", action="store_true", help="Skip reading per-step CSVs; summary JSON checks still run")
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    output_dir = (args.output_dir or (project_root / "experiments/analysis/v3c_v3d_three_policy_90run")).resolve()
    if not project_root.is_dir():
        fail(f"Project root does not exist: {project_root}")
    if output_dir == project_root or project_root not in output_dir.parents:
        fail(f"For safety, output directory must be inside the project root and not equal to it: {output_dir}")

    print("[1/5] Discovering and auditing 90 run summaries...")
    runs = discover_runs(project_root, args.skip_csv_audit)
    print(f"      PASS: {len(runs)}/90 summaries; {'CSV audit skipped' if args.skip_csv_audit else 'all per-step CSVs audited'}")

    print("[2/5] Building run-level audit table...")
    run_rows = []
    for key in sorted(runs, key=lambda k: (k[1], k[2], POLICIES.index(k[0]))):
        r = runs[key]
        run_rows.append({
            "policy": r["policy"], "seed": r["seed"], "credits": r["credits"],
            "accuracy": f"{r['accuracy']:.12f}", "macro_f1": f"{r['macro_f1']:.12f}",
            "labels_acquired": r["labels_acquired"], "optimizer_updates": r["optimizer_updates"],
            "initial_model_hash": r["initial_model_hash"], "source_hash": r["source_hash"],
            "summary_path": r["summary_path"], "csv_path": r["csv_path"],
            **{k: r.get(k, "") for k in ["csv_rows", "csv_first_step", "csv_last_step", "csv_label_events", "csv_optimizer_updates_sum", "csv_optimizer_updates_nonzero_rows", "csv_optimizer_updates_max_per_step", "csv_final_step_optimizer_updates", "csv_final_labels_remaining", "csv_final_compute_remaining"]},
        })

    print("[3/5] Computing descriptive means and sample SDs...")
    descriptive_rows = []
    for credits in CREDITS:
        for policy in POLICIES:
            subset = [runs[(policy, seed, credits)] for seed in SEEDS]
            for metric in ("accuracy", "macro_f1"):
                values = [r[metric] for r in subset]
                mean, sd = mean_sd(values)
                descriptive_rows.append({
                    "credits": credits, "policy": policy, "metric": metric,
                    "n": len(values), "mean": f"{mean:.12f}", "sample_sd": f"{sd:.12f}",
                })

    print("[4/5] Computing paired tests and Holm correction...")
    comparison_rows = []
    for metric in ("accuracy", "macro_f1"):
        family_indices_t = []
        family_indices_w = []
        for credits in CREDITS:
            for policy_a, policy_b in POLICY_PAIRS:
                a = [runs[(policy_a, seed, credits)][metric] for seed in SEEDS]
                b = [runs[(policy_b, seed, credits)][metric] for seed in SEEDS]
                diffs = [x - y for x, y in zip(a, b)]
                n = len(diffs)
                mean_diff = statistics.mean(diffs)
                sd_diff = statistics.stdev(diffs)
                se = sd_diff / math.sqrt(n)
                ci_low = mean_diff - T_CRIT_95_DF9 * se
                ci_high = mean_diff + T_CRIT_95_DF9 * se
                p_t = paired_t_pvalue(diffs)
                p_w = wilcoxon_exact_two_sided(diffs)
                comparison_rows.append({
                    "metric": metric, "credits": credits,
                    "policy_a": policy_a, "policy_b": policy_b,
                    "difference_definition": f"{policy_a} minus {policy_b}",
                    "n_pairs": n,
                    "mean_paired_difference": mean_diff,
                    "sd_paired_difference": sd_diff,
                    "ci95_low_paired_t": ci_low,
                    "ci95_high_paired_t": ci_high,
                    "paired_t_statistic": mean_diff / se if se else 0.0,
                    "paired_t_p": p_t,
                    "wilcoxon_exact_two_sided_p": p_w,
                })
                family_indices_t.append(len(comparison_rows) - 1)
                family_indices_w.append(len(comparison_rows) - 1)
        t_adj = holm_adjust([comparison_rows[i]["paired_t_p"] for i in family_indices_t])
        w_adj = holm_adjust([comparison_rows[i]["wilcoxon_exact_two_sided_p"] for i in family_indices_w])
        for idx, p_adj in zip(family_indices_t, t_adj):
            comparison_rows[idx]["paired_t_p_holm_within_metric_family_9"] = p_adj
        for idx, p_adj in zip(family_indices_w, w_adj):
            comparison_rows[idx]["wilcoxon_p_holm_within_metric_family_9"] = p_adj

    print("[5/5] Writing analysis artifacts...")
    output_dir.mkdir(parents=True, exist_ok=True)
    run_csv = output_dir / "three_policy_90_run_audit.csv"
    desc_csv = output_dir / "three_policy_descriptive_summary.csv"
    pair_csv = output_dir / "three_policy_paired_comparisons.csv"
    report_json = output_dir / "three_policy_analysis_report.json"

    write_csv(run_csv, run_rows, list(run_rows[0].keys()))
    write_csv(desc_csv, descriptive_rows, ["credits", "policy", "metric", "n", "mean", "sample_sd"])
    comparison_out = [
        {k: (f"{v:.12g}" if isinstance(v, float) else v) for k, v in row.items()}
        for row in comparison_rows
    ]
    write_csv(pair_csv, comparison_out, list(comparison_out[0].keys()))

    source_hashes = {policy: sorted({runs[(policy, seed, credits)]["source_hash"] for seed in SEEDS for credits in CREDITS}) for policy in POLICIES}
    report = {
        "analysis_name": "V3C DQN vs Fixed Reference vs V3D-RANDOM; paired 10-seed analysis",
        "run_count": len(runs),
        "seeds": SEEDS,
        "compute_credits": CREDITS,
        "policies": POLICIES,
        "paired_design": "Each policy is paired by the same seed and compute-credit budget; initial task-model SHA-256 equality was verified across all policies and budgets within each of the 10 seeds.",
        "metadata_audit": "Verified one source SHA-256 per policy, identical selected-dependency SHA-256 manifests, and identical test, held-out-test, scaler, and data-directory protocol metadata across all 90 runs.",
        "csv_audit_performed": not args.skip_csv_audit,
        "optimizer_update_csv_semantics": "task_optimizer_updates is a per-step increment, not a cumulative counter; run total is the sum over all 10,015 rows.",
        "csv_audit_scope": "10,015 sequential rows per run; policy/credit columns; acquired_label is audited as a class ID in 1..6 (blank/null means no label event); task_optimizer_updates is treated as a per-step increment and summed across all rows against the summary total; final remaining-resource counters are checked on the last row.",
        "metrics": "held_out_test_pooled_metrics.accuracy and macro_f1_fixed_six",
        "confidence_interval": "Unadjusted paired-t 95% CI, n=10, df=9.",
        "paired_tests": "Two-sided paired t-test and exact two-sided Wilcoxon signed-rank sign-enumeration test.",
        "holm_correction": "Separate family for each metric; 9 tests per family (3 budgets × 3 policy pairs), applied separately to paired-t p-values and Wilcoxon p-values.",
        "source_sha256_by_policy": source_hashes,
        "limitations": [
            "The 10 seeds are the paired units; conclusions are limited to this dataset, stream, pilot configuration, and evaluation protocol.",
            "V3C DQN reward uses repeated within-batch validation feedback, which the run metadata identifies as an adaptive overfitting/model-selection risk; the held-out test partition was not used for reward or policy selection.",
            "The compute-credit mapping is explicitly provisional and is not a measured hardware-compute equivalence.",
            "The random policy is uniform over feasible joint actions, not a component-wise balanced random policy.",
            "Novelty and open-set discovery are not evaluated because the corresponding state slots are fixed at zero in these pilots.",
        ],
        "artifacts": {
            "run_audit_csv": str(run_csv.relative_to(project_root)),
            "descriptive_summary_csv": str(desc_csv.relative_to(project_root)),
            "paired_comparisons_csv": str(pair_csv.relative_to(project_root)),
        },
    }
    with report_json.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    print("\nPASS: analysis completed.")
    print(f"Runs audited: {len(runs)}/90")
    print(f"Analysis script SHA-256: {script_hash}")
    print(f"Output directory: {output_dir}")
    print("Files:")
    print(f"  {run_csv.name}")
    print(f"  {desc_csv.name}")
    print(f"  {pair_csv.name}")
    print(f"  {report_json.name}")
    print("\nDescriptive summary (mean ± sample SD):")
    for row in descriptive_rows:
        print(f"  {row['credits']:>3} credits | {row['policy']:<16} | {row['metric']:<9} | {float(row['mean']):.4f} ± {float(row['sample_sd']):.4f}")
    print("\nPaired comparisons use policy_a minus policy_b. See CSV for CIs and Holm-adjusted p-values.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
