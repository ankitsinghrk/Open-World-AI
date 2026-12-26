from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

try:
    from scipy.stats import t as student_t
except Exception as exc:
    raise RuntimeError(
        "SciPy is required for independent Student-t confidence intervals."
    ) from exc


CURRENT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CURRENT_ROOT.parent
LEGACY_ROOT = PROJECT_ROOT / "open_world_ai_step8_work"
RESULTS = LEGACY_ROOT / "experiments" / "results"
OUTPUT = PROJECT_ROOT / "Open-World-AI" / "research" / "audits" / (
    "e1_e4_independent_recheck_20261222_v2_historical_ci"
)

TOL = 1e-10
T_CRIT_DF9_HISTORICAL = 2.262
T_CRIT_DF9_FULL_PRECISION = float(student_t.ppf(0.975, 9))
T_CRIT_DF9 = T_CRIT_DF9_HISTORICAL

CHECKS: list[dict] = []
DESCRIPTIVE: dict = {}
ERRORS: list[str] = []


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def num(value) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Non-finite numeric value: {value!r}")
    return result


def check(exp: str, item: str, field: str, recorded, calculated,
          tolerance: float = TOL) -> None:
    try:
        r = num(recorded)
        c = num(calculated)
        error = abs(r - c)
        status = "PASS" if error <= tolerance else "FAIL"
        CHECKS.append({
            "experiment": exp,
            "item": item,
            "field": field,
            "recorded": r,
            "calculated": c,
            "absolute_error": error,
            "tolerance": tolerance,
            "status": status,
        })
    except Exception as exc:
        CHECKS.append({
            "experiment": exp,
            "item": item,
            "field": field,
            "recorded": str(recorded),
            "calculated": str(calculated),
            "absolute_error": "",
            "tolerance": tolerance,
            "status": "FAIL",
        })
        ERRORS.append(f"{exp}/{item}/{field}: {exc}")


def flag(exp: str, item: str, field: str, passed: bool,
         detail: str = "") -> None:
    CHECKS.append({
        "experiment": exp,
        "item": item,
        "field": field,
        "recorded": detail,
        "calculated": "",
        "absolute_error": "",
        "tolerance": "",
        "status": "PASS" if passed else "FAIL",
    })


def descriptive(values: list[float]) -> dict:
    if not values:
        raise ValueError("Cannot summarize an empty set")
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "sample_sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "minimum": min(values),
        "maximum": max(values),
    }


def inferential(values: list[float]) -> dict:
    result = descriptive(values)
    n = result["n"]
    if n != 10:
        raise ValueError(f"Expected 10 observations, found {n}")
    half = T_CRIT_DF9 * result["sample_sd"] / math.sqrt(n)
    result["ci95_low"] = result["mean"] - half
    result["ci95_high"] = result["mean"] + half
    return result


def compare_stats(exp: str, item: str, recorded: dict,
                  calculated: dict, include_minmax: bool = False) -> None:
    fields = ["n", "mean", "sample_sd", "ci95_low", "ci95_high"]
    if include_minmax:
        fields += ["minimum", "maximum"]

    for field in fields:
        if field in calculated and field in recorded:
            check(exp, item, field, recorded[field], calculated[field])


def last_csv_row(path: Path) -> dict:
    rows = load_csv(path)
    if not rows:
        raise ValueError(f"Empty CSV: {path}")
    return rows[-1]


def verify_pooled_confusion_matrix(pool: dict) -> dict:
    cm = pool["confusion_matrix_labels_1_to_6"]
    if len(cm) != 6 or any(len(row) != 6 for row in cm):
        raise ValueError("Confusion matrix is not 6x6")

    total = sum(sum(int(v) for v in row) for row in cm)
    correct = sum(int(cm[i][i]) for i in range(6))
    f1_sum = 0.0

    for i in range(6):
        tp = int(cm[i][i])
        actual = sum(int(v) for v in cm[i])
        predicted = sum(int(cm[j][i]) for j in range(6))
        denominator = actual + predicted

        # Fixed six-class Macro-F1: undefined class F1 contributes zero.
        f1_sum += (2.0 * tp / denominator) if denominator else 0.0

    if total == 0:
        raise ValueError("Empty pooled confusion matrix")

    return {
        "samples": total,
        "accuracy": correct / total,
        "macro_f1": f1_sum / 6.0,
    }


def normalize_key_part(value):
    if isinstance(value, str):
        stripped = value.strip()
        try:
            return int(stripped)
        except ValueError:
            return stripped
    return value


def get_run_map(records: list[dict], key_fields: tuple[str, ...]) -> dict:
    result = {}
    for row in records:
        key = tuple(normalize_key_part(row[field]) for field in key_fields)
        if key in result:
            raise ValueError(f"Duplicate run key: {key}")
        result[key] = row
    return result


def audit_e1_crossed() -> None:
    exp = "E1_CROSSED"
    root = RESULTS / "e1_crossed_5x5_sampling42-46_training42-46"
    summary = load_json(root / "summary.json")
    rows = load_csv(root / "crossed_results.csv")
    runs = summary["runs"]

    expected_cells = {
        (s, t) for s in range(42, 47) for t in range(42, 47)
    }
    actual_cells = {
        (int(r["sampling_seed"]), int(r["training_seed"])) for r in rows
    }

    flag(exp, "design", "25_unique_seed_pairs",
         len(rows) == 25 and actual_cells == expected_cells)
    flag(exp, "design", "25_summary_run_records", len(runs) == 25)

    run_map = get_run_map(
        runs, ("sampling_seed", "training_seed")
    )

    accuracy = []
    macro = []
    matrix_accuracy = []
    matrix_macro = []

    for row in rows:
        s = int(row["sampling_seed"])
        t = int(row["training_seed"])
        key = (s, t)
        item = f"sampling_{s}_training_{t}"

        if key not in run_map:
            flag(exp, item, "summary_run_present", False)
            continue

        record = run_map[key]
        flag(
            exp, item, "selected_row_hash",
            row["selected_row_hash"] == record["selected_row_hash"]
        )

        for metric in ("pooled_future_accuracy", "pooled_future_macro_f1",
                       "pooled_future_samples"):
            check(exp, item, metric, row[metric], record[metric])

        run_dir = Path(record["output_dir"])
        metric_row = last_csv_row(run_dir / "metrics.csv")

        flag(
            exp, item, "pooled_future_evaluation_row",
            metric_row["evaluation"] == "pooled_future_batches_2_to_10"
        )
        check(exp, item, "metrics_csv_samples",
              row["pooled_future_samples"], metric_row["samples"])
        check(exp, item, "metrics_csv_accuracy",
              row["pooled_future_accuracy"], metric_row["accuracy"])
        check(exp, item, "metrics_csv_macro_f1",
              row["pooled_future_macro_f1"],
              metric_row["macro_f1_all_six_classes"])

        accuracy.append(num(row["pooled_future_accuracy"]))
        macro.append(num(row["pooled_future_macro_f1"]))

    metric_map = {
        "accuracy": ("pooled_future_accuracy", accuracy),
        "macro_f1": ("pooled_future_macro_f1", macro),
    }

    for metric, (summary_key, values) in metric_map.items():
        calc = descriptive(values)
        recorded = summary["metrics_summary"][summary_key]
        compare_stats(exp, metric, {
            "mean": recorded["mean"],
            "sample_sd": recorded["sample_sd"],
            "minimum": recorded["minimum"],
            "maximum": recorded["maximum"],
        }, calc, include_minmax=True)

    # Balanced two-factor decomposition without within-cell error.
    for metric, values in metric_map.items():
        mat = [
            [
                num(next(
                    r["pooled_future_" + (
                        "accuracy" if metric == "accuracy" else "macro_f1"
                    )]
                    for r in rows
                    if int(r["sampling_seed"]) == s
                    and int(r["training_seed"]) == t
                ))
                for t in range(42, 47)
            ]
            for s in range(42, 47)
        ]

        grand = sum(map(sum, mat)) / 25.0
        row_means = [sum(r) / 5.0 for r in mat]
        col_means = [
            sum(mat[i][j] for i in range(5)) / 5.0
            for j in range(5)
        ]

        ss_sampling = 5.0 * sum((v - grand) ** 2 for v in row_means)
        ss_training = 5.0 * sum((v - grand) ** 2 for v in col_means)
        ss_total = sum(
            (mat[i][j] - grand) ** 2
            for i in range(5) for j in range(5)
        )
        ss_interaction = ss_total - ss_sampling - ss_training

        parts = {
            "sampling_seed": ss_sampling,
            "training_seed": ss_training,
            "sampling_training_interaction": ss_interaction,
        }

        recorded = summary["factorial_decomposition"][metric]
        check(exp, metric, "grand_mean", recorded["grand_mean"], grand)
        check(exp, metric, "total_sum_of_squares",
              recorded["total_sum_of_squares"], ss_total)

        for name, value in parts.items():
            check(exp, metric, f"SS_{name}",
                  recorded["sum_of_squares"][name], value)
            calculated_share = 100.0 * value / ss_total
            check(
                exp, metric, f"share_{name}_percent",
                recorded["share_of_total_variation_percent"][name],
                calculated_share
            )

        flag(
            exp, metric, "no_within_cell_error_df",
            recorded["degrees_of_freedom"]["independent_within_cell_error"] == 0
        )


def audit_e1_randomness() -> None:
    exp = "E1_RANDOMNESS"
    root = RESULTS / "e1_randomness_decomposition"
    descriptive_output = {}

    for mode in ("selection_effect", "training_effect"):
        directory = root / mode
        summary = load_json(directory / "summary.json")
        csv_rows = load_csv(directory / "summary.csv")
        runs = summary["runs"]
        item = mode.upper()

        flag(exp, item, "10_csv_rows", len(csv_rows) == 10)
        flag(exp, item, "10_json_run_records", len(runs) == 10)

        csv_map = get_run_map(
            csv_rows, ("sampling_seed", "training_seed")
        )
        json_map = get_run_map(
            runs, ("sampling_seed", "training_seed")
        )

        flag(exp, item, "csv_json_seed_pairs_equal",
             set(csv_map) == set(json_map))

        hashes = []
        accuracies = []
        macros = []

        for key, row in csv_map.items():
            record = json_map.get(key)
            if record is None:
                flag(exp, str(key), "matching_json_record", False)
                continue

            flag(exp, str(key), "selected_row_hash",
                 row["selected_row_hash"] == record["selected_row_hash"])

            for metric in ("pooled_future_accuracy",
                           "pooled_future_macro_f1",
                           "pooled_future_samples"):
                check(exp, f"{item}_{key}", metric, row[metric], record[metric])

            run_dir = Path(record["output_dir"])
            metrics_row = last_csv_row(run_dir / "metrics.csv")

            flag(
                exp, f"{item}_{key}", "pooled_future_evaluation",
                metrics_row["evaluation"] == "pooled_future_batches_2_to_10"
            )
            check(exp, f"{item}_{key}", "metrics_csv_accuracy",
                  record["pooled_future_accuracy"], metrics_row["accuracy"])
            check(exp, f"{item}_{key}", "metrics_csv_macro_f1",
                  record["pooled_future_macro_f1"],
                  metrics_row["macro_f1_all_six_classes"])

            hashes.append(record["selected_row_hash"])
            accuracies.append(num(record["pooled_future_accuracy"]))
            macros.append(num(record["pooled_future_macro_f1"]))

        if mode == "selection_effect":
            flag(
                exp, item, "fixed_training_seed_42",
                all(int(r["training_seed"]) == 42 for r in runs)
            )
            flag(
                exp, item, "10_sampling_seeds",
                sorted(int(r["sampling_seed"]) for r in runs)
                == list(range(42, 52))
            )
            flag(exp, item, "selected_rows_vary",
                 len(set(hashes)) == 10)
        else:
            flag(
                exp, item, "fixed_sampling_seed_42",
                all(int(r["sampling_seed"]) == 42 for r in runs)
            )
            flag(
                exp, item, "10_training_seeds",
                sorted(int(r["training_seed"]) for r in runs)
                == list(range(42, 52))
            )
            flag(exp, item, "selected_rows_held_fixed",
                 len(set(hashes)) == 1)

        descriptive_output[mode] = {
            "accuracy": descriptive(accuracies),
            "macro_f1": descriptive(macros),
        }

    DESCRIPTIVE["E1_randomness_decomposition"] = descriptive_output


def audit_e2() -> dict:
    exp = "E2"
    root = RESULTS / "e2_temporal_baseline_seeds42-51"
    summary = load_json(root / "summary.json")
    rows = load_csv(root / "summary.csv")
    json_records = summary["seed_records"]

    flag(exp, "design", "10_summary_csv_rows", len(rows) == 10)
    flag(exp, "design", "10_json_seed_records", len(json_records) == 10)

    csv_map = get_run_map(rows, ("seed",))
    json_map = get_run_map(json_records, ("seed",))

    fields = [
        "static_accuracy", "static_macro_f1",
        "online_accuracy", "online_macro_f1",
        "paired_accuracy_difference_online_minus_static",
        "paired_macro_f1_difference_online_minus_static",
        "online_mean_forgetting_batches1to9",
        "static_mean_current_batch_accuracy",
        "online_mean_current_batch_accuracy",
        "static_mean_current_batch_macro_f1",
        "online_mean_current_batch_macro_f1",
    ]

    values_by_field = {field: [] for field in fields}

    for key, row in csv_map.items():
        seed = int(key[0])
        record = json_map.get(key)

        if record is None:
            flag(exp, f"seed_{seed}", "matching_json_seed", False)
            continue

        for field in fields:
            check(exp, f"seed_{seed}", f"csv_json_{field}",
                  row[field], record[field])
            values_by_field[field].append(num(row[field]))

        metrics_path = Path(record["output_dir"]) / "metrics.json"
        metrics = load_json(metrics_path)

        for strategy, key_name, acc_field, f1_field in (
            ("static", "static_final_pooled_metrics",
             "static_accuracy", "static_macro_f1"),
            ("online", "online_final_pooled_metrics",
             "online_accuracy", "online_macro_f1"),
        ):
            pool = metrics[key_name]
            calc = verify_pooled_confusion_matrix(pool)
            item = f"seed_{seed}_{strategy}_pooled"

            check(exp, item, "sample_count_json",
                  pool["samples"], calc["samples"])
            check(exp, item, "sample_count_summary",
                  pool["samples"], calc["samples"])
            check(exp, item, "accuracy_from_confusion_matrix",
                  pool["accuracy"], calc["accuracy"])
            check(exp, item, "macro_f1_from_confusion_matrix",
                  pool["macro_f1_all_six_classes_undefined_as_zero"],
                  calc["macro_f1"])

            check(exp, item, "accuracy_vs_seed_summary",
                  record[acc_field], calc["accuracy"])
            check(exp, item, "macro_f1_vs_seed_summary",
                  record[f1_field], calc["macro_f1"])

    for field, values in values_by_field.items():
        calculated = inferential(values)
        recorded = summary["outcomes"][field]
        compare_stats(exp, field, recorded, calculated)

    return csv_map


def audit_e3(e2_map: dict) -> dict:
    exp = "E3"
    root = RESULTS / "e3_fixed_reservoir_replay_seeds42-51"
    summary = load_json(root / "summary.json")
    rows = load_csv(root / "summary.csv")
    json_records = summary["seed_records"]

    flag(exp, "design", "10_summary_csv_rows", len(rows) == 10)
    flag(exp, "design", "10_json_seed_records", len(json_records) == 10)

    csv_map = get_run_map(rows, ("seed",))
    json_map = get_run_map(json_records, ("seed",))

    fields = [
        "reservoir_accuracy", "reservoir_macro_f1",
        "reservoir_mean_forgetting",
        "e2_no_replay_accuracy", "e2_no_replay_macro_f1",
        "e2_no_replay_mean_forgetting",
        "paired_accuracy_difference_replay_minus_no_replay",
        "paired_macro_f1_difference_replay_minus_no_replay",
        "paired_forgetting_difference_replay_minus_no_replay",
        "reservoir_current_batch_accuracy_mean",
        "reservoir_current_batch_macro_f1_mean",
    ]
    values_by_field = {field: [] for field in fields}

    for key, row in csv_map.items():
        seed = int(key[0])
        record = json_map.get(key)

        if record is None:
            flag(exp, f"seed_{seed}", "matching_json_seed", False)
            continue

        for field in fields:
            check(exp, f"seed_{seed}", f"csv_json_{field}",
                  row[field], record[field])
            values_by_field[field].append(num(row[field]))

        if (seed,) not in e2_map:
            flag(exp, f"seed_{seed}", "paired_E2_seed_present", False)
            continue

        e2 = e2_map[(seed,)]

        check(exp, f"seed_{seed}", "E2_reference_accuracy",
              record["e2_no_replay_accuracy"], e2["online_accuracy"])
        check(exp, f"seed_{seed}", "E2_reference_macro_f1",
              record["e2_no_replay_macro_f1"], e2["online_macro_f1"])
        check(exp, f"seed_{seed}", "E2_reference_forgetting",
              record["e2_no_replay_mean_forgetting"],
              e2["online_mean_forgetting_batches1to9"])

        check(
            exp, f"seed_{seed}", "paired_accuracy_difference_formula",
            record["paired_accuracy_difference_replay_minus_no_replay"],
            num(record["reservoir_accuracy"]) - num(e2["online_accuracy"])
        )
        check(
            exp, f"seed_{seed}", "paired_macro_f1_difference_formula",
            record["paired_macro_f1_difference_replay_minus_no_replay"],
            num(record["reservoir_macro_f1"]) - num(e2["online_macro_f1"])
        )
        check(
            exp, f"seed_{seed}", "paired_forgetting_difference_formula",
            record["paired_forgetting_difference_replay_minus_no_replay"],
            num(record["reservoir_mean_forgetting"])
            - num(e2["online_mean_forgetting_batches1to9"])
        )

        final_metric = last_csv_row(
            Path(record["output_dir"]) / "metrics.csv"
        )
        flag(
            exp, f"seed_{seed}", "pooled_all_batches_row",
            final_metric["evaluation"] == "pooled_future_batches_1_to_10"
        )
        check(exp, f"seed_{seed}", "metrics_csv_accuracy",
              record["reservoir_accuracy"], final_metric["accuracy"])
        check(exp, f"seed_{seed}", "metrics_csv_macro_f1",
              record["reservoir_macro_f1"],
              final_metric["macro_f1_all_six_classes"])

    for field, values in values_by_field.items():
        calculated = inferential(values)
        recorded = summary["outcomes"][field]
        compare_stats(exp, field, recorded, calculated)

    return csv_map


def audit_e4(e3_map: dict) -> None:
    exp = "E4"
    root = RESULTS / "e4_memory_capacity_sweep_seeds42-51"
    summary = load_json(root / "summary.json")
    rows = load_csv(root / "summary.csv")
    paired_csv = load_csv(root / "paired_comparisons_vs_capacity20.csv")

    flag(exp, "design", "40_capacity_seed_rows", len(rows) == 40)
    flag(exp, "design", "4_capacities",
         sorted({int(r["capacity"]) for r in rows}) == [10, 20, 40, 80])
    flag(exp, "design", "10_seeds_per_capacity",
         all(
             len([r for r in rows if int(r["capacity"]) == c]) == 10
             for c in (10, 20, 40, 80)
         ))

    json_records = summary["seed_records"]
    flag(exp, "design", "40_json_seed_records", len(json_records) == 40)

    csv_map = get_run_map(rows, ("capacity", "seed"))
    json_map = get_run_map(json_records, ("capacity", "seed"))

    fields = [
        "reservoir_accuracy", "reservoir_macro_f1",
        "reservoir_mean_forgetting",
        "paired_accuracy_difference_replay_minus_no_replay",
        "paired_macro_f1_difference_replay_minus_no_replay",
        "paired_forgetting_difference_replay_minus_no_replay",
    ]

    for key, row in csv_map.items():
        record = json_map.get(key)
        item = f"capacity_{key[0]}_seed_{key[1]}"

        if record is None:
            flag(exp, item, "matching_json_record", False)
            continue

        for field in fields:
            check(exp, item, f"csv_json_{field}", row[field], record[field])

    grouped = {}
    for capacity in (10, 20, 40, 80):
        group = [r for r in rows if int(r["capacity"]) == capacity]
        grouped[capacity] = group
        reported_group = next(
            item for item in summary["outcomes_by_capacity"]
            if int(item["capacity"]) == capacity
        )

        metric_mapping = (
            ("accuracy", "reservoir_accuracy"),
            ("macro_f1", "reservoir_macro_f1"),
            ("mean_forgetting", "reservoir_mean_forgetting"),
        )

        for metric, csv_field in metric_mapping:
            values = [num(r[csv_field]) for r in group]
            calculated = inferential(values)
            compare_stats(
                exp, f"capacity_{capacity}_{metric}",
                reported_group[metric], calculated
            )

        # E4 paired differences against the E2 no-replay control.
        for metric, csv_field, json_field in (
            ("accuracy_vs_E2",
             "paired_accuracy_difference_replay_minus_no_replay",
             "paired_accuracy_difference_vs_e2"),
            ("macro_f1_vs_E2",
             "paired_macro_f1_difference_replay_minus_no_replay",
             "paired_macro_f1_difference_vs_e2"),
            ("forgetting_vs_E2",
             "paired_forgetting_difference_replay_minus_no_replay",
             "paired_forgetting_difference_vs_e2"),
        ):
            values = [num(r[csv_field]) for r in group]
            compare_stats(
                exp, f"capacity_{capacity}_{metric}",
                reported_group[json_field], inferential(values)
            )

    paired_json = summary["paired_comparisons_vs_capacity20"]

    for capacity in (10, 40, 80):
        cap_map = {
            int(r["seed"]): r for r in grouped[capacity]
        }
        ref_map = {
            int(r["seed"]): r for r in grouped[20]
        }

        differences = {
            "accuracy": [],
            "macro_f1": [],
            "forgetting": [],
        }

        for seed in range(42, 52):
            a = cap_map[seed]
            b = ref_map[seed]
            differences["accuracy"].append(
                num(a["reservoir_accuracy"]) - num(b["reservoir_accuracy"])
            )
            differences["macro_f1"].append(
                num(a["reservoir_macro_f1"]) - num(b["reservoir_macro_f1"])
            )
            differences["forgetting"].append(
                num(a["reservoir_mean_forgetting"])
                - num(b["reservoir_mean_forgetting"])
            )

        item = next(
            p for p in paired_json if int(p["capacity"]) == capacity
        )
        csv_item = next(
            p for p in paired_csv if int(p["capacity"]) == capacity
        )

        mapping = (
            ("accuracy", "accuracy_difference_vs_capacity20",
             "accuracy_difference_mean"),
            ("macro_f1", "macro_f1_difference_vs_capacity20",
             "macro_f1_difference_mean"),
            ("forgetting", "forgetting_difference_vs_capacity20",
             "forgetting_difference_mean"),
        )

        for metric, json_field, csv_mean_field in mapping:
            calculated = inferential(differences[metric])
            compare_stats(
                exp, f"capacity_{capacity}_vs_20_{metric}",
                item[json_field], calculated
            )
            check(
                exp, f"capacity_{capacity}_vs_20_{metric}",
                "paired_csv_mean",
                csv_item[csv_mean_field], calculated["mean"]
            )
            check(
                exp, f"capacity_{capacity}_vs_20_{metric}",
                "paired_csv_ci_low",
                csv_item[f"{metric}_difference_ci95_low"],
                calculated["ci95_low"]
            )
            check(
                exp, f"capacity_{capacity}_vs_20_{metric}",
                "paired_csv_ci_high",
                csv_item[f"{metric}_difference_ci95_high"],
                calculated["ci95_high"]
            )

    # E3 vs E4 capacity-20 exact file reproduction.
    metric_matches = 0
    trace_matches = 0

    for seed in range(42, 52):
        e3 = e3_map[(seed,)]
        e4 = csv_map[(20, seed)]

        d3 = Path(e3["output_dir"])
        d4 = Path(e4["output_dir"])

        for filename, counter, label in (
            ("metrics.csv", "metrics", "metrics"),
            ("memory_trace.csv", "trace", "memory_trace"),
        ):
            p3 = d3 / filename
            p4 = d4 / filename

            if not p3.is_file() or not p4.is_file():
                flag(exp, f"capacity20_seed_{seed}", f"{label}_exists", False)
                continue

            equal = sha256(p3) == sha256(p4)
            flag(exp, f"capacity20_seed_{seed}", f"{label}_sha256_equal", equal)

            if label == "metrics" and equal:
                metric_matches += 1
            if label == "memory_trace" and equal:
                trace_matches += 1

    flag(exp, "capacity20_replication", "10_metrics_files_identical",
         metric_matches == 10, f"{metric_matches}/10")
    flag(exp, "capacity20_replication", "10_memory_traces_identical",
         trace_matches == 10, f"{trace_matches}/10")

    for record in summary["capacity20_replication_checks"]:
        seed = int(record["seed"])
        flag(
            exp, f"capacity20_seed_{seed}", "recorded_replication_status",
            record["status"] == "PASS"
        )
        for field in ("accuracy", "macro_f1", "mean_forgetting"):
            check(
                exp, f"capacity20_seed_{seed}",
                f"recorded_replication_{field}_difference",
                record[field], 0.0
            )


def main() -> None:
    print("E1-E4 INDEPENDENT STATISTICAL AUDIT")
    print(f"Current project: {PROJECT_ROOT / 'Open-World-AI'}")
    print(f"Legacy results:  {RESULTS}")
    print(f"Student-t critical value, df=9: {T_CRIT_DF9:.15f}")

    if not RESULTS.is_dir():
        raise FileNotFoundError(f"Legacy result directory missing: {RESULTS}")

    audit_e1_crossed()
    audit_e1_randomness()
    e2_map = audit_e2()
    e3_map = audit_e3(e2_map)
    audit_e4(e3_map)

    csv_path = OUTPUT / "e1_e4_independent_statistical_audit.csv"
    json_path = OUTPUT / "e1_e4_independent_statistical_audit_summary.json"

    columns = [
        "experiment", "item", "field", "recorded", "calculated",
        "absolute_error", "tolerance", "status",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(CHECKS)

    counts = {
        status: sum(1 for c in CHECKS if c["status"] == status)
        for status in ("PASS", "FAIL")
    }

    report = {
        "audit_name": "Independent E1-E4 raw-result statistical recheck",
        "method": {
            "independent_implementation": True,
            "original_experiment_functions_reused": False,
            "numeric_tolerance": TOL,
            "student_t_critical_df9": T_CRIT_DF9,
            "student_t_critical_df9_full_precision": T_CRIT_DF9_FULL_PRECISION,
            "historical_ci_critical_value_note": (
                "Historical reproduction uses the E2 recorded rounded value 2.262. "
                "Full-precision Student-t value is retained for sensitivity."
            ),
            "confidence_interval": "two-sided 95% Student-t, n=10, df=9",
            "sample_sd": "n-1 denominator",
            "e1_crossed_factorial": (
                "descriptive balanced two-factor decomposition; "
                "no within-cell error and no inferential F-tests"
            ),
            "macro_f1": (
                "fixed-six-class macro average; undefined class F1 contributes zero"
            ),
        },
        "checks_total": len(CHECKS),
        "checks_passed": counts["PASS"],
        "checks_failed": counts["FAIL"],
        "experiment_status": {
            name: {
                "checks": sum(1 for c in CHECKS if c["experiment"] == name),
                "failed": sum(
                    1 for c in CHECKS
                    if c["experiment"] == name and c["status"] == "FAIL"
                ),
            }
            for name in sorted({c["experiment"] for c in CHECKS})
        },
        "e1_randomness_descriptive_statistics": DESCRIPTIVE,
        "known_provenance_limitations": [
            (
                "E3 historical runner SHA-256 is recorded in the summary, "
                "but neither currently available E3 script copy matches it."
            ),
            (
                "E4's recorded E3 engine SHA-256 has the same unresolved "
                "historical-source mismatch."
            ),
            (
                "The exact capacity-20 E3/E4 metrics and memory-trace files "
                "are independently compared by SHA-256 in this audit."
            ),
            (
                "Statistical agreement does not by itself establish correctness "
                "of every historical software dependency or runtime environment."
            ),
        ],
        "error_messages": ERRORS,
        "csv_report": str(csv_path),
    }

    report["audit_status"] = (
        "PASS_WITH_KNOWN_PROVENANCE_LIMITATIONS"
        if counts["FAIL"] == 0 else "FAIL_REQUIRES_INVESTIGATION"
    )

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print("\n========== AUDIT TOTALS ==========")
    print(f"Checks:  {len(CHECKS)}")
    print(f"PASS:    {counts['PASS']}")
    print(f"FAIL:    {counts['FAIL']}")

    print("\n========== BY EXPERIMENT ==========")
    for name, values in report["experiment_status"].items():
        print(
            f"{name}: {values['checks']} checks, "
            f"{values['failed']} failures"
        )

    print("\n========== FAILED CHECKS ==========")
    failures = [c for c in CHECKS if c["status"] == "FAIL"]
    if not failures:
        print("NONE")
    else:
        for item in failures[:30]:
            print(
                f"{item['experiment']} | {item['item']} | "
                f"{item['field']} | recorded={item['recorded']} | "
                f"calculated={item['calculated']} | "
                f"error={item['absolute_error']}"
            )

    print("\n========== FINAL STATUS ==========")
    print(report["audit_status"])
    print("\nReports saved:")
    print(csv_path)
    print(json_path)


if __name__ == "__main__":
    main()
