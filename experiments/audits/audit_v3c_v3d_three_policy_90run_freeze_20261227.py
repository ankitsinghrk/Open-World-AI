from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean, stdev
from datetime import datetime, timezone
import csv, json, hashlib, math, subprocess, sys

from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve()
OUT = ROOT / "experiments/analysis/v3c_v3d_three_policy_90run_provenance_20261227"
ORIGINAL = ROOT / "experiments/analysis/v3c_v3d_three_policy_90run"
PATCHED = ROOT / "experiments/analysis/v3c_v3d_three_policy_90run_patched_validator_20261222"

if OUT.exists():
    raise SystemExit(f"REFUSING TO OVERWRITE: {OUT}")

def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()

def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def rel(path):
    return path.resolve().relative_to(ROOT).as_posix()

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def same_number(a, b, tol=1e-9):
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)

def holm(pvalues):
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m-rank) * pvalues[idx]))
        adjusted[idx] = running
    return adjusted

def deep_diff(a, b, prefix=""):
    differences = []
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            p = f"{prefix}.{key}" if prefix else str(key)
            if key not in a:
                differences.append(p)
            elif key not in b:
                differences.append(p)
            else:
                differences.extend(deep_diff(a[key], b[key], p))
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            differences.append(prefix + ".__length__")
        for i, (x, y) in enumerate(zip(a, b)):
            differences.extend(deep_diff(x, y, f"{prefix}[{i}]"))
    elif a != b:
        differences.append(prefix)
    return differences

# ---------------------------------------------------------------------
# Frozen source/dependency identities supplied by the run records.
# ---------------------------------------------------------------------

DEPENDENCIES = {
    "config.py": "167dbd9e8dbf34f43db797daaa24fb58e65e61d9f9a47cd6b66a4a2f2d3af08c",
    "experiments/open_world_budget_calibration_e5b.py": "b59473c108c60364a0874156c6ebfee9132033f134d6eaad8bc2638a86f143f6",
    "experiments/open_world_e2_temporal_baseline.py": "e9625e425847daa4f8ec164b7149e592a7a160222e32ddda087b0c14744b615b",
    "experiments/open_world_static_100_baseline_v2.py": "cea3a7f2754f84d64893fb7b50766f7c09a7471a191a79bcfaf875c0b94a46e3",
    "src/action_manager.py": "5716d36a9f5ddc1eb7853012947375fba2a9b228fbfa2d8d47b975f9d156f150",
    "src/decision_functions.py": "77f5527c1a70d9f09e4d98ef1dfc124216a5661df14b0244740551b91c71fd8c",
    "src/dqn_agent.py": "e42fad89dd8a38ad1ce185def53031b2bfca1e7a0f80cae890beb91507791685",
    "src/dqn_trainer.py": "1a53d0d4c163d0ad254780a94ab1dd30ca20301a313bd04547057c10994e6c8c",
    "src/dqn_training_loop.py": "6fcbdfa68208af094bac380eef450da3dbdc46db0a0913bdbdc0c1aba253978d",
    "src/environment/environment.py": "617f65571d96765cfb5a123f50f2035a9c98362b6f9e7a9537997d24134fcefd",
    "src/feature_extractor.py": "8ba4fdb593f4def6ca58dca9be3d8db86f3e29be0ad686c9c928eb8f85bc3b20",
    "src/hybrid_batch_trainer.py": "8b1c1b9837e0b1111e1ee01fcf78da70be2b2728cd9c23b3b05624d4c0c96cb4",
    "src/memory_manager.py": "9ec0b753059cca70569f18a0c3676f3f226fcc13576692b0947f8e38cc304047",
    "src/replay_buffer.py": "8b7de3080e52762f13e9976ef6c2904a5af87e4662fc05635f8f30973a897b59",
    "src/resource_manager.py": "1e8eabd4401d583a04201b609b3fa36dff7b9852a3ce53390495a22c80409ea1",
    "src/reward_calculator.py": "fdab1687637ad5cc7b193ebe34fbc940de420b789597961800597c209ffaecb5",
    "src/state_builder.py": "31f2272f1dd676cafa4f4c8cca64bf9f5e448fe9d0ceb0b359ca788ba6bf7ae8",
    "src/state_encoder.py": "4284f9814d3b5811094ae497a8e40e5d214990af63060fbf784e4890b0860142",
}

SOURCE_FILES = {
    "experiments/open_world_causal_dqn_pilot_v3c.py": "1f8f0edc61dd89a7a85d152958bd78537d6b7bbec42a5d2bccbc632f39c50c27",
    "experiments/open_world_causal_dqn_pilot_v3d_random.py": "071d0dc26090b909bf8b687d840c3d55579e3cc7288164719c23b6740645cf95",
    "experiments/analyze_v3c_v3d_three_policy.py": "9cec4dd2608e811d99d201705e8b2836fdb80d5e2f174ea84764e8e769bb525e",
    "experiments/run_v3d_random_multiseed.py": "a542af54251050f6d1e489fb39739dabc0102a841533559f9bdbdf471e0ed1a0",
    "experiments/create_v3d_random.py": "b9a1dc21c8c93a2c337c9269e773b8d2a1d3e9ff2725388e610aaeba8a67c642",
}

INPUT_FILES = {
    "experiments/analysis/v3c_v3d_three_policy_90run/three_policy_90_run_audit.csv": "aa168a9b3c6e24c4f407521d144e8bd65fd4ea511f2520ceb682bf8c7ddecc3d",
    "experiments/analysis/v3c_v3d_three_policy_90run/three_policy_analysis_report.json": "0fc294eb4feb20deddc6aacee86003932d1c396dab03e967ffd36e8d02bbc647",
    "experiments/analysis/v3c_v3d_three_policy_90run/three_policy_descriptive_summary.csv": "a9389e84c269f83ecfb117e8e08653e483296fa9cba1ddf7a119caf4df93d4ad",
    "experiments/analysis/v3c_v3d_three_policy_90run/three_policy_paired_comparisons.csv": "4c52bd8f5f73fb0f81e34b3a2f07bd6574a242c09636ccd6a19438bc19bd607f",
    "experiments/analysis/v3c_v3d_three_policy_90run/independent_statistical_recheck_20261222.csv": "013d392b275ddd7ebbfd59de1a1d4e20f3229b34daf05d3c3c0a6fe87f71684d",
    "experiments/analysis/v3c_v3d_three_policy_90run_patched_validator_20261222/three_policy_analysis_report.json": "74b65d8b7614696eb5de473c06ff4259e36b49b427d0ed00df48bab198ccc0d7",
    "experiments/analysis/v3c_60run_independent_audit_v1/v3c_60run_independent_audit.csv": "204f083f181ed908d67a3807955dafc04b06dd0807a8cb25006acf933ee39b05",
    "experiments/analysis/v3c_60run_independent_audit_v1/v3c_60run_independent_audit.json": "f959f00c54fad8af298d8daeb6de18448c2ec0826a2f009982c70418114a1a5e",
    "experiments/results/v3d_random_fullstream_validation/v3d_random_multiseed_verified.json": "138244be739b71d9866ae9b6196dab401efe3fd49916d22521119983ce1fea12",
    "experiments/results/v3d_random_fullstream_validation/multiseed_progress.json": "a32bb3dbc85cdf388d8728b7854e8f9f7d5addeeb554d878705d07344d674a3c",
}

print("=" * 76)
print("V3C–V3D PROVENANCE FREEZE: PREFLIGHT")
print("=" * 76)

require(len(DEPENDENCIES) == 18, "Expected exactly 18 selected dependencies.")
require(OUT.is_relative_to(ROOT), "Output path is outside repository root.")

# Verify every selected dependency against its run-recorded SHA.
dependency_actual = {}
dependency_mismatches = []

for name, expected in DEPENDENCIES.items():
    path = ROOT / name
    if not path.is_file():
        dependency_mismatches.append((name, "MISSING", expected))
        continue
    actual = sha_file(path)
    dependency_actual[name] = actual
    if actual != expected:
        dependency_mismatches.append((name, actual, expected))

if dependency_mismatches:
    print("DEPENDENCY HASH MISMATCHES:")
    for item in dependency_mismatches:
        print(item)
    raise SystemExit("Stopped: selected dependency files do not match run provenance.")

canonical_dependency = json.dumps(
    DEPENDENCIES, sort_keys=True, ensure_ascii=False, separators=(",", ":")
)
dependency_manifest_sha = sha_bytes(canonical_dependency.encode("utf-8"))
require(
    dependency_manifest_sha ==
    "f5ecc4362896532161c73073bc2d94168d73c25e3876afe37851ee9f48564065",
    "Canonical dependency-manifest hash mismatch."
)

# Verify runners, analyzer, and recorded input-artifact hashes.
for group_name, expected_group in [
    ("SOURCE", SOURCE_FILES),
    ("INPUT", INPUT_FILES),
]:
    failures = []
    for name, expected in expected_group.items():
        path = ROOT / name
        if not path.is_file():
            failures.append((name, "MISSING", expected))
            continue
        actual = sha_file(path)
        if actual != expected:
            failures.append((name, actual, expected))
    if failures:
        print(group_name, "HASH MISMATCHES:")
        for item in failures:
            print(item)
        raise SystemExit(f"Stopped: {group_name.lower()} hash verification failed.")

# The original and patched statistical CSVs must be byte-identical.
for filename in [
    "three_policy_90_run_audit.csv",
    "three_policy_descriptive_summary.csv",
    "three_policy_paired_comparisons.csv",
]:
    a = ORIGINAL / filename
    b = PATCHED / filename
    require(a.is_file() and b.is_file(), f"Missing original/patched artifact: {filename}")
    require(a.read_bytes() == b.read_bytes(), f"Original/patched CSV differs: {filename}")

# The report JSONs should differ only in the three output artifact paths.
old_report = read_json(ORIGINAL / "three_policy_analysis_report.json")
new_report = read_json(PATCHED / "three_policy_analysis_report.json")
report_diff_paths = deep_diff(old_report, new_report)
expected_report_paths = {
    "artifacts.descriptive_summary_csv",
    "artifacts.paired_comparisons_csv",
    "artifacts.run_audit_csv",
}
require(set(report_diff_paths) == expected_report_paths,
        f"Unexpected original/patched JSON differences: {report_diff_paths}")

print("PASS: 18/18 selected dependencies match their recorded hashes.")
print("PASS: Original and patched analysis CSVs are byte-identical.")
print("PASS: Report JSON differs only in three output paths.")

# ---------------------------------------------------------------------
# Reconcile the 90 run summaries and 90 full-stream CSVs.
# ---------------------------------------------------------------------

audit_path = ORIGINAL / "three_policy_90_run_audit.csv"
audit_rows = read_csv(audit_path)
require(len(audit_rows) == 90, f"Expected 90 audit rows, got {len(audit_rows)}")

policies = ["dqn", "fixed_reference", "random_feasible"]
seeds = list(range(42, 52))
credits_list = [4, 40, 100]
expected_keys = {
    (p, s, c) for p in policies for s in seeds for c in credits_list
}

found = {}
raw_metrics = {}
run_artifacts = []
source_by_policy = defaultdict(set)
initial_by_seed = defaultdict(set)
dependency_values = set()
metadata_values = defaultdict(set)
trace_counts = defaultdict(Counter)
fixed_schedules = defaultdict(dict)

total_csv_rows = 0
total_label_events = 0
total_optimizer_updates = 0
total_compute_spent = 0

DQN_VALIDATION_TEXT = (
    "Per-batch 10% stratified subset of the 80% stream pool. "
    "Macro-F1 is evaluated before and after each action; its delta "
    "contributes to DQN reward. Validation labels are not exposed to "
    "the label provider or task-learner optimizer. Repeated feedback "
    "within each batch creates adaptive overfitting/model-selection risk."
)

RANDOM_VALIDATION_TEXT = (
    "Per-batch 10% stratified subset of the 80% stream pool. "
    "Macro-F1 is evaluated before and after each action. The delta is "
    "recorded for analysis but is not used for random action selection. "
    "Validation labels are not exposed to the label provider or "
    "task-learner optimizer."
)

for record in audit_rows:
    policy = record["policy"]
    seed = int(record["seed"])
    credits = int(record["credits"])
    key = (policy, seed, credits)

    require(key in expected_keys, f"Unexpected design cell: {key}")
    require(key not in found, f"Duplicate design cell: {key}")

    summary_path = Path(record["summary_path"])
    csv_path = Path(record["csv_path"])
    if not summary_path.is_absolute():
        summary_path = ROOT / summary_path
    if not csv_path.is_absolute():
        csv_path = ROOT / csv_path

    require(summary_path.is_file(), f"Missing summary: {summary_path}")
    require(csv_path.is_file(), f"Missing run CSV: {csv_path}")

    summary = read_json(summary_path)
    require(summary["status"] == "completed_single_seed_exploratory_run",
            f"Run status mismatch: {key}")
    require(summary["policy"] == policy, f"Summary policy mismatch: {key}")
    require(int(summary["seed"]) == seed, f"Summary seed mismatch: {key}")
    require(int(summary["compute_credits_requested"]) == credits,
            f"Summary credits mismatch: {key}")
    require(int(summary["steps"]) == 10015, f"Summary steps mismatch: {key}")
    require(int(summary["labels_acquired"]) == 100, f"Label count mismatch: {key}")
    require(int(summary["task_optimizer_updates"]) == credits,
            f"Optimizer update count mismatch: {key}")
    require(int(summary["compute_budget_initial"]) == credits * 250,
            f"Initial compute proxy mismatch: {key}")
    require(int(summary["compute_budget_spent"]) == credits * 250,
            f"Spent compute proxy mismatch: {key}")
    require(int(summary["compute_credits_spent"]) == credits,
            f"Compute credits spent mismatch: {key}")
    require(int(summary["compute_budget_remaining"]) == 0,
            f"Compute budget not exhausted: {key}")
    require(int(summary["label_budget_remaining"]) == 0,
            f"Label budget not exhausted: {key}")

    expected_source = (
        SOURCE_FILES["experiments/open_world_causal_dqn_pilot_v3d_random.py"]
        if policy == "random_feasible"
        else SOURCE_FILES["experiments/open_world_causal_dqn_pilot_v3c.py"]
    )
    require(summary["source_sha256"] == expected_source,
            f"Run source hash mismatch: {key}")

    dependency = summary["selected_dependency_sha256"]
    dependency_values.add(json.dumps(
        dependency, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ))
    require(dependency == DEPENDENCIES, f"Run dependency manifest mismatch: {key}")

    model_hash = summary["task_model_initial_state_sha256"]
    initial_by_seed[seed].add(model_hash)
    source_by_policy[policy].add(summary["source_sha256"])

    # Same test/scaler/data protocol across all 90 runs.
    for field in [
        "held_out_test_protocol",
        "test_protocol",
        "scaler_protocol",
        "data_directory",
    ]:
        metadata_values[field].add(json.dumps(summary.get(field), sort_keys=True))

    metadata_values[f"validation_protocol::{policy}"].add(
        summary.get("validation_protocol", "<MISSING>")
    )

    # Reconcile final held-out metrics directly against the analysis CSV.
    pooled = summary["held_out_test_pooled_metrics"]
    metric_values = {
        "accuracy": float(pooled["accuracy"]),
        "macro_f1": float(pooled["macro_f1_fixed_six"]),
    }
    for metric, value in metric_values.items():
        require(same_number(value, record[metric], 1e-12),
                f"Raw metric differs from analysis audit CSV: {key}/{metric}")
    raw_metrics[key] = metric_values

    # Audit every row in the 10,015-step trace.
    counts = Counter()
    last_row = None
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required_columns = {
            "policy", "compute_credits", "step", "acquired_label",
            "task_optimizer_updates", "reward", "dqn_loss",
            "utility_before_macro_f1", "utility_after_macro_f1",
            "utility_delta", "labels_remaining", "compute_remaining",
        }
        require(required_columns.issubset(set(reader.fieldnames or [])),
                f"Required trace columns missing: {key}")

        for row_number, row in enumerate(reader, start=1):
            counts["rows"] += 1
            require(int(row["step"]) == row_number,
                    f"Non-sequential step in {key}: row {row_number}")
            require(row["policy"] == policy, f"CSV policy mismatch: {key}")
            require(int(row["compute_credits"]) == credits,
                    f"CSV credits mismatch: {key}")

            if row["acquired_label"].strip():
                label = int(float(row["acquired_label"]))
                require(1 <= label <= 6, f"Invalid acquired class ID: {key}")
                counts["labels"] += 1

            update_text = row["task_optimizer_updates"].strip()
            if update_text:
                counts["updates"] += int(float(update_text))

            for field in [
                "utility_before_macro_f1",
                "utility_after_macro_f1",
                "utility_delta",
            ]:
                require(row[field].strip() != "",
                        f"Missing validation trace value {field}: {key}")

            if row["reward"].strip():
                float(row["reward"])
                counts["reward_nonblank"] += 1

            if row["dqn_loss"].strip():
                float(row["dqn_loss"])
                counts["dqn_loss_nonblank"] += 1

            last_row = row

    require(counts["rows"] == 10015, f"Wrong trace row count: {key}")
    require(counts["labels"] == 100, f"Wrong CSV label count: {key}")
    require(counts["updates"] == credits, f"Wrong CSV update sum: {key}")
    require(last_row is not None, f"Empty trace: {key}")
    require(int(float(last_row["labels_remaining"])) == 0,
            f"Final label counter not zero: {key}")
    require(int(float(last_row["compute_remaining"])) == 0,
            f"Final compute counter not zero: {key}")

    trace_counts[policy].update(counts)
    total_csv_rows += counts["rows"]
    total_label_events += counts["labels"]
    total_optimizer_updates += counts["updates"]
    total_compute_spent += credits * 250

    # Retain hashes for every raw summary and per-step CSV.
    run_artifacts.append({
        "policy": policy,
        "seed": seed,
        "credits": credits,
        "summary_path": rel(summary_path),
        "summary_sha256": sha_file(summary_path),
        "csv_path": rel(csv_path),
        "csv_sha256": sha_file(csv_path),
        "source_sha256": summary["source_sha256"],
        "initial_task_model_sha256": model_hash,
    })

    # Verify fixed-reference schedules.
    if policy == "fixed_reference":
        schedule = summary["fixed_reference_schedule"]
        schedule_text = json.dumps(
            schedule, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        )
        schedule_hash = sha_bytes(schedule_text.encode("utf-8"))
        fixed_schedules[credits][seed] = schedule_hash

        require(len(schedule["label_positions_zero_based"]) == 100,
                f"Fixed schedule label event count mismatch: {key}")
        require(len(schedule["compute_positions_zero_based"]) == credits,
                f"Fixed schedule compute event count mismatch: {key}")
        require(schedule["warmup_complete_after_step"] == 902,
                f"Fixed schedule warm-up mismatch: {key}")
        require(schedule["tier"] == 1 and schedule["tier_cost"] == 250,
                f"Fixed schedule tier mismatch: {key}")
        require(schedule["optimizer_updates_per_event"] == 1,
                f"Fixed schedule update mapping mismatch: {key}")
        require(schedule["initial_compute_budget"] == credits * 250,
                f"Fixed schedule initial budget mismatch: {key}")
        require(schedule["label_compute_overlap_count"] == 0,
                f"Fixed schedule label/compute collision: {key}")
        require(schedule["replay_pool_size_at_compute_events"] == 10,
                f"Fixed schedule replay pool mismatch: {key}")
        require(schedule["scheduler_version"] ==
                "fixed_collision_free_after_memory_warmup_v0.2",
                f"Unexpected scheduler version: {key}")

    found[key] = summary

require(set(found) == expected_keys,
        f"Missing design cells: {sorted(expected_keys - set(found))}")
require(len(found) == 90, "90-run reconciliation count mismatch.")
require(total_csv_rows == 901350, "Total trace row count mismatch.")
require(total_label_events == 9000, "Total acquired-label count mismatch.")
require(total_optimizer_updates == 4320, "Total optimizer-update count mismatch.")
require(total_compute_spent == 1080000, "Total compute proxy spend mismatch.")

for seed in seeds:
    require(len(initial_by_seed[seed]) == 1,
            f"Initial task-model hash mismatch across policies/budgets: seed={seed}")

for policy in policies:
    require(len(source_by_policy[policy]) == 1,
            f"Multiple source hashes within policy {policy}")

require(len(dependency_values) == 1,
        "Selected dependency manifest differs among run summaries.")

for field in ["held_out_test_protocol", "test_protocol",
              "scaler_protocol", "data_directory"]:
    require(len(metadata_values[field]) == 1,
            f"Protocol field differs across runs: {field}")

for credits in credits_list:
    require(len(fixed_schedules[credits]) == 10,
            f"Fixed schedule count mismatch for budget {credits}")
    require(len(set(fixed_schedules[credits].values())) == 1,
            f"Fixed schedule differs across seeds for budget {credits}")

# Explicitly identify and retain the fixed-reference metadata defect.
dqn_validation = next(iter(metadata_values["validation_protocol::dqn"]))
fixed_validation = next(iter(metadata_values["validation_protocol::fixed_reference"]))
random_validation = next(iter(metadata_values["validation_protocol::random_feasible"]))

require(dqn_validation == DQN_VALIDATION_TEXT,
        "Unexpected DQN validation metadata.")
require(fixed_validation == DQN_VALIDATION_TEXT,
        "Fixed-reference metadata no longer matches the observed known defect.")
require(random_validation == RANDOM_VALIDATION_TEXT,
        "Unexpected random-policy validation metadata.")

# Trace evidence: DQN receives reward; fixed and random do not.
require(trace_counts["dqn"]["reward_nonblank"] == 300450,
        "Unexpected DQN reward trace population.")
require(trace_counts["fixed_reference"]["reward_nonblank"] == 0,
        "Fixed-reference reward trace is not fully blank.")
require(trace_counts["random_feasible"]["reward_nonblank"] == 0,
        "Random-policy reward trace is not fully blank.")
require(trace_counts["fixed_reference"]["dqn_loss_nonblank"] == 0,
        "Fixed-reference unexpectedly has DQN loss values.")
require(trace_counts["random_feasible"]["dqn_loss_nonblank"] == 0,
        "Random policy unexpectedly has DQN loss values.")
require(trace_counts["dqn"]["dqn_loss_nonblank"] == 299520,
        "Unexpected DQN loss trace count.")

# ---------------------------------------------------------------------
# Recompute paired statistics from the 90 raw pilot summaries.
# ---------------------------------------------------------------------

print("\nRecomputing paired statistics from raw summary JSON files...")
print("SciPy version:", stats.__version__ if hasattr(stats, "__version__") else "see scipy module")

pairs = [
    ("dqn", "fixed_reference"),
    ("dqn", "random_feasible"),
    ("fixed_reference", "random_feasible"),
]

results = []
for metric in ["accuracy", "macro_f1"]:
    for credits in credits_list:
        for policy_a, policy_b in pairs:
            a = [raw_metrics[(policy_a, seed, credits)][metric] for seed in seeds]
            b = [raw_metrics[(policy_b, seed, credits)][metric] for seed in seeds]
            differences = [x-y for x, y in zip(a, b)]

            n = len(differences)
            m = mean(differences)
            sd = stdev(differences)
            se = sd / math.sqrt(n)
            tcrit = float(stats.t.ppf(0.975, df=n-1))
            t_result = stats.ttest_rel(a, b, alternative="two-sided")
            w_result = stats.wilcoxon(
                a, b, alternative="two-sided",
                zero_method="wilcox", method="exact"
            )

            results.append({
                "metric": metric,
                "credits": credits,
                "policy_a": policy_a,
                "policy_b": policy_b,
                "n_pairs": n,
                "mean_paired_difference": m,
                "sd_paired_difference": sd,
                "ci95_low_unadjusted_paired_t": m-tcrit*se,
                "ci95_high_unadjusted_paired_t": m+tcrit*se,
                "paired_t_statistic": float(t_result.statistic),
                "paired_t_p": float(t_result.pvalue),
                "wilcoxon_exact_two_sided_p": float(w_result.pvalue),
            })

for metric in ["accuracy", "macro_f1"]:
    indices = [i for i, r in enumerate(results) if r["metric"] == metric]
    t9 = holm([results[i]["paired_t_p"] for i in indices])
    w9 = holm([results[i]["wilcoxon_exact_two_sided_p"] for i in indices])
    for j, i in enumerate(indices):
        results[i]["t_holm_9"] = t9[j]
        results[i]["w_holm_9"] = w9[j]

t18 = holm([r["paired_t_p"] for r in results])
w18 = holm([r["wilcoxon_exact_two_sided_p"] for r in results])
for i, r in enumerate(results):
    r["t_holm_18"] = t18[i]
    r["w_holm_18"] = w18[i]

# Compare recomputation with both historical comparison files.
old_pairs = read_csv(ORIGINAL / "three_policy_paired_comparisons.csv")
independent = read_csv(ORIGINAL / "independent_statistical_recheck_20261222.csv")
require(len(old_pairs) == 18, "Historical paired-comparison CSV does not have 18 rows.")
require(len(independent) == 18, "Independent recheck CSV does not have 18 rows.")

old_lookup = {
    (r["metric"], int(r["credits"]), r["policy_a"], r["policy_b"]): r
    for r in old_pairs
}
ind_lookup = {
    (r["metric"], int(r["credits"]), r["policy_a"], r["policy_b"]): r
    for r in independent
}

comparisons = {
    "mean_paired_difference": "mean_paired_difference",
    "sd_paired_difference": "sd_paired_difference",
    "paired_t_statistic": "paired_t_statistic",
    "paired_t_p": "paired_t_p",
    "wilcoxon_exact_two_sided_p": "wilcoxon_exact_two_sided_p",
    "t_holm_9": "paired_t_p_holm_within_metric_family_9",
    "w_holm_9": "wilcoxon_p_holm_within_metric_family_9",
}

for result in results:
    key = (
        result["metric"], result["credits"],
        result["policy_a"], result["policy_b"]
    )
    require(key in old_lookup and key in ind_lookup,
            f"Missing statistical row: {key}")
    for local, source_col in comparisons.items():
        require(same_number(result[local], old_lookup[key][source_col], 1e-8),
                f"Recomputed/original comparison mismatch: {key}/{local}")
    for local in ["paired_t_p", "wilcoxon_exact_two_sided_p",
                  "t_holm_9", "w_holm_9", "t_holm_18", "w_holm_18"]:
        source_col = {
            "paired_t_p": "paired_t_p",
            "wilcoxon_exact_two_sided_p": "wilcoxon_exact_two_sided_p",
            "t_holm_9": "t_holm_9",
            "w_holm_9": "w_holm_9",
            "t_holm_18": "t_holm_18",
            "w_holm_18": "w_holm_18",
        }[local]
        require(same_number(result[local], ind_lookup[key][source_col], 1e-8),
                f"Recomputed/independent recheck mismatch: {key}/{local}")

# ---------------------------------------------------------------------
# Capture Git context and create the new evidence bundle.
# ---------------------------------------------------------------------

def git_output(args):
    p = subprocess.run(
        ["git", *args], cwd=ROOT, text=True,
        capture_output=True, check=False
    )
    return p.stdout.strip() if p.returncode == 0 else None

git_branch = git_output(["branch", "--show-current"])
git_head = git_output(["rev-parse", "HEAD"])

tracking_paths = [
    "experiments/open_world_causal_dqn_pilot_v3c.py",
    "experiments/open_world_causal_dqn_pilot_v3d_random.py",
    "experiments/analyze_v3c_v3d_three_policy.py",
    "experiments/analysis/v3c_v3d_three_policy_90run/three_policy_90_run_audit.csv",
]

git_tracking = {}
for path in tracking_paths:
    git_tracking[path] = bool(git_output(["ls-files", "--error-unmatch", path]))

OUT.mkdir(parents=True, exist_ok=False)

# Write a new independently reproducible paired-statistics CSV.
statistics_path = OUT / "paired_statistics_recomputed_from_raw_summaries_20261227.csv"
stat_fields = [
    "metric", "credits", "policy_a", "policy_b", "n_pairs",
    "mean_paired_difference", "sd_paired_difference",
    "ci95_low_unadjusted_paired_t", "ci95_high_unadjusted_paired_t",
    "paired_t_statistic", "paired_t_p",
    "wilcoxon_exact_two_sided_p",
    "t_holm_9", "w_holm_9", "t_holm_18", "w_holm_18",
]
with statistics_path.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=stat_fields)
    writer.writeheader()
    for r in results:
        writer.writerow({k: r[k] for k in stat_fields})

# Build complete SHA-256 inventory. It includes each of the 180 run
# artifacts, all 18 dependencies, code sources and supporting analyses.
inventory = {}

def inventory_add(path):
    path = path.resolve()
    name = rel(path)
    digest = sha_file(path)
    if name in inventory:
        require(inventory[name] == digest, f"Inventory hash conflict: {name}")
    inventory[name] = digest

for name in DEPENDENCIES:
    inventory_add(ROOT / name)
for name in SOURCE_FILES:
    inventory_add(ROOT / name)
for name in INPUT_FILES:
    inventory_add(ROOT / name)
for item in run_artifacts:
    inventory_add(ROOT / item["summary_path"])
    inventory_add(ROOT / item["csv_path"])
inventory_add(SCRIPT)
inventory_add(statistics_path)

# ---------------------------------------------------------------------
# Compose provenance addendum.
# ---------------------------------------------------------------------

min_t18 = min(r["t_holm_18"] for r in results)
min_w18 = min(r["w_holm_18"] for r in results)

sensitivity_rows = [
    r for r in results
    if r["metric"] == "accuracy"
    and r["credits"] == 40
    and r["policy_a"] == "dqn"
    and r["policy_b"] == "fixed_reference"
]
sensitivity = sensitivity_rows[0]

addendum = f"""# V3C–V3D Three-Policy, 90-Run Provenance and Statistical Audit

**Freeze date:** 2026-12-27  
**Evidence status:** `EXPLORATORY_REPRODUCED_AUDIT_WITH_KNOWN_METADATA_DEFECT`  
**Repository branch:** `{git_branch}`  
**Git HEAD at audit:** `{git_head}`

## 1. Scope

This addendum records a post-run integrity, provenance and statistical recheck of the V3C DQN, fixed-reference and V3D random-feasible comparison.

The design contains three policies, three task-compute budgets (4, 40 and 100 credits), and ten paired seeds (42–51): 90 full-stream runs in total. Every run has 10,015 sequential steps and is marked `completed_single_seed_exploratory_run`.

The audit reconciled all 90 summary JSON files with their corresponding 90 per-step CSV files. The complete trace inventory contains 901,350 rows, 9,000 label-acquisition events and 4,320 task-learner optimizer updates.

## 2. Run integrity and pairing

All 90 policy/seed/budget cells are present exactly once. There are no missing or duplicate design cells.

For each seed, the initial task-model SHA-256 is identical across all three policies and all three budgets. The 90 summaries also contain one common selected-dependency manifest.

- Selected dependencies: 18 files.
- Canonical selected-dependency manifest SHA-256: `{dependency_manifest_sha}`.
- Current on-disk dependency files: 18/18 match their run-recorded hashes.
- V3C DQN and fixed-reference runner SHA-256: `{SOURCE_FILES['experiments/open_world_causal_dqn_pilot_v3c.py']}`.
- V3D random-feasible runner SHA-256: `{SOURCE_FILES['experiments/open_world_causal_dqn_pilot_v3d_random.py']}`.
- Analysis runner SHA-256: `{SOURCE_FILES['experiments/analyze_v3c_v3d_three_policy.py']}`.

The held-out test protocol, test protocol, scaler protocol and data-directory string are consistent across all 90 summaries. The split code uses a seed-derived stratified split: 20% per batch is held out for final testing; 10% of the remaining 80% stream pool is used as validation. The scaler is fitted on the Batch-1 learning partition and frozen across batches.

**Scope limitation:** a common data-directory string and matching code-dependency hashes do not prove that the raw dataset bytes were identical historically. Per-run raw dataset-content hashes were not found in the inspected run summaries.

## 3. Policy definitions and validation-feedback distinction

### DQN

The DQN policy selects among feasible actions using its controller. The per-action validation Macro-F1 change is used in the reward calculation and is also appended to the DQN history supplied to its next state. The reward is stored in DQN experience and used for controller training.

### Fixed-reference

The fixed-reference policy uses the predeclared deterministic E5B-style event schedule. It does not learn a policy from validation feedback. Its action selection is schedule-based.

### Random-feasible

The random-feasible policy samples uniformly from the currently feasible joint-action indices. Its validation change is recorded but is not used for random action selection.

All three policies record validation metrics. Only DQN uses validation change as a learning signal.

## 4. Confirmed historical metadata defect

The 30 fixed-reference summaries contain the same `validation_protocol` description as DQN, including the statement that validation Macro-F1 change contributes to DQN reward. This is incorrect for fixed-reference.

The source-controlled behavior and traces establish the distinction:

- Fixed-reference action selection uses `build_fixed_reference_action()` and its deterministic schedule.
- DQN reward calculation is inside the DQN policy branch.
- All 300,450 fixed-reference `reward` trace cells are blank.
- All 300,450 random-feasible `reward` trace cells are blank.
- All 300,450 DQN `reward` trace cells are populated.
- DQN loss is populated in 299,520 DQN rows and in zero fixed-reference or random-feasible rows.

The fixed-reference metadata defect is documented here rather than silently editing historical summaries. The raw files remain unchanged.

## 5. Reward and resource accounting

The V1 reward is:

\\[
R_t = (U_{{t+1}}-U_t)-C_t
\\]

where utility is validation Macro-F1 and:

\\[
C_t = \\lambda_L c_L \\ell_t
      + \\lambda_M c_M(\\mu_t)
      + \\lambda_C C_C(c_t)
\\]

The recorded V3C weights are label `0.01`, memory `0.001`, and compute `0.0001`. The configuration defines label cost 1; memory operation costs DISCARD 0, STORE 1 and REPLACE 1; compute-tier costs 0, 250, 500 and 1,000.

The requested credits map to task-compute proxy budgets of 1,000, 10,000 and 25,000 units. Each completed run consumes its requested task-learner optimizer updates. This mapping is a provisional pilot assumption, not a measured equivalence in FLOPs, energy or hardware runtime. DQN controller optimisation, state construction and evaluator work are not debited from this task-compute budget.

## 6. Fixed-reference schedule

All ten fixed-reference runs within each budget share the same recorded schedule:

| Credits | Compute events | Initial proxy budget | Canonical schedule SHA-256 |
|---:|---:|---:|---|
| 4 | 4 | 1,000 | `bb98767381527919b245fc5fd9b84e89ecaff0955a59a1f4f685a656c11b2c50` |
| 40 | 40 | 10,000 | `020f2f7ba5abb319eb0d3d45067b2154683440a8ac5966381b820d5c07e87490` |
| 100 | 100 | 25,000 | `7e55e54f707fc64a60040517a262ae3e9f40e5230e212aac43671e9d96707c08` |

The schedule version is `fixed_collision_free_after_memory_warmup_v0.2`. Compute events begin after the recorded warm-up completion at step 902, use tier 1 with one optimizer update per event, and have zero label/compute overlaps. The recorded replay-pool size at compute events is 10.

## 7. Held-out evaluation

Pooled held-out accuracy and fixed-six-class Macro-F1 are read directly from each run's `held_out_test_pooled_metrics`. Those 90 raw summary values match the corresponding analysis-audit CSV values with no mismatches.

The source evaluates the held-out test partitions after stream training. The test metrics are not used in reward, policy selection or model selection. This separation does not remove the distinct adaptive-overfitting risk from repeated use of the validation partition by DQN.

## 8. Statistical reanalysis

The paired unit is the seed; each comparison uses 10 paired observations. The two metrics are held-out pooled accuracy and fixed-six-class Macro-F1. At each budget, the three pairwise contrasts are DQN minus fixed-reference, DQN minus random-feasible, and fixed-reference minus random-feasible: 18 total comparisons.

The audit script recomputes paired t-tests, exact two-sided Wilcoxon signed-rank tests and unadjusted paired-t 95% confidence intervals directly from the 90 raw summaries. Recomputed p-values and Holm adjustments match all 18 rows of the previously recorded independent statistical recheck and the original paired-comparison CSV within numerical tolerance.

No V3C–V3D-specific frozen protocol was located that predeclares one metric as primary or specifies the 9-test rather than 18-test multiplicity family. Therefore the conservative 18-comparison Holm family is used for the main interpretation; 9-test within-metric adjustments are retained as sensitivity results, not as a predeclared confirmatory analysis.

- Smallest paired-t Holm-adjusted p-value across the 18 tests: {min_t18:.12g}.
- Smallest Wilcoxon Holm-adjusted p-value across the 18 tests: {min_w18:.12g}.
- No pairwise comparison is below 0.05 under either 18-test Holm adjustment.
- Under the 9-test-per-metric sensitivity analysis, DQN minus fixed-reference at 40 credits on accuracy has paired-t Holm p = {sensitivity['t_holm_9']:.12g}, but Wilcoxon Holm p = {sensitivity['w_holm_9']:.12g}. This is not consistent significance across both tests and does not survive the 18-test family correction.

The paired-t confidence intervals are unadjusted for multiplicity. A non-significant result does not establish equivalence, absence of an effect or policy interchangeability.

## 9. Other limitations

1. Ten seeds provide limited precision; inference is restricted to this dataset, stream, implementation and protocol.
2. Repeated within-batch validation feedback is used by DQN as a reward and state-history signal, creating adaptive overfitting/model-selection risk.
3. Only six known classes are evaluated. Novelty is fixed at zero; open-set recognition and novel-class discovery are not evaluated.
4. Memory capacity is ten records, not a byte-level or RAM budget. REPLACE uses a fixed victim rule rather than a learned memory-victim choice.
5. Compute credits are a task-learner proxy budget; DQN-controller and evaluator costs are outside that budget.
6. The fixed-reference validation metadata defect described above remains in the historical summaries by design; this addendum is the corrective record.
7. The previous independent statistical recheck's generating source file was not located in the searched `experiments/` and `research/` locations. This bundle preserves a new audit script for future reproduction of the statistical recomputation.

## 10. Original versus patched analysis report

The original and patched-validator versions have byte-identical run-audit, descriptive-summary and paired-comparison CSVs. Their JSON reports differ only in the three paths pointing to those CSV artifacts. No statistical result changed.

## 11. Evidence files and integrity

This bundle contains:

- `paired_statistics_recomputed_from_raw_summaries_20261227.csv`: all 18 re-computed comparisons, with both Holm-9 and Holm-18 adjustments.
- `bundle_manifest.json`: input artifact hashes, all 180 raw run artifact hashes, dependency hashes, source identities, checks and Git context.
- `SHA256SUMS.txt`: checksum inventory for the audit script, addendum, recomputed table, 180 run artifacts, 18 dependencies and supporting artifacts.
- `BUNDLE_MANIFEST_SHA256.txt`: detached checksum for the bundle manifest.

The checksum inventory does not self-list. The bundle manifest is covered by its detached checksum sidecar.

## 12. Git status

At audit time the repository was on branch `{git_branch}` at HEAD `{git_head}`. The V3C/V3D runner scripts and analysis artifacts were reported as untracked in the working tree. This evidence bundle is therefore a verified worktree artifact set, not yet a Git commit. No unrelated files are staged or committed by this procedure.
"""

addendum_path = OUT / "V3C_V3D_90_RUN_PROVENANCE_ADDENDUM.md"
addendum_path.write_text(addendum, encoding="utf-8")

# Include all audited artifacts in the checksum inventory.
inventory_add(addendum_path)

sums_path = OUT / "SHA256SUMS.txt"
sums_text = "".join(
    f"{digest}  {path}\n"
    for path, digest in sorted(inventory.items())
)
sums_path.write_text(sums_text, encoding="utf-8")

# Detached inventory hash: manifest itself is intentionally excluded
# from SHA256SUMS to avoid a circular self-hash.
sums_hash = sha_file(sums_path)

# Capture current Git tracked/untracked state for the bundle record.
status = git_output(["status", "--short"]) or ""

manifest = {
    "bundle_name": "V3C-V3D three-policy 90-run provenance freeze",
    "bundle_version": "1.0",
    "freeze_date": "2026-12-27",
    "evidence_status": "EXPLORATORY_REPRODUCED_AUDIT_WITH_KNOWN_METADATA_DEFECT",
    "repository": {
        "branch": git_branch,
        "head": git_head,
        "relevant_paths_tracked": git_tracking,
        "git_status_short": status.splitlines(),
    },
    "audit_script": {
        "path": rel(SCRIPT),
        "sha256": sha_file(SCRIPT),
    },
    "design": {
        "policies": policies,
        "seeds": seeds,
        "credits": credits_list,
        "runs": len(run_artifacts),
        "steps_per_run": 10015,
        "total_trace_rows": total_csv_rows,
        "total_label_events": total_label_events,
        "total_optimizer_updates": total_optimizer_updates,
        "total_task_compute_proxy_units_spent": total_compute_spent,
    },
    "selected_dependency_manifest": {
        "canonical_sha256": dependency_manifest_sha,
        "dependency_count": len(DEPENDENCIES),
        "recorded_hashes": DEPENDENCIES,
        "current_file_hashes": dependency_actual,
        "all_match": True,
    },
    "source_files": SOURCE_FILES,
    "input_artifacts": INPUT_FILES,
    "raw_run_artifacts": run_artifacts,
    "fixed_reference_schedule_hashes": {
        str(credits): next(iter(set(fixed_schedules[credits].values())))
        for credits in credits_list
    },
    "policy_trace_counts": {
        policy: dict(counts) for policy, counts in trace_counts.items()
    },
    "metadata_finding": {
        "fixed_reference_validation_metadata_is_mislabeled": True,
        "fixed_reference_validation_text_matches_dqn": fixed_validation == dqn_validation,
        "fixed_reference_reward_trace_nonblank": trace_counts["fixed_reference"]["reward_nonblank"],
        "random_feasible_reward_trace_nonblank": trace_counts["random_feasible"]["reward_nonblank"],
        "dqn_reward_trace_nonblank": trace_counts["dqn"]["reward_nonblank"],
    },
    "statistics": {
        "method": "Paired t-test, exact two-sided Wilcoxon signed-rank test, unadjusted paired-t 95% CI",
        "paired_seed_count": 10,
        "comparison_count": 18,
        "holm_9_within_each_metric": True,
        "holm_18_across_both_metrics": True,
        "minimum_t_holm_18": min_t18,
        "minimum_wilcoxon_holm_18": min_w18,
        "all_recomputed_rows_match_original_and_recheck": True,
        "recomputed_rows": results,
    },
    "outputs": {
        "addendum": {
            "path": rel(addendum_path),
            "sha256": sha_file(addendum_path),
        },
        "recomputed_statistics_csv": {
            "path": rel(statistics_path),
            "sha256": sha_file(statistics_path),
        },
        "sha256_inventory": {
            "path": rel(sums_path),
            "sha256": sums_hash,
            "entry_count": len(inventory),
            "self_hash_excluded": True,
        },
    },
    "inventory_scope": {
        "raw_run_summaries_and_csvs": 180,
        "selected_dependencies": 18,
        "supporting_inputs_and_sources_included": True,
        "bundle_manifest_self_hash_excluded_from_sha256_inventory": True,
    },
    "notes": [
        "All source/input hash checks passed before this bundle was written.",
        "Original run summaries, raw run CSVs and historical reports were not modified.",
        "No experiments were run or rerun.",
        "A detached sidecar stores the bundle manifest SHA-256.",
    ],
}

manifest_path = OUT / "bundle_manifest.json"
manifest_path.write_text(
    json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
    encoding="utf-8"
)

manifest_hash = sha_file(manifest_path)
sidecar = OUT / "BUNDLE_MANIFEST_SHA256.txt"
sidecar.write_text(
    f"{manifest_hash}  bundle_manifest.json\n",
    encoding="utf-8"
)

# Final verify all files just written.
require(sha_file(addendum_path) == manifest["outputs"]["addendum"]["sha256"],
        "Addendum post-write hash mismatch.")
require(sha_file(statistics_path) == manifest["outputs"]["recomputed_statistics_csv"]["sha256"],
        "Statistics CSV post-write hash mismatch.")
require(sha_file(sums_path) == sums_hash, "SHA256SUMS post-write hash mismatch.")
require(sha_file(manifest_path) == manifest_hash, "Manifest post-write hash mismatch.")
require(sha_file(sidecar) == sha_bytes(
    f"{manifest_hash}  bundle_manifest.json\n".encode("utf-8")
), "Manifest sidecar verification failed.")

print("\n" + "=" * 76)
print("V3C–V3D 90-RUN PROVENANCE BUNDLE CREATED")
print("=" * 76)
print("PASS: 18/18 dependency files match run-recorded hashes")
print("PASS: 90/90 raw summary and CSV pairs reconciled")
print("PASS: 901,350 sequential trace rows")
print("PASS: 9,000 acquired labels")
print("PASS: 4,320 task optimizer updates")
print("PASS: 180 raw run artifacts individually hashed")
print("PASS: 18/18 paired comparisons match original and independent recheck")
print("PASS: original/patched statistical CSVs byte-identical")
print("PASS: fixed-reference schedule consistent across seeds per budget")
print("PASS: fixed-reference metadata defect explicitly documented")

print("\nOutput directory:", rel(OUT))
print("Addendum SHA256:", sha_file(addendum_path))
print("Recomputed statistics SHA256:", sha_file(statistics_path))
print("SHA256SUMS entries:", len(inventory))
print("SHA256SUMS SHA256:", sums_hash)
print("Bundle manifest SHA256:", manifest_hash)
print("Manifest sidecar:", rel(sidecar))
print("\n[PROVENANCE FREEZE COMPLETE — NO EXPERIMENTS RERUN]")
