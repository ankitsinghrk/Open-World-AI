import csv
import json
import re
import sys
import hashlib
from pathlib import Path

root = Path(sys.argv[1]).resolve()
runner = Path(sys.argv[2]).resolve()

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def number(row, key):
    value = row.get(key, "")
    return int(float(value)) if str(value).strip() else 0

def resolve_artifact(value):
    p = Path(value)
    if p.is_absolute() and p.exists():
        return p
    for candidate in (Path.cwd() / p, root / p):
        if candidate.exists():
            return candidate
    return None

if not root.is_dir():
    raise SystemExit("Results directory does not exist.")

if not runner.is_file():
    raise SystemExit("Runner source file does not exist.")

actual_runner_hash = sha256(runner).lower()

summaries = []

for path in root.rglob("summary.json"):
    match = re.search(
        r"credits_(\d+)[\\/]+seed_(\d+)_full[\\/]+summary\.json$",
        str(path),
        re.IGNORECASE
    )
    if match:
        credits, seed = map(int, match.groups())
        if credits in (4, 40, 100) and 42 <= seed <= 51:
            summaries.append((credits, seed, path))

summaries.sort(key=lambda x: (x[0], x[1]))

print("SELECTED FULL RUN SUMMARIES:", len(summaries))
print("EXPECTED:", 30)
print("CURRENT RUNNER SHA256:", actual_runner_hash)

totals = {
    "rows": 0,
    "labels": 0,
    "computes": 0,
    "updates": 0,
    "replay": 0,
}

passed_runs = 0
failed_runs = 0
runner_hashes = set()
all_failures = []

for credits, seed, summary_path in summaries:
    errors = []

    try:
        data = json.loads(summary_path.read_text(encoding="utf-8-sig"))
        step_path = resolve_artifact(data["artifacts"]["steps_csv"])

        if step_path is None:
            raise FileNotFoundError(
                f"Steps CSV not found: {data['artifacts']['steps_csv']}"
            )

        with step_path.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))

        scheduler = data.get("scheduler", {})

        expected_labels = set(
            map(int, scheduler.get("label_positions_zero_based", []))
        )
        expected_computes = set(
            map(int, scheduler.get("compute_positions_zero_based", []))
        )

        actual_labels = set()
        actual_computes = set()

        run_totals = {
            "rows": len(rows),
            "labels": 0,
            "computes": 0,
            "updates": 0,
            "replay": 0,
        }

        if len(rows) != 10015:
            errors.append(f"Expected 10015 rows, found {len(rows)}")

        required = {
            "step", "label_event", "compute_event",
            "label_action", "memory_operation", "compute_tier",
            "acquired_label", "replay_pool_size",
            "replay_pool_sample_ids", "replay_presentations",
            "task_optimizer_updates"
        }

        if rows:
            missing = required - set(rows[0])
            if missing:
                errors.append(f"Missing CSV columns: {sorted(missing)}")
        else:
            errors.append("CSV contains no data rows.")

        for index, row in enumerate(rows, start=1):
            try:
                step = number(row, "step")
                label = number(row, "label_event")
                compute = number(row, "compute_event")
                action = number(row, "label_action")
                tier = number(row, "compute_tier")
                pool = number(row, "replay_pool_size")
                replay = number(row, "replay_presentations")
                updates = number(row, "task_optimizer_updates")

                if step != index:
                    errors.append(f"Row {index}: step sequence mismatch")

                if label not in (0, 1) or compute not in (0, 1):
                    errors.append(f"Step {step}: invalid event flag")

                if label and compute:
                    errors.append(f"Step {step}: label/compute overlap")

                if label:
                    actual_labels.add(step - 1)
                    run_totals["labels"] += 1

                    if action != 1:
                        errors.append(f"Step {step}: label_action != 1")

                    if not str(row.get("acquired_label", "")).strip():
                        errors.append(f"Step {step}: acquired label missing")

                    if row.get("memory_operation") not in ("STORE", "REPLACE"):
                        errors.append(f"Step {step}: invalid label memory operation")
                else:
                    if action != 0:
                        errors.append(f"Step {step}: unscheduled label action")

                    if str(row.get("acquired_label", "")).strip():
                        errors.append(f"Step {step}: unscheduled label acquired")

                if compute:
                    actual_computes.add(step - 1)
                    run_totals["computes"] += 1

                    if tier != 1:
                        errors.append(f"Step {step}: compute tier is not 1")
                    if pool != 10:
                        errors.append(f"Step {step}: replay pool size is not 10")
                    if updates != 1:
                        errors.append(f"Step {step}: optimizer updates != 1")
                    if replay != 10:
                        errors.append(f"Step {step}: replay presentations != 10")

                    try:
                        sample_ids = json.loads(row["replay_pool_sample_ids"])
                        if len(sample_ids) != 10:
                            errors.append(
                                f"Step {step}: replay sample ID count != 10"
                            )
                    except Exception:
                        errors.append(
                            f"Step {step}: invalid replay sample ID JSON"
                        )
                else:
                    if tier != 0:
                        errors.append(f"Step {step}: unscheduled compute tier")
                    if updates != 0:
                        errors.append(f"Step {step}: update without compute event")
                    if replay != 0:
                        errors.append(f"Step {step}: replay without compute event")

                run_totals["updates"] += updates
                run_totals["replay"] += replay

            except Exception as exc:
                errors.append(
                    f"Step {index}: {type(exc).__name__}: {exc}"
                )

        if actual_labels != expected_labels:
            errors.append("Label positions differ from recorded schedule")

        if actual_computes != expected_computes:
            errors.append("Compute positions differ from recorded schedule")

        if run_totals["labels"] != 100:
            errors.append("Label-event total is not 100")

        if run_totals["computes"] != credits:
            errors.append("Compute-event total differs from credits")

        if run_totals["updates"] != credits:
            errors.append("Optimizer-update total differs from credits")

        if run_totals["replay"] != credits * 10:
            errors.append("Replay-presentation total differs from expected")

        budget = data.get("budget_condition", {})

        for field, expected in (
            ("planned_compute_events", credits),
            ("compute_events_processed", credits),
            ("planned_task_optimizer_updates", credits),
            ("completed_task_optimizer_updates", credits),
        ):
            if budget.get(field) != expected:
                errors.append(f"Summary {field} mismatch")

        provenance = data.get("data_provenance", {})
        recorded_runner = provenance.get("runner_sha256")

        if not recorded_runner:
            errors.append("Recorded runner SHA256 missing")
        else:
            runner_hashes.add(recorded_runner.lower())
            if recorded_runner.lower() != actual_runner_hash:
                errors.append("Current runner hash differs from recorded hash")

        for key in totals:
            totals[key] += run_totals[key]

        if errors:
            failed_runs += 1
            all_failures.append((credits, seed, errors))
            status = "FAIL"
        else:
            passed_runs += 1
            status = "PASS"

        print(
            f"credits={credits:3} seed={seed} "
            f"rows={run_totals['rows']} "
            f"labels={run_totals['labels']} "
            f"compute={run_totals['computes']} "
            f"updates={run_totals['updates']} "
            f"replay={run_totals['replay']} [{status}]"
        )

    except Exception as exc:
        failed_runs += 1
        all_failures.append((credits, seed, [repr(exc)]))
        print(f"credits={credits} seed={seed} [ERROR] {exc}")

print("\n========== INDEPENDENT RAW-CSV RECHECK ==========")
print("Runs found:", len(summaries))
print("Runs passed:", passed_runs)
print("Runs failed:", failed_runs)
print("Aggregate totals:", totals)
print("Recorded runner hashes:", sorted(runner_hashes))

print("\n========== FAILURES ==========")
for credits, seed, errors in all_failures:
    print(f"credits={credits}, seed={seed}")
    for error in errors[:12]:
        print(" -", error)

success = (
    len(summaries) == 30
    and passed_runs == 30
    and failed_runs == 0
    and totals == {
        "rows": 300450,
        "labels": 3000,
        "computes": 1440,
        "updates": 1440,
        "replay": 14400,
    }
    and runner_hashes == {actual_runner_hash}
)

if success:
    print("\n[PASS] All 30 raw run CSVs passed the independent checks.")
    sys.exit(0)
else:
    print("\n[NOT PASS] Investigation required.")
    sys.exit(2)
