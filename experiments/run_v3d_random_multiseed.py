from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"

SCRIPT = ROOT / "experiments" / "open_world_causal_dqn_pilot_v3d_random.py"

OUTPUT = RESULTS / "v3d_random_fullstream_validation"
LOGS = OUTPUT / "_logs"
PROGRESS = OUTPUT / "multiseed_progress.json"

EXPECTED_SOURCE_HASH = (
    "071d0dc26090b909bf8b687d840c3d55579e3cc7288164719c23b6740645cf95"
)

SEEDS = range(42, 52)
BUDGETS = (4, 40, 100)
TOTAL_STEPS = 10015

COMPUTE_COSTS = {0: 0, 1: 250, 2: 500, 3: 1000}
COMPUTE_UPDATES = {0: 0, 1: 1, 2: 2, 3: 4}

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_baseline_hashes():
    records = defaultdict(lambda: defaultdict(set))

    for path in RESULTS.rglob("pilot_summary.json"):
        try:
            s = read_json(path)
        except Exception:
            continue

        if s.get("pilot_id") != "CDQN-PILOT-01-V3C":
            continue

        policy = s.get("policy")
        if policy not in ("dqn", "fixed_reference"):
            continue

        seed = s.get("seed")
        credits = s.get("compute_credits_requested")
        model_hash = s.get("task_model_initial_state_sha256")

        if seed in SEEDS and credits in BUDGETS:
            records[(seed, credits)][policy].add(model_hash)

    baseline = {}

    for seed in SEEDS:
        for credits in BUDGETS:
            policies = records[(seed, credits)]
            dqn = policies.get("dqn", set())
            fixed = policies.get("fixed_reference", set())

            if (
                len(dqn) != 1
                or len(fixed) != 1
                or dqn != fixed
                or None in dqn
            ):
                raise RuntimeError(
                    f"V3C baseline hash preflight failed: "
                    f"seed={seed}, credits={credits}, records={dict(policies)}"
                )

            baseline[(seed, credits)] = next(iter(dqn))

    print("PASS: All 30 V3C baseline pairs have matching initial model hashes.")
    return baseline


def verify_completed_run(folder, seed, credits, baseline_hash):
    summary_path = folder / "pilot_summary.json"
    csv_path = folder / "pilot_steps.csv"

    if not summary_path.is_file() or not csv_path.is_file():
        raise RuntimeError(f"Missing summary or CSV: {folder}")

    s = read_json(summary_path)

    if s.get("pilot_id") != "CDQN-PILOT-01-V3D-RANDOM":
        raise RuntimeError(f"Incorrect pilot ID: {folder}")

    if s.get("policy") != "random_feasible":
        raise RuntimeError(f"Incorrect policy: {folder}")

    if s.get("seed") != seed:
        raise RuntimeError(f"Incorrect seed: {folder}")

    if s.get("compute_credits_requested") != credits:
        raise RuntimeError(f"Incorrect budget: {folder}")

    if s.get("steps") != TOTAL_STEPS:
        raise RuntimeError(f"Incorrect step count: {folder}")

    if s.get("status") != "completed_single_seed_exploratory_run":
        raise RuntimeError(f"Run is not a completed full-stream run: {folder}")

    if s.get("source_sha256") != EXPECTED_SOURCE_HASH:
        raise RuntimeError(f"V3D source hash mismatch: {folder}")

    if s.get("task_model_initial_state_sha256") != baseline_hash:
        raise RuntimeError(f"Initial model hash mismatch: {folder}")

    cfg = s.get("run_configuration", {})

    if (
        cfg.get("seed") != seed
        or cfg.get("compute_credits") != credits
        or cfg.get("policy") != "random_feasible"
        or cfg.get("max_steps") != 0
    ):
        raise RuntimeError(f"Run configuration mismatch: {folder}")

    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    steps = [int(r["step"]) for r in rows]

    if steps != list(range(1, TOTAL_STEPS + 1)):
        raise RuntimeError(f"Missing, duplicate or unordered steps: {folder}")

    label_count = sum(
        r["acquired_label"] not in ("", "None", "null")
        for r in rows
    )

    if label_count != s["labels_acquired"]:
        raise RuntimeError(f"Label count mismatch: {folder}")

    update_count = 0
    compute_spent = 0

    for row in rows:
        action_id = int(row["action_id"])
        tier = int(row["compute_tier"])
        label_action = int(row["label_action"])

        if not 1 <= action_id <= 24:
            raise RuntimeError(f"Invalid action ID: {folder}")

        if tier not in COMPUTE_COSTS or label_action not in (0, 1):
            raise RuntimeError(f"Invalid action component: {folder}")

        if row["memory_operation"] not in ("DISCARD", "STORE", "REPLACE"):
            raise RuntimeError(f"Invalid memory operation: {folder}")

        compute_spent += COMPUTE_COSTS[tier]
        update_count += int(row["task_optimizer_updates"])

    if compute_spent != s["compute_budget_spent"]:
        raise RuntimeError(f"Compute expenditure mismatch: {folder}")

    if update_count != s["task_optimizer_updates"]:
        raise RuntimeError(f"Optimizer update mismatch: {folder}")

    if (
        s["compute_budget_spent"] + s["compute_budget_remaining"]
        != s["compute_budget_initial"]
    ):
        raise RuntimeError(f"Compute budget accounting mismatch: {folder}")

    if (
        s["labels_acquired"] + s["label_budget_remaining"] != 100
    ):
        raise RuntimeError(f"Label budget accounting mismatch: {folder}")

    if label_count != 100 or s["label_requests_outside_learning_partition"] != 0:
        raise RuntimeError(f"Label protocol validation failed: {folder}")

    if int(rows[-1]["memory_used"]) != s["memory_final_used"]:
        raise RuntimeError(f"Final memory count mismatch: {folder}")

    return {
        "seed": seed,
        "credits": credits,
        "steps": len(rows),
        "accuracy": s["held_out_test_pooled_metrics"]["accuracy"],
        "macro_f1": s["held_out_test_pooled_metrics"]["macro_f1_fixed_six"],
        "labels": label_count,
        "optimizer_updates": update_count,
        "initial_model_hash": baseline_hash,
        "source_hash": s["source_sha256"],
    }


def save_progress(completed):
    data = {
        "pilot_id": "CDQN-PILOT-01-V3D-RANDOM",
        "source_sha256": EXPECTED_SOURCE_HASH,
        "completed_runs": completed,
    }

    temporary = PROGRESS.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(PROGRESS)


def main():
    if not SCRIPT.is_file():
        raise FileNotFoundError(SCRIPT)

    actual_hash = hashlib.sha256(SCRIPT.read_bytes()).hexdigest()

    if actual_hash != EXPECTED_SOURCE_HASH:
        raise RuntimeError(
            f"Frozen V3D source hash mismatch: {actual_hash}"
        )

    baseline_hashes = verify_baseline_hashes()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)

    completed = []
    executed = 0
    skipped = 0

    print("\n========== V3D RANDOM MULTISEED RUNNER ==========")
    print("Source SHA-256:", actual_hash)
    print("Output:", OUTPUT)

    for seed in SEEDS:
        for credits in BUDGETS:
            folder = OUTPUT / f"random_feasible_credits_{credits}_seed_{seed}"
            baseline_hash = baseline_hashes[(seed, credits)]

            if folder.exists():
                result = verify_completed_run(
                    folder, seed, credits, baseline_hash
                )
                skipped += 1
                print(
                    f"SKIP VERIFIED: seed={seed}, credits={credits}, "
                    f"Macro-F1={result['macro_f1']:.6f}"
                )

            else:
                print(
                    f"\nSTART: seed={seed}, credits={credits}",
                    flush=True
                )

                command = [
                    sys.executable,
                    str(SCRIPT),
                    "--policy", "random_feasible",
                    "--compute-credits", str(credits),
                    "--seed", str(seed),
                    "--max-steps", "0",
                    "--output-dir",
                    "experiments/results/v3d_random_fullstream_validation",
                ]

                process = subprocess.run(
                    command,
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )

                log_path = LOGS / f"seed_{seed}_credits_{credits}.log"
                log_path.write_text(
                    process.stdout
                    + "\n\n===== STDERR =====\n"
                    + process.stderr,
                    encoding="utf-8",
                )

                if process.returncode != 0:
                    print(process.stdout[-4000:])
                    print(process.stderr[-4000:])
                    raise RuntimeError(
                        f"Run failed: seed={seed}, credits={credits}. "
                        f"Inspect {log_path}"
                    )

                result = verify_completed_run(
                    folder, seed, credits, baseline_hash
                )

                executed += 1
                print(
                    f"PASS: seed={seed}, credits={credits}, "
                    f"steps={result['steps']}, "
                    f"Macro-F1={result['macro_f1']:.6f}",
                    flush=True,
                )

            completed.append(result)
            save_progress(completed)

    report_path = OUTPUT / "v3d_random_multiseed_verified.json"
    report_path.write_text(
        json.dumps(completed, indent=2),
        encoding="utf-8",
    )

    print("\n========== BATCH COMPLETE ==========")
    print("Verified runs:", len(completed))
    print("Newly executed:", executed)
    print("Previously verified and reused:", skipped)
    print("Report:", report_path)
    print("PASS: All 30 V3D-RANDOM runs verified.")


if __name__ == "__main__":
    main()
