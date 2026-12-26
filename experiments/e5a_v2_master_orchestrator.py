#!/usr/bin/env python3
"""Sequential, fail-closed orchestrator for E5A V2 confirmatory runs 1-60.

Safety properties:
- Does not modify the frozen protocol, schedule, execution lock, runner, or dependencies.
- Re-audits every already-published run with the independent V2 auditor before resuming.
- Re-audits every already-completed pair before starting new work.
- Uses the frozen lock module for a read-only preflight before every new run.
- Runs one experiment at a time, then the individual audit; after the second arm,
  runs the paired audit before proceeding to the next pair.
- Stops on any failed command, failed audit, unexpected output directory, or active
  reservation. It never deletes or overwrites experiment artifacts.
- Writes its own logs/reports under research/audits, separate from experiment outputs.

Run first with --plan-only. The normal invocation executes all remaining scheduled runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ORCHESTRATOR_VERSION = "1.0.0"
AUDITOR_REL = Path("experiments/e5a_v2_independent_artifact_auditor_v2.py")
RUNNER_REL = Path("experiments/open_world_progress_state_e5a_confirmatory_v1.py")
LOCK_MODULE_REL = Path("experiments/e5a_v2_confirmatory_lock.py")
ANALYZER_REL = Path("experiments/analyze_e5a_v2_confirmatory.py")
EXPECTED_AUDITOR_SHA256 = "0e1df6ce463908ac133e1d735e12292c5ee47b0cd4f4745752f45583710fbc38"
DATA_DIR = "data/raw/gas_sensor_array_drift/Dataset"
PREDICTION_CHECKPOINT = "experiments/results/static_baseline_100_seed42/model_and_scaler.pt"

class OrchestratorError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_schedule_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else root / path).resolve()


def make_run_args(row: dict[str, Any]) -> Namespace:
    return Namespace(
        policy="dqn",
        state_mode=str(row["state_mode"]),
        compute_budget=int(row["budget"]),
        seed=int(row["seed"]),
        run_role="confirmatory",
        run_number=int(row["run_number"]),
        max_steps=0,
        epsilon_start=1.0,
        epsilon_end=0.05,
        gamma=0.99,
        learning_rate=0.001,
        dqn_batch_size=32,
        dqn_replay_capacity=5000,
        target_update_frequency=100,
        label_cost_weight=0.01,
        compute_cost_weight=0.0001,
        memory_cost_weight=0.001,
        data_dir=DATA_DIR,
        prediction_checkpoint=PREDICTION_CHECKPOINT,
        output_dir=str(row["output_directory"]),
    )


def final_output_dir(root: Path, row: dict[str, Any]) -> Path:
    return resolve_schedule_path(root, str(row["output_directory"]))


def contiguous_completed_prefix(root: Path, rows: list[dict[str, Any]]) -> int:
    """Return count of consecutive scheduled final output directories already present."""
    first_missing_index: int | None = None
    for index, row in enumerate(rows):
        output = final_output_dir(root, row)
        if output.exists():
            if first_missing_index is not None:
                later_runs = [
                    int(r["run_number"]) for r in rows[first_missing_index + 1:]
                    if final_output_dir(root, r).exists()
                ]
                raise OrchestratorError(
                    "Non-contiguous confirmatory outputs found. "
                    f"First missing run={first_missing_index + 1}; later output directories exist for runs={later_runs}. "
                    "Manual review is required; no execution started."
                )
        elif first_missing_index is None:
            first_missing_index = index
    return len(rows) if first_missing_index is None else first_missing_index


def check_pending_attempt_state(root: Path, row: dict[str, Any], allow_failed_retry: bool) -> None:
    output = final_output_dir(root, row)
    reservation = output.parent / f".{output.name}.execution.lock"
    if reservation.exists():
        raise OrchestratorError(
            f"An execution reservation already exists for run {row['run_number']}: {reservation}. "
            "It may belong to a live or interrupted process. Do not remove it automatically."
        )

    attempt_root = output.parent / f".{output.name}.attempts"
    if not attempt_root.exists():
        return

    statuses: list[tuple[Path, str]] = []
    for child in sorted(attempt_root.iterdir()):
        if not child.is_dir():
            continue
        status_path = child / "attempt.json"
        if not status_path.is_file():
            raise OrchestratorError(
                f"Unrecognized attempt directory for run {row['run_number']}: {child}. "
                "Manual review is required."
            )
        try:
            record = json.loads(status_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            raise OrchestratorError(f"Cannot read attempt metadata {status_path}: {exc}") from exc
        status = str(record.get("status", "unknown"))
        statuses.append((child, status))
        if status != "failed":
            raise OrchestratorError(
                f"Pending run {row['run_number']} has prior attempt status={status!r} in {child}. "
                "Only clearly failed attempts can be considered for a deliberate retry."
            )
    if statuses and not allow_failed_retry:
        locations = ", ".join(str(path) for path, _ in statuses)
        raise OrchestratorError(
            f"Run {row['run_number']} has failed attempt history: {locations}. "
            "Review failure.json first; rerun only with --allow-failed-attempt-retry."
        )


def unique_log_dir(root: Path) -> Path:
    base = root / "research" / "audits" / "e5a_v2_master_orchestrator_runs"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    candidate = base / f"session_{stamp}_{os.getpid()}"
    suffix = 1
    while candidate.exists():
        candidate = base / f"session_{stamp}_{os.getpid()}_{suffix}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def print_audit_summary(output: str, label: str) -> None:
    relevant = [
        line.strip() for line in output.splitlines()
        if line.strip().startswith(("FROZEN PROVENANCE:", "TARGET AUDIT:", "OVERALL AUDIT:"))
    ]
    print(f"\n--- {label} ---")
    if relevant:
        for line in relevant[-3:]:
            print(line)
    else:
        lines = output.splitlines()
        for line in lines[-12:]:
            print(line)


def run_auditor(
    root: Path,
    auditor_path: Path,
    *,
    run_number: int | None = None,
    pair_index: int | None = None,
    log_dir: Path | None = None,
    label: str,
) -> None:
    if (run_number is None) == (pair_index is None):
        raise ValueError("Exactly one of run_number or pair_index must be supplied")
    command = [sys.executable, str(auditor_path), "--project-root", str(root)]
    report_path: Path | None = None
    if run_number is not None:
        command += ["--run-number", str(run_number)]
        stem = f"run_{run_number:02d}_individual"
    else:
        command += ["--pair-index", str(pair_index)]
        stem = f"pair_{pair_index:02d}_paired"
    if log_dir is not None:
        report_dir = log_dir / "audit_reports"
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_dir / f"{stem}.json"
        if report_path.exists():
            raise OrchestratorError(f"Refusing to overwrite existing audit report: {report_path}")
        command += ["--json-report", str(report_path)]

    completed = subprocess.run(
        command,
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    output = completed.stdout or ""
    if log_dir is not None:
        log_path = log_dir / "logs" / f"{stem}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(output, encoding="utf-8")
    print_audit_summary(output, label)

    if completed.returncode != 0:
        raise OrchestratorError(
            f"{label} failed with exit code {completed.returncode}. "
            f"Full output: {(log_dir / 'logs' / (stem + '.log')) if log_dir else 'console output'}. "
            "Execution stopped; no later run will be launched."
        )
    if report_path is not None:
        if not report_path.is_file():
            raise OrchestratorError(f"Auditor returned success but JSON report is missing: {report_path}")
        report = json.loads(report_path.read_text(encoding="utf-8-sig"))
        if report.get("status") != "PASS":
            raise OrchestratorError(f"Auditor JSON report did not declare PASS: {report_path}")


def run_preflight(root: Path, lock: Any, rows: list[dict[str, Any]], run_number: int) -> dict[str, Any]:
    row = rows[run_number - 1]
    args = make_run_args(row)
    metadata = lock.validate_confirmatory_invocation(
        args=args,
        runner_path=(root / RUNNER_REL).resolve(),
        project_root=root,
    )
    if int(metadata.get("run_number", -1)) != run_number:
        raise OrchestratorError(f"Lock preflight returned the wrong run number for run {run_number}")
    print(
        f"[PREFLIGHT PASS] Run {run_number}: pair={metadata['pair_id']}, "
        f"budget={metadata['budget']}, seed={metadata['seed']}, mode={metadata['state_mode']}"
    )
    return metadata


def stream_process(command: list[str], root: Path, log_path: Path, label: str) -> None:
    print(f"\n===== START {label} =====")
    print("COMMAND:", subprocess.list2cmdline(command))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("x", encoding="utf-8", newline="\n") as log_handle:
        log_handle.write("COMMAND: " + subprocess.list2cmdline(command) + "\n\n")
        with subprocess.Popen(
            command,
            cwd=root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        ) as process:
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                log_handle.write(line)
                log_handle.flush()
            return_code = process.wait()
    if return_code != 0:
        raise OrchestratorError(
            f"{label} failed with exit code {return_code}. Full log: {log_path}. "
            "Execution stopped; no later run will be launched."
        )
    print(f"===== COMPLETE {label}: PASS =====")


def build_runner_command(root: Path, row: dict[str, Any]) -> list[str]:
    output = str(row["output_directory"])
    return [
        sys.executable, "-u", str(root / RUNNER_REL),
        "--policy", "dqn",
        "--state-mode", str(row["state_mode"]),
        "--compute-budget", str(int(row["budget"])),
        "--seed", str(int(row["seed"])),
        "--run-role", "confirmatory",
        "--run-number", str(int(row["run_number"])),
        "--max-steps", "0",
        "--epsilon-start", "1.0",
        "--epsilon-end", "0.05",
        "--gamma", "0.99",
        "--learning-rate", "0.001",
        "--dqn-batch-size", "32",
        "--dqn-replay-capacity", "5000",
        "--target-update-frequency", "100",
        "--label-cost-weight", "0.01",
        "--compute-cost-weight", "0.0001",
        "--memory-cost-weight", "0.001",
        "--data-dir", DATA_DIR,
        "--prediction-checkpoint", PREDICTION_CHECKPOINT,
        "--output-dir", output,
    ]


def audit_existing_prefix(
    root: Path,
    auditor: Path,
    rows: list[dict[str, Any]],
    prefix: int,
    log_dir: Path | None,
) -> None:
    print(f"\n===== REVALIDATING EXISTING PREFIX: RUNS 1..{prefix} =====")
    for run_number in range(1, prefix + 1):
        run_auditor(
            root, auditor, run_number=run_number, log_dir=log_dir,
            label=f"Existing run {run_number} V2 individual audit",
        )
    complete_pairs = prefix // 2
    print(f"\n===== REVALIDATING EXISTING COMPLETE PAIRS: 1..{complete_pairs} =====")
    for pair_index in range(1, complete_pairs + 1):
        run_auditor(
            root, auditor, pair_index=pair_index, log_dir=log_dir,
            label=f"Existing pair {pair_index} V2 paired audit",
        )
    if prefix % 2:
        print(f"[INFO] Run {prefix} is the first arm of its pair; paired audit waits for the second arm.")


def write_master_summary(log_dir: Path, summary: dict[str, Any]) -> None:
    path = log_dir / "master_session_summary.json"
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def parse_args() -> argparse.Namespace:
    default_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=default_root)
    parser.add_argument(
        "--plan-only", action="store_true",
        help="Revalidate existing outputs and preflight the next scheduled run, but execute nothing and write no files.",
    )
    parser.add_argument(
        "--allow-failed-attempt-retry", action="store_true",
        help="Permit a new isolated attempt only when the pending run has prior attempts all explicitly marked failed.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.project_root.resolve()
    if not root.is_dir():
        raise OrchestratorError(f"Project root does not exist: {root}")

    for relative in (AUDITOR_REL, RUNNER_REL, LOCK_MODULE_REL, ANALYZER_REL):
        path = root / relative
        if not path.is_file():
            raise OrchestratorError(f"Required project file is missing: {path}")

    auditor = (root / AUDITOR_REL).resolve()
    actual_auditor_hash = sha256_file(auditor)
    if actual_auditor_hash != EXPECTED_AUDITOR_SHA256:
        raise OrchestratorError(
            "Independent auditor V2 SHA-256 mismatch. "
            f"Expected {EXPECTED_AUDITOR_SHA256}, got {actual_auditor_hash}."
        )

    sys.path.insert(0, str(root))
    from experiments import e5a_v2_confirmatory_lock as lock  # type: ignore

    manifest, rows = lock.load_schedule_bundle(root)
    if len(rows) != 60:
        raise OrchestratorError(f"Frozen lock returned {len(rows)} schedule rows, expected 60")

    prefix = contiguous_completed_prefix(root, rows)
    next_run = prefix + 1
    pending_row = rows[prefix] if prefix < len(rows) else None

    if pending_row is not None:
        check_pending_attempt_state(root, pending_row, args.allow_failed_attempt_retry)

    log_dir: Path | None = None if args.plan_only else unique_log_dir(root)
    audit_existing_prefix(root, auditor, rows, prefix, log_dir)

    if pending_row is not None:
        run_preflight(root, lock, rows, next_run)
        remaining = [
            {
                "run_number": int(row["run_number"]),
                "pair_index": int(row["pair_index"]),
                "pair_id": row["pair_id"],
                "budget": int(row["budget"]),
                "seed": int(row["seed"]),
                "state_mode": row["state_mode"],
            }
            for row in rows[prefix:]
        ]
    else:
        remaining = []

    print("\n===== E5A MASTER ORCHESTRATOR PLAN =====")
    print(f"Version: {ORCHESTRATOR_VERSION}")
    print(f"Existing contiguous completed runs: {prefix}/60")
    print(f"Remaining scheduled runs: {len(remaining)}")
    if remaining:
        print(f"Next run: {remaining[0]}")
        print(f"Last scheduled run: {remaining[-1]}")
    else:
        print("All 60 scheduled runs already have output directories.")

    if args.plan_only:
        print("PLAN-ONLY PASS — no experiments launched and no files written by this orchestrator.")
        return 0

    assert log_dir is not None
    print(f"Master session logs: {log_dir}")
    session_summary: dict[str, Any] = {
        "orchestrator_version": ORCHESTRATOR_VERSION,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(root),
        "auditor_v2_sha256": actual_auditor_hash,
        "initial_completed_prefix": prefix,
        "runs_executed_this_session": [],
        "individual_audits_passed_this_session": [],
        "paired_audits_passed_this_session": [],
        "status": "running",
    }

    try:
        for run_number in range(next_run, 61):
            row = rows[run_number - 1]
            # Recheck reservation and previous-run provenance immediately before each run.
            check_pending_attempt_state(root, row, args.allow_failed_attempt_retry)
            run_preflight(root, lock, rows, run_number)
            output_dir = final_output_dir(root, row)
            if output_dir.exists():
                raise OrchestratorError(
                    f"Scheduled output path appeared after preflight; refusing to overwrite: {output_dir}"
                )

            command = build_runner_command(root, row)
            run_log = log_dir / "logs" / f"run_{run_number:02d}_execution.log"
            stream_process(command, root, run_log, f"CONFIRMATORY RUN {run_number}/60")
            session_summary["runs_executed_this_session"].append(run_number)

            run_auditor(
                root, auditor, run_number=run_number, log_dir=log_dir,
                label=f"Run {run_number} post-execution V2 individual audit",
            )
            session_summary["individual_audits_passed_this_session"].append(run_number)

            if int(row["within_pair_order"]) == 2:
                pair_index = int(row["pair_index"])
                run_auditor(
                    root, auditor, pair_index=pair_index, log_dir=log_dir,
                    label=f"Pair {pair_index} post-execution V2 paired audit",
                )
                session_summary["paired_audits_passed_this_session"].append(pair_index)

        # Generate frozen-protocol statistical analysis only after all 60 run and 30 pair audits pass.
        analysis_dir = log_dir / "final_analysis"
        analyzer_command = [
            sys.executable, str(root / ANALYZER_REL),
            "--project-root", str(root),
            "--output-dir", str(analysis_dir),
        ]
        stream_process(
            analyzer_command, root,
            log_dir / "logs" / "final_statistical_analysis.log",
            "FINAL CONFIRMATORY STATISTICAL ANALYSIS",
        )
        session_summary["status"] = "completed_all_60_runs_and_30_pairs"
        session_summary["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        session_summary["final_analysis_directory"] = str(analysis_dir)
        write_master_summary(log_dir, session_summary)
        print("\nMASTER ORCHESTRATOR: COMPLETE — all scheduled runs, individual audits, paired audits, and final analysis passed.")
        print(f"Session evidence: {log_dir}")
        return 0
    except BaseException as exc:
        session_summary["status"] = "stopped_on_failure_or_interruption"
        session_summary["stopped_at_utc"] = datetime.now(timezone.utc).isoformat()
        session_summary["error_type"] = type(exc).__name__
        session_summary["error_message"] = str(exc)
        try:
            write_master_summary(log_dir, session_summary)
        except Exception:
            pass
        print(f"\nMASTER ORCHESTRATOR STOPPED: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(f"Existing artifacts preserved. Session evidence: {log_dir}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
