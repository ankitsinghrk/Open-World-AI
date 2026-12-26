"""Create an isolated, trace-instrumented copy of the historical E5A V2 runner.

This script never edits the historical V2 runner. It verifies its known SHA-256,
then copies and patches it with strict single-occurrence source anchors.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys

EXPECTED_HISTORICAL_RUNNER_SHA256 = (
    "9c7b415dc692e42b5434f0f9cd4192514548532e3086a8e6784a1fec3cbb1352"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def replace_once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"Refusing to patch: anchor {label!r} occurred {count} times; expected exactly once."
        )
    return source.replace(old, new, 1)


def main() -> int:
    project_root = Path(__file__).resolve().parent
    historical_path = project_root / "experiments" / "open_world_progress_state_e5a_v2.py"
    trace_path = project_root / "src" / "e5a_v2_trace.py"
    test_path = project_root / "tests" / "test_e5a_v2_trace.py"
    target_path = project_root / "experiments" / "open_world_progress_state_e5a_confirmatory_v1.py"

    for required in (historical_path, trace_path, test_path):
        if not required.is_file():
            raise FileNotFoundError(f"Required file is missing: {required}")
    if target_path.exists():
        raise FileExistsError(
            f"Target already exists; refusing to overwrite: {target_path}"
        )

    historical_hash = sha256_file(historical_path)
    if historical_hash != EXPECTED_HISTORICAL_RUNNER_SHA256:
        raise RuntimeError(
            "Historical V2 runner SHA-256 does not match the previously audited "
            f"version. Expected {EXPECTED_HISTORICAL_RUNNER_SHA256}, got {historical_hash}. "
            "No files were modified. Re-audit the source before proceeding."
        )

    if "TRACE_SCHEMA_VERSION = \"e5a-v2-trace-v1\"" not in trace_path.read_text(encoding="utf-8"):
        raise RuntimeError("Trace module schema marker is missing or unexpected")

    source = historical_path.read_text(encoding="utf-8")

    source = replace_once(
        source,
        "import open_world_progress_state_e5a as e5a_helpers\n"
        "import open_world_causal_dqn_pilot_v2 as pilot_v2\n",
        "import open_world_progress_state_e5a as e5a_helpers\n"
        "import open_world_causal_dqn_pilot_v2 as pilot_v2\n"
        "from src.e5a_v2_trace import (\n"
        "    TRACE_SCHEMA_VERSION,\n"
        "    integer_sequence_sha256,\n"
        "    mask_sha256,\n"
        "    peek_action_selection_type,\n"
        "    peek_replay_sample_indices,\n"
        "    rng_state_sha256,\n"
        "    vector_sha256,\n"
        ")\n",
        "trace imports",
    )

    source = replace_once(
        source,
        'EXPERIMENT_ID = "CDQN-PROGRESS-STATE-01-E5A-V2"',
        'EXPERIMENT_ID = "CDQN-PROGRESS-STATE-01-E5A-CONFIRMATORY-V1"',
        "experiment ID",
    )

    source = replace_once(
        source,
        "    output_dir = _resolve_output_dir(args)\n",
        "    output_dir = _resolve_output_dir(args)\n"
        "    if args.run_role == \"confirmatory\":\n"
        "        if args.seed not in range(53, 63):\n"
        "            raise ValueError(\"Confirmatory runs are restricted to frozen seeds 53-62\")\n"
        "        if args.max_steps != 0:\n"
        "            raise ValueError(\"Confirmatory runs must process the full stream (--max-steps 0)\")\n",
        "output collision and confirmatory-role guard",
    )

    selector_old = (
        "        selected_index = e5a_helpers.select_masked_dqn_action(\n"
        "            dqn_agent,\n"
        "            current_state,\n"
        "            current_mask,\n"
        "            epsilon_now,\n"
        "            action_rng,\n"
        "        )\n"
    )
    selector_new = (
        "        # Trace hashes and branch prediction are side-effect-free. The\n"
        "        # action branch is previewed on a deep-copied RNG; the original\n"
        "        # selector below is still called exactly once.\n"
        "        current_state_sha256_f64le = vector_sha256(current_state, \"float64_le\")\n"
        "        current_policy_input_sha256_f32le = vector_sha256(current_state, \"float32_le\")\n"
        "        current_mask_sha256 = mask_sha256(current_mask)\n"
        "        action_rng_before_sha256 = rng_state_sha256(action_rng)\n"
        "        action_selection_type = peek_action_selection_type(action_rng, epsilon_now)\n"
        "        selected_index = e5a_helpers.select_masked_dqn_action(\n"
        "            dqn_agent,\n"
        "            current_state,\n"
        "            current_mask,\n"
        "            epsilon_now,\n"
        "            action_rng,\n"
        "        )\n"
        "        action_rng_after_sha256 = rng_state_sha256(action_rng)\n"
    )
    source = replace_once(source, selector_old, selector_new, "action-selection trace")

    source = replace_once(
        source,
        "        dqn_started = time.perf_counter()\n"
        "        environment.store_dqn_experience(\n",
        "        next_state_sha256_f64le = vector_sha256(next_state, \"float64_le\")\n"
        "        next_policy_input_sha256_f32le = vector_sha256(next_state, \"float32_le\")\n"
        "        next_mask_sha256 = mask_sha256(next_mask)\n"
        "\n"
        "        dqn_started = time.perf_counter()\n"
        "        environment.store_dqn_experience(\n",
        "next-state trace",
    )

    source = replace_once(
        source,
        "        dqn_loss = dqn_trainer.train()\n"
        "        timing[\"dqn_training_seconds\"] += time.perf_counter() - dqn_started\n",
        "        # Preview the next replay indices on a cloned private RNG.\n"
        "        # The actual DQNTrainer.train() call remains unchanged.\n"
        "        replay_rng_before_sha256 = rng_state_sha256(replay_buffer._rng)\n"
        "        replay_sample_indices = peek_replay_sample_indices(\n"
        "            replay_buffer, args.dqn_batch_size\n"
        "        )\n"
        "        replay_sample_performed = replay_sample_indices is not None\n"
        "        replay_sample_indices_json = (\n"
        "            json.dumps(replay_sample_indices, separators=(\",\", \":\"))\n"
        "            if replay_sample_performed else \"\"\n"
        "        )\n"
        "        replay_sample_indices_sha256 = (\n"
        "            integer_sequence_sha256(replay_sample_indices)\n"
        "            if replay_sample_performed else \"\"\n"
        "        )\n"
        "        dqn_loss = dqn_trainer.train()\n"
        "        replay_rng_after_sha256 = rng_state_sha256(replay_buffer._rng)\n"
        "        timing[\"dqn_training_seconds\"] += time.perf_counter() - dqn_started\n",
        "replay RNG and sampled-index trace",
    )

    source = replace_once(
        source,
        '        rows.append({\n            "step": step_number + 1,\n',
        '        rows.append({\n'
        '            "trace_schema_version": TRACE_SCHEMA_VERSION,\n'
        '            "current_state_sha256_f64le": current_state_sha256_f64le,\n'
        '            "current_policy_input_sha256_f32le": current_policy_input_sha256_f32le,\n'
        '            "current_mask_sha256": current_mask_sha256,\n'
        '            "action_selection_type": action_selection_type,\n'
        '            "action_rng_before_sha256": action_rng_before_sha256,\n'
        '            "action_rng_after_sha256": action_rng_after_sha256,\n'
        '            "next_state_sha256_f64le": next_state_sha256_f64le,\n'
        '            "next_policy_input_sha256_f32le": next_policy_input_sha256_f32le,\n'
        '            "next_mask_sha256": next_mask_sha256,\n'
        '            "replay_rng_before_sha256": replay_rng_before_sha256,\n'
        '            "replay_rng_after_sha256": replay_rng_after_sha256,\n'
        '            "replay_sample_performed": replay_sample_performed,\n'
        '            "replay_sample_indices_json": replay_sample_indices_json,\n'
        '            "replay_sample_indices_sha256": replay_sample_indices_sha256,\n'
        '            "step": step_number + 1,\n',
        "CSV trace columns",
    )

    source = replace_once(
        source,
        '    summary = {\n        "experiment_id": EXPERIMENT_ID,\n',
        '    summary = {\n'
        '        "experiment_id": EXPERIMENT_ID,\n'
        '        "run_role": args.run_role,\n'
        '        "runtime_versions": {\n'
        '            "python": sys.version,\n'
        '            "numpy": np.__version__,\n'
        '            "pytorch": torch.__version__,\n'
        '        },\n'
        '        "trace_instrumentation": {\n'
        '            "schema_version": TRACE_SCHEMA_VERSION,\n'
        '            "state_hashes": "canonical little-endian float64 state and float32 policy-input vectors, including shape and schema domain",\n'
        '            "mask_hashes": "24 Boolean action-mask bytes with schema domain",\n'
        '            "action_rng": "before/after state fingerprints; branch preview uses a deep copy and does not advance the original RNG",\n'
        '            "replay_rng": "before/after private RNG state fingerprints; sampled indices previewed on a deep copy",\n'
        '            "replay_sampling": "actual DQNTrainer.train() and ReplayBuffer.sample() calls remain unchanged",\n'
        '        },\n',
        "summary trace metadata",
    )

    source = replace_once(
        source,
        '            "v2_runner_source_sha256": _sha256_file(Path(__file__).resolve()),\n',
        '            "historical_v2_runner_source_sha256": _sha256_file(\n'
        '                PROJECT_ROOT / "experiments" / "open_world_progress_state_e5a_v2.py"\n'
        '            ),\n'
        '            "confirmatory_runner_source_sha256": _sha256_file(Path(__file__).resolve()),\n'
        '            "trace_module_source_sha256": _sha256_file(\n'
        '                PROJECT_ROOT / "src" / "e5a_v2_trace.py"\n'
        '            ),\n',
        "source provenance hashes",
    )

    source = replace_once(
        source,
        '    parser.add_argument("--seed", type=int, default=52)\n',
        '    parser.add_argument("--seed", type=int, default=52)\n'
        '    parser.add_argument(\n'
        '        "--run-role", choices=("development", "confirmatory"),\n'
        '        default="development",\n'
        '        help="Use confirmatory only for frozen seeds 53-62 and full-stream runs.",\n'
        '    )\n',
        "run-role CLI argument",
    )

    source = replace_once(
        source,
        '            f"experiments/results/progress_state_e5a_v2/budget_{args.compute_budget}/"\n',
        '            f"experiments/results/progress_state_e5a_v2_confirmatory_v1/budget_{args.compute_budget}/"\n',
        "default confirmatory output root",
    )

    target_path.write_text(source, encoding="utf-8", newline="\n")

    # Compile the isolated copy before declaring success.
    import py_compile

    try:
        py_compile.compile(str(target_path), doraise=True)
        py_compile.compile(str(trace_path), doraise=True)
    except Exception:
        target_path.unlink(missing_ok=True)
        raise

    print("PASS: isolated confirmatory runner created")
    print(f"Historical runner: {historical_path}")
    print(f"Historical runner SHA-256: {historical_hash}")
    print(f"New runner: {target_path}")
    print(f"New runner SHA-256: {sha256_file(target_path)}")
    print(f"Trace module SHA-256: {sha256_file(trace_path)}")
    print("Historical runner was not modified.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
