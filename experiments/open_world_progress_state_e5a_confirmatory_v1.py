"""Progressive-resource controlled comparison for Open-World AI.

Experiment ID: CDQN-PROGRESS-STATE-01-E5A-V2

This is a new runner. It does not modify the historical E5A runner, the
frozen V2 pilot, or the core Environment implementation. It reuses audited
pure/helper routines from ``open_world_progress_state_e5a`` and records that
helper source hash in every run manifest.

Decision timing (one-based resource decision step t):
    release(t) -> build state(t) and mask(t) -> choose/execute action(t)

Before constructing a non-terminal next state, the runner releases t+1 and
builds that next state and its mask from the same resource snapshot. The next
loop iteration consumes this prebuilt decision context rather than releasing
again. Smoke-prefix endings are truncations, not true terminal transitions;
they bootstrap from the actual next stream observation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

# Import only reusable helper functions/classes. The old runner's run_one()
# is never called; its source is hashed and recorded for reproducibility.
import open_world_progress_state_e5a as e5a_helpers
import open_world_causal_dqn_pilot_v2 as pilot_v2
import e5a_v2_confirmatory_lock as confirmatory_lock
from src.e5a_v2_trace import (
    TRACE_SCHEMA_VERSION,
    integer_sequence_sha256,
    mask_sha256,
    peek_action_selection_type,
    peek_replay_sample_indices,
    rng_state_sha256,
    vector_sha256,
)
from config import (
    COMPUTE_COSTS,
    INITIAL_LABEL_BUDGET,
    LABEL_COST,
    MEMORY_CAPACITY,
)
from src.action_manager import ActionManager
from src.dqn_agent import DQNNetworks
from src.dqn_trainer import DQNTrainer
from src.e5a_v2_runtime import (
    build_e5a_v2_runtime_action_mask,
    release_resources_for_decision,
    resource_accounting_snapshot,
    validate_selected_action_index,
)
from src.environment.environment import Environment
from src.feature_extractor import FeatureExtractor
from src.hybrid_batch_trainer import HybridBatchTrainer
from src.memory_manager import MemoryManager
from src.prediction_provider import PredictionProvider
from src.progressive_resource_manager import ProgressiveResourceManager
from src.reward_calculator import RewardCalculator
from src.state_builder import StateBuilder
from src.state_encoder import StateEncoder

EXPERIMENT_ID = "CDQN-PROGRESS-STATE-01-E5A-CONFIRMATORY-V1"
PARENT_EXPERIMENT_ID = "CDQN-PROGRESS-STATE-01-E5A"
FROZEN_PILOT_ID = "CDQN-PILOT-01-V2"
POLICIES = ("dqn",)
STATE_MODES = ("baseline", "progress")
COMPUTE_BUDGETS = (1_000, 10_000, 25_000)
COMPUTE_BUDGET_TO_TIER1_EQUIVALENTS = {
    1_000: 4,
    10_000: 40,
    25_000: 100,
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_json_hash(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _is_true_terminal(step_index: int, full_stream_length: int) -> bool:
    """Return True only at the end of the complete stream, not a smoke prefix."""
    if (
        not isinstance(step_index, int)
        or isinstance(step_index, bool)
        or not isinstance(full_stream_length, int)
        or isinstance(full_stream_length, bool)
        or full_stream_length <= 0
        or not 0 <= step_index < full_stream_length
    ):
        raise ValueError("Invalid step index/full stream length")
    return step_index == full_stream_length - 1


def _epsilon_for_step(
    step_index: int,
    full_stream_length: int,
    epsilon_start: float,
    epsilon_end: float,
) -> float:
    """Linear epsilon schedule over the full stream, not the smoke prefix."""
    progress = e5a_helpers.normalized_stream_progress(
        step_index, full_stream_length
    )
    if not all(np.isfinite(x) for x in (epsilon_start, epsilon_end)):
        raise ValueError("epsilon endpoints must be finite")
    if not (0.0 <= epsilon_start <= 1.0 and 0.0 <= epsilon_end <= 1.0):
        raise ValueError("epsilon endpoints must lie in [0, 1]")
    return float(epsilon_start + (epsilon_end - epsilon_start) * progress)


def _prepare_full_stream(
    data_dir: Path, seed: int
) -> tuple[
    list[dict[str, Any]],
    dict[str, int],
    dict[int, tuple[np.ndarray, np.ndarray]],
    list[dict[str, Any]],
    dict[str, str],
    str,
]:
    """Prepare the complete stream once; prefix truncation is applied later."""
    return e5a_helpers._prepare_stream(data_dir, seed, max_steps=0)


def build_decision_context(
    *,
    step_index: int,
    sample: dict[str, Any],
    full_stream_length: int,
    state_mode: str,
    environment: Environment,
    action_manager: ActionManager,
    memory: MemoryManager,
    resources: ProgressiveResourceManager,
    history: list[float],
) -> dict[str, Any]:
    """Release resources, then construct state and mask from one snapshot.

    ``step_index`` is zero-based; resource release is one-based. This helper
    is used both for the first decision and for each next-state transition.
    """
    if not isinstance(step_index, int) or isinstance(step_index, bool):
        raise ValueError("step_index must be an integer")
    if not 0 <= step_index < full_stream_length:
        raise ValueError("step_index is outside the full stream")

    release_delta = release_resources_for_decision(resources, step_index + 1)
    resource_snapshot = resources.get_resources()
    accounting = resource_accounting_snapshot(resources)
    if accounting["last_released_step"] != step_index + 1:
        raise RuntimeError("Decision context does not match released resource step")

    state_started = time.perf_counter()
    base_state = pilot_v2.build_pilot_state(
        environment=environment,
        raw_observation=sample["raw"],
        scaled_state_features=sample["scaled"],
        resources=resource_snapshot,
        history=history[-pilot_v2.HISTORY_SIZE:],
    )
    state = e5a_helpers.build_state_for_mode(
        base_state,
        state_mode,
        step_index,
        full_stream_length,
    )
    expected_base_dim = pilot_v2.N_FEATURES + pilot_v2.N_CLASSES + pilot_v2.HISTORY_SIZE
    expected_dim = expected_base_dim + (1 if state_mode == "progress" else 0)
    if len(state) != expected_dim:
        raise RuntimeError(
            f"Decision state dimension mismatch: expected {expected_dim}, got {len(state)}"
        )
    state_build_seconds = time.perf_counter() - state_started

    mask_started = time.perf_counter()
    mask = build_e5a_v2_runtime_action_mask(
        environment=environment,
        action_manager=action_manager,
        memory_manager=memory,
        resource_manager=resources,
        compute_costs=COMPUTE_COSTS,
    )
    if not mask[0] or not any(mask):
        raise RuntimeError("V2 decision context lost its ABSTAIN/non-empty-mask invariant")

    return {
        "step_index": step_index,
        "state": state,
        "mask": mask,
        "resources": resource_snapshot,
        "accounting": accounting,
        "release_delta": release_delta,
        "state_build_seconds": state_build_seconds,
        "action_mask_seconds": time.perf_counter() - mask_started,
    }


def _validate_args(args: argparse.Namespace) -> None:
    if args.policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}")
    if args.state_mode not in STATE_MODES:
        raise ValueError(f"state_mode must be one of {STATE_MODES}")
    if args.compute_budget not in COMPUTE_BUDGETS:
        raise ValueError(f"compute_budget must be one of {COMPUTE_BUDGETS}")
    tier1_cost = COMPUTE_COSTS.get(1)
    if (
        not isinstance(tier1_cost, int)
        or isinstance(tier1_cost, bool)
        or tier1_cost <= 0
        or args.compute_budget % tier1_cost != 0
        or args.compute_budget // tier1_cost
        != COMPUTE_BUDGET_TO_TIER1_EQUIVALENTS[args.compute_budget]
    ):
        raise RuntimeError(
            "Configured compute tiers no longer match the frozen E5A V2 budget conditions"
        )
    if not isinstance(args.seed, int) or isinstance(args.seed, bool) or args.seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not isinstance(args.max_steps, int) or isinstance(args.max_steps, bool) or args.max_steps < 0:
        raise ValueError("max_steps must be a non-negative integer")
    if args.dqn_batch_size <= 0 or args.dqn_replay_capacity <= 0:
        raise ValueError("DQN batch size and replay capacity must be positive")
    if args.target_update_frequency <= 0:
        raise ValueError("target_update_frequency must be positive")


def _resolve_output_dir(args: argparse.Namespace) -> Path:
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty; refusing to overwrite: {output_dir}"
        )
    return output_dir


def _run_one_impl(
    args: argparse.Namespace,
    attempt_lease: Any = None,
) -> dict[str, Any]:
    _validate_args(args)

    confirmatory_schedule = None
    if args.run_role == "confirmatory":
        if attempt_lease is None:
            raise RuntimeError(
                "Confirmatory execution requires an active attempt lease"
            )
        confirmatory_schedule = dict(attempt_lease.metadata)
        confirmatory_schedule["attempt_number"] = attempt_lease.attempt_number
        output_dir = attempt_lease.attempt_dir

        if args.seed not in range(53, 63):
            raise ValueError("Confirmatory runs are restricted to frozen seeds 53-62")
        if args.max_steps != 0:
            raise ValueError("Confirmatory runs must process the full stream (--max-steps 0)")
    else:
        if attempt_lease is not None:
            raise RuntimeError("Development runs cannot use a confirmatory attempt lease")
        output_dir = _resolve_output_dir(args)

    # Confirm the underlying frozen pilot before loading data or training.
    frozen_pilot_hash = e5a_helpers._check_v2_unchanged()
    shared_helper_path = Path(e5a_helpers.__file__).resolve()
    shared_helper_hash = _sha256_file(shared_helper_path)
    runtime_adapter_path = PROJECT_ROOT / "src" / "e5a_v2_runtime.py"
    action_mask_path = PROJECT_ROOT / "src" / "e5a_v2_action_mask.py"
    resource_manager_path = PROJECT_ROOT / "src" / "progressive_resource_manager.py"
    for required_path in (runtime_adapter_path, action_mask_path, resource_manager_path):
        if not required_path.is_file():
            raise FileNotFoundError(f"Required E5A V2 component is missing: {required_path}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir
    checkpoint = Path(args.prediction_checkpoint)
    if not checkpoint.is_absolute():
        checkpoint = PROJECT_ROOT / checkpoint
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Prediction checkpoint not found: {checkpoint}")

    (
        full_stream,
        label_map,
        batch_validation,
        prepared,
        data_hashes,
        split_signature,
    ) = _prepare_full_stream(data_dir, args.seed)
    full_stream_length = len(full_stream)
    if full_stream_length <= 0:
        raise ValueError("Full learning stream is empty")
    if (
        args.run_role == "confirmatory"
        and full_stream_length != confirmatory_lock.FULL_STREAM_STEPS
    ):
        raise RuntimeError(
            "Confirmatory execution requires exactly "
            f"{confirmatory_lock.FULL_STREAM_STEPS} stream decisions; "
            f"found {full_stream_length}"
        )
    stream = (
        full_stream[:args.max_steps]
        if args.max_steps > 0
        else full_stream
    )
    if not stream:
        raise ValueError("No learning-stream samples available")
    is_full_stream = len(stream) == full_stream_length
    is_smoke_prefix = not is_full_stream

    label_provider = pilot_v2.LearningOnlyLabelProvider(label_map)
    prediction_provider = PredictionProvider(str(checkpoint))
    memory = MemoryManager(capacity=MEMORY_CAPACITY)
    resources = ProgressiveResourceManager(
        label_budget=INITIAL_LABEL_BUDGET,
        compute_budget=args.compute_budget,
        total_steps=full_stream_length,
    )
    action_manager = ActionManager()
    feature_extractor = FeatureExtractor(
        lambda row: np.asarray(row, dtype=np.float64).tolist()
    )
    state_builder = StateBuilder(initial_compute_budget=args.compute_budget)
    state_encoder = StateEncoder(
        pilot_v2.N_FEATURES,
        history_size=pilot_v2.HISTORY_SIZE,
    )
    base_state_dim = state_encoder.state_dim
    actual_state_dim = base_state_dim + (1 if args.state_mode == "progress" else 0)

    # Keep task-model initialization order identical to the parent runner.
    learner_model = pilot_v2.base.SmallMLP()
    task_initial_hash = e5a_helpers.state_dict_hash(learner_model.state_dict())
    hybrid_trainer = HybridBatchTrainer(
        learner_model,
        learning_rate=args.learning_rate,
        device="cpu",
        input_dim=pilot_v2.N_FEATURES,
        num_classes=pilot_v2.N_CLASSES,
    )
    reward_calculator = RewardCalculator(
        forgetting_weight=0.0,
        label_cost_weight=args.label_cost_weight,
        compute_cost_weight=args.compute_cost_weight,
        memory_cost_weight=args.memory_cost_weight,
    )
    environment = Environment(
        feature_extractor=feature_extractor,
        state_builder=state_builder,
        state_encoder=state_encoder,
        memory_manager=memory,
        action_manager=action_manager,
        resource_manager=resources,
        reward_calculator=reward_calculator,
        prediction_provider=prediction_provider,
    )

    replay_rng_seed = args.seed + 271_828
    action_rng_seed = args.seed + 91_337
    replay_buffer = e5a_helpers.V1RingReplayBuffer(
        capacity=args.dqn_replay_capacity,
        rng_seed=replay_rng_seed,
    )
    dqn_agent, controller_initialization = e5a_helpers.build_paired_dqn_controller(
        base_state_dim=base_state_dim,
        state_mode=args.state_mode,
        seed=args.seed,
    )
    if dqn_agent.online_network.network[0].in_features != actual_state_dim:
        raise RuntimeError("DQN input dimension does not match V2 state mode")
    dqn_trainer = DQNTrainer(
        dqn_agent,
        replay_buffer,
        batch_size=args.dqn_batch_size,
        gamma=args.gamma,
        target_update_frequency=args.target_update_frequency,
    )
    action_rng = random.Random(action_rng_seed)

    history: list[float] = []
    rows: list[dict[str, Any]] = []
    stage_rows: list[dict[str, Any]] = []
    dqn_losses: list[float] = []
    acquired_labels = 0
    task_updates = 0
    memory_operation_counts = {"DISCARD": 0, "STORE": 0, "REPLACE": 0}
    timing = {
        "state_prediction_seconds": 0.0,
        "action_mask_seconds": 0.0,
        "step_validation_seconds": 0.0,
        "stage_validation_seconds": 0.0,
        "heldout_test_seconds": 0.0,
        "policy_selection_seconds": 0.0,
        "action_execution_seconds": 0.0,
        "task_training_seconds": 0.0,
        "dqn_training_seconds": 0.0,
        "stream_loop_wall_seconds": 0.0,
    }

    # Prefetch decision 1 once. Each subsequent next-state build performs the
    # next release exactly once and passes that context to the next loop turn.
    end_to_end_started = time.perf_counter()
    current_context = build_decision_context(
        step_index=0,
        sample=stream[0],
        full_stream_length=full_stream_length,
        state_mode=args.state_mode,
        environment=environment,
        action_manager=action_manager,
        memory=memory,
        resources=resources,
        history=history,
    )
    timing["state_prediction_seconds"] += current_context["state_build_seconds"]
    timing["action_mask_seconds"] += current_context["action_mask_seconds"]

    last_action_accounting: dict[str, int] | None = None

    for step_number, sample in enumerate(stream):
        step_started = time.perf_counter()
        if current_context["step_index"] != step_number:
            raise RuntimeError("Prefetched decision context is out of sequence")

        batch_number = int(sample["batch"])
        raw_features = sample["raw"]
        scaled_features = sample["scaled"]
        sample_id = sample["sample_id"]
        current_state = current_context["state"]
        current_mask = current_context["mask"]
        current_progress = e5a_helpers.normalized_stream_progress(
            step_number, full_stream_length
        )
        epsilon_now = _epsilon_for_step(
            step_number,
            full_stream_length,
            args.epsilon_start,
            args.epsilon_end,
        )

        validation_x, validation_y = batch_validation[batch_number]
        val_started = time.perf_counter()
        utility_before = pilot_v2.evaluate_model(
            hybrid_trainer.model, validation_x, validation_y
        )["macro_f1_fixed_six"]
        validation_seconds = time.perf_counter() - val_started

        policy_started = time.perf_counter()
        # Trace hashes and branch prediction are side-effect-free. The
        # action branch is previewed on a deep-copied RNG; the original
        # selector below is still called exactly once.
        current_state_sha256_f64le = vector_sha256(current_state, "float64_le")
        current_policy_input_sha256_f32le = vector_sha256(current_state, "float32_le")
        current_mask_sha256 = mask_sha256(current_mask)
        action_rng_before_sha256 = rng_state_sha256(action_rng)
        action_selection_type = peek_action_selection_type(action_rng, epsilon_now)
        selected_index = e5a_helpers.select_masked_dqn_action(
            dqn_agent,
            current_state,
            current_mask,
            epsilon_now,
            action_rng,
        )
        action_rng_after_sha256 = rng_state_sha256(action_rng)
        validate_selected_action_index(selected_index, current_mask)
        # Environment's decoder validates the exact V2 mask, not just the
        # base resource mask. It also applies the project index -> ID mapping.
        selected_action = environment.decode_agent_action(
            selected_index, current_mask
        )
        if action_manager.get_network_index(selected_action["id"]) != selected_index:
            raise RuntimeError("DQN action index/action ID mapping mismatch")
        policy_seconds = time.perf_counter() - policy_started
        timing["policy_selection_seconds"] += policy_seconds

        pre_action_records = memory.get_memory_records()
        labelled_replay = []
        for record in pre_action_records:
            item = record.get("item", {})
            if isinstance(item, dict) and item.get("label") is not None:
                labelled_replay.append({
                    "id": record["id"],
                    "item": {
                        "features": item["features"],
                        "label": int(item["label"]),
                    },
                })

        item_for_memory = {
            "features": scaled_features.tolist(),
            "sample_id": sample_id,
            "batch": batch_number,
        }
        action_kwargs = {
            "item": item_for_memory
            if selected_action["memory"] in ("STORE", "REPLACE") else None,
            "index": 0 if selected_action["memory"] in ("DISCARD", "REPLACE") else None,
            "sample_id": sample_id if selected_action["label"] == 1 else None,
            "label_provider": label_provider if selected_action["label"] == 1 else None,
        }

        action_started = time.perf_counter()
        execution = environment.execute_agent_action(
            action=selected_action, **action_kwargs
        )
        action_seconds = time.perf_counter() - action_started
        timing["action_execution_seconds"] += action_seconds
        memory_operation_counts[selected_action["memory"]] += 1

        acquired_label = execution["acquired_label"]
        if acquired_label is not None:
            acquired_labels += 1
            current_features = [scaled_features.tolist()]
            current_labels = [int(acquired_label)]
        else:
            current_features = []
            current_labels = []

        task_started = time.perf_counter()
        tier_updates = pilot_v2.COMPUTE_TO_UPDATES[selected_action["compute"]]
        update_result = hybrid_trainer.train_batch(
            current_features=current_features,
            current_labels=current_labels,
            replay_records=labelled_replay,
            optimizer_updates=tier_updates,
            stage=batch_number,
            seed=args.seed + step_number,
        )
        task_seconds = time.perf_counter() - task_started
        timing["task_training_seconds"] += task_seconds
        task_updates += int(update_result["completed_optimizer_updates"])

        val_started = time.perf_counter()
        utility_after = pilot_v2.evaluate_model(
            hybrid_trainer.model, validation_x, validation_y
        )["macro_f1_fixed_six"]
        validation_seconds += time.perf_counter() - val_started
        timing["step_validation_seconds"] += validation_seconds

        utility_delta = float(utility_after - utility_before)
        reward_result = environment.calculate_v1_reward(
            utility_before=utility_before,
            utility_after=utility_after,
            action=selected_action,
        )

        # True terminal means the complete learning stream ended. A smoke
        # prefix is only a time-limit truncation and must bootstrap from the
        # actual next full-stream observation.
        done = _is_true_terminal(step_number, full_stream_length)
        truncated = (step_number == len(stream) - 1) and not done
        action_accounting = resource_accounting_snapshot(resources)
        last_action_accounting = action_accounting

        next_context = None
        if done:
            next_state = list(current_state)
            next_mask = [False] * 24
            next_release_delta = {"labels": 0, "compute": 0}
        else:
            next_sample = full_stream[step_number + 1]
            next_context = build_decision_context(
                step_index=step_number + 1,
                sample=next_sample,
                full_stream_length=full_stream_length,
                state_mode=args.state_mode,
                environment=environment,
                action_manager=action_manager,
                memory=memory,
                resources=resources,
                history=(history + [utility_delta]),
            )
            timing["state_prediction_seconds"] += next_context["state_build_seconds"]
            timing["action_mask_seconds"] += next_context["action_mask_seconds"]
            next_state = next_context["state"]
            next_mask = next_context["mask"]
            next_release_delta = next_context["release_delta"]

        next_state_sha256_f64le = vector_sha256(next_state, "float64_le")
        next_policy_input_sha256_f32le = vector_sha256(next_state, "float32_le")
        next_mask_sha256 = mask_sha256(next_mask)

        dqn_started = time.perf_counter()
        environment.store_dqn_experience(
            replay_buffer=replay_buffer,
            state=current_state,
            action_index=selected_index,
            reward_result=reward_result,
            next_state=next_state,
            done=done,
            next_feasible_mask=next_mask,
        )
        # Preview the next replay indices on a cloned private RNG.
        # The actual DQNTrainer.train() call remains unchanged.
        replay_rng_before_sha256 = rng_state_sha256(replay_buffer._rng)
        replay_sample_indices = peek_replay_sample_indices(
            replay_buffer, args.dqn_batch_size
        )
        replay_sample_performed = replay_sample_indices is not None
        replay_sample_indices_json = (
            json.dumps(replay_sample_indices, separators=(",", ":"))
            if replay_sample_performed else ""
        )
        replay_sample_indices_sha256 = (
            integer_sequence_sha256(replay_sample_indices)
            if replay_sample_performed else ""
        )
        dqn_loss = dqn_trainer.train()
        replay_rng_after_sha256 = rng_state_sha256(replay_buffer._rng)
        timing["dqn_training_seconds"] += time.perf_counter() - dqn_started
        if dqn_loss is not None:
            dqn_losses.append(float(dqn_loss))

        history.append(utility_delta)
        rows.append({
            "trace_schema_version": TRACE_SCHEMA_VERSION,
            "current_state_sha256_f64le": current_state_sha256_f64le,
            "current_policy_input_sha256_f32le": current_policy_input_sha256_f32le,
            "current_mask_sha256": current_mask_sha256,
            "action_selection_type": action_selection_type,
            "action_rng_before_sha256": action_rng_before_sha256,
            "action_rng_after_sha256": action_rng_after_sha256,
            "next_state_sha256_f64le": next_state_sha256_f64le,
            "next_policy_input_sha256_f32le": next_policy_input_sha256_f32le,
            "next_mask_sha256": next_mask_sha256,
            "replay_rng_before_sha256": replay_rng_before_sha256,
            "replay_rng_after_sha256": replay_rng_after_sha256,
            "replay_sample_performed": replay_sample_performed,
            "replay_sample_indices_json": replay_sample_indices_json,
            "replay_sample_indices_sha256": replay_sample_indices_sha256,
            "step": step_number + 1,
            "policy": args.policy,
            "state_mode": args.state_mode,
            "state_dimension": len(current_state),
            "stream_progress": current_progress,
            "epsilon": epsilon_now,
            "batch": batch_number,
            "sample_id": sample_id,
            "action_id": selected_action["id"],
            "network_action_index": selected_index,
            "current_mask_feasible_action_count": sum(current_mask),
            "current_mask_bits": "".join("1" if value else "0" for value in current_mask),
            "label_action": selected_action["label"],
            "memory_operation": selected_action["memory"],
            "compute_tier": selected_action["compute"],
            "acquired_label": acquired_label if acquired_label is not None else "",
            "utility_before_macro_f1": utility_before,
            "utility_after_macro_f1": utility_after,
            "utility_delta": utility_delta,
            "reward": float(reward_result["reward"]),
            "task_optimizer_updates": int(update_result["completed_optimizer_updates"]),
            "task_mean_loss": update_result["mean_loss"] if update_result["mean_loss"] is not None else "",
            "dqn_loss": dqn_loss if dqn_loss is not None else "",
            "memory_used": memory.get_memory_status()["used"],
            "labels_available_after_action": action_accounting["labels_available"],
            "labels_spent_total": action_accounting["labels_spent"],
            "labels_unreleased_after_action": action_accounting["labels_unreleased"],
            "compute_available_after_action": action_accounting["compute_available"],
            "compute_spent_total": action_accounting["compute_spent"],
            "compute_unreleased_after_action": action_accounting["compute_unreleased"],
            "decision_release_labels": current_context["release_delta"]["labels"],
            "decision_release_compute": current_context["release_delta"]["compute"],
            "next_decision_release_labels": next_release_delta["labels"],
            "next_decision_release_compute": next_release_delta["compute"],
            "next_mask_feasible_action_count": sum(next_mask),
            "next_mask_bits": "".join("1" if value else "0" for value in next_mask),
            "resource_decision_step": step_number + 1,
            "terminal": done,
            "truncated_prefix_boundary": truncated,
            "replay_buffer_size": len(replay_buffer),
            "policy_selection_seconds": policy_seconds,
            "action_execution_seconds": action_seconds,
            "task_training_seconds": task_seconds,
            "validation_seconds_step": validation_seconds,
        })

        # A real chronological batch boundary can be evaluated even when a
        # smoke prefix happens to end exactly on that boundary.
        has_next_full = step_number + 1 < full_stream_length
        boundary = (
            has_next_full
            and int(full_stream[step_number + 1]["batch"]) != batch_number
        )
        final_full_boundary = done and is_full_stream
        if boundary or final_full_boundary:
            stage_started = time.perf_counter()
            stage_eval = e5a_helpers._evaluate_stage_validation(
                hybrid_trainer.model, batch_validation, batch_number
            )
            timing["stage_validation_seconds"] += time.perf_counter() - stage_started
            for metric in stage_eval:
                stage_rows.append({"after_batch": batch_number, **metric})

        timing["stream_loop_wall_seconds"] += time.perf_counter() - step_started
        if next_context is not None:
            current_context = next_context

    heldout_metrics = None
    if is_full_stream:
        test_started = time.perf_counter()
        heldout_metrics = e5a_helpers._heldout_test_metrics(
            hybrid_trainer.model, prepared
        )
        timing["heldout_test_seconds"] += time.perf_counter() - test_started

    end_to_end_seconds = time.perf_counter() - end_to_end_started
    final_accounting = resource_accounting_snapshot(resources)
    dqn_training_steps = dqn_trainer.training_steps

    output_dir.mkdir(parents=True, exist_ok=True)
    steps_path = output_dir / "steps.csv"
    with steps_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    stage_path = output_dir / "stage_validation_trajectory.csv"
    if stage_rows:
        with stage_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(stage_rows[0].keys()))
            writer.writeheader()
            writer.writerows(stage_rows)

    task_model_path = output_dir / "task_model_final.pt"
    torch.save(hybrid_trainer.model.state_dict(), task_model_path)
    dqn_model_path = output_dir / "dqn_controller_final.pt"
    torch.save({
        "online_network": dqn_agent.online_network.state_dict(),
        "target_network": dqn_agent.target_network.state_dict(),
    }, dqn_model_path)

    resource_path = output_dir / "resource_accounting.json"
    resource_path.write_text(
        json.dumps({
            "final_after_bootstrap_context": final_accounting,
            "after_last_processed_action": last_action_accounting,
        }, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    core_source_paths = {
        "environment": PROJECT_ROOT / "src" / "environment" / "environment.py",
        "action_manager": PROJECT_ROOT / "src" / "action_manager.py",
        "decision_functions": PROJECT_ROOT / "src" / "decision_functions.py",
        "dqn_agent": PROJECT_ROOT / "src" / "dqn_agent.py",
        "dqn_trainer": PROJECT_ROOT / "src" / "dqn_trainer.py",
        "state_builder": PROJECT_ROOT / "src" / "state_builder.py",
        "state_encoder": PROJECT_ROOT / "src" / "state_encoder.py",
    }
    missing_core = [str(path) for path in core_source_paths.values() if not path.is_file()]
    if missing_core:
        raise FileNotFoundError("Missing core source files for manifest: " + ", ".join(missing_core))
    core_source_hashes = {
        name: _sha256_file(path) for name, path in core_source_paths.items()
    }

    summary = {
        "experiment_id": EXPERIMENT_ID,
        "run_role": args.run_role,
        "runtime_versions": {
            "python": sys.version,
            "numpy": np.__version__,
            "pytorch": torch.__version__,
        },
        "trace_instrumentation": {
            "schema_version": TRACE_SCHEMA_VERSION,
            "state_hashes": "canonical little-endian float64 state and float32 policy-input vectors, including shape and schema domain",
            "mask_hashes": "24 Boolean action-mask bytes with schema domain",
            "action_rng": "before/after state fingerprints; branch preview uses a deep copy and does not advance the original RNG",
            "replay_rng": "before/after private RNG state fingerprints; sampled indices previewed on a deep copy",
            "replay_sampling": "actual DQNTrainer.train() and ReplayBuffer.sample() calls remain unchanged",
        },
        "parent_experiment_id": PARENT_EXPERIMENT_ID,
        "frozen_pilot_id": FROZEN_PILOT_ID,
        "policy": args.policy,
        "status": "completed_full_stream_single_seed" if is_full_stream else "completed_smoke_prefix",
        "seed": args.seed,
        "steps_processed": len(rows),
        "full_stream_steps": full_stream_length,
        "full_stream_evaluated": bool(is_full_stream),
        "smoke_prefix_is_truncated_not_terminal": bool(is_smoke_prefix),
        "state_representation": {
            "mode": args.state_mode,
            "base_dimension": base_state_dim,
            "actual_dimension": actual_state_dim,
            "progress_feature_appended": args.state_mode == "progress",
            "progress_definition": "zero-based step_index/(T-1) for T>1; 0 for T=1",
            "progress_horizon": "full learning-stream length, including smoke-prefix runs",
            "compute_normalization_denominator": args.compute_budget,
        },
        "progressive_resource_release": {
            "formula": "floor(total_budget * one_based_decision_step / full_stream_steps)",
            "decision_steps_are_one_based": True,
            "initial_available_labels": 0,
            "initial_available_compute": 0,
            "unspent_released_resources_carry_forward": True,
            "resource_horizon": full_stream_length,
            "compute_budget_total": args.compute_budget,
            "compute_budget_tier1_equivalents": COMPUTE_BUDGET_TO_TIER1_EQUIVALENTS[args.compute_budget],
            "label_budget_total": INITIAL_LABEL_BUDGET,
            "accounting_after_final_processed_action": last_action_accounting,
            "accounting_after_final_bootstrap_context": final_accounting,
        },
        "controller_initialization": controller_initialization,
        "random_number_protocol": {
            "controller_seed": controller_initialization["controller_init_seed"],
            "action_rng_seed": action_rng_seed,
            "replay_rng_seed": replay_rng_seed,
            "action_and_replay_rngs_are_independent": True,
        },
        "label_budget_initial": INITIAL_LABEL_BUDGET,
        "labels_acquired": acquired_labels,
        "labels_spent": final_accounting["labels_spent"],
        "labels_available_final": final_accounting["labels_available"],
        "labels_unreleased_final": final_accounting["labels_unreleased"],
        "compute_budget_initial": args.compute_budget,
        "compute_budget_spent": final_accounting["compute_spent"],
        "compute_budget_available_final": final_accounting["compute_available"],
        "compute_budget_unreleased_final": final_accounting["compute_unreleased"],
        "compute_budget_released_final": final_accounting["compute_released"],
        "compute_budget_scope": "task-learner compute tier costs only; policy/controller, state-prediction and evaluator costs are measured separately",
        "task_optimizer_updates": task_updates,
        "compute_update_mapping": pilot_v2.COMPUTE_TO_UPDATES,
        "compute_update_mapping_status": "provisional pilot mapping; not FLOPs, energy, or hardware-independent compute",
        "memory_capacity_examples": MEMORY_CAPACITY,
        "memory_final_used": memory.get_memory_status()["used"],
        "memory_operations": memory_operation_counts,
        "dqn_training_steps": dqn_training_steps,
        "dqn_mean_training_loss": float(np.mean(dqn_losses)) if dqn_losses else None,
        "epsilon_schedule": {
            "start": args.epsilon_start,
            "end": args.epsilon_end,
            "shape": "linear across full stream horizon; independent of smoke-prefix length",
        },
        "task_learner_configuration": {
            "architecture": "SmallMLP 128-64-6",
            "optimizer": "Adam",
            "learning_rate": args.learning_rate,
            "device": "CPU",
        },
        "dqn_controller_configuration": {
            "architecture": "DQN 128-128 hidden layers, 24 actions",
            "state_dimension": actual_state_dim,
            "gamma": args.gamma,
            "learning_rate": 0.001,
            "replay_capacity": args.dqn_replay_capacity,
            "batch_size": args.dqn_batch_size,
            "target_update_frequency": args.target_update_frequency,
            "optimization_frequency": "every stream step after replay warm-up",
        },
        "reward_weights": {
            "label": args.label_cost_weight,
            "memory": args.memory_cost_weight,
            "compute": args.compute_cost_weight,
            "forgetting_weight": 0.0,
        },
        "stage_validation_trajectory": stage_rows,
        "validation_forgetting_proxy_macro_f1": e5a_helpers._forgetting_proxy(stage_rows),
        "heldout_test": heldout_metrics,
        "same_seed_pairing": {
            "initial_task_model_sha256": task_initial_hash,
            "split_manifest_sha256": split_signature,
            "full_stream_sample_ids_sha256": _stable_json_hash(
                [sample["sample_id"] for sample in full_stream]
            ),
            "processed_prefix_sample_ids_sha256": _stable_json_hash(
                [sample["sample_id"] for sample in stream]
            ),
            "dataset_batch_sha256": data_hashes,
            "prediction_checkpoint_sha256": _sha256_file(checkpoint),
            "frozen_pilot_source_sha256": frozen_pilot_hash,
            "parent_runner_helper_source_sha256": shared_helper_hash,
            "runtime_adapter_source_sha256": _sha256_file(runtime_adapter_path),
            "action_mask_source_sha256": _sha256_file(action_mask_path),
            "progressive_resource_manager_source_sha256": _sha256_file(resource_manager_path),
            "core_source_sha256": core_source_hashes,
            "historical_v2_runner_source_sha256": _sha256_file(
                PROJECT_ROOT / "experiments" / "open_world_progress_state_e5a_v2.py"
            ),
            "confirmatory_runner_source_sha256": _sha256_file(Path(__file__).resolve()),
            "confirmatory_lock_source_sha256": _sha256_file(
                Path(confirmatory_lock.__file__).resolve()
            ),
            "trace_module_source_sha256": _sha256_file(
                PROJECT_ROOT / "src" / "e5a_v2_trace.py"
            ),
        },
        "timing_seconds": {
            **timing,
            "end_to_end_run_seconds": end_to_end_seconds,
            "timing_note": "Per-component timers are nested within the stream-loop/end-to-end timers; do not add them to infer wall time.",
        },
        "limitations": [
            "Six known classes only; unknown-class discovery/open-set recognition is not evaluated.",
            "Memory capacity is measured in records, not bytes or RAM.",
            "Compute tiers are provisional proxy costs; controller/evaluator compute is not debited from task budget.",
            "Reward has no explicit forgetting penalty; forgetting is reported separately using validation-only stage-boundary measurements.",
            "The current environment uses fixed REPLACE slot 0; the policy does not select a memory victim. DISCARD drops the incoming sample and leaves persistent memory unchanged.",
            "The stratified split construction uses class labels; held-out test labels are never used for training, reward, or policy selection.",
            "The 10% per-batch validation subset is repeatedly used for within-run reward; this pilot protocol may permit adaptation to validation feedback.",
            "A smoke prefix is an execution-path check, not evidence of policy effectiveness; its final replay transition bootstraps from the next full-stream state and is not marked terminal.",
            "Both state arms share the same progressive release schedule and action mask. Feasible-action masks expose environment feasibility, including future-compute affordability constraints; conclusions are conditional on this observation protocol.",
            "This runner imports reusable helper routines from the parent E5A runner; their source hash is recorded to preserve dependency provenance.",
        ],
        "artifacts": {
            "steps_csv": str(steps_path),
            "stage_validation_csv": str(stage_path) if stage_rows else None,
            "task_model": str(task_model_path),
            "dqn_controller": str(dqn_model_path),
            "resource_accounting": str(resource_path),
        },
    }
    if confirmatory_schedule is not None:
        summary["confirmatory_schedule"] = confirmatory_schedule
        summary["command_line"] = list(sys.argv)
        summary["run_configuration"] = vars(args).copy()

        # Artifacts are written in the private attempt directory but published
        # under the frozen final directory after successful completion.
        for artifact_name, artifact_value in summary["artifacts"].items():
            if artifact_value is not None:
                summary["artifacts"][artifact_name] = str(
                    attempt_lease.final_dir / Path(artifact_value).name
                )

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return summary


def run_one(args: argparse.Namespace) -> dict[str, Any]:
    """Run development directly or confirmatory work under a retry-safe lease."""
    if args.run_role != "confirmatory":
        return _run_one_impl(args)

    _validate_args(args)

    schedule_metadata = confirmatory_lock.validate_confirmatory_invocation(
        args,
        Path(__file__).resolve(),
    )

    lease = confirmatory_lock.begin_confirmatory_attempt(
        args.output_dir,
        schedule_metadata,
    )

    try:
        summary = _run_one_impl(args, attempt_lease=lease)
        lease.commit()
        return summary
    except BaseException as exc:
        if not lease.committed:
            lease.fail(exc)
        raise
    finally:
        lease.release()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=EXPERIMENT_ID)
    parser.add_argument("--policy", choices=POLICIES, default="dqn")
    parser.add_argument("--state-mode", choices=STATE_MODES, required=True)
    parser.add_argument("--compute-budget", type=int, choices=COMPUTE_BUDGETS, required=True)
    parser.add_argument("--seed", type=int, default=52)
    parser.add_argument(
        "--run-role", choices=("development", "confirmatory"),
        default="development",
        help="Use confirmatory only for frozen scheduled runs.",
    )
    parser.add_argument(
        "--run-number",
        type=int,
        default=None,
        help="Mandatory schedule row number 1-60 for confirmatory runs.",
    )
    parser.add_argument(
        "--max-steps", type=int, default=40,
        help="Positive value runs a smoke prefix; 0 processes the complete stream.",
    )
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--dqn-batch-size", type=int, default=32)
    parser.add_argument("--dqn-replay-capacity", type=int, default=5000)
    parser.add_argument("--target-update-frequency", type=int, default=100)
    parser.add_argument("--label-cost-weight", type=float, default=0.01)
    parser.add_argument("--compute-cost-weight", type=float, default=0.0001)
    parser.add_argument("--memory-cost-weight", type=float, default=0.001)
    parser.add_argument("--data-dir", default="data/raw/gas_sensor_array_drift/Dataset")
    parser.add_argument(
        "--prediction-checkpoint",
        default="experiments/results/static_baseline_100_seed42/model_and_scaler.pt",
    )
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    if args.output_dir is None:
        suffix = f"_smoke_{args.max_steps}" if args.max_steps > 0 else ""
        args.output_dir = (
            f"experiments/results/progress_state_e5a_v2_confirmatory_v1/budget_{args.compute_budget}/"
            f"{args.state_mode}/seed_{args.seed}{suffix}"
        )
    return args


if __name__ == "__main__":
    run_one(parse_args())
