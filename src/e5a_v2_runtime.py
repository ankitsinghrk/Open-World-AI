"""Runtime adapters for the E5A v2 progressive-resource experiment.

This module keeps the historical E5A v1 runner and core Environment code
untouched. It coordinates one-based progressive releases with the existing
Environment action mask and the separately audited E5A v2 overlay.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from src.e5a_v2_action_mask import build_e5a_v2_action_mask


def release_resources_for_decision(resource_manager: Any, step: int) -> dict[str, int]:
    """Release resources for one-based decision ``step``.

    Repeated calls for the same step are safe because the progressive manager
    guarantees idempotence for its most recently released step.
    """
    release = getattr(resource_manager, "release_for_step", None)
    if not callable(release):
        raise TypeError("resource_manager must provide release_for_step(step)")
    result = release(step)
    if not isinstance(result, dict) or set(result) != {"labels", "compute"}:
        raise RuntimeError("Progressive resource manager returned invalid release data")
    for name, amount in result.items():
        if not isinstance(amount, int) or isinstance(amount, bool) or amount < 0:
            raise RuntimeError(f"Invalid released {name} amount")
    return result


def _validate_non_negative_int(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def build_e5a_v2_runtime_action_mask(
    environment: Any,
    action_manager: Any,
    memory_manager: Any,
    resource_manager: Any,
    compute_costs: Mapping[int, int],
) -> list[bool]:
    """Build the V2 mask from current released resources and future capacity.

    The Environment's base mask remains authoritative for currently available
    labels, compute, and memory capacity. The V2 overlay then applies the
    experiment constraints. A label-only STORE/REPLACE is allowed only when:
      1. at least one future decision remains (some compute is unreleased), and
      2. available + unreleased compute can eventually fund at least one
         positive compute tier.

    This prevents storing a labelled record that can never be replay-trained
    because the remaining compute balance is below the cheapest update cost.
    """
    if not isinstance(compute_costs, Mapping) or 0 not in compute_costs:
        raise ValueError("compute_costs must map compute tiers to costs")

    positive_costs = []
    for tier, cost in compute_costs.items():
        if (
            not isinstance(tier, int)
            or isinstance(tier, bool)
            or tier not in (0, 1, 2, 3)
        ):
            raise ValueError("compute_costs contains an invalid tier")
        if not isinstance(cost, int) or isinstance(cost, bool) or cost < 0:
            raise ValueError("compute_costs must contain non-negative integer costs")
        if tier > 0:
            if cost <= 0:
                raise ValueError("positive compute tiers must have positive costs")
            positive_costs.append(cost)

    if compute_costs[0] != 0 or not positive_costs:
        raise ValueError("tier 0 must cost zero and positive tiers must exist")

    base_mask = environment.build_action_mask()
    actions = action_manager.generate_actions()
    memory_status = memory_manager.get_memory_status()
    resources = resource_manager.get_resources()
    accounting = resource_manager.get_accounting()

    if not isinstance(memory_status, dict) or "used" not in memory_status:
        raise RuntimeError("Memory manager returned invalid memory status")
    memory_used = _validate_non_negative_int(memory_status["used"], "memory_used")

    if not isinstance(resources, dict) or "compute" not in resources:
        raise RuntimeError("Resource manager returned invalid resource balances")
    compute_available = _validate_non_negative_int(
        resources["compute"], "compute_available"
    )

    if not isinstance(accounting, dict) or "compute_unreleased" not in accounting:
        raise RuntimeError("Resource manager returned invalid accounting data")
    compute_unreleased = _validate_non_negative_int(
        accounting["compute_unreleased"], "compute_unreleased"
    )

    mask = build_e5a_v2_action_mask(
        base_mask=base_mask,
        actions=actions,
        memory_used=memory_used,
        future_compute_remaining=compute_unreleased,
    )

    # The initial overlay checks whether future compute is non-zero. Refine
    # that condition using the actual remaining spendable pool: available
    # credits carry forward, and all unreleased credits are released by T.
    can_fund_future_update = (
        compute_unreleased > 0
        and compute_available + compute_unreleased >= min(positive_costs)
    )
    if not can_fund_future_update:
        for index, action in enumerate(actions):
            if (
                action["label"] == 1
                and action["memory"] in ("STORE", "REPLACE")
                and action["compute"] == 0
            ):
                mask[index] = False

    if len(mask) != 24 or any(type(value) is not bool for value in mask):
        raise RuntimeError("V2 runtime produced an invalid action mask")
    if not mask[0]:
        raise RuntimeError("V2 runtime must preserve ABSTAIN (action ID 1)")
    if not any(mask):
        raise RuntimeError("V2 runtime produced an empty action mask")

    return mask


def validate_selected_action_index(action_index: int, feasible_mask: Sequence[bool]) -> None:
    """Fail closed if a selected DQN index is not allowed by the V2 mask."""
    if (
        not isinstance(action_index, int)
        or isinstance(action_index, bool)
        or not 0 <= action_index < 24
    ):
        raise ValueError("action_index must be an integer from 0 through 23")
    if not isinstance(feasible_mask, (list, tuple)) or len(feasible_mask) != 24:
        raise ValueError("feasible_mask must contain 24 Boolean values")
    if any(type(value) is not bool for value in feasible_mask):
        raise ValueError("feasible_mask must contain only Boolean values")
    if not any(feasible_mask):
        raise ValueError("feasible_mask cannot be empty")
    if not feasible_mask[action_index]:
        raise ValueError("Selected action is forbidden by the V2 feasibility mask")


def resource_accounting_snapshot(resource_manager: Any) -> dict[str, int]:
    """Return and validate the complete accounting state for run diagnostics."""
    accounting = resource_manager.get_accounting()
    required = (
        "total_steps",
        "last_released_step",
        "labels_total",
        "labels_released",
        "labels_available",
        "labels_spent",
        "labels_unreleased",
        "compute_total",
        "compute_released",
        "compute_available",
        "compute_spent",
        "compute_unreleased",
    )
    if not isinstance(accounting, dict) or any(key not in accounting for key in required):
        raise RuntimeError("Resource accounting snapshot is incomplete")
    snapshot: dict[str, int] = {}
    for key in required:
        snapshot[key] = _validate_non_negative_int(accounting[key], key)

    if snapshot["labels_released"] != (
        snapshot["labels_available"] + snapshot["labels_spent"]
    ):
        raise RuntimeError("Label released = available + spent invariant failed")
    if snapshot["labels_total"] != (
        snapshot["labels_released"] + snapshot["labels_unreleased"]
    ):
        raise RuntimeError("Label total = released + unreleased invariant failed")
    if snapshot["compute_released"] != (
        snapshot["compute_available"] + snapshot["compute_spent"]
    ):
        raise RuntimeError("Compute released = available + spent invariant failed")
    if snapshot["compute_total"] != (
        snapshot["compute_released"] + snapshot["compute_unreleased"]
    ):
        raise RuntimeError("Compute total = released + unreleased invariant failed")
    return snapshot
