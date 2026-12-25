"""Shared action-mask constraints for the E5A v2 experiment.

This module is intentionally separate from the historical E5A v1 runner.
It applies experiment-level constraints on top of the Environment's base
resource/memory feasibility mask. It does not modify or replace that base
mask, except that it validates the invariant that ABSTAIN (action ID 1) is
already feasible at zero resource cost.
"""

from __future__ import annotations

from typing import Any, Sequence


ACTION_COUNT = 24
ABSTAIN_ACTION_ID = 1


def _require_non_negative_integer(value: Any, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def build_e5a_v2_action_mask(
    base_mask: Sequence[bool],
    actions: Sequence[dict[str, Any]],
    memory_used: int,
    future_compute_remaining: int,
) -> list[bool]:
    """Build the common E5A v2 feasibility mask for either state mode.

    ``base_mask`` must come from ``Environment.build_action_mask()`` and
    therefore already encodes currently released label/compute balances and
    hard memory-capacity constraints. ``future_compute_remaining`` is the
    not-yet-released compute amount from the progressive resource manager.

    Experiment-level rules:
      * ABSTAIN (ID 1: no label, DISCARD, tier 0) remains feasible.
      * STORE/REPLACE without acquiring a label are prohibited.
      * Positive compute without a new label is prohibited when memory is
        empty, because there is no labelled replay record to train on.
      * Label + DISCARD + tier 0 is prohibited: the acquired label is neither
        retained nor used for an optimizer update.
      * Label-only STORE/REPLACE is permitted while some compute budget is
        still unreleased, allowing the labelled record to enter future replay.
        It is prohibited once no future compute release remains.

    Actions that are infeasible in ``base_mask`` can never be re-enabled.
    """
    _require_non_negative_integer(memory_used, "memory_used")
    _require_non_negative_integer(
        future_compute_remaining, "future_compute_remaining"
    )

    if not isinstance(base_mask, (list, tuple)) or len(base_mask) != ACTION_COUNT:
        raise ValueError("base_mask must be a 24-element list or tuple")
    if any(type(value) is not bool for value in base_mask):
        raise ValueError("base_mask must contain only Boolean values")

    if not isinstance(actions, (list, tuple)) or len(actions) != ACTION_COUNT:
        raise ValueError("actions must contain exactly 24 action dictionaries")

    # The project uses action ID as the stable network-order index + 1.
    # Validate the full order so a malformed action list cannot silently
    # apply constraints to the wrong DQN output positions.
    for index, action in enumerate(actions):
        if not isinstance(action, dict):
            raise ValueError(f"actions[{index}] must be a dictionary")
        expected_id = index + 1
        if action.get("id") != expected_id:
            raise ValueError(
                "actions must be in canonical order with IDs 1 through 24"
            )
        if action.get("label") not in (0, 1) or type(action.get("label")) is not int:
            raise ValueError(f"Action {expected_id} has an invalid label choice")
        if action.get("memory") not in ("DISCARD", "STORE", "REPLACE"):
            raise ValueError(f"Action {expected_id} has an invalid memory operation")
        if (
            not isinstance(action.get("compute"), int)
            or isinstance(action.get("compute"), bool)
            or action["compute"] not in (0, 1, 2, 3)
        ):
            raise ValueError(f"Action {expected_id} has an invalid compute tier")

    abstain = actions[ABSTAIN_ACTION_ID - 1]
    if not (
        abstain["label"] == 0
        and abstain["memory"] == "DISCARD"
        and abstain["compute"] == 0
    ):
        raise ValueError("Action ID 1 must be the canonical ABSTAIN action")
    if not base_mask[ABSTAIN_ACTION_ID - 1]:
        raise RuntimeError(
            "Environment base mask unexpectedly marks zero-cost ABSTAIN infeasible"
        )

    mask = list(base_mask)

    for index, action in enumerate(actions):
        label_choice = action["label"]
        operation = action["memory"]
        compute_tier = action["compute"]

        # Never retain an observation that has not been labelled: the current
        # execution path has no later relabelling operation.
        if label_choice == 0 and operation in ("STORE", "REPLACE"):
            mask[index] = False
            continue

        # With empty memory, compute without a newly acquired label has no
        # labelled replay sample to train on. Labelled current-sample training
        # (including label + DISCARD + positive compute) remains allowed.
        if memory_used == 0 and label_choice == 0 and compute_tier > 0:
            mask[index] = False
            continue

        # A label with DISCARD and zero compute is acquired but neither
        # retained in memory nor used for task-learner updates.
        if (
            label_choice == 1
            and operation == "DISCARD"
            and compute_tier == 0
        ):
            mask[index] = False
            continue

        # A labelled record stored with tier 0 is useful only if compute can
        # still be released later for replay-based learning.
        if (
            label_choice == 1
            and operation in ("STORE", "REPLACE")
            and compute_tier == 0
            and future_compute_remaining == 0
        ):
            mask[index] = False

    if not any(mask):
        raise RuntimeError("E5A v2 action mask contains no feasible action")

    # Defensive postcondition: the fallback action must never disappear.
    if not mask[ABSTAIN_ACTION_ID - 1]:
        raise RuntimeError("E5A v2 action mask unexpectedly removed ABSTAIN")

    return mask
