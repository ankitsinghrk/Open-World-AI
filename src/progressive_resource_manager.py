"""Progressive, cumulative resource release for the E5A v2 experiment.

This module is deliberately separate from the legacy ResourceManager.
Resources are released cumulatively over a fixed stream horizon. Unspent
released resources carry forward; spending and rollback affect only the
available/spent split, never the amount already released.
"""

from __future__ import annotations


class ProgressiveResourceManager:
    """Manage label and compute budgets released over ``total_steps``.

    At the beginning of one-based decision step ``t``, cumulative released
    resources are:

        released(t) = floor(total_budget * t / total_steps)

    The class exposes ``label_budget`` and ``compute_budget`` as the currently
    available balances so it can satisfy the read interface used by the
    existing Environment action-execution and rollback code.

    ``release_for_step`` must be called sequentially. Repeating the most
    recently released step is idempotent and returns zero new release, which
    supports safe next-state construction without accidentally double-crediting
    resources.
    """

    def __init__(
        self,
        label_budget: int,
        compute_budget: int,
        total_steps: int,
    ) -> None:
        self._validate_non_negative_integer(label_budget, "label_budget")
        self._validate_non_negative_integer(compute_budget, "compute_budget")
        self._validate_positive_integer(total_steps, "total_steps")

        self.total_label_budget = label_budget
        self.total_compute_budget = compute_budget
        self.initial_label_budget = label_budget
        self.initial_compute_budget = compute_budget
        self.total_steps = total_steps

        self._label_budget = 0
        self._compute_budget = 0
        self._labels_released = 0
        self._compute_released = 0
        self._labels_spent = 0
        self._compute_spent = 0
        self._last_released_step = 0

        self._assert_invariants()

    @staticmethod
    def _validate_non_negative_integer(value: int, name: str) -> None:
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")

    @staticmethod
    def _validate_positive_integer(value: int, name: str) -> None:
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")

    @property
    def label_budget(self) -> int:
        """Currently available labels (Environment-compatible read property)."""
        return self._label_budget

    @property
    def compute_budget(self) -> int:
        """Currently available compute (Environment-compatible read property)."""
        return self._compute_budget

    @property
    def last_released_step(self) -> int:
        return self._last_released_step

    def release_for_step(self, step: int) -> dict[str, int]:
        """Release this step's cumulative allocation before action selection.

        ``step`` is one-based and must be the next unreleased step. Calling
        this method again for the same step is safe and releases nothing.
        Skipped or out-of-order steps are rejected to prevent silent budget
        schedule corruption.
        """
        self._validate_positive_integer(step, "step")
        if step > self.total_steps:
            raise ValueError("step cannot exceed total_steps")

        if step == self._last_released_step:
            return {"labels": 0, "compute": 0}

        expected_step = self._last_released_step + 1
        if step != expected_step:
            raise ValueError(
                f"Resource release must be sequential; expected step {expected_step}, got {step}"
            )

        target_labels_released = (
            self.total_label_budget * step
        ) // self.total_steps
        target_compute_released = (
            self.total_compute_budget * step
        ) // self.total_steps

        newly_released_labels = target_labels_released - self._labels_released
        newly_released_compute = target_compute_released - self._compute_released

        if newly_released_labels < 0 or newly_released_compute < 0:
            raise RuntimeError("Cumulative resource release cannot decrease")

        self._label_budget += newly_released_labels
        self._compute_budget += newly_released_compute
        self._labels_released = target_labels_released
        self._compute_released = target_compute_released
        self._last_released_step = step

        self._assert_invariants()
        return {
            "labels": newly_released_labels,
            "compute": newly_released_compute,
        }

    def consume_label(self) -> int:
        """Spend one currently available label."""
        if self._label_budget <= 0:
            raise ValueError("Label budget is not currently available")

        self._label_budget -= 1
        self._labels_spent += 1
        self._assert_invariants()
        return self._label_budget

    def consume_compute(self, cost: int) -> int:
        """Spend an integer compute cost from the currently available balance."""
        self._validate_non_negative_integer(cost, "compute cost")
        if cost > self._compute_budget:
            raise ValueError("Compute budget currently available is insufficient")

        self._compute_budget -= cost
        self._compute_spent += cost
        self._assert_invariants()
        return self._compute_budget

    def restore_label(self) -> int:
        """Rollback one previously consumed label after a failed action."""
        if self._labels_spent <= 0:
            raise ValueError("No consumed label is available to restore")

        self._labels_spent -= 1
        self._label_budget += 1
        self._assert_invariants()
        return self._label_budget

    def restore_compute(self, amount: int) -> int:
        """Rollback previously consumed compute after a failed action."""
        self._validate_positive_integer(amount, "compute restore amount")
        if amount > self._compute_spent:
            raise ValueError("Cannot restore more compute than has been spent")

        self._compute_spent -= amount
        self._compute_budget += amount
        self._assert_invariants()
        return self._compute_budget

    def get_resources(self) -> dict[str, int]:
        """Return available balances using the legacy Environment key names."""
        return {
            "labels": self._label_budget,
            "compute": self._compute_budget,
        }

    def get_accounting(self) -> dict[str, int]:
        """Return complete resource accounting for diagnostics and manifests."""
        return {
            "total_steps": self.total_steps,
            "last_released_step": self._last_released_step,
            "labels_total": self.total_label_budget,
            "labels_released": self._labels_released,
            "labels_available": self._label_budget,
            "labels_spent": self._labels_spent,
            "labels_unreleased": self.total_label_budget - self._labels_released,
            "compute_total": self.total_compute_budget,
            "compute_released": self._compute_released,
            "compute_available": self._compute_budget,
            "compute_spent": self._compute_spent,
            "compute_unreleased": self.total_compute_budget - self._compute_released,
        }

    def _assert_invariants(self) -> None:
        if self._label_budget < 0 or self._compute_budget < 0:
            raise RuntimeError("Available resource balances cannot be negative")
        if self._labels_spent < 0 or self._compute_spent < 0:
            raise RuntimeError("Spent resource balances cannot be negative")
        if self._labels_released != self._label_budget + self._labels_spent:
            raise RuntimeError("Label accounting invariant violated")
        if self._compute_released != self._compute_budget + self._compute_spent:
            raise RuntimeError("Compute accounting invariant violated")
        if not 0 <= self._labels_released <= self.total_label_budget:
            raise RuntimeError("Released label budget is outside total budget")
        if not 0 <= self._compute_released <= self.total_compute_budget:
            raise RuntimeError("Released compute budget is outside total budget")
        if not 0 <= self._last_released_step <= self.total_steps:
            raise RuntimeError("Released step is outside the stream horizon")
