"""Side-effect-free trace helpers for the E5A V2 confirmatory runner.

All RNG inspection is performed on deep copies. The helpers never advance the
actual action-selection or replay-buffer RNG streams.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from typing import Any

import numpy as np

TRACE_SCHEMA_VERSION = "e5a-v2-trace-v1"


def _hash_with_domain(domain: bytes, payload: bytes) -> str:
    digest = hashlib.sha256()
    digest.update(domain)
    digest.update(b"\x00")
    digest.update(payload)
    return digest.hexdigest()


def vector_sha256(values: Any, dtype: str) -> str:
    """Hash a finite 1-D state using an explicit little-endian float schema."""
    dtype_map = {
        "float64_le": np.dtype("<f8"),
        "float32_le": np.dtype("<f4"),
    }
    if dtype not in dtype_map:
        raise ValueError("dtype must be 'float64_le' or 'float32_le'")

    array = np.asarray(values, dtype=dtype_map[dtype])
    if array.ndim != 1 or array.size == 0:
        raise ValueError("state must be a non-empty one-dimensional vector")
    if not np.isfinite(array).all():
        raise ValueError("state must contain only finite values")
    array = np.ascontiguousarray(array)

    header = json.dumps(
        {"schema": TRACE_SCHEMA_VERSION, "dtype": dtype, "shape": list(array.shape)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return _hash_with_domain(b"e5a-v2-state", header + b"\x00" + array.tobytes(order="C"))


def mask_sha256(mask: Any) -> str:
    """Hash the 24-element Boolean action mask without coercing non-booleans."""
    array = np.asarray(mask)
    if array.shape != (24,) or array.dtype != np.dtype(bool):
        raise ValueError("action mask must be exactly 24 Boolean values")
    payload = np.ascontiguousarray(array, dtype=np.uint8).tobytes(order="C")
    return _hash_with_domain(b"e5a-v2-action-mask-bool24-v1", payload)


def _jsonable_rng_state(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_jsonable_rng_state(item) for item in value]
    if isinstance(value, list):
        return [_jsonable_rng_state(item) for item in value]
    if isinstance(value, (int, str)) or value is None:
        return value
    raise TypeError(f"Unsupported RNG state member: {type(value).__name__}")


def rng_state_sha256(rng: Any) -> str:
    """Return a canonical SHA-256 fingerprint of a random.Random state."""
    getstate = getattr(rng, "getstate", None)
    if not callable(getstate):
        raise TypeError("rng must expose getstate()")
    state = _jsonable_rng_state(getstate())
    payload = json.dumps(state, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    return _hash_with_domain(b"python-random-state-v1", payload)


def peek_action_selection_type(rng: Any, epsilon: float) -> str:
    """Predict the selector branch using a cloned RNG; do not mutate rng."""
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
        raise ValueError("epsilon must be numeric")
    if not math.isfinite(epsilon) or not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must be finite and lie in [0, 1]")
    random_method = getattr(rng, "random", None)
    if not callable(random_method):
        raise TypeError("rng must expose random()")
    shadow_rng = copy.deepcopy(rng)
    return "explore" if shadow_rng.random() < float(epsilon) else "greedy"


def peek_replay_sample_indices(replay_buffer: Any, batch_size: int) -> list[int] | None:
    """Preview the next replay sample on a cloned private RNG.

    Returns None when the buffer has not reached the batch-size warm-up
    threshold. This mirrors V1RingReplayBuffer.sample(), which samples from
    range(_size) using its private _rng.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    size = getattr(replay_buffer, "_size", None)
    rng = getattr(replay_buffer, "_rng", None)
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise TypeError("replay_buffer must expose a non-negative integer _size")
    if rng is None or not callable(getattr(rng, "sample", None)):
        raise TypeError("replay_buffer must expose a private _rng with sample()")
    if size < batch_size:
        return None
    shadow_rng = copy.deepcopy(rng)
    return [int(index) for index in shadow_rng.sample(range(size), batch_size)]


def integer_sequence_sha256(values: list[int]) -> str:
    """Hash a sequence of integer replay indices with an explicit schema."""
    if not isinstance(values, list) or any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in values
    ):
        raise ValueError("values must be a list of non-negative integers")
    payload = json.dumps(values, separators=(",", ":")).encode("ascii")
    return _hash_with_domain(b"e5a-v2-replay-indices-int-list-v1", payload)
