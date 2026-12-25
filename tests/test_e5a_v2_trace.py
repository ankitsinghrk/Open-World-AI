import random
import unittest

import numpy as np

from experiments.open_world_progress_state_e5a import V1RingReplayBuffer

from src.e5a_v2_trace import (
    TRACE_SCHEMA_VERSION,
    integer_sequence_sha256,
    mask_sha256,
    peek_action_selection_type,
    peek_replay_sample_indices,
    rng_state_sha256,
    vector_sha256,
)


class FakeReplayBuffer:
    def __init__(self, size, seed):
        self._size = size
        self._rng = random.Random(seed)


class E5AV2TraceTests(unittest.TestCase):
    def test_schema_version_is_fixed(self):
        self.assertEqual(TRACE_SCHEMA_VERSION, "e5a-v2-trace-v1")

    def test_vector_hash_is_stable_and_shape_sensitive(self):
        vector = [0.25, -1.5, 3.0]
        first = vector_sha256(vector, "float64_le")
        self.assertEqual(first, vector_sha256(vector, "float64_le"))
        self.assertNotEqual(first, vector_sha256(vector, "float32_le"))
        self.assertNotEqual(first, vector_sha256([0.25, -1.5, 3.0, 0.0], "float64_le"))
        self.assertNotEqual(first, vector_sha256([0.25, -1.5, 3.0001], "float64_le"))

    def test_vector_hash_rejects_invalid_vectors(self):
        with self.assertRaises(ValueError):
            vector_sha256([], "float64_le")
        with self.assertRaises(ValueError):
            vector_sha256([[1.0, 2.0]], "float64_le")
        with self.assertRaises(ValueError):
            vector_sha256([1.0, float("nan")], "float64_le")
        with self.assertRaises(ValueError):
            vector_sha256([1.0], "float16")

    def test_mask_hash_is_stable_and_strict(self):
        mask = [False] * 24
        mask[3] = True
        mask[19] = True
        digest = mask_sha256(mask)
        self.assertEqual(digest, mask_sha256(mask))
        changed = list(mask)
        changed[4] = True
        self.assertNotEqual(digest, mask_sha256(changed))
        with self.assertRaises(ValueError):
            mask_sha256([0] * 24)
        with self.assertRaises(ValueError):
            mask_sha256([False] * 23)

    def test_action_branch_peek_does_not_advance_rng(self):
        for seed in (0, 42, 2026):
            for epsilon in (0.0, 0.25, 1.0):
                rng = random.Random(seed)
                before = rng.getstate()
                branch = peek_action_selection_type(rng, epsilon)
                self.assertEqual(rng.getstate(), before)

                reference = random.Random(seed)
                expected = "explore" if reference.random() < epsilon else "greedy"
                self.assertEqual(branch, expected)
                self.assertEqual(rng_state_sha256(rng), rng_state_sha256(random.Random(seed)))

    def test_replay_sample_peek_matches_next_actual_sample(self):
        buffer = FakeReplayBuffer(size=100, seed=98765)
        before_state = buffer._rng.getstate()
        before_hash = rng_state_sha256(buffer._rng)

        preview = peek_replay_sample_indices(buffer, 32)
        self.assertIsNotNone(preview)
        self.assertEqual(buffer._rng.getstate(), before_state)
        self.assertEqual(rng_state_sha256(buffer._rng), before_hash)

        actual = buffer._rng.sample(range(buffer._size), 32)
        self.assertEqual(preview, actual)
        self.assertNotEqual(rng_state_sha256(buffer._rng), before_hash)
        self.assertEqual(integer_sequence_sha256(preview), integer_sequence_sha256(actual))

    def test_real_v1_ring_replay_buffer_preview_matches_actual_sample(self):
        buffer = V1RingReplayBuffer(capacity=128, rng_seed=98765)

        for index in range(100):
            buffer.add(
                state=index,
                action=index % 24,
                reward=float(index),
                next_state=index + 1,
                done=False,
                next_feasible_mask=[True] * 24,
            )

        before_state = buffer._rng.getstate()
        before_hash = rng_state_sha256(buffer._rng)

        preview = peek_replay_sample_indices(buffer, 32)

        self.assertIsNotNone(preview)
        self.assertEqual(buffer._rng.getstate(), before_state)
        self.assertEqual(rng_state_sha256(buffer._rng), before_hash)

        actual = buffer.sample(32)
        actual_indices = [int(item[0]) for item in actual]

        self.assertEqual(preview, actual_indices)
        self.assertNotEqual(rng_state_sha256(buffer._rng), before_hash)

    def test_replay_warmup_returns_none_without_rng_change(self):
        buffer = FakeReplayBuffer(size=31, seed=123)
        before = buffer._rng.getstate()
        self.assertIsNone(peek_replay_sample_indices(buffer, 32))
        self.assertEqual(buffer._rng.getstate(), before)

    def test_invalid_rng_and_replay_arguments_raise(self):
        with self.assertRaises(ValueError):
            peek_action_selection_type(random.Random(1), float("nan"))
        with self.assertRaises(ValueError):
            peek_action_selection_type(random.Random(1), 1.1)
        with self.assertRaises(TypeError):
            rng_state_sha256(object())
        with self.assertRaises(ValueError):
            peek_replay_sample_indices(FakeReplayBuffer(10, 1), 0)
        with self.assertRaises(ValueError):
            integer_sequence_sha256([1, -1])


if __name__ == "__main__":
    unittest.main()
