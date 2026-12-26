E5A V2 runtime adapter stage

Files:
  src/e5a_v2_runtime.py
  tests/test_e5a_v2_runtime.py

Purpose:
  - Coordinate the ProgressiveResourceManager with the Environment's base
    action mask and the E5A V2 action-mask overlay.
  - Permit label-only STORE/REPLACE only if a future decision remains and
    available + unreleased compute can fund at least the cheapest positive
    compute tier.
  - Validate selected DQN action indices against the actual V2 mask.
  - Produce a checked resource-accounting snapshot for the run manifest.

Required loop order (step_number is zero-based):
  1. Before building the current state, call
       release_resources_for_decision(resources, step_number + 1)
  2. Build the current state using resources.get_resources().
  3. Build the mask with build_e5a_v2_runtime_action_mask(...).
  4. Select an action; call validate_selected_action_index(index, current_mask)
     before decoding/executing it.
  5. After executing step t, and before building a nonterminal next state,
     call release_resources_for_decision(resources, step_number + 2).
  6. Build next_state and next_mask from the same post-release resource state.
  7. Store the transition. The next loop's release call is idempotent.

Important:
  - This package does not modify the historical E5A V1 runner or core
    Environment/DQN files.
  - This is an integration adapter, not yet a complete E5A V2 runner.
  - For the V2 epsilon schedule, use normalized_stream_progress(
    step_number, full_stream_length), not len(truncated_stream).
  - The resource manager horizon must be full_stream_length, even for smoke
    prefixes. A short prefix may release no label or affordable compute; that
    is expected and is not a meaningful performance experiment.
