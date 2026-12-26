# E5A V2 Progressive-Resource Runner

## Files in this stage

- `experiments/open_world_progress_state_e5a_v2.py` — new runner for the progressive-resource E5A V2 protocol.
- `tests/test_e5a_v2_runner.py` — 13 runner-focused integration/protocol tests.

This package intentionally does **not** overwrite or modify:

- `experiments/open_world_progress_state_e5a.py` (historical E5A parent runner)
- `experiments/open_world_causal_dqn_pilot_v2.py` (frozen pilot)
- core `src/` modules

## Prerequisites

The project must already contain the previously installed E5A V2 components:

- `src/progressive_resource_manager.py`
- `src/e5a_v2_action_mask.py`
- `src/e5a_v2_runtime.py`
- their corresponding tests

The new runner reuses helper functions from `experiments/open_world_progress_state_e5a.py`. Its source SHA-256 is recorded in each run's `summary.json`, along with hashes for the frozen pilot, runtime adapter, action mask, resource manager, and key core source files.

## Installation

Extract the ZIP at the project root. The PowerShell command supplied with the package download checks all target paths before extraction. Do not use `-Force`; do not overwrite existing files.

## Local validation

From the project root:

```powershell
python -m unittest discover -s tests -p "test_e5a_v2_runner.py" -v
python -m unittest discover -s tests -q
```

At the time this package was prepared, the expected complete suite count was 361 (the prior verified 348 plus 13 new tests). Treat the actual local test output as authoritative.

## Smoke-run commands (do not run until local tests pass)

Baseline state, 4 tier-1-equivalent compute updates:

```powershell
python .\experiments\open_world_progress_state_e5a_v2.py --state-mode baseline --compute-budget 1000 --seed 52 --max-steps 40
```

Progress state, same condition and seed:

```powershell
python .\experiments\open_world_progress_state_e5a_v2.py --state-mode progress --compute-budget 1000 --seed 52 --max-steps 40
```

A smoke prefix is only a wiring check, not an efficacy experiment. Its last transition is treated as a truncation: it bootstraps from the next observation in the full stream and is not marked terminal. The resource schedule still uses the full-stream horizon.

## Full run syntax (not authorized by this installation stage)

Use `--max-steps 0` only after the protocol and smoke wiring have been independently audited. The three supported compute budgets are 1000, 10000, and 25000 credits, corresponding to 4, 40, and 100 tier-1-equivalent updates at the frozen tier-1 cost of 250 credits. State modes are `baseline` and `progress`.

## Key implementation details

1. At one-based decision step `t`, resources are released before constructing the current state and mask.
2. Before constructing a non-terminal next state and next mask, the next decision's resources are released. Both are built from the same resource snapshot.
3. The next decision context is carried into the next loop iteration; release is not duplicated.
4. Compute normalization uses the selected condition's original total compute budget.
5. Epsilon decays over the full stream horizon, not the smoke-prefix length.
6. True terminal is only the final full-stream decision. A smoke-prefix end is a truncation and bootstraps.
7. The summary separates available, spent, released, and unreleased resource balances. It does not mislabel unreleased resources as spent.
8. The same state-independent action-mask and release protocol is used for both state modes. The action mask is part of the feasible-action observation protocol and can reveal resource feasibility; interpretations are conditional on that protocol.

No experiment seeds are launched by this package or its tests.
