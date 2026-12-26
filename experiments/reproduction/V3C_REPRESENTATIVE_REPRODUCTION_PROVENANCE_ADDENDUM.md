# V3C Representative Reproduction ? Provenance and Limitation Addendum

## 1. Scope

This addendum documents two representative single-seed reproductions from V3C:

- Fixed-reference policy, seed 42, 100 compute credits.
- DQN policy, seed 42, 100 compute credits.

These are trace-reproduction checks, not a multi-seed statistical study and not evidence of generalization across seeds or environments.

No new experiment was run to create this addendum. It documents the six existing artifacts and the source/run metadata they contain.

## 2. Main trace-comparison results

| Measure | Fixed-reference | DQN |
|---|---:|---:|
| Historical rows | 10,015 | 10,015 |
| Reproduction rows | 10,015 | 10,015 |
| Compared fields | 23 | 23 |
| Compared cells | 230,345 | 230,345 |
| Differing cells | 0 | 0 |
| Differing rows | 0 | 0 |
| Per-batch metric mismatches | 0 | 0 |
| Initial model hash match | True | True |
| Runner source hash match | True | True |
| Audit status | PASS | PASS |

Both comparisons matched 23 substantive trace fields over 230,345 cells, with zero differing cells and zero differing rows.

The compared fields include policy, budget, step, epsilon, batch, sample ID, action ID, label/memory/compute decisions, acquired-label state, utility and reward values, optimizer updates, losses, memory usage, remaining resources, replay-buffer size and maximum absolute scaled state feature.

## 3. Timing exclusions and full-file identity

Seven timing columns were excluded from exact trace comparison:

- `state_construction_seconds`
- `validation_seconds_step`
- `action_execution_seconds`
- `task_training_seconds`
- `dqn_training_seconds`
- `policy_selection_seconds`
- `stream_loop_seconds`

Both reports record different historical and reproduction CSV SHA-256 values. Thus, neither full CSV is byte-identical to its historical counterpart.

The PASS status refers to the explicitly compared non-timing trace and metric checks. It must not be described as full CSV identity or exact wall-clock reproduction.

## 4. Source and initialization provenance

Both run summaries record the same V3C runner source SHA-256:

`1f8f0edc61dd89a7a85d152958bd78537d6b7bbec42a5d2bccbc632f39c50c27`

Both record the same initial task-model SHA-256:

`e3811ae5c86798918ceaea56cba5110d42f1dd4f752575e9358f865488d99ee2`

Both audit reports mark the source and initial-model hash checks as matching.

Fixed-reference dependency audit:
- Historical dependency count: 18
- Reproduction dependency count: 18
- Dependency mismatches: 0

Selected dependency entries recorded in run summaries:
- Fixed-reference: 18
- DQN: 18

The DQN comparison report does not expose the same explicit historical/reproduction dependency-count fields as the fixed-reference report. Its run summary does contain a selected dependency hash map. These differently scoped fields are not treated as interchangeable.

## 5. Compute-credit semantics

Both summaries explicitly define:

`One credit is 250 provisional task-learner compute-budget units (tier-1-equivalent); optimizer updates follow the declared provisional compute-tier mapping.`

The recorded arithmetic is:

- Requested credits: 100
- Initial task-learner compute budget: 25,000 units
- Compute budget spent: 25,000 units
- Credits spent: 100

Therefore, the recorded conversion is:

`100 credits ? 250 provisional tier-1-equivalent units = 25,000 units`

The compute-tier optimizer-update mapping is:

`{"0": 0, "1": 1, "2": 2, "3": 4}`

This mapping is expressly marked as a **provisional pilot assumption, not a measured compute equivalence**.

The compute budget covers task-learner compute action costs only. DQN controller optimization, state construction and validation inference are outside this budget and are timed separately. It is therefore not a measurement of total system compute, hardware energy, FLOPs or wall-clock-equivalent resources.

DQN training steps recorded:
- Fixed-reference: 0
- DQN: 9984

## 6. Output-root provenance

Fixed-reference:
- `output_root_preexisted_at_preflight`: `True`
- `clean_output_root_verified_before_run`: `False`

The fixed-reference output root already existed, and a clean output root was not verified before the run. This weakens clean-room provenance, even though the recorded trace comparison passed.

DQN:
- `output_root_preexisted_at_preflight`: **not recorded**
- `clean_output_root_verified_before_run`: **not recorded**

The absence of these fields is not treated as proof that the DQN output root was clean or contaminated. Its pre-run output-root condition remains undocumented in this comparison report.

## 7. Final checkpoint limitation

Both reports state:

`Historical final task-model checkpoint was not preserved; final model-weight equality was not tested.`

An initial model hash match does not establish equality of the final task-model weights. No claim of final checkpoint identity is made.

## 8. Additional experimental limitations

Both run summaries describe the compute-update mapping as provisional. The budget does not include DQN-controller optimization, state construction or validation inference.

The recorded validation protocol uses per-batch feedback whose repeated use creates adaptive overfitting/model-selection risk.

Novelty is fixed at `0.0`; novelty detection and novel-class discovery were not evaluated.

Each policy is represented here by one seed (42). These representative reproductions do not establish cross-seed robustness or statistical superiority of one policy.

## 9. Interpretation

The two audits support representative substantive trace reproduction for the explicitly compared fields and pooled/per-batch checks recorded by the reports.

They do not establish:
- byte-identical full CSVs;
- timing reproducibility;
- clean-room execution for both policies;
- equality of historical final model weights;
- measured equivalence of compute credits to hardware-independent compute;
- multi-seed statistical reproducibility; or
- novelty-detection performance.

The correct description is **PASS for the defined representative non-timing trace comparisons, subject to the provenance limitations above**.

## 10. Artifact identities

### Fixed-reference

- Audit: `8a4d4c903c1313c018b4cc3d798140351da52607e9949e6a6d1fd4591e8921fb`
- Run summary: `8b25cc0dbcf368e678a8ec718759bf1b2175f70b859550281583d01dadea436d`
- Reproduction CSV: `d5903026785a0ac3bb6450ba9ccbf40b848d06c7b2c9e87a0192ff6b3018cd6e`

### DQN

- Audit: `03da93db9dfa67bed06a726e9da14eb9445b2e27a5d98084a5d42a9315ce9f7b`
- Run summary: `97e2c9d43bff537f1d9fcfd1a64bd738088916682401a849590646091d6efe85`
- Reproduction CSV: `26c03775d8a0c0ea5d292ac848e02cabc0374e12e0fab9603a9aa67aa6b1b2a5`

### Runner source

- `1f8f0edc61dd89a7a85d152958bd78537d6b7bbec42a5d2bccbc632f39c50c27`

The companion `V3C_REPRESENTATIVE_REPRODUCTION_SHA256SUMS.txt` records the seven source/evidence file hashes and the addendum hash.
