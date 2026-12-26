# E5A V2 — Seed 52 State Reconstruction Audit

Date: 2026-12-23

## 1. Objective

Independently reconstruct and audit the 1,100-decision smoke-prefix
state inputs of the paired baseline and progress E5A V2 runs.

This audit does not claim policy effectiveness or full-stream evaluation.

## 2. Historical runs

Experiment ID: CDQN-PROGRESS-STATE-01-E5A-V2
Seed: 52
Compute budget: 10,000
Full stream length: 10,015
Processed decisions: 1,100

Baseline:
experiments/results/progress_state_e5a_v2/budget_10000/baseline/seed_52_smoke_1100

Progress:
experiments/results/progress_state_e5a_v2/budget_10000/progress/seed_52_smoke_1100

Both runs completed as smoke prefixes, not full-stream terminal evaluations.

## 3. Dataset and stream provenance

Dataset batch hashes: 10/10 PASS
Prediction checkpoint hash: PASS

Split manifest SHA-256:
9bb2bba72ed1beea34696f2dea9e2f8c2b00088b64f2cfe3aae63c85db4bd6c2

Full stream sample-ID SHA-256:
12159c7bef325204f6547f0cff5e1a9898218a51aaf248c11605aebfecabbf75

First 1,100 sample-ID SHA-256:
e6ffe64e7ccd603b8db6b7480890962a4b8ec74be931c5c943ac70fbf8440118

Full stream length: 10,015
Prepared batches: 10
Learning label-map entries: 10,015

All reconstruction comparisons: PASS.

## 4. Source provenance

The following recorded fingerprints matched their current source files:

Frozen pilot:
6a2863258198f79eca09c682fe3523ab78f0d4b01b83591b0f0cb2e665870a61

V2 runner:
9c7b415dc692e42b5434f0f9cd4192514548532e3086a8e6784a1fec3cbb1352

Parent helper:
1c4a166f163b20529368bb5b7d50673bdf703a5ba5640a385892ba6f79863c75

Environment:
617f65571d96765cfb5a123f50f2035a9c98362b6f9e7a9537997d24134fcefd

Action manager:
5716d36a9f5ddc1eb7853012947375fba2a9b228fbfa2d8d47b975f9d156f150

Decision functions:
77f5527c1a70d9f09e4d98ef1dfc124216a5661df14b0244740551b91c71fd8c

DQN agent:
e42fad89dd8a38ad1ce185def53031b2bfca1e7a0f80cae890beb91507791685

DQN trainer:
1a53d0d4c163d0ad254780a94ab1dd30ca20301a313bd04547057c10994e6c8c

StateBuilder:
31f2272f1dd676cafa4f4c8cca64bf9f5e448fe9d0ceb0b359ca788ba6bf7ae8

StateEncoder:
4284f9814d3b5811094ae497a8e40e5d214990af63060fbf784e4890b0860142

Progressive resource manager:
a9d4c39cef9de240f7ba413e91213330801d9e58cda6502284797661423e3ed3

Runtime adapter:
dab327d595f69ff2bd2440a9671d6457897c11d3612e0915fc842dcaca9409cd

Action mask:
fb72650db52c27d4024e355c98a388b4cbdbaa64d176517586c36d9df5ced4aa

Prediction checkpoint:
0e64c2b9a6867e0e9fdd2fdaafcc3b567608df9bca512ee4344e4b1be31964fa

## 5. Individual run accounting audit

Baseline:
- Rows: 1,100
- Failed checks: 0
- Result: PASS

Progress:
- Rows: 1,100
- Failed checks: 0
- Result: PASS

Checks covered resource release, spending, available balances,
memory occupancy, masks, action feasibility, progress, epsilon,
utility deltas and truncation flags.

## 6. Paired log comparison

Rows compared: 1,100
Common fields compared: 34
Total field comparisons: 37,400
Differences: 0
Result: PASS

## 7. Numerical state reconstruction

Baseline:
- Shape: 1,100 x 139
- Failed checks: 0
- Result: PASS

Reconstructed state SHA-256:
42bb2a24f8ad517537c1c76becd692197bf57c420ad96269a725e9faae93752c

Progress:
- Shape: 1,100 x 140
- Failed checks: 0
- Result: PASS

Reconstructed state SHA-256:
66bb1dbbeb7b0a30d34b5897d476f52970d7b6ed5f645482a07027aed4a97e4b

Common 139-feature SHA-256:
42bb2a24f8ad517537c1c76becd692197bf57c420ad96269a725e9faae93752c

Prediction and uncertainty SHA-256:
b836fdeecf5d6f7cfde2ef92048c1e1315a8e29930fcc50997fb69bf99624ad4

Paired common-state comparison:
- Decisions: 1,100
- Common dimensions: 139
- Scalar comparisons: 152,900
- Different values: 0
- Maximum absolute difference: 0.0
- Progress column formula: exact match
- Result: PASS

## 8. Interpretation

The reconstructed baseline and progress arms have identical
common 139-dimensional inputs over all 1,100 decisions.

The progress arm appends the independently verified normalized
stream-progress value as its 140th feature.

The evidence establishes reproducible stream construction,
accounting consistency and numerical state reconstruction
under the currently available source and checkpoint files.

It does not establish improved policy performance.

## 9. Limitations

1. Original historical DQN state vectors and per-step state hashes
   were not persisted. The hashes in this report identify newly
   reconstructed state sequences, not original training-time hashes.

2. Several supporting dependencies did not have independent
   execution-time hashes recorded in the original manifest.
   Current Git-tracked status is not equivalent to a historical
   execution-time fingerprint.

3. The runs processed only 1,100 of 10,015 stream decisions.

4. No held-out test evaluation was completed in these smoke runs.

5. These audits do not establish generalization, optimality,
   open-set recognition or policy effectiveness.

## 10. Final audit status

Dataset provenance: PASS
Checkpoint provenance: PASS
Recorded core and V2 source fingerprints: PASS
Stream reconstruction: PASS
Resource and decision-log audit: PASS
Paired log comparison: PASS
Numerical state reconstruction: PASS

Overall:
PASS_WITH_DOCUMENTED_HISTORICAL_PROVENANCE_LIMITATIONS

No historical experiment output or source file was modified
by the reconstruction procedure.
