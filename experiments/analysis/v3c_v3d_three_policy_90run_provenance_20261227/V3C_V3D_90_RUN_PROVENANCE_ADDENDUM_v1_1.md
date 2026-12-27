# V3C–V3D Three-Policy, 90-Run Provenance and Statistical Audit

**Freeze date:** 2026-12-27  
**Evidence status:** `EXPLORATORY_REPRODUCED_AUDIT_WITH_KNOWN_METADATA_DEFECT`  
**Repository branch:** `main`  
**Git HEAD at audit:** `a60cdadbe7b38bbd61330345cc0287bc305ced56`

## 1. Scope

This addendum records a post-run integrity, provenance and statistical recheck of the V3C DQN, fixed-reference and V3D random-feasible comparison.

The design contains three policies, three task-compute budgets (4, 40 and 100 credits), and ten paired seeds (42–51): 90 full-stream runs in total. Every run has 10,015 sequential steps and is marked `completed_single_seed_exploratory_run`.

The audit reconciled all 90 summary JSON files with their corresponding 90 per-step CSV files. The complete trace inventory contains 901,350 rows, 9,000 label-acquisition events and 4,320 task-learner optimizer updates.

## 2. Run integrity and pairing

All 90 policy/seed/budget cells are present exactly once. There are no missing or duplicate design cells.

For each seed, the initial task-model SHA-256 is identical across all three policies and all three budgets. The 90 summaries also contain one common selected-dependency manifest.

- Selected dependencies: 18 files.
- Canonical selected-dependency manifest SHA-256: `f5ecc4362896532161c73073bc2d94168d73c25e3876afe37851ee9f48564065`.
- Current on-disk dependency files: 18/18 match their run-recorded hashes.
- V3C DQN and fixed-reference runner SHA-256: `1f8f0edc61dd89a7a85d152958bd78537d6b7bbec42a5d2bccbc632f39c50c27`.
- V3D random-feasible runner SHA-256: `071d0dc26090b909bf8b687d840c3d55579e3cc7288164719c23b6740645cf95`.
- Analysis runner SHA-256: `9cec4dd2608e811d99d201705e8b2836fdb80d5e2f174ea84764e8e769bb525e`.

The held-out test protocol, test protocol, scaler protocol and data-directory string are consistent across all 90 summaries. The split code uses a seed-derived stratified split: 20% per batch is held out for final testing; 10% of the remaining 80% stream pool is used as validation. The scaler is fitted on the Batch-1 learning partition and frozen across batches.

**Scope limitation:** a common data-directory string and matching code-dependency hashes do not prove that the raw dataset bytes were identical historically. Per-run raw dataset-content hashes were not found in the inspected run summaries.

## 3. Policy definitions and validation-feedback distinction

### DQN

The DQN policy selects among feasible actions using its controller. The per-action validation Macro-F1 change is used in the reward calculation and is also appended to the DQN history supplied to its next state. The reward is stored in DQN experience and used for controller training.

### Fixed-reference

The fixed-reference policy uses the predeclared deterministic E5B-style event schedule. It does not learn a policy from validation feedback. Its action selection is schedule-based.

### Random-feasible

The random-feasible policy samples uniformly from the currently feasible joint-action indices. Its validation change is recorded but is not used for random action selection.

All three policies record validation metrics. Only DQN uses validation change as a learning signal.

## 4. Confirmed historical metadata defect

The 30 fixed-reference summaries contain the same `validation_protocol` description as DQN, including the statement that validation Macro-F1 change contributes to DQN reward. This is incorrect for fixed-reference.

The inspected runner source files, whose SHA-256 identities are recorded in this bundle, and the raw traces support the distinction:

- Fixed-reference action selection uses `build_fixed_reference_action()` and its deterministic schedule.
- DQN reward calculation is inside the DQN policy branch.
- All 300,450 fixed-reference `reward` trace cells are blank.
- All 300,450 random-feasible `reward` trace cells are blank.
- All 300,450 DQN `reward` trace cells are populated.
- DQN loss is populated in 299,520 DQN rows and in zero fixed-reference or random-feasible rows.

The fixed-reference metadata defect is documented here rather than silently editing historical summaries. The raw files remain unchanged.

## 5. Reward and resource accounting

The V1 reward is:

\[
R_t = (U_{t+1}-U_t)-C_t
\]

where utility is validation Macro-F1 and:

\[
C_t = \lambda_L c_L \ell_t
      + \lambda_M c_M(\mu_t)
      + \lambda_C C_C(c_t)
\]

The recorded V3C weights are label `0.01`, memory `0.001`, and compute `0.0001`. The configuration defines label cost 1; memory operation costs DISCARD 0, STORE 1 and REPLACE 1; compute-tier costs 0, 250, 500 and 1,000.

The requested credits map to task-compute proxy budgets of 1,000, 10,000 and 25,000 units. Each completed run consumes its requested task-learner optimizer updates. This mapping is a provisional pilot assumption, not a measured equivalence in FLOPs, energy or hardware runtime. DQN controller optimisation, state construction and evaluator work are not debited from this task-compute budget.

## 6. Fixed-reference schedule

All ten fixed-reference runs within each budget share the same recorded schedule:

| Credits | Compute events | Initial proxy budget | Canonical schedule SHA-256 |
|---:|---:|---:|---|
| 4 | 4 | 1,000 | `a50a400ebec527ba8084028d41aaba2cd8aac40d4078788843fadda992f4f774` |
| 40 | 40 | 10,000 | `d1df4509086f32c810b131a19bbe301df7dc4bcf6fd3e0bb516d20b8ed917ded` |
| 100 | 100 | 25,000 | `7baf787c258cd6086c1bb0a81ec16dea473f25c7fa8c63273a3fc3914e4b490b` |

The schedule version is `fixed_collision_free_after_memory_warmup_v0.2`. Compute events begin after the recorded warm-up completion at step 902, use tier 1 with one optimizer update per event, and have zero label/compute overlaps. The recorded replay-pool size at compute events is 10.

## 7. Held-out evaluation

Pooled held-out accuracy and fixed-six-class Macro-F1 are read directly from each run's `held_out_test_pooled_metrics`. Those 90 raw summary values match the corresponding analysis-audit CSV values with no mismatches.

The source evaluates the held-out test partitions after stream training. The test metrics are not used in reward, policy selection or model selection. This separation does not remove the distinct adaptive-overfitting risk from repeated use of the validation partition by DQN.

## 8. Statistical reanalysis

The paired unit is the seed; each comparison uses 10 paired observations. The two metrics are held-out pooled accuracy and fixed-six-class Macro-F1. At each budget, the three pairwise contrasts are DQN minus fixed-reference, DQN minus random-feasible, and fixed-reference minus random-feasible: 18 total comparisons.

The audit script recomputes paired t-tests, exact two-sided Wilcoxon signed-rank tests and unadjusted paired-t 95% confidence intervals directly from the 90 raw summaries. Recomputed p-values and Holm adjustments match all 18 rows of the previously recorded independent statistical recheck and the original paired-comparison CSV within numerical tolerance.

No V3C–V3D-specific frozen protocol was located that predeclares one metric as primary or specifies the 9-test rather than 18-test multiplicity family. Therefore the conservative 18-comparison Holm family is used for the main interpretation; 9-test within-metric adjustments are retained as sensitivity results, not as a predeclared confirmatory analysis.

- Smallest paired-t Holm-adjusted p-value across the 18 tests: 0.0909642728829.
- Smallest Wilcoxon Holm-adjusted p-value across the 18 tests: 0.10546875.
- No pairwise comparison is below 0.05 under either 18-test Holm adjustment.
- Under the 9-test-per-metric sensitivity analysis, DQN minus fixed-reference at 40 credits on accuracy has paired-t Holm p = 0.0454821364415, but Wilcoxon Holm p = 0.052734375. This is not consistent significance across both tests and does not survive the 18-test family correction.

The paired-t confidence intervals are unadjusted for multiplicity. A non-significant result does not establish equivalence, absence of an effect or policy interchangeability.

## 9. Other limitations

1. Ten seeds provide limited precision; inference is restricted to this dataset, stream, implementation and protocol.
2. Repeated within-batch validation feedback is used by DQN as a reward and state-history signal, creating adaptive overfitting/model-selection risk.
3. Only six known classes are evaluated. Novelty is fixed at zero; open-set recognition and novel-class discovery are not evaluated.
4. Memory capacity is ten records, not a byte-level or RAM budget. REPLACE uses a fixed victim rule rather than a learned memory-victim choice.
5. Compute credits are a task-learner proxy budget; DQN-controller and evaluator costs are outside that budget.
6. The fixed-reference validation metadata defect described above remains in the historical summaries by design; this addendum is the corrective record.
7. The previous independent statistical recheck's generating source file was not located in the searched `experiments/` and `research/` locations. This bundle preserves a new audit script for future reproduction of the statistical recomputation.

## 10. Original versus patched analysis report

The original and patched-validator versions have byte-identical run-audit, descriptive-summary and paired-comparison CSVs. Their JSON reports differ only in the three paths pointing to those CSV artifacts. No statistical result changed.

## 11. Evidence files and integrity

This bundle contains:

- `paired_statistics_recomputed_from_raw_summaries_20261227.csv`: all 18 re-computed comparisons, with both Holm-9 and Holm-18 adjustments.
- `bundle_manifest.json`: input artifact hashes, all 180 raw run artifact hashes, dependency hashes, source identities, checks and Git context.
- `SHA256SUMS.txt`: checksum inventory for the audit script, addendum, recomputed table, 180 run artifacts, 18 dependencies and supporting artifacts.
- `BUNDLE_MANIFEST_SHA256.txt`: detached checksum for the bundle manifest.

The checksum inventory does not self-list. The bundle manifest is covered by its detached checksum sidecar.

## 12. Git status

At audit time the repository was on branch `main` at HEAD `a60cdadbe7b38bbd61330345cc0287bc305ced56`. The V3C/V3D runner scripts and analysis artifacts were reported as untracked in the working tree. This evidence bundle is therefore a verified worktree artifact set, not yet a Git commit. No unrelated files are staged or committed by this procedure.

## 13. v1.1 correction history

This v1.1 addendum corrects three fixed-reference schedule hashes that were
incorrectly hardcoded in the v1.0 addendum table. The historical v1.0 file is
preserved unchanged.

The corrected hashes were independently recomputed from all 30 raw
fixed-reference summaries (ten seeds per budget), using sorted-key compact
JSON serialization with UTF-8 encoding. For each budget, all ten raw
summaries produce one identical schedule hash, and the recomputed value
matches `fixed_reference_schedule_hashes` in `bundle_manifest.json`.

| Credits | Incorrect v1.0 value | Correct v1.1 canonical SHA-256 |
|---:|---|---|
| 4 | `bb98767381527919b245fc5fd9b84e89ecaff0955a59a1f4f685a656c11b2c50` | `a50a400ebec527ba8084028d41aaba2cd8aac40d4078788843fadda992f4f774` |
| 40 | `020f2f7ba5abb319eb0d3d45067b2154683440a8ac5966381b820d5c07e87490` | `d1df4509086f32c810b131a19bbe301df7dc4bcf6fd3e0bb516d20b8ed917ded` |
| 100 | `7e55e54f707fc64a60040517a262ae3e9f40e5230e212aac43671e9d96707c08` | `7baf787c258cd6086c1bb0a81ec16dea473f25c7fa8c63273a3fc3914e4b490b` |

The original v1.0 addendum remains at
`experiments/analysis/v3c_v3d_three_policy_90run_provenance_20261227/V3C_V3D_90_RUN_PROVENANCE_ADDENDUM.md` with SHA-256
`cab6c0902453a6363aec2c2bee7d1dfba8ca617cdce6fe3965cf0c6d4bfd0709`.

The wording in Section 4 was also changed from “source-controlled behavior”
to “inspected runner source files” because the relevant runner files were
untracked at the captured Git HEAD. Their recorded byte identities are
verified in this bundle, but the evidence set is a worktree artifact set,
not a Git-committed source snapshot.

The initial detached manifest sidecar was CRLF-terminated and did not satisfy
the audit script's exact LF-byte check. The current sidecar was normalized to
LF and independently verified. The v1.1 sidecar is regenerated with explicit
UTF-8 LF bytes.

No historical run summary, per-step CSV, original statistical report, source
file or experiment result was edited. No experiment was run or rerun for this
documentation correction.

Correction script: `experiments/audits/correct_v3c_v3d_three_policy_90run_freeze_20261227.py`  
Correction script SHA-256: `7e7745a756eb9ff68f37bb889a89202e6a99760223855dbba629098e4fed1aea`  
Corrected addendum path: `experiments/analysis/v3c_v3d_three_policy_90run_provenance_20261227/V3C_V3D_90_RUN_PROVENANCE_ADDENDUM_v1_1.md`

