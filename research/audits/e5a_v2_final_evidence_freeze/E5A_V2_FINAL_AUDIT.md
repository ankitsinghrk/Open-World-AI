# E5A V2 — Final Experimental Evidence Audit

Audit date: 2026-12-26

## 1. Experimental design

Experiment: CDQN-PROGRESS-STATE-01-E5A-CONFIRMATORY-V1

Intervention:
Adding normalized stream-progress information to the DQN state.

Frozen design:
- State modes: baseline and progress
- Compute budgets: 1,000; 10,000; 25,000
- Seeds: 53–62
- Scheduled runs: 60
- Paired comparisons: 30
- Full stream length: 10,015 decisions

## 2. Frozen protocol identifiers

Protocol SHA256:
7dae8af1db851f1267d4c1138f42e2e2fefaf228fd48bd43c57efe95bdcec87b

Schedule SHA256:
35d9d2acb32107c33bf31297ef32b69ce3a454ada2fe6adafa28c01c4cd56295

Confirmatory lock SHA256:
2817a05dcd83a6c2bc8330f5a2f9487f1eac3dfaffd36de16838473d6dc5ebab

## 3. Schedule integrity

- Expected conditions: 60
- Actual scheduled conditions: 60
- Missing conditions: 0
- Duplicate conditions: 0
- Six mode-budget groups: 10 runs each
- Scheduled directory/JSON budget matches: 60/60

## 4. Individual and paired audits

- Individual run audits: 60/60 passed
- Paired audits: 30/30 passed
- First-divergence comparisons: 30/30 passed
- Same pre-action feasible mask at first divergence: 30/30
- Same action RNG state: 30/30
- Same replay sampling: 30/30
- Same epsilon: 30/30
- Greedy/greedy selection: 30/30

## 5. Controller initialization

Source-level paired initialization mechanism:
- Common baseline parameters copied into progress controller.
- Additional progress-feature input weights initialized to zero.
- Remaining online-network parameters copied.
- Target network synchronized from initialized online network.
- Runtime verification checks parameter equivalence.

Saved initialization metadata:
- Total records inspected: 72
- Baseline metadata checks: 36/36 passed
- Progress metadata checks: 36/36 passed

The 72 records include supplementary experiments and do not represent 72 confirmatory runs.

## 6. Supplementary records

Twelve records outside the frozen seed range were identified:
- Seed 42: two historical predecessor records.
- Seed 52: four smoke records and two trace-equivalence records.
- Seed 63: two full-stream trace diagnostic records.
- Seed 64: two development smoke records.

These records are excluded from the frozen confirmatory schedule and primary statistical analysis.

## 7. Policy divergence findings

Across 30 paired comparisons:
- All 30 pairs showed at least one action divergence.
- First divergence occurred under matched mask, RNG, replay sampling and epsilon.
- Both policies used greedy selection at first divergence.
- 861 action-different decision rows were observed among 300,450 paired decision positions.
- 393 compute-tier-different rows were observed.

These observations support a change in learned policy decisions. Per-step Q-values were not directly logged; exact Q-value changes are therefore not directly observed.

## 8. Primary statistical endpoint

Metric:
heldout_test.pooled.macro_f1_fixed_six

Independent statistical unit:
Seed-level paired averages across the three compute budgets.

- Independent sample size: n = 10
- Mean progress-minus-baseline difference: -0.005933705074
- 95% confidence interval: [-0.02217505347, 0.01030764332]
- Paired t-test: p = 0.4299030694
- Cohen's dz: -0.2613524936
- Exact Wilcoxon signed-rank p: 0.375
- Exact paired sign-flip p: 0.416015625

Budget-level analyses are secondary and Holm-adjusted.

## 9. Interpretation

The addition of normalized stream-progress information altered learned policy decisions under paired controller initialization.

However, the experiment did not demonstrate a statistically significant improvement in held-out macro-F1 under the tested conditions.

A nonsignificant result does not establish equivalence, absence of effect, or baseline superiority.

## 10. Experimental limitations

- Ten independent seed-level units in the primary analysis.
- Compute-tier costs are a provisional pilot mapping, not FLOPs, energy, or hardware-independent compute.
- Per-step Q-values were not logged.
- Results do not establish universal open-world learning improvement or universal policy optimality.

## 11. Key preserved analysis artifacts

Corrected analyzer:
experiments/analyze_e5a_v2_confirmatory_v2.py

Corrected analyzer SHA256:
a564778939432432bc09e9da2ddba586481e15be190c6234d60aed27d482eb88

Original analyzer SHA256:
5bb8ed81d4d84d5cb969cb325d9ff0cffe94d46e83d3502e9c8548f745c00d12

Policy divergence summary:
research/audits/e5a_v2_policy_divergence_audit_v1/all_30_pair_divergence_summary.csv

Full divergence audit:
research/audits/e5a_v2_policy_divergence_audit_v1/all_30_pair_divergence_full.json

Corrected statistical analysis:
research/audits/e5a_v2_master_orchestrator_runs/session_20261226T062335Z_14716/final_analysis_v2/

## 12. Final status

E5A V2 confirmatory execution and principal audit checks are complete.

This record consolidates the currently verified findings. It does not certify that the entire Open-World AI research project or manuscript is complete.
