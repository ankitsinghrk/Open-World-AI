# Research-Gap Assessment and V3C Experimental Status

**Project:** Open-World AI — Resource-Bounded Open-World Continual Learning  
**Document version:** 1.0  
**Date:** 20 December 2026  
**Status:** Provisional literature-informed assessment; experimental results are local and not yet independently reproducible from this repository.

## 1. Purpose and claim discipline

This document brings together the current research question, a focused literature check, the latest local three-policy pilot, and the limitations that affect interpretation.

It is **not** a claim that the project has established a novel research gap. The literature scan below is targeted rather than systematic. Several closely related research directions already exist, including continual active learning, computationally budgeted continual learning, computationally constrained reinforcement-learning formulations, and capacity-constrained continual learning.

Accordingly, the defensible claim at this stage is narrower: the project is investigating an empirical policy-design question about coordinating annotation, memory, and computation under a common sequential resource budget. Whether that precise formulation is sufficiently distinct from prior work remains to be established through a broader literature review and direct comparison of problem definitions and algorithms.

## 2. Research problem

The central question remains:

> How can a learning system coordinate limited annotation, memory, and computational resources while learning from a changing data stream?

The three coupled decisions are:

1. **Annotation:** whether an incoming observation should receive an expensive label.
2. **Memory:** whether the labelled observation should be stored, used to replace a retained item, or discarded from persistent memory.
3. **Computation:** how much learner-training effort should be allocated at a batch or stream stage.

The intended objective is not to maximize one-step accuracy alone. It is to study long-horizon predictive performance and knowledge retention while respecting finite label, memory, and compute budgets.

## 3. Focused literature map

The following papers are directly relevant to the current framing. They are counter-evidence to any broad assertion that the component ideas are new.

### 3.1 Continual active learning already couples annotation and replay

Ho et al. (2024), *Learning to learn for few-shot continual active learning*, introduce Meta-Continual Active Learning. Their method sequentially queries informative examples for annotation and uses meta-learning and experience replay to address continual-learning problems and forgetting. The paper therefore already connects limited annotation with replay-based retention. It also reports that random sample selection can be a useful default for generalization in its evaluated setting.

**Implication for this project:** combining label selection with continual learning or replay is not, by itself, a defensible novelty claim. The project must specify what additional compute-allocation decision, constraints, policy structure, and evaluation protocol it contributes.

### 3.2 Computationally budgeted continual learning is established

Prabhu et al. (CVPR 2023), *Computationally Budgeted Continual Learning: What Does Matter?*, study continual-learning methods under restricted computation. Their experiments show that the ranking of methods can change under compute constraints, and that a simple memory-sampling baseline can outperform more complex methods in their tested settings.

**Implication for this project:** compute must be measured as a first-class constraint, and a learned controller must be compared against strong simple baselines. A DQN result cannot be interpreted as useful merely because it is adaptive.

### 3.3 Continual learning as computationally constrained reinforcement learning

Kumar et al. (2023; arXiv version subsequently revised), *Continual Learning as Computationally Constrained Reinforcement Learning*, formulate continual learning through an average-reward objective subject to a computational constraint. The work provides a broad sequential decision perspective on learning under limited compute.

**Implication for this project:** the reinforcement-learning framing and compute-constrained long-horizon objective have important prior foundations. The project must make its precise action structure, annotation and memory decisions, feasibility rules, and empirical contribution explicit.

### 3.4 Capacity-constrained continual learning

Wen et al. (2025), *Capacity-Constrained Continual Learning*, study sequential prediction under an information-capacity constraint and derive allocation results for decomposable subproblems under stated assumptions.

**Implication for this project:** resource allocation under continual-learning capacity limits is already a formal research direction. The project's contribution cannot be described simply as “allocating limited resources over time.”

## 4. Provisional research gap

The current candidate gap is an **empirical systems-and-policy question**, not a claim of an entirely untouched topic:

> In a non-stationary stream, how should a learner jointly schedule label acquisition, persistent-example retention, and batch-level model updates when all three consume coupled, finite budgets—and what evidence shows that a state-dependent joint policy improves long-horizon learning and resource efficiency over well-specified fixed, random-feasible, and decoupled alternatives?

This candidate gap needs further work before it can be called an established literature gap. A systematic review must test whether closely related methods already learn all three decisions, whether their budgets are coupled or independent, whether actions are made at the same temporal granularity, and whether their evaluations use comparable long-horizon and held-out protocols.

### Research question

**RQ1.** Under fixed annotation, memory, and computational budgets, does a state-dependent policy that coordinates all three decisions improve long-horizon held-out performance and retention compared with fixed and random-feasible policies?

### What would count as evidence

A persuasive answer requires more than a higher final score in one run. At minimum, it requires:

- pre-specified and reproducible resource accounting;
- strong fixed, random-feasible, and relevant decoupled baselines;
- paired multi-seed comparisons with uncertainty intervals and appropriate multiplicity handling;
- tests of performance over time, not only a final aggregate;
- explicit forgetting, retention, and adaptation measurements;
- ablations showing which decision dimensions contribute;
- a measured compute cost (for example, wall-clock, FLOPs, or energy) alongside any provisional internal credit proxy.

## 5. Latest local pilot: CDQN-PILOT-01-V3C

The following summary is based on the local experiment and audit outputs described in the project record. The V3C runner, raw run outputs, and audit CSV/JSON files are **not currently present in this public repository snapshot**. These figures should therefore be treated as a local research record, not as independently reproducible public results.

### 5.1 Experimental design

- Policies: DQN, Fixed Reference, and Random Feasible.
- Compute-budget conditions: 4, 40, and 100 credits.
- Seeds: 42–51 (10 seeds per policy-budget cell).
- Total: 3 policies × 3 budgets × 10 seeds = **90 runs**.
- Stream length: 10,015 sequential observations/steps per run.
- Per-run label-acquisition quota: 100.
- Persistent memory capacity: 10 records.
- State dimension: 139.
- Joint action space: 24 actions.
- The V3C pilot is predictor-free. Prediction-, uncertainty-, and novelty-related state fields are fixed at zero; genuine novelty detection was not tested.
- The DQN used epsilon decay from 1.0 to 0.05 over the stream, gamma 0.99, batch size 32, and replay capacity 5,000.

The underlying UCI Gas Sensor Array Drift dataset is recorded elsewhere in the repository as containing 13,910 observations across ten batches. The V3C run audit records 10,015 stream steps per run. The reason for this difference is not documented in this report and must be reconciled in the final experimental protocol.

### 5.2 Reward and evaluation separation

The controller reward uses the change in validation Macro-F1. The validation subset is drawn from the 80% stream pool; the held-out 20% per-batch test partition is reserved for evaluation and excluded from reward and policy selection.

This separation is preferable to directly rewarding on the held-out test partition. However, repeated adaptive decisions against a fixed validation subset can still create model-selection or validation-overfitting risk. The next protocol should specify validation reuse, report the number of policy-selection opportunities, and include an independent evaluation design.

### 5.3 Descriptive performance

Each cell contains 10 runs. Values are mean ± sample standard deviation across runs.

| Compute credits | Policy | Accuracy | Macro-F1 |
|---:|---|---:|---:|
| 4 | DQN | 0.2030 ± 0.0662 | 0.1079 ± 0.0487 |
| 4 | Fixed Reference | **0.2204 ± 0.0704** | **0.1186 ± 0.0588** |
| 4 | Random Feasible | 0.1907 ± 0.0521 | 0.0928 ± 0.0393 |
| 40 | DQN | 0.2518 ± 0.0511 | 0.1595 ± 0.0517 |
| 40 | Fixed Reference | **0.3109 ± 0.0478** | **0.1927 ± 0.0501** |
| 40 | Random Feasible | 0.2467 ± 0.0384 | 0.1610 ± 0.0302 |
| 100 | DQN | 0.3033 ± 0.0603 | 0.2143 ± 0.0652 |
| 100 | Fixed Reference | **0.3820 ± 0.0590** | **0.2733 ± 0.0681** |
| 100 | Random Feasible | 0.2982 ± 0.0630 | 0.2075 ± 0.0593 |

**Descriptive finding:** Fixed Reference has the highest mean Accuracy and Macro-F1 in all three tested budget conditions. At 40 credits, Random Feasible has a slightly higher mean Macro-F1 than DQN (0.1610 versus 0.1595). The current results therefore do **not** support a claim that the tested adaptive DQN outperforms the Fixed Reference.

These are descriptive means and standard deviations, not evidence of statistical significance. Although paired-comparison artifacts were generated locally, inferential claims are intentionally omitted here because the corresponding paired estimates, uncertainty intervals, and multiplicity treatment are not included in this public report.

### 5.4 Raw-run audit

The local audit records:

- 90 run summaries and 90 per-step CSV files;
- 901,350 per-step rows audited, matching 90 × 10,015;
- zero raw-file audit errors;
- zero label/update consistency mismatches in the audit.

This establishes internal consistency checks for the audited local outputs. It does not establish independent reproducibility by another researcher.

## 6. Resource-use and mechanism diagnostics

### 6.1 Label-to-memory event reconstruction

The local lifecycle reconstruction reports 9,000 label events across 90 runs. Every run acquired 100 labels, issued 10 STORE actions, and ended with 10 retained memory records. The reconstructed totals are 7,709 replacements/evictions and 900 final memory records across all runs, with zero reconstruction errors against the logged memory occupancy counts.

Counts below are aggregated over the 10 seeds in each policy-budget cell (1,000 label events per row).

| Policy | Credits | STORE | REPLACE | DISCARD |
|---|---:|---:|---:|---:|
| DQN | 4 | 100 | 891 | 9 |
| DQN | 40 | 100 | 838 | 62 |
| DQN | 100 | 100 | 762 | 138 |
| Fixed Reference | 4 | 100 | 900 | 0 |
| Fixed Reference | 40 | 100 | 900 | 0 |
| Fixed Reference | 100 | 100 | 900 | 0 |
| Random Feasible | 4 | 100 | 894 | 6 |
| Random Feasible | 40 | 100 | 849 | 51 |
| Random Feasible | 100 | 100 | 775 | 125 |

The reconstruction validates event counts and memory occupancy. Exact item-retention ages and victim identities should not be treated as fully confirmed until the V3C runner's actual replacement-selector call path is published and audited. The public controller contains a replacement-selector path, so a separate reconstruction assumption must not be substituted for the path used in the 90 runs.

A second unresolved question is whether a label acquired with a DISCARD memory action is still supplied to the current-batch learner independently of persistent-memory insertion. The public controller shows that DISCARD prevents persistent retention of the incoming candidate, but the V3C orchestration that assembles current-batch training labels is not in this repository snapshot. This caller-level path must be checked before making a claim about whether discarded labels contribute to immediate training.

### 6.2 Compute-exhaustion timing

For DQN, the local timeline audit reports the following mean step numbers across 10 seeds:

| Compute credits | Mean step of compute exhaustion | Mean step of last label acquisition | Mean labels acquired after exhaustion |
|---:|---:|---:|---:|
| 4 | 3.3 | 181.9 | 97.0 |
| 40 | 23.1 | 179.7 | 83.0 |
| 100 | 54.3 | 172.9 | 61.2 |

The final column is an average count out of the 100-label per-run quota, not a percentage of all 1,000 labels pooled across seeds.

**Mechanistic concern:** DQN and Random Feasible exhausted their compute resources well before completing label acquisition. For DQN, substantial annotation continued after compute exhaustion, so additional acquired labels may have had limited immediate learning value. This is a diagnostic signal, not yet a causal explanation of the performance gap.

The Fixed Reference schedule did not show the same early-exhaustion pattern; its update schedule extended to the final stream step in the local audit. Step 10,015 should not be interpreted as proof that its compute budget was exhausted.

## 7. Interpretation

The V3C pilot is informative because it exposes a failure mode rather than confirming the original expectation:

1. The tested DQN did not beat Fixed Reference on either reported final metric at any of the three budgets.
2. Random Feasible was close to DQN in some conditions, and slightly higher on Macro-F1 at 40 credits.
3. The DQN frequently exhausted compute long before finishing its label quota.
4. The pilot is predictor-free and does not test genuine unknown-class discovery or novelty estimation.
5. Internal compute credits are provisional proxies, not hardware-independent FLOPs, energy, or wall-clock time.
6. Memory is measured as a count of retained records, not a byte-level storage or RAM cost.
7. The validation reward is repeatedly consulted during policy learning, leaving validation-adaptation risk.
8. The public repository does not yet contain the V3C runner, raw result files, or full analysis outputs.

The appropriate conclusion is that this pilot does not validate the effectiveness of adaptive joint resource allocation. It does not prove that adaptive allocation is impossible or that all DQN designs will fail. It identifies specific controller, scheduling, measurement, and reproducibility questions that should be resolved before another performance claim is made.

## 8. Next verification priorities

1. Publish the exact V3C runner, configuration, source hashes, seed list, and compact run manifests needed to reproduce the 90-run study. Keep large raw datasets and checkpoints out of Git unless there is a clear reason and suitable data handling.
2. Reconcile the 10,015-step V3C stream with the 13,910-observation source dataset and document the exact split and batch construction.
3. Trace the V3C caller to establish whether DISCARD-acquired labels enter current-batch training.
4. Trace the actual replacement-selector path and verify victim identities before reporting retention age, class balance, or FIFO behavior.
5. Publish and inspect the paired per-seed analysis, including effect sizes, confidence intervals, and multiple-comparison handling, before making significance claims.
6. Diagnose compute scheduling and label usefulness after compute exhaustion. Compare against a compute-aware fixed baseline and a decoupled policy before changing the controller.
7. Add explicit forgetting, retention, temporal adaptation, and resource-efficiency metrics.
8. Evaluate unknown-class discovery and uncertainty calibration separately; the current six-known-class pilot does not establish open-set capability.

## 9. References

1. Ho, S. et al. (2024). *Learning to learn for few-shot continual active learning*. Artificial Intelligence Review, 57, 280. https://doi.org/10.1007/s10462-024-10924-x
2. Prabhu, A. et al. (2023). *Computationally Budgeted Continual Learning: What Does Matter?* Proceedings of CVPR 2023. https://openaccess.thecvf.com/content/CVPR2023/html/Prabhu_Computationally_Budgeted_Continual_Learning_What_Does_Matter_CVPR_2023_paper.html
3. Kumar, S. et al. (2023). *Continual Learning as Computationally Constrained Reinforcement Learning*. arXiv:2307.04345. https://arxiv.org/abs/2307.04345
4. Wen, Z., Precup, D., Van Roy, B., & Singh, S. (2025). *Capacity-Constrained Continual Learning*. arXiv:2507.21479. https://arxiv.org/abs/2507.21479

---

**Research status:** Ongoing. The candidate gap is provisional, the V3C findings are local descriptive results, and further source-path, statistical, and reproducibility checks remain open.
