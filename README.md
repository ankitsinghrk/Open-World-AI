# Open-World AI: Resource-Bounded Open-World Continual Learning

**An independent research project by Ankit Kumar**

Investigating how learning systems can adapt to changing environments while managing limited annotation, memory, and computational resources.

---

## 1. Motivation

This research began with a simple question:

**Can an AI system continue learning when it has limited memory?**

That initial curiosity led to a broader research problem: AI systems are often trained on a limited set of data, yet they may encounter changing environments and unfamiliar concepts after deployment.

A continually learning system must not only learn from new observations, but also decide what is worth learning, what knowledge should be retained, and how to use limited resources over time.

This project investigates that problem through the lens of resource-bounded open-world continual learning.

## 2. Research Problem

The central research question is:

**How can a learning system coordinate limited annotation, memory, and computational resources while learning from a changing data stream?**

The project treats these as interconnected sequential decisions:

- **Annotation:** Which incoming observations should receive labels?
- **Memory:** Which previously observed examples should be retained, replaced, or discarded?
- **Computation:** How much computational effort should be allocated to learning at each stage?

The broader objective is to investigate whether coordinating these decisions through a state-dependent policy can improve long-term learning and resource-use trade-offs compared with fixed or independently designed strategies.

## 3. Long-Term Research Objectives

The intended system should investigate the ability to:

1. Recognize what it currently knows.
2. Detect observations that may fall outside its known knowledge.
3. Estimate which unfamiliar observations are worth learning.
4. Learn new concepts incrementally.
5. Retain previously acquired knowledge.
6. Detect when previous knowledge becomes unreliable.
7. Quantify and communicate uncertainty.
8. Operate under limited annotation, memory, and computational budgets.

These are research objectives, not claims that all capabilities have already been implemented or validated.

## 4. Open Research Questions — To Investigate

**Q1. Learning with Limited Labels**

Can a learning system acquire useful new knowledge from very few labelled examples?

**Q2. Adaptation to Changing Environments**

Can it adapt reliably when the environment or data distribution changes over time?

**Q3. Knowledge Retention**

Can it learn genuinely new classes while retaining previously acquired knowledge and minimizing catastrophic forgetting?

**Q4. Learning-Value Estimation**

Can it determine which unfamiliar observations are genuinely worth spending limited annotation, memory, and computational resources on?

**Q5. Reliability Under Uncertainty**

Can it respond appropriately when its confidence is incorrect or poorly calibrated?

## 5. Research Formulation and Approach

The problem is being developed as a resource-constrained sequential decision process.

The formulation considers:

- A state representation describing the current observation, prediction-related information, uncertainty indicators, and remaining resources.
- A joint action involving annotation, memory management, and computation allocation.
- Feasibility constraints imposed by the available budgets and memory capacity.
- A reward or utility formulation intended to account for learning performance and resource expenditure.

An initial feasibility-masked Deep Q-Network (DQN) implementation has been developed as a pilot for investigating sequential resource-allocation decisions.

The effectiveness of adaptive joint-resource allocation remains to be established experimentally.

The formal design is documented in [Chapter 11 – Mathematical Specification (PDF)](docs/formulation/Open_World_AI_Chapter_11_Mathematical_Specification_Updated.pdf).

## 6. Dataset and Experimental Setting

The preliminary experimental work uses the **UCI Gas Sensor Array Drift dataset**.

The dataset contains a sequential stream with 10 batches, 6 known classes, and 13,910 observations, consistent with the ten batch sizes recorded in the E2 audit. The source is the [UCI Gas Sensor Array Drift Dataset](https://archive.ics.uci.edu/dataset/224/gas%2Bsensor%2Barray%2Bdrift%2Bdataset) (Vergara, 2012; DOI: [10.24432/C5RP6W](https://doi.org/10.24432/C5RP6W)).

Current experimental constraints include:

- Limited annotation budget.
- Persistent memory capacity of 10 records in the pilot setup.
- Explicit computational budget constraints.
- Sequential evaluation using held-out data.
- Multiple random seeds for experimental consistency.

The current evaluation covers six known classes. Genuine unknown-class discovery has not yet been established in these experiments.

The dataset itself and generated model checkpoints are not included in the source-code upload. Their absence limits out-of-the-box reproduction of some data- and checkpoint-dependent runs.

## 7. Experimental Progress

### E5-A — Progress-State Pilot

An experiment investigated adding an explicit stream-progress feature to the controller state.

The implementation and semantic checks passed, but the full seed-42 comparison produced identical action sequences and identical task-learner evaluation metrics between the baseline and progress-state conditions.

This did not establish an improvement from adding the progress feature.

### E5-B — Fixed Compute-Budget Calibration

A 10-seed calibration study compared three fixed compute-allocation conditions:

- 4 task-learner updates.
- 40 task-learner updates.
- 100 task-learner updates.

The study used the same seed-specific data split and initial task-model setup across the three conditions within each seed.

**Aggregate results across 10 seeds:**

| Fixed update condition | Mean accuracy | Mean macro-F1 |
|---|---:|---:|
| 4 updates | 0.220431 | 0.118591 |
| 40 updates | 0.310880 | 0.192687 |
| 100 updates | 0.382011 | 0.273306 |

The results showed increasing held-out performance across the tested fixed compute-dose and pacing conditions.

**Interpretation and limitations:**

- E5-B evaluated a fixed reference scheduler, not an adaptive DQN policy.
- The number of updates and their temporal distribution varied together.
- Therefore, this study does not isolate compute quantity from update timing.
- The results do not establish the benefit of joint adaptive resource allocation.
- The results are specific to the tested dataset, setup, and evaluation protocol.

The experiment is considered a calibration study, not proof of the central research hypothesis.

### V3C — Three-Policy Resource-Allocation Pilot (Local Results)

A later local pilot compared three policies over three compute-budget conditions and ten seeds (42–51): DQN, Fixed Reference, and Random Feasible. This is a **90-run descriptive comparison**. The V3C runner, raw run outputs, and audit tables are not yet included in this public repository snapshot; the figures below are therefore not independently reproducible from this upload.

Each cell contains mean ± sample standard deviation across 10 runs.

| Credits | Policy | Accuracy | Macro-F1 |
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

**Current descriptive conclusion:** Fixed Reference has the highest mean Accuracy and Macro-F1 in all three tested budget conditions. At 40 credits, Random Feasible has a slightly higher mean Macro-F1 than DQN (0.1610 versus 0.1595). The tested DQN therefore did not outperform Fixed Reference in this pilot. No statistical-significance claim is made in this README.

The local raw-run audit reports 90 summaries, 90 per-step CSV files, 901,350 audited per-step rows, zero audit errors, and zero label/update consistency mismatches.

**Resource-scheduling diagnostic:** DQN exhausted its compute budget at mean steps 3.3, 23.1, and 54.3 under budgets 4, 40, and 100, respectively. Its last label acquisitions occurred much later (mean steps 181.9, 179.7, and 172.9). On average, 97.0, 83.0, and 61.2 of its 100 label acquisitions per run occurred after compute exhaustion. This is a diagnostic concern, not yet a proven causal explanation for performance.

The pilot is predictor-free: prediction-, uncertainty-, and novelty-related state fields are fixed at zero, and genuine unknown-class discovery was not evaluated. Internal compute credits are provisional proxies, not hardware-independent FLOPs, energy, or wall-clock measurements. See the detailed [Research-Gap Assessment and V3C Experimental Status](docs/RESEARCH_GAP_AND_EXPERIMENTAL_STATUS.md).

### Current Status

The project has a formal problem specification, E1–E5 studies, and a local 90-run three-policy pilot. The latest pilot does **not** establish the effectiveness of adaptive joint-resource allocation: Fixed Reference has the strongest descriptive mean results in all tested budget conditions. The candidate research gap remains provisional pending broader literature review, additional mechanism audits, statistical analysis, and independent reproducibility.

## 8. Current Limitations

The following limitations remain important:

- The V3C three-policy runner, raw run files, and full audit outputs are local and are not included in this public repository snapshot.
- The 90-run V3C results are descriptive; this README does not claim statistical significance.
- The tested DQN did not outperform Fixed Reference on mean Accuracy or Macro-F1 at any tested compute budget.
- Genuine unknown-class discovery has not yet been evaluated.
- Reliable open-set recognition is not yet established.
- The effectiveness of an adaptive joint-resource allocation policy remains unverified.
- Catastrophic forgetting requires more comprehensive evaluation.
- Uncertainty calibration requires dedicated evaluation.
- Prediction-, uncertainty-, and novelty-related state fields in the V3C predictor-free pilot are fixed at zero.
- Compute credits are provisional experimental proxies, not hardware-independent FLOPs, energy, or wall-clock measurements.
- Memory usage is currently measured in retained records rather than a complete byte-level or RAM-cost model.
- The V3C local run audit records 10,015 stream steps per run, while the source dataset audit records 13,910 observations; the exact stream truncation/split protocol must be documented.
- Whether DISCARD-acquired labels contribute to immediate current-batch training, and the exact replacement-selector path used by the V3C runner, still require caller-level source verification.
- The current evaluation covers six known classes. It does not establish open-world unknown-class discovery.

These limitations define important parts of the ongoing research agenda.

## 9. Planned Research Directions

The next phase prioritizes verification before additional performance claims:

1. Publish the exact V3C runner, configuration, source hashes, seed list, and compact run manifests needed for independent reproduction.
2. Reconcile the 10,015-step pilot stream with the 13,910-observation UCI source dataset and document the data split.
3. Verify how DISCARD-acquired labels enter or do not enter current-batch training, and confirm the replacement-selector path used in V3C.
4. Inspect paired per-seed comparisons, effect sizes, confidence intervals, and multiple-comparison handling before making inferential claims.
5. Diagnose early compute exhaustion and compare against compute-aware fixed and decoupled baselines.
6. Add temporal forgetting, retention, adaptation, and resource-efficiency metrics.
7. Conduct ablations of annotation, memory, and compute decisions.
8. Evaluate genuine unknown-class discovery and uncertainty calibration separately.

These are planned investigations, not completed results. The candidate research gap is provisional and is documented with related literature in [Research-Gap Assessment and V3C Experimental Status](docs/RESEARCH_GAP_AND_EXPERIMENTAL_STATUS.md).

## 10. Repository Structure

The repository contains the initial implementation, experiment runners, tests, research reports, and mathematical documentation.

| Path | Contents |
|---|---|
| `src/` | Core resource managers, state construction, memory utilities, DQN agents, training loops, and environment code |
| `experiments/` | E1–E5 experiment and analysis scripts, including E5-B compute-budget calibration |
| `tests/` | Unit and integration tests for agents, environment, memory, resource management, and training |
| `research/` | E1–E4 research reports |
| `docs/formulation/` | Research problem formulation and Chapter 11 mathematical specification |
| `config.py` | Project configuration |
| `requirements.txt` | Runtime dependencies |
| `requirements-dev.txt` | Development and test dependencies |

The repository is a source-code and documentation snapshot. Dataset files, generated checkpoints, and the full experiment-result directories have not been included in this upload.

## 11. Environment Setup

The dependency versions used for the local validation run were Python 3.14.10, NumPy 2.5.4, PyTorch 2.15.0+cpu, and pytest 9.2.0.

Create and activate a virtual environment (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

On other operating systems, activate the virtual environment using the appropriate command for that shell.

## 12. Test Status

The uploaded test suite was run locally with the following command:

```powershell
python -m pytest -q
```

In the validation run performed before this code upload:

- 277 tests passed.
- 59 subtests passed.
- 2 checkpoint-dependent tests could not be completed because the required checkpoint file was not included in the repository.

The two tests were therefore deselected for the passing test run:

```powershell
python -m pytest -q --deselect=tests/test_environment_prediction_checkpoint.py::TestRealPredictionStateIntegration::test_real_checkpoint_to_encoded_state --deselect=tests/test_real_prediction_dqn.py::TestRealPredictionDQN::test_real_checkpoint_to_dqn
```

That run reported **277 passed, 2 deselected, 59 subtests passed**. This is a record of the local validation environment, not a guarantee that every environment or dependency combination will produce the same result.

## 13. Reproducibility Notes

The experiment scripts are published, but a complete clean-machine reproduction package is not yet available. Reproduction requires, at minimum:

- Access to the specified dataset and the expected data layout.
- Any experiment-specific configuration and initialization assets.
- Generated checkpoints for tests and runs that explicitly depend on them.
- Matching dependency versions and execution settings.

Do not interpret the published scripts or reported results as independently reproducible from this repository alone. Reproduction instructions and the required data/checkpoint handling will be documented as those materials are prepared and verified.

## 14. Research Interests

Continual Learning · Open-World Learning · Active Learning · Reinforcement Learning · Uncertainty Estimation · Resource-Aware AI

---

**Researcher:** Ankit Kumar  
**Project:** Open-World AI  
**Status:** Ongoing independent research
