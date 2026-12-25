# E5A V2 Confirmatory Experimental Protocol

Protocol ID: E5A-V2-CONFIRMATORY-01
Version: 1.0
Date: 2026-12-23
Status: DESIGN FROZEN — EXECUTION GATES PENDING

---

## 1. Research objective

Estimate the effect of appending normalized stream progress to the
DQN state representation in a resource-bounded continual-learning
environment.

The comparison is conditional on the E5A V2 environment, its
progressive resource-release schedule, action-feasibility mask,
reward function and task-learning protocol.

The experiment does not independently establish general open-world
novel-class discovery or universal policy optimality.

## 2. Experimental design

Factor A: State representation
- baseline: 139-dimensional state
- progress: 140-dimensional state

Factor B: Total task-learner compute budget
- 1,000 credits
- 10,000 credits
- 25,000 credits

Fresh confirmatory seeds:
53, 54, 55, 56, 57, 58, 59, 60, 61, 62.

Total:
- 3 compute budgets
- 2 state modes
- 10 seeds
- 60 runs
- 30 same-seed, same-budget pairs

Seed 52 is excluded from confirmatory inference because it has
already been used for a 1,100-step smoke run and its outputs have
been inspected. It remains development/reproducibility evidence.

No seed may be replaced because its result is inconvenient.

## 3. Full-run requirement

Every confirmatory run must process the complete learning stream.

Required:
- full stream length: 10,015
- max_steps: 0 (no smoke-prefix truncation)
- status: completed full stream
- full_stream_evaluated: true
- held-out test metrics present
- terminal state corresponds to the end of the complete stream

A run that processes fewer than 10,015 decisions is not a completed
confirmatory replicate.

Smoke tests are implementation checks only and must not enter the
confirmatory statistical analysis.

## 4. Fixed environment and resource protocol

Total label budget: 100
Memory capacity: 10 records
Label cost: 1

Compute tier costs:
- tier 0: 0
- tier 1: 250
- tier 2: 500
- tier 3: 1,000

Tier-to-task-optimizer-update mapping:
- tier 0: 0 updates
- tier 1: 1 update
- tier 2: 2 updates
- tier 3: 4 updates

This mapping is a provisional pilot convention. It is not a
measurement of FLOPs, energy or hardware-independent computation.

Compute budgets correspond to:
- 1,000 credits: 4 tier-1 equivalents
- 10,000 credits: 40 tier-1 equivalents
- 25,000 credits: 100 tier-1 equivalents

Progressive release horizon: 10,015 decisions.

For one-based decision step t and total budget B:

released(t) = floor(B * t / 10015)

Unspent released resources carry forward.

The state receives currently available resources, not unreleased
future resources.

State normalization:
- labels remaining / 100
- compute remaining / condition-specific initial compute budget
- memory remaining = 1 - memory_used / 10

Resource conservation must hold at every decision:

released = available + spent

total = available + spent + unreleased

## 5. State representation

The common 139 state dimensions are:

- 0–127: 128 pilot-scaled sensor features
- 128: frozen prediction
- 129: normalized predictive entropy
- 130: novelty, fixed at 0.0
- 131: memory remaining ratio
- 132: available label ratio
- 133: available compute ratio
- 134–138: five previous utility deltas

The progress arm appends one additional feature at index 139:

progress = zero_based_step_index / (full_stream_length - 1)

For this experiment the denominator is 10014.

The common 139 dimensions must use identical construction rules
in both arms. The extra progress input must be initialized to zero
so the initial projected Q-function matches the baseline Q-function
on shared dimensions.

The action-feasibility mask is constructed using the same V2
implementation in both arms. Masks expose environment feasibility;
therefore results are conditional on this observation protocol.

## 6. Data and preprocessing protocol

Dataset: ten verified batch files from the Gas Sensor Array Drift
dataset directory used by the E5A V2 pilot.

Seed-specific stratified split and stream-shuffle procedure must
remain unchanged.

Split structure:
- 20% per-batch held-out test partition
- remaining stream pool split into learning and validation subsets
- validation labels are evaluator-only and are not exposed through
  the learning-only label provider
- test labels are not used for training, reward or model selection

Scaler:
- fitted on Batch 1 learning rows only
- frozen across all batches
- transform future observations without clipping
- constant features map to zero

Prediction:
- frozen PredictionProvider checkpoint
- raw observations supplied to its own checkpoint scaler
- prediction and uncertainty are state inputs only
- separate task learner begins from its prescribed fresh initialization

Dataset and checkpoint SHA-256 values must be recorded in every
confirmatory run manifest.

## 7. Fixed learning and reward protocol

Epsilon schedule:
- start: 1.0
- end: 0.05
- linear over the complete 10,015-step stream
- independent of run-prefix length

Reward weights:
- label: 0.01
- memory: 0.001
- compute: 0.0001
- forgetting: 0.0

Do not change the reward function, epsilon schedule, action mask,
compute tier mapping, replay protocol, task learner configuration,
or state dimensions after confirmatory execution begins.

The task learner uses the frozen pilot configuration.
The DQN uses the frozen V2 configuration.

Execution uses CPU and one PyTorch thread, consistent with the
validated V2 runner protocol.

## 8. Pairing and random-number protocol

For each seed and compute budget, baseline and progress form a pair.

The pair must share:
- dataset partitions
- full stream ordering
- frozen prediction checkpoint
- task-learner initial weights
- common controller initialization
- resource-release schedule
- action-mask implementation
- reward and training hyperparameters

The progress controller's additional input column is initialized
to zero.

Preserve the V2 per-seed random-number derivation for controller,
action and replay RNGs. Record the actual values in each run manifest.

Do not assume that action trajectories remain identical after the
two policies begin selecting different actions. Same-seed pairing
does not imply identical later environment states.

Run execution order must be prepared and saved before confirmatory
results are inspected. Pair order should be balanced so that
baseline-first and progress-first execution occur equally often.

## 9. Primary endpoint and estimand

Primary endpoint:
Final pooled held-out Macro-F1 over the six fixed known classes,
calculated after the full learning stream.

The pooled metric is calculated over concatenated held-out test
predictions, not as an unweighted average of per-batch Macro-F1.

The fixed-six metric assigns zero F1 to a class with an undefined
class-specific F1, consistent with the frozen pilot evaluator.

For seed s and budget b:

delta(s,b) = progress Macro-F1 - baseline Macro-F1

For each seed:

D(s) = mean of delta(s,b) over the three equally weighted budgets.

Primary estimand:
Mean of the ten independent seed-level D(s) values.

Positive values favour the progress state representation.

## 10. Confirmatory statistical analysis

Primary test:
- two-sided one-sample/paired t-test on ten seed-level D(s) values
- null hypothesis: mean D = 0
- alternative: mean D is not 0
- alpha = 0.05
- report two-sided 95% t confidence interval
- report mean, standard deviation, median, range and Cohen's dz

Budget-specific secondary contrasts:
- ten same-seed paired differences per compute budget
- paired t-test for each budget
- report effect estimates and 95% confidence intervals
- apply Holm correction across the three budget-specific p-values
- family-wise alpha = 0.05

Sensitivity analyses:
- paired Wilcoxon signed-rank results
- seed-level paired sign-flip analysis, with its symmetry assumption
  explicitly stated
- report all ten seed-level values and all budget-specific paired
  differences

Budget-by-state-effect heterogeneity is exploratory. Do not claim
that the progress feature has the same effect at every budget merely
because an interaction test is not significant.

Do not interpret a non-significant result as proof of equivalence.

No seed exclusion, outlier removal, outcome transformation,
alternative endpoint selection or subgroup selection after looking
at results.

## 11. Secondary and process outcomes

Report, without substituting for the primary endpoint:

- pooled held-out accuracy
- per-batch held-out Macro-F1 and accuracy
- labels acquired and spent
- compute released, spent and available
- task optimizer update count
- memory occupancy and memory operations
- DQN training loss and training-step count
- non-ABSTAIN action frequency
- number of decisions with multiple feasible actions
- validation stage trajectory
- forgetting proxy

Validation metrics are not independent test outcomes. Repeated
validation feedback is part of the current pilot reward protocol.

Process metrics explain behaviour and resource allocation; they
do not replace final held-out task performance.

## 12. Sample size and practical significance

Ten paired seeds are fixed for this protocol.

No claim is made that ten seeds provide adequate power for small
effects. The seed-52 smoke run does not provide a multi-seed
variance estimate for a defensible power guarantee.

A smallest practically important Macro-F1 difference has not been
independently justified and is therefore not numerically declared.

Report confidence intervals and effect sizes. Statistical
significance alone must not be described as proof of practical
importance.

Do not add seeds after observing confirmatory outcomes to obtain
a desired p-value.

## 13. Run order, output and provenance

Use a new output root:

experiments/results/progress_state_e5a_v2_confirmatory_v1/

Each run must have a unique directory keyed by budget, state mode
and seed. Never overwrite an existing run directory.

Before each run, verify that its output directory is absent or
empty.

For every run preserve:
- complete steps.csv
- summary.json
- resource_accounting.json
- validation trajectory
- final task model
- final DQN controller
- source dependency SHA-256 manifest
- dataset batch hashes
- prediction checkpoint hash
- Python, NumPy and PyTorch versions
- exact command line and run configuration
- state and action-mask fingerprints for every decision, where
  the confirmatory runner instrumentation supports them

Instrumentation must not alter action selection, RNG consumption,
resource accounting or learning updates. It must be tested against
the existing V2 smoke path before confirmatory execution.

The original V2 runner and all historical smoke outputs must remain
unchanged.

## 14. Failure handling and stopping rules

Stop execution immediately if:
- dataset or checkpoint hash mismatches
- required source fingerprint mismatches
- stream length or stream signature mismatches
- resource accounting invariant fails
- a selected action is infeasible under the recorded mask
- state dimensions or finite-value checks fail
- a run unexpectedly terminates before the full horizon
- held-out test metrics are missing
- output paths risk overwriting an existing run

A transient execution failure may be retried only with the same
seed, configuration and code, in a new attempt directory. Preserve
the failed attempt and document the reason.

If a methodological or code correction changes the learning or
evaluation protocol after confirmatory results have begun, stop
and version the protocol. Do not silently combine results from
different protocol versions.

No interim significance testing or early stopping.

## 15. Interpretation rules

Evidence favouring progress requires:
- positive primary effect estimate
- primary two-sided p-value below 0.05
- 95% confidence interval excluding zero on the positive side

Evidence of harm is interpreted symmetrically.

Otherwise classify the primary result as inconclusive, while
reporting the estimate and confidence interval.

Budget-specific findings must use Holm-adjusted p-values.

No claim of open-world novel-class discovery, policy optimality,
hardware-independent compute efficiency or broad external
generalization is supported by this experiment alone.

## 16. Pre-launch readiness gates

All gates must pass before the 60-run experiment begins:

1. Protocol file hash recorded and preserved.
2. Confirmatory runner version and source hashes frozen.
3. Instrumentation equivalence tests pass.
4. Full-stream execution smoke test passes outside the confirmatory
   seed set.
5. Dataset and checkpoint hashes match.
6. All relevant source dependencies are fingerprinted.
7. Statistical analysis script is tested on synthetic data.
8. The 30-pair execution schedule is generated and saved.
9. All output paths are unique and non-overwriting.
10. Full-run and held-out evaluation behaviour is verified.

Passing the seed-52 reconstruction audit does not by itself
satisfy these final execution gates.

## 17. Final status

Protocol design:
FROZEN CANDIDATE

Confirmatory execution:
NOT AUTHORIZED UNTIL ALL PRE-LAUNCH READINESS GATES PASS

Historical seed-52 evidence:
DEVELOPMENT / REPRODUCIBILITY ONLY

Confirmatory seed set:
53–62

Total confirmatory runs:
60

Primary endpoint:
Final pooled held-out six-class Macro-F1

Primary estimand:
Equal-weight average progress-minus-baseline effect across
the three compute budgets, aggregated within each seed.

No confirmatory result has yet been generated under this protocol.
