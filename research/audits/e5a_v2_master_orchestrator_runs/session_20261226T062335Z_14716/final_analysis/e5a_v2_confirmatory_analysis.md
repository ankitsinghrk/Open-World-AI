# E5A V2 Confirmatory Statistical Analysis

- Protocol: `E5A-V2-CONFIRMATORY-01`
- Metric: `heldout_test.pooled.macro_f1_fixed_six`
- Schedule SHA-256: `35d9d2acb32107c33bf31297ef32b69ce3a454ada2fe6adafa28c01c4cd56295`
- Validated runs: 60 / 60
- Paired comparisons: 30 / 30

## Primary endpoint

The unit of analysis is the seed. For each seed, the three budget-specific progress-minus-baseline differences are averaged with equal weights.

- n: 10
- Mean seed-level difference: -0.005933705074
- Sample SD: 0.02270383952
- Median: -0.007303816549
- Range: [-0.04213818747, 0.04047446745]
- Paired t statistic: -0.8264691520573787
- Degrees of freedom: 9
- Two-sided p-value: 0.4299030694
- 95% CI: [-0.02217505347, 0.01030764332]
- Cohen's dz: -0.2613524936369352

## Sensitivity analyses

- Exact two-sided Wilcoxon signed-rank p-value: 0.375 (nonzero n=10)
- Exact two-sided sign-flip p-value: 0.416015625 (enumerated 1024 assignments)

## Secondary budget-specific paired tests

| Budget | Mean paired difference | t | Raw p | Holm-adjusted p |
|---:|---:|---:|---:|---:|
| 1000 | -0.004551369021 | -0.8907033144333069 | 0.3962744882 | 0.5822641791 |
| 10000 | 0.01259069861 | 1.1214331505868997 | 0.2911320896 | 0.5822641791 |
| 25000 | -0.02584044481 | -1.4376458270674255 | 0.1843793734 | 0.5531381202 |

## Interpretation constraints

- The primary inferential sample size is 10 independent seed-level values, not 30 budget pairs.
- Budget-specific tests are secondary and their three p-values are Holm-adjusted.
- The exact sign-flip test relies on sign-symmetry of seed-level differences under the null.
- A non-significant result does not establish equivalence or absence of an effect.
- The tested intervention is the addition of the normalized stream-progress state input under this protocol; broader open-world or universal-optimality claims are not supported by this experiment alone.

Per-seed primary values and all 30 budget-level paired differences are provided in the accompanying CSV files.
