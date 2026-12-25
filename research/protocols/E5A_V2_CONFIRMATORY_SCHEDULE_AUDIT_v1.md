# E5A V2 Confirmatory Schedule Audit

Date: 2026-12-23

Protocol ID: E5A-V2-CONFIRMATORY-01
Protocol version: 1.0

## Integrity

Protocol SHA-256: 7dae8af1db851f1267d4c1138f42e2e2fefaf228fd48bd43c57efe95bdcec87b
Schedule CSV SHA-256: 35d9d2acb32107c33bf31297ef32b69ce3a454ada2fe6adafa28c01c4cd56295

Both matched their expected fingerprints.

## Structural checks

- Total scheduled runs: 60
- Unique paired comparisons: 30
- Unique output paths: 60
- Confirmatory seeds: 53-62
- Compute budgets: 1,000; 10,000; 25,000
- All pairs contain one baseline and one progress run.
- Both runs in each pair share the same seed and budget.
- Paired runs are consecutive in the schedule.
- Run numbers are sequential from 1 to 60.
- No scheduled output directory existed at audit time.

## Execution-order balance

| Budget | Baseline first | Progress first |
|---:|---:|---:|
| 1,000 | 5 | 5 |
| 10,000 | 5 | 5 |
| 25,000 | 5 | 5 |

## Result

SCHEDULE AUDIT: PASS

This audit validates schedule integrity and output-path uniqueness.
It does not authorize confirmatory execution or establish that
the confirmatory runner has passed its readiness gates.
