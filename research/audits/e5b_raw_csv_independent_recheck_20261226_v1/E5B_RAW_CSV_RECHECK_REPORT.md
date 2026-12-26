# E5B Independent Raw-CSV Recheck

Date: 2026-12-26
Experiment: E5B Budget Calibration
Scope: 30 full runs, credits 4/40/100, seeds 42-51.

## Independent verification

- Full runs: 30/30 PASS
- Rows checked: 300,450
- Label events: 3,000
- Compute events: 1,440
- Optimizer updates: 1,440
- Replay presentations: 14,400
- Run-level errors: 0
- CSV/JSON aggregate reconciliation: exact match

## Runner source

SHA-256: B59473C108C60364A0874156C6EBFEE9132033F134D6EAAD8BC2638A86F143F6

## Interpretation and limitations

The raw step CSVs agree with the recorded schedules and summary
metadata under the checks implemented by the independent verifier.

Compute credits are tier-1 optimizer-update credits, not FLOPs,
energy measurements, or hardware-independent compute units.

Replay sampling is with replacement. Therefore, 10 replay
presentations do not necessarily represent 10 distinct records.

The checkpoint structural audit has a separate provenance limitation:
historical final-state model hashes were not recorded in the original
summaries.

## Classification

E5B raw-CSV and resource-accounting consistency: PASS.

Checkpoint historical final-state provenance: LIMITED.

Compute-budget interpretation: PROXY ONLY.
