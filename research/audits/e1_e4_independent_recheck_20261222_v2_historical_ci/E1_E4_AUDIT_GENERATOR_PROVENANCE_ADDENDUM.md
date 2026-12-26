# E1-E4 Audit Generator Provenance Addendum

Date: 26 December 2026

## 1. Available auditor source

Source:
experiments/audit_e1_e4_independent_statistics.py

SHA-256:
bd47cf86f85a943dfba848d079e58e17764af457621bb0b9c7a155a3ed4b8fe1

An available backup copy:

experiments/audit_e1_e4_independent_statistics.py.pre_historical_ci_patch_20261222.bak

has the same SHA-256. The two files are byte-identical.

## 2. Methodology correspondence

The inspected source defines:

- Historical Student-t critical value: 2.262
- Full-precision Student-t sensitivity value: 2.262157162798205
- Active historical convention: 2.262

This is consistent with the V2 audit summary, which records both values and identifies 2.262 as the historical reproduction convention.

## 3. Observed input and output paths

The auditor reads experiment results from:

open_world_ai_step8_work/experiments/results

The configured V2 output directory is:

research/audits/e1_e4_independent_recheck_20261222_v2_historical_ci

The inspected source explicitly writes:

- e1_e4_independent_statistical_audit.csv
- e1_e4_independent_statistical_audit_summary.json

The static source inspection found no explicit delete, unlink, rename, move, or recursive removal operations.

This is a source-code inspection finding, not a runtime sandbox guarantee.

## 4. Existing V2 artifact integrity

The preserved V2 CSV SHA-256 is:

676b8d2994c85ec7ac1f0bfab97ee5e204629bdb2db325a77102184f5e8470bc

The preserved V2 JSON SHA-256 is:

7bf1b015b99e001674a37db909499bd8f5a07aea84e9ba4a9b3e97c376648df7

The V2 report records 1,422 checks passed and zero failed, with status:

PASS_WITH_KNOWN_PROVENANCE_LIMITATIONS

## 5. Generator-to-output provenance limitation

The original V2 provenance record does not contain the auditor source SHA-256.

No contemporaneous execution lock or execution log linking the exact source bytes above to the generation of the existing V2 CSV and JSON artifacts has been established in this inspection.

Therefore:

- The available auditor source is methodologically consistent with the preserved V2 report.
- Its exact identity as the source that generated the historical V2 artifacts is not independently proven.
- The current source must not be represented as conclusively proven historical generator code.

This limitation is separate from the unresolved E3 experiment-time source-code provenance.

## 6. Preservation rule

Do not rerun this auditor directly against the finalized V2 output directory without first redirecting its output to a separate location.

Do not modify original experiment result files.

Preserve V1 as full-precision sensitivity evidence and V2 as the historical-rounded-convention audit.

Do not remove or silently replace either audit version.
