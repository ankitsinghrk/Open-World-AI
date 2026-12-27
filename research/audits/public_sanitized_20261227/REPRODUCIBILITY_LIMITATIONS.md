# Reproducibility and audit limitations

## E5A V3 historical validation
The historical V3 validation evidence is preserved as recorded. Its paired
validation summary reported 4 passing pairs and 6 failures caused by the
historical auditor's schedule-order assumption. These failures must not be
silently replaced by later V4 results.

## E5A V4 validation
The corrected V4 paired audit reported 10/10 pairs passing. The source-bound
re-audit preserves the auditor identity, source metadata, pair reports, and
logs. The public derivative is sanitized; the original local manifest remains
unchanged.

## E5B per-step audit
The V2 per-step audit output reports 30/30 runs passing. The independent
per-step auditor source was not recovered in the repository or inspected
raw-results archive. The output is preserved, but the audit procedure is not
independently rerunnable from the currently available source.

The earlier V1 per-step audit reported failures. Those historical results are
preserved and must not be confused with V2.

## E5B checkpoint audit
The checkpoint audit outputs are preserved. Historical run summaries recorded
the initial model hash but did not record a final state-dict hash at run time.
Hashes computed later during audit are not historical run-time hashes.

## V3C/V3D memory lifecycle reconstruction
The four reconstruction CSVs are preserved with original and sanitized SHA-256
values. The reconstruction generator source was not found. This is an
integrity record, not evidence that the reconstruction procedure is
independently reproducible.

## Interpretation
Integrity verification, software tests, audit reproducibility, and scientific
validity are distinct claims. Passing one does not establish the others.
