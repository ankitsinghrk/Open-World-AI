# E3 Source Provenance — Investigation Addendum

Date: 22 December 2026

## 1. Experiment-time fingerprint

Recorded runner SHA-256:

1594cd76129e5cf8d303f3e25538adb14aa64744ae694cd526caccf8d4712f48

This fingerprint remains preserved in the original E3 summary
and is not replaced by any later source fingerprint.

## 2. Additional historical source fingerprints

The provenance audit dated 15 November 2026 recorded:

3852cbb94da0b384465ad39df436a1b7cf3d822ebcc9f5589e42b84cb1285a86

That audit documented the then-current runner timestamp as
15 November 2026, 15:35:55.

VS Code Local History subsequently exposed revision E9fN.py:

- Resource: legacy E3 runner path
- History source: searchReplace.source
- Timestamp: 16 November 2026, 15:52:11
- File size: 42,785 bytes
- SHA-256:

6379c8ef2b6f8c9400a56bfa5a2713ef688f09c934dfadfa984fb1d6df4a561d

The Local History revision, current project runner, and legacy
project runner are byte-identical.

## 3. Recovery attempts

- Git commit/path inspection: 6 commits; no exact source match.
- Git object database: 119 blobs; no exact source match.
- ZIP archive search: no exact source match.
- VS Code and Cursor history: 1,011 files scanned; no exact
  experiment-time source match.
- The recovered E9fN.py revision matches the current source,
  not the experiment-time fingerprint.

The earlier statement "Git history available: NO" describes
the state of the investigation on 15 November 2026. A later
investigation found an available Git repository, but no
matching historical E3 source object.

## 4. Final provenance classification

UNRESOLVED_SOURCE_CODE_PROVENANCE

The experiment-time source bytes could not be recovered.
The three fingerprints document distinct source identities,
but the exact code differences have not been established.

The later source revision must not be represented as the
exact source that generated the original experiment results.

## 5. Separate experimental evidence

The E1-E4 independent statistical audit passed 1,422/1,422
checks using the historical Student-t critical value convention.

This statistical verification does not establish exact E3
experiment-time source-code identity.

Previously recorded dataset, memory trace, checkpoint,
model-loading, and E2 reference checks remain separate
supporting evidence.

## 6. Integrity principle

Do not replace the experiment-time SHA-256.
Do not reconstruct or relabel a later source file as the
historical original.
Retain this limitation in future research reports.
