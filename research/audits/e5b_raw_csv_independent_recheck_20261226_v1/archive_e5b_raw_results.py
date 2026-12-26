import csv
import hashlib
import sys
import zipfile
from pathlib import Path

repo = Path.cwd().resolve()
results = repo / "experiments" / "results" / "budget_calibration_e5b"
audit = repo / "research" / "audits" / "e5b_raw_csv_independent_recheck_20261226_v1"

manifest = audit / "E5B_RAW_CSV_SHA256_MANIFEST_REPO_RELATIVE.csv"
archive = audit / "E5B_RAW_RESULTS_ARCHIVE.zip"
metadata = audit / "E5B_RAW_RESULTS_ARCHIVE_METADATA.txt"

def sha256(data):
    return hashlib.sha256(data).hexdigest()

if not results.is_dir():
    raise SystemExit("E5B results directory missing.")

if not manifest.is_file():
    raise SystemExit("Portable SHA-256 manifest missing.")

with manifest.open("r", encoding="utf-8-sig", newline="") as f:
    manifest_rows = list(csv.DictReader(f))

expected = {}

for row in manifest_rows:
    rel = row["File"].replace("\\", "/")
    if rel.startswith("experiments/results/budget_calibration_e5b/"):
        expected[rel] = {
            "sha256": row["SHA256"].lower(),
            "bytes": int(row["Bytes"]),
        }

if len(expected) != 120:
    raise SystemExit(f"Expected 120 result entries; found {len(expected)}.")

actual = {
    p.relative_to(repo).as_posix(): p
    for p in results.rglob("*")
    if p.is_file()
}

if set(actual) != set(expected):
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    raise SystemExit(
        f"Result inventory mismatch. Missing={missing[:5]}, Extra={extra[:5]}"
    )

# Verify every source file before archiving.
total_bytes = 0

for rel, path in actual.items():
    data = path.read_bytes()
    record = expected[rel]

    if len(data) != record["bytes"]:
        raise SystemExit(f"Size mismatch: {rel}")

    if sha256(data) != record["sha256"]:
        raise SystemExit(f"SHA-256 mismatch: {rel}")

    total_bytes += len(data)

# Build archive using repository-relative paths.
with zipfile.ZipFile(
    archive,
    "w",
    compression=zipfile.ZIP_DEFLATED,
    compresslevel=6,
) as zf:
    for rel in sorted(actual):
        zf.write(actual[rel], arcname=rel)

# Independently inspect archive contents and compare every byte.
with zipfile.ZipFile(archive, "r") as zf:
    infos = zf.infolist()
    names = [info.filename for info in infos]

    if len(names) != 120 or len(set(names)) != 120:
        raise SystemExit("Archive entry count or uniqueness check failed.")

    if set(names) != set(expected):
        raise SystemExit("Archive paths differ from the manifest.")

    for info in infos:
        data = zf.read(info.filename)
        record = expected[info.filename]

        if len(data) != record["bytes"]:
            raise SystemExit(f"Archived size mismatch: {info.filename}")

        if sha256(data) != record["sha256"]:
            raise SystemExit(f"Archived SHA-256 mismatch: {info.filename}")

archive_bytes = archive.stat().st_size
archive_hash = sha256(archive.read_bytes())
manifest_hash = sha256(manifest.read_bytes())

metadata.write_text(
    "\n".join([
        "E5B RAW RESULTS ARCHIVE",
        "Scope: experiments/results/budget_calibration_e5b/",
        "Source files: 120",
        f"Source bytes: {total_bytes}",
        f"Archive bytes: {archive_bytes}",
        f"Archive SHA256: {archive_hash}",
        f"Portable source manifest SHA256: {manifest_hash}",
        "Archive member path verification: PASS",
        "Archive member size verification: PASS",
        "Archive member SHA256 verification: PASS",
        "",
    ]),
    encoding="utf-8",
)

print("========== E5B RAW RESULTS ARCHIVE ==========")
print("Source files:", len(actual))
print("Source bytes:", total_bytes)
print("Archive bytes:", archive_bytes)
print("Archive SHA256:", archive_hash)
print("Portable manifest SHA256:", manifest_hash)
print("[PASS] All 120 archived files match the portable manifest.")
