import sys
import json
import hashlib
import re
import os
import copy
import subprocess
from pathlib import Path
from collections import defaultdict

ROOT = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
SCRIPT = Path(sys.argv[3]).resolve()

MANIFEST = OUT / "bundle_manifest.json"
SUMS = OUT / "SHA256SUMS.txt"
SIDECAR = OUT / "BUNDLE_MANIFEST_SHA256.txt"
ORIGINAL = OUT / "V3C_V3D_90_RUN_PROVENANCE_ADDENDUM.md"
CORRECTED = OUT / "V3C_V3D_90_RUN_PROVENANCE_ADDENDUM_v1_1.md"

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()

def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def safe_path(relative):
    path = (ROOT / relative).resolve()
    try:
        path.relative_to(ROOT)
    except ValueError:
        raise RuntimeError(f"Path escapes repository: {relative}")
    return path

def verify_inventory(data):
    lines = data.decode("utf-8-sig").splitlines()
    seen = set()

    for line in lines:
        match = re.fullmatch(r"([0-9a-fA-F]{64})  (.+)", line)
        require(match is not None, f"Malformed checksum entry: {line}")

        expected, relative = match.groups()
        require(relative not in seen, f"Duplicate inventory entry: {relative}")
        seen.add(relative)

        path = safe_path(relative)
        require(path.is_file(), f"Inventory file missing: {relative}")
        require(
            sha_file(path) == expected.lower(),
            f"Inventory hash mismatch: {relative}"
        )

    return len(lines)

def main():
    require(OUT.is_relative_to(ROOT), "Output directory is outside repository")
    require(SCRIPT.is_relative_to(ROOT), "Correction script is outside repository")
    require(SCRIPT.is_file(), "Correction script file is missing")
    require(not CORRECTED.exists(), "Refusing to overwrite corrected addendum")

    for path in (MANIFEST, SUMS, SIDECAR, ORIGINAL):
        require(path.is_file(), f"Required bundle file missing: {path.name}")

    old_manifest_bytes = MANIFEST.read_bytes()
    old_sums_bytes = SUMS.read_bytes()
    old_sidecar_bytes = SIDECAR.read_bytes()
    old_original_hash = sha_file(ORIGINAL)

    manifest = json.loads(old_manifest_bytes.decode("utf-8-sig"))

    require(
        old_original_hash == manifest["outputs"]["addendum"]["sha256"],
        "Original addendum hash does not match manifest"
    )

    old_manifest_hash = sha_bytes(old_manifest_bytes)
    expected_old_sidecar = (
        f"{old_manifest_hash}  bundle_manifest.json\n"
    ).encode("utf-8")

    require(
        old_sidecar_bytes == expected_old_sidecar,
        "Existing manifest sidecar is not exact LF-terminated content"
    )

    require(
        sha_file(SUMS) == manifest["outputs"]["sha256_inventory"]["sha256"],
        "Existing checksum inventory hash differs from manifest"
    )

    old_entry_count = verify_inventory(old_sums_bytes)
    require(old_entry_count == 216, f"Expected 216 old inventory entries, got {old_entry_count}")
    require(
        old_entry_count == manifest["outputs"]["sha256_inventory"]["entry_count"],
        "Old inventory entry count differs from manifest"
    )

    # Validate all five source files.
    for relative, expected in manifest["source_files"].items():
        require(
            sha_file(safe_path(relative)) == expected,
            f"Source-file hash mismatch: {relative}"
        )

    # Validate all 18 selected dependencies.
    dependency_map = manifest["selected_dependency_manifest"]["recorded_hashes"]
    require(len(dependency_map) == 18, "Expected 18 selected dependencies")

    for relative, expected in dependency_map.items():
        require(
            sha_file(safe_path(relative)) == expected,
            f"Dependency hash mismatch: {relative}"
        )

    # Validate all 90 raw summary/CSV pairs and recompute fixed schedules.
    records = manifest["raw_run_artifacts"]
    require(len(records) == 90, "Expected exactly 90 raw-run records")

    combos = set()
    model_hashes = defaultdict(set)
    schedule_hashes = defaultdict(list)

    v3c_hash = manifest["source_files"]["experiments/open_world_causal_dqn_pilot_v3c.py"]
    v3d_hash = manifest["source_files"]["experiments/open_world_causal_dqn_pilot_v3d_random.py"]

    for record in records:
        policy = record["policy"]
        seed = int(record["seed"])
        credits = int(record["credits"])
        combos.add((policy, seed, credits))

        summary_path = safe_path(record["summary_path"])
        csv_path = safe_path(record["csv_path"])

        require(sha_file(summary_path) == record["summary_sha256"],
                f"Raw summary hash mismatch: {record['summary_path']}")
        require(sha_file(csv_path) == record["csv_sha256"],
                f"Raw CSV hash mismatch: {record['csv_path']}")

        summary = json.loads(summary_path.read_text(encoding="utf-8-sig"))

        expected_source = v3d_hash if policy == "random_feasible" else v3c_hash
        expected_filename = (
            "open_world_causal_dqn_pilot_v3d_random.py"
            if policy == "random_feasible"
            else "open_world_causal_dqn_pilot_v3c.py"
        )

        require(summary["policy"] == policy, f"Policy mismatch: {record['summary_path']}")
        require(int(summary["seed"]) == seed, f"Seed mismatch: {record['summary_path']}")
        require(int(summary["compute_credits_requested"]) == credits,
                f"Credit mismatch: {record['summary_path']}")
        require(summary["source_sha256"] == expected_source,
                f"Source hash mismatch: {record['summary_path']}")
        require(summary["source_file"] == expected_filename,
                f"Source filename mismatch: {record['summary_path']}")
        require(summary["selected_dependency_sha256"] == dependency_map,
                f"Dependency-map mismatch: {record['summary_path']}")
        require(summary["task_model_initial_state_sha256"] ==
                record["initial_task_model_sha256"],
                f"Initial model hash mismatch: {record['summary_path']}")

        model_hashes[seed].add(record["initial_task_model_sha256"])

        if policy == "fixed_reference":
            schedule = summary["fixed_reference_schedule"]
            canonical = json.dumps(
                schedule,
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":")
            )
            schedule_hashes[credits].append(
                hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            )

    require(len(combos) == 90, "Run design has duplicate or missing combinations")
    require(len(model_hashes) == 10, "Expected ten seed-level model-hash groups")

    for seed in range(42, 52):
        require(len(model_hashes[seed]) == 1,
                f"Initial model hash differs within seed {seed}")

    corrected_schedule_hashes = {}

    for credits in (4, 40, 100):
        hashes = schedule_hashes[credits]
        require(len(hashes) == 10,
                f"Expected ten fixed-reference schedules at budget {credits}")
        require(len(set(hashes)) == 1,
                f"Fixed-reference schedules differ across seeds at budget {credits}")

        actual = hashes[0]
        expected = manifest["fixed_reference_schedule_hashes"][str(credits)]
        require(actual == expected,
                f"Raw schedule hash does not match manifest at budget {credits}")

        corrected_schedule_hashes[str(credits)] = actual

    # Correct the v1.0 documentation without modifying it.
    original_text = ORIGINAL.read_text(encoding="utf-8")
    corrected_text = original_text

    old_values = {
        "4": "bb98767381527919b245fc5fd9b84e89ecaff0955a59a1f4f685a656c11b2c50",
        "40": "020f2f7ba5abb319eb0d3d45067b2154683440a8ac5966381b820d5c07e87490",
        "100": "7e55e54f707fc64a60040517a262ae3e9f40e5230e212aac43671e9d96707c08",
    }

    for budget, old_value in old_values.items():
        require(corrected_text.count(old_value) == 1,
                f"Expected exactly one v1.0 hash entry for budget {budget}")
        corrected_text = corrected_text.replace(
            old_value, corrected_schedule_hashes[budget], 1
        )

    old_phrase = "The source-controlled behavior and traces establish the distinction:"
    new_phrase = (
        "The inspected runner source files, whose SHA-256 identities are recorded "
        "in this bundle, and the raw traces support the distinction:"
    )

    require(corrected_text.count(old_phrase) == 1,
            "Expected source-controlled wording was not found exactly once")
    corrected_text = corrected_text.replace(old_phrase, new_phrase, 1)

    script_relative = SCRIPT.relative_to(ROOT).as_posix()
    script_hash = sha_file(SCRIPT)
    corrected_relative = CORRECTED.relative_to(ROOT).as_posix()

    correction_section = f"""

## 13. v1.1 correction history

This v1.1 addendum corrects three fixed-reference schedule hashes that were
incorrectly hardcoded in the v1.0 addendum table. The historical v1.0 file is
preserved unchanged.

The corrected hashes were independently recomputed from all 30 raw
fixed-reference summaries (ten seeds per budget), using sorted-key compact
JSON serialization with UTF-8 encoding. For each budget, all ten raw
summaries produce one identical schedule hash, and the recomputed value
matches `fixed_reference_schedule_hashes` in `bundle_manifest.json`.

| Credits | Incorrect v1.0 value | Correct v1.1 canonical SHA-256 |
|---:|---|---|
| 4 | `{old_values["4"]}` | `{corrected_schedule_hashes["4"]}` |
| 40 | `{old_values["40"]}` | `{corrected_schedule_hashes["40"]}` |
| 100 | `{old_values["100"]}` | `{corrected_schedule_hashes["100"]}` |

The original v1.0 addendum remains at
`{manifest["outputs"]["addendum"]["path"]}` with SHA-256
`{old_original_hash}`.

The wording in Section 4 was also changed from “source-controlled behavior”
to “inspected runner source files” because the relevant runner files were
untracked at the captured Git HEAD. Their recorded byte identities are
verified in this bundle, but the evidence set is a worktree artifact set,
not a Git-committed source snapshot.

The initial detached manifest sidecar was CRLF-terminated and did not satisfy
the audit script's exact LF-byte check. The current sidecar was normalized to
LF and independently verified. The v1.1 sidecar is regenerated with explicit
UTF-8 LF bytes.

No historical run summary, per-step CSV, original statistical report, source
file or experiment result was edited. No experiment was run or rerun for this
documentation correction.

Correction script: `{script_relative}`  
Correction script SHA-256: `{script_hash}`  
Corrected addendum path: `{corrected_relative}`
"""

    corrected_text = corrected_text.rstrip() + correction_section + "\n"
    corrected_bytes = corrected_text.encode("utf-8")
    corrected_hash = sha_bytes(corrected_bytes)

    # Extend the existing inventory without changing its 216 historical lines.
    existing_lines = old_sums_bytes.decode("utf-8-sig").splitlines()
    existing_paths = {
        re.fullmatch(r"[0-9a-fA-F]{64}  (.+)", line).group(1)
        for line in existing_lines
    }

    require(corrected_relative not in existing_paths,
            "Corrected addendum is already in the old inventory")
    require(script_relative not in existing_paths,
            "Correction script is already in the old inventory")

    newline = b"\r\n" if b"\r\n" in old_sums_bytes else b"\n"
    require(old_sums_bytes.endswith(b"\n"), "Old inventory lacks final newline")

    new_entries = [
        f"{corrected_hash}  {corrected_relative}",
        f"{script_hash}  {script_relative}",
    ]

    new_sums_bytes = old_sums_bytes + newline.join(
        item.encode("utf-8") for item in new_entries
    ) + newline

    new_inventory_count = len(new_sums_bytes.decode("utf-8-sig").splitlines())
    require(new_inventory_count == 218,
            f"Expected 218 inventory entries, got {new_inventory_count}")

    # Validate every proposed inventory entry before replacing bundle files.
    for line in new_sums_bytes.decode("utf-8-sig").splitlines():
        match = re.fullmatch(r"([0-9a-fA-F]{64})  (.+)", line)
        require(match is not None, f"Malformed proposed inventory entry: {line}")
        expected, relative = match.groups()

        if relative == corrected_relative:
            actual = corrected_hash
        else:
            actual = sha_file(safe_path(relative))

        require(actual == expected.lower(),
                f"Proposed inventory verification failed: {relative}")

    new_manifest = copy.deepcopy(manifest)
    new_manifest["bundle_version"] = "1.1"
    new_manifest["supersedes_bundle_version"] = "1.0"

    new_manifest["outputs"]["corrected_addendum"] = {
        "path": corrected_relative,
        "sha256": corrected_hash,
    }
    new_manifest["outputs"]["correction_script"] = {
        "path": script_relative,
        "sha256": script_hash,
    }

    inventory_hash = sha_bytes(new_sums_bytes)
    new_manifest["outputs"]["sha256_inventory"] = {
        "path": manifest["outputs"]["sha256_inventory"]["path"],
        "sha256": inventory_hash,
        "entry_count": new_inventory_count,
        "self_hash_excluded": True,
    }

    new_manifest["inventory_scope"]["correction_artifacts_included"] = 2
    new_manifest["inventory_scope"]["historical_v1_0_addendum_preserved"] = True

    try:
        git_head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True
        ).strip()
    except Exception:
        git_head = "unavailable"

    new_manifest["correction"] = {
        "version": "1.1",
        "date": "2026-12-27",
        "reason": "Incorrect fixed-reference schedule hashes in v1.0 addendum table",
        "raw_fixed_reference_summaries_rechecked": 30,
        "corrected_schedule_hashes": corrected_schedule_hashes,
        "original_addendum_path": manifest["outputs"]["addendum"]["path"],
        "original_addendum_sha256": old_original_hash,
        "corrected_addendum_path": corrected_relative,
        "corrected_addendum_sha256": corrected_hash,
        "correction_script_path": script_relative,
        "correction_script_sha256": script_hash,
        "repository_head_at_correction": git_head,
        "sidecar_line_ending": "LF",
        "checksum_inventory_entry_count": new_inventory_count,
    }

    notes = list(new_manifest.get("notes", []))
    notes.extend([
        "Bundle v1.1 adds a corrected addendum; historical v1.0 addendum is preserved unchanged.",
        "The three fixed-reference schedule hashes in v1.1 were independently recomputed from all 30 raw fixed-reference summaries and match the manifest.",
        "The correction script and v1.1 addendum are included in the updated checksum inventory.",
        "The detached manifest sidecar is written as explicit UTF-8 LF bytes.",
    ])
    new_manifest["notes"] = notes

    new_manifest_bytes = (
        json.dumps(new_manifest, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")

    new_manifest_hash = sha_bytes(new_manifest_bytes)
    new_sidecar_bytes = (
        f"{new_manifest_hash}  bundle_manifest.json\n"
    ).encode("utf-8")

    # Preflight all temporary destinations.
    temp_addendum = OUT / ".v1_1_addendum.tmp"
    temp_sums = OUT / ".SHA256SUMS_v1_1.tmp"
    temp_manifest = OUT / ".bundle_manifest_v1_1.tmp"
    temp_sidecar = OUT / ".manifest_sidecar_v1_1.tmp"

    for path in (temp_addendum, temp_sums, temp_manifest, temp_sidecar):
        require(not path.exists(), f"Temporary destination already exists: {path.name}")

    # Write all temporary files before replacing any existing bundle artifact.
    temp_addendum.write_bytes(corrected_bytes)
    temp_sums.write_bytes(new_sums_bytes)
    temp_manifest.write_bytes(new_manifest_bytes)
    temp_sidecar.write_bytes(new_sidecar_bytes)

    try:
        os.replace(temp_addendum, CORRECTED)
        os.replace(temp_sums, SUMS)
        os.replace(temp_manifest, MANIFEST)
        os.replace(temp_sidecar, SIDECAR)

        # Verify the committed bundle state.
        final_manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        final_inventory_count = verify_inventory(SUMS.read_bytes())

        require(final_inventory_count == 218,
                "Final inventory does not contain 218 verified entries")
        require(sha_file(SUMS) == final_manifest["outputs"]["sha256_inventory"]["sha256"],
                "Final inventory hash does not match manifest")
        require(sha_file(CORRECTED) == final_manifest["outputs"]["corrected_addendum"]["sha256"],
                "Corrected addendum hash does not match manifest")
        require(sha_file(ORIGINAL) == old_original_hash,
                "Historical v1.0 addendum was changed")
        require(
            SIDECAR.read_bytes() ==
            (f"{sha_file(MANIFEST)}  bundle_manifest.json\n").encode("utf-8"),
            "Final detached manifest sidecar verification failed"
        )

    except Exception:
        # Roll back the three existing bundle files; preserve v1.0.
        SUMS.write_bytes(old_sums_bytes)
        MANIFEST.write_bytes(old_manifest_bytes)
        SIDECAR.write_bytes(old_sidecar_bytes)

        if CORRECTED.exists():
            CORRECTED.unlink()

        raise

    finally:
        for path in (temp_addendum, temp_sums, temp_manifest, temp_sidecar):
            if path.exists():
                path.unlink()

    print("\nV3C/V3D PROVENANCE BUNDLE v1.1: PASS")
    print(f"Raw fixed-reference schedules verified: 30")
    print(f"Corrected schedule hashes: {corrected_schedule_hashes}")
    print(f"Historical v1.0 addendum preserved: {old_original_hash}")
    print(f"Corrected addendum SHA-256: {corrected_hash}")
    print(f"Correction script SHA-256: {script_hash}")
    print(f"Checksum inventory entries: {final_inventory_count}")
    print(f"Manifest SHA-256: {sha_file(MANIFEST)}")
    print(f"Detached sidecar SHA-256: {sha_file(SIDECAR)}")

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nCORRECTION ABORTED: {exc}", file=sys.stderr)
        sys.exit(1)