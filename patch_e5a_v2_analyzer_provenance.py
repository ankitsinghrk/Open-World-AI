from __future__ import annotations

import datetime as _dt
import hashlib
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path.cwd().resolve()
ANALYZER = ROOT / "experiments" / "analyze_e5a_v2_confirmatory.py"
TESTS = ROOT / "tests" / "test_e5a_v2_statistics.py"
LOCK_MODULE = ROOT / "experiments" / "e5a_v2_confirmatory_lock.py"

for required in (ANALYZER, TESTS, LOCK_MODULE):
    if not required.is_file():
        raise SystemExit(f"Required project file is missing: {required}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


analyzer_original = ANALYZER.read_text(encoding="utf-8")
tests_original = TESTS.read_text(encoding="utf-8")

# Refuse to patch an unexpected version or a partially patched file.
required_analyzer_tokens = (
    'import hashlib\nimport itertools\n',
    'def load_and_validate_run(row: dict[str, Any]) -> dict[str, Any]:',
    'def load_confirmatory_metrics(schedule_rows: list[dict[str, Any]])',
    'def build_analysis(\n',
    '    _, budget_pairs = load_confirmatory_metrics(schedule_rows)\n',
)
for token in required_analyzer_tokens:
    if analyzer_original.count(token) != 1:
        raise SystemExit(f"Analyzer anchor missing/ambiguous; no files changed: {token!r}")
if "def load_execution_lock(" in analyzer_original or "def _validate_run_provenance(" in analyzer_original:
    raise SystemExit("Analyzer appears partially/already patched; no files changed.")

required_test_tokens = (
    'from experiments.analyze_e5a_v2_confirmatory import (\n',
    '            for row in rows:\n',
    '                    "run_role": "confirmatory",\n',
    '            report = build_analysis(schedule, root)\n',
    'if __name__ == "__main__":\n',
)
for token in required_test_tokens:
    if tests_original.count(token) != 1:
        raise SystemExit(f"Test-file anchor missing/ambiguous; no files changed: {token!r}")
if "class RunArtifactProvenanceTests" in tests_original:
    raise SystemExit("Provenance tests already appear to be present; no files changed.")

# Build all modifications in memory first. No project file is written until every
# replacement has passed its exact-one-occurrence check.
def replace_once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected exactly one anchor, found {count}: {old[:100]!r}")
    return source.replace(old, new, 1)


new_analyzer = analyzer_original
new_analyzer = replace_once(
    new_analyzer,
    "import hashlib\nimport itertools\n",
    "import hashlib\nimport importlib.util\nimport itertools\n",
    "analyzer import",
)

lock_functions = r'''def _validate_sha256_value(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdefABCDEF" for character in value)
    ):
        raise AnalysisError(f"{label} must be a 64-character SHA-256 hex digest")
    return value.lower()


def load_execution_lock(project_root: Path) -> dict[str, Any]:
    """Load the frozen execution lock and verify its source fingerprints."""
    root = project_root.resolve()
    lock_path = root / "research" / "protocols" / "E5A_V2_CONFIRMATORY_EXECUTION_LOCK_v1.json"
    protocol_path = root / "research" / "protocols" / "E5A_V2_CONFIRMATORY_PROTOCOL.md"
    schedule_path = root / "research" / "protocols" / SCHEDULE_NAME
    lock_module_path = root / "experiments" / "e5a_v2_confirmatory_lock.py"

    for path in (lock_path, protocol_path, schedule_path, lock_module_path):
        if not path.is_file():
            raise AnalysisError(f"Required confirmatory execution-lock file is missing: {path}")

    try:
        with lock_path.open("r", encoding="utf-8-sig") as stream:
            manifest = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise AnalysisError(f"Could not read execution-lock manifest {lock_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise AnalysisError("Execution-lock manifest root must be a JSON object")

    actual_protocol_hash = sha256_file(protocol_path)
    actual_schedule_hash = sha256_file(schedule_path)
    if actual_protocol_hash != EXPECTED_PROTOCOL_SHA256:
        raise AnalysisError("Current protocol SHA-256 does not match the frozen expected hash")
    if actual_schedule_hash != EXPECTED_SCHEDULE_SHA256:
        raise AnalysisError("Current schedule SHA-256 does not match the frozen expected hash")
    if manifest.get("protocol_sha256") != actual_protocol_hash:
        raise AnalysisError("Execution-lock protocol SHA-256 does not match the frozen protocol")
    if manifest.get("schedule_sha256") != actual_schedule_hash:
        raise AnalysisError("Execution-lock schedule SHA-256 does not match the frozen schedule")

    source_hashes = manifest.get("source_sha256")
    if not isinstance(source_hashes, dict) or not source_hashes:
        raise AnalysisError("Execution-lock manifest has no source_sha256 dependency map")
    for relative, digest in source_hashes.items():
        _validate_sha256_value(digest, f"source_sha256[{relative!r}]")

    # Reuse the lock module's canonical dependency inventory and verifier instead
    # of duplicating its 28-file list in the statistical analyzer.
    spec = importlib.util.spec_from_file_location(
        "_e5a_v2_confirmatory_lock_for_analysis", lock_module_path
    )
    if spec is None or spec.loader is None:
        raise AnalysisError("Could not load the confirmatory lock verifier module")
    lock_module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(lock_module)
        lock_module.verify_source_hash_manifest(source_hashes, root)
    except Exception as exc:
        raise AnalysisError(f"Execution-lock source dependency verification failed: {exc}") from exc

    dataset_hashes = manifest.get("dataset_batch_sha256")
    if not isinstance(dataset_hashes, dict) or len(dataset_hashes) != 10:
        raise AnalysisError("Execution-lock manifest must contain exactly ten dataset batch hashes")
    for filename, digest in dataset_hashes.items():
        if not isinstance(filename, str) or not filename:
            raise AnalysisError("Execution-lock dataset hash map contains an invalid filename")
        _validate_sha256_value(digest, f"dataset_batch_sha256[{filename!r}]")

    checkpoint_hash = _validate_sha256_value(
        manifest.get("prediction_checkpoint_sha256"),
        "prediction_checkpoint_sha256",
    )

    return {
        "manifest": manifest,
        "manifest_sha256": sha256_file(lock_path),
        "source_sha256": source_hashes,
        "dataset_batch_sha256": dataset_hashes,
        "prediction_checkpoint_sha256": checkpoint_hash,
    }


'''
new_analyzer = replace_once(
    new_analyzer,
    "def _as_int(value: Any, label: str) -> int:\n",
    lock_functions + "def _as_int(value: Any, label: str) -> int:\n",
    "insert execution-lock loader",
)

provenance_function = r'''def _validate_run_provenance(
    summary: dict[str, Any],
    row: dict[str, Any],
    summary_path: Path,
    execution_lock_info: dict[str, Any],
) -> None:
    metadata = summary.get("confirmatory_schedule")
    if not isinstance(metadata, dict):
        raise AnalysisError(f"{summary_path}: confirmatory_schedule provenance is missing or invalid")

    expected_fields = {
        "run_number": row["run_number"],
        "pair_index": row["pair_index"],
        "pair_id": row["pair_id"],
        "budget": row["budget"],
        "seed": row["seed"],
        "state_mode": row["state_mode"],
        "within_pair_order": row["within_pair_order"],
        "first_mode": row["first_mode"],
        "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
        "schedule_sha256": EXPECTED_SCHEDULE_SHA256,
        "execution_lock_manifest_sha256": execution_lock_info["manifest_sha256"],
    }
    integer_fields = {
        "run_number", "pair_index", "budget", "seed", "within_pair_order"
    }
    for field, expected in expected_fields.items():
        actual = metadata.get(field)
        if field in integer_fields:
            if isinstance(actual, bool) or not isinstance(actual, int) or actual != expected:
                raise AnalysisError(
                    f"{summary_path}: confirmatory_schedule.{field}={actual!r}; expected {expected!r}"
                )
        elif actual != expected:
            raise AnalysisError(
                f"{summary_path}: confirmatory_schedule.{field}={actual!r}; expected {expected!r}"
            )

    actual_output = metadata.get("output_directory")
    try:
        actual_output_path = Path(str(actual_output)).resolve()
        expected_output_path = Path(row["output_directory"]).resolve()
    except (OSError, TypeError, ValueError) as exc:
        raise AnalysisError(f"{summary_path}: invalid confirmatory output_directory provenance") from exc
    if str(actual_output_path).casefold() != str(expected_output_path).casefold():
        raise AnalysisError(
            f"{summary_path}: confirmatory output_directory does not match its frozen schedule row"
        )

    attempt_number = metadata.get("attempt_number")
    if (
        isinstance(attempt_number, bool)
        or not isinstance(attempt_number, int)
        or attempt_number < 1
    ):
        raise AnalysisError(f"{summary_path}: confirmatory_schedule.attempt_number must be a positive integer")

    expected_sources = execution_lock_info["source_sha256"]
    actual_sources = metadata.get("source_sha256")
    if not isinstance(actual_sources, dict) or actual_sources != expected_sources:
        raise AnalysisError(
            f"{summary_path}: confirmatory source_sha256 does not match the frozen execution lock"
        )
    if not isinstance(summary.get("command_line"), list):
        raise AnalysisError(f"{summary_path}: command_line provenance is missing or invalid")
    if not isinstance(summary.get("run_configuration"), dict):
        raise AnalysisError(f"{summary_path}: run_configuration provenance is missing or invalid")

    pairing = summary.get("same_seed_pairing")
    if not isinstance(pairing, dict):
        raise AnalysisError(f"{summary_path}: same_seed_pairing provenance is missing or invalid")
    if pairing.get("dataset_batch_sha256") != execution_lock_info["dataset_batch_sha256"]:
        raise AnalysisError(f"{summary_path}: dataset batch hashes do not match the execution lock")
    if pairing.get("prediction_checkpoint_sha256") != execution_lock_info["prediction_checkpoint_sha256"]:
        raise AnalysisError(f"{summary_path}: prediction checkpoint hash does not match the execution lock")

    mirrored_source_fields = {
        "experiments/open_world_progress_state_e5a_confirmatory_v1.py": "confirmatory_runner_source_sha256",
        "experiments/e5a_v2_confirmatory_lock.py": "confirmatory_lock_source_sha256",
        "src/e5a_v2_trace.py": "trace_module_source_sha256",
    }
    for relative, summary_field in mirrored_source_fields.items():
        expected_hash = expected_sources.get(relative)
        if expected_hash is None or pairing.get(summary_field) != expected_hash:
            raise AnalysisError(
                f"{summary_path}: same_seed_pairing.{summary_field} does not match frozen source {relative}"
            )


'''
new_analyzer = replace_once(
    new_analyzer,
    "def load_and_validate_run(row: dict[str, Any]) -> dict[str, Any]:\n",
    provenance_function + "def load_and_validate_run(\n    row: dict[str, Any], execution_lock_info: dict[str, Any]\n) -> dict[str, Any]:\n",
    "insert provenance validator and change run loader signature",
)
new_analyzer = replace_once(
    new_analyzer,
    "    validate_state_representation(summary, row, summary_path)\n\n    checks = {\n",
    "    validate_state_representation(summary, row, summary_path)\n    _validate_run_provenance(summary, row, summary_path, execution_lock_info)\n\n    checks = {\n",
    "validate run provenance call",
)
new_analyzer = replace_once(
    new_analyzer,
    "    if summary.get(\"full_stream_evaluated\") is not True:\n",
    "    if summary.get(\"status\") != \"completed_full_stream_single_seed\":\n        raise AnalysisError(\n            f\"{summary_path}: status must be 'completed_full_stream_single_seed'; got {summary.get('status')!r}\"\n        )\n    if summary.get(\"full_stream_evaluated\") is not True:\n",
    "enforce completed full-stream status",
)
new_analyzer = replace_once(
    new_analyzer,
    "def load_confirmatory_metrics(schedule_rows: list[dict[str, Any]]) -> tuple[dict[tuple[int, int, str], dict[str, Any]], list[dict[str, Any]]]:\n",
    "def load_confirmatory_metrics(\n    schedule_rows: list[dict[str, Any]], execution_lock_info: dict[str, Any]\n) -> tuple[dict[tuple[int, int, str], dict[str, Any]], list[dict[str, Any]]]:\n",
    "change metrics loader signature",
)
new_analyzer = replace_once(
    new_analyzer,
    "            metrics[key] = load_and_validate_run(row)\n",
    "            if key in metrics:\n                raise AnalysisError(f\"Duplicate run artifact identity in schedule: {key}\")\n            metrics[key] = load_and_validate_run(row, execution_lock_info)\n",
    "pass execution lock into run loader",
)
new_analyzer = replace_once(
    new_analyzer,
    "    manifest_info: dict[str, Any] | None = None,\n) -> dict[str, Any]:\n    schedule_rows = load_and_validate_schedule(schedule_path, project_root)\n    _, budget_pairs = load_confirmatory_metrics(schedule_rows)\n",
    "    manifest_info: dict[str, Any] | None = None,\n    execution_lock_info: dict[str, Any] | None = None,\n) -> dict[str, Any]:\n    schedule_rows = load_and_validate_schedule(schedule_path, project_root)\n    if execution_lock_info is None:\n        execution_lock_info = load_execution_lock(project_root)\n    _, budget_pairs = load_confirmatory_metrics(schedule_rows, execution_lock_info)\n",
    "wire execution lock into analysis builder",
)

# Update the test module imports.
new_tests = tests_original
new_tests = replace_once(
    new_tests,
    "from experiments.analyze_e5a_v2_confirmatory import (\n",
    "from experiments.e5a_v2_confirmatory_lock import SOURCE_DEPENDENCIES\n\nfrom experiments.analyze_e5a_v2_confirmatory import (\n",
    "test lock dependency import",
)
new_tests = replace_once(
    new_tests,
    "    AnalysisError,\n",
    "    AnalysisError,\n    EXPECTED_PROTOCOL_SHA256,\n    EXPECTED_SCHEDULE_SHA256,\n    load_and_validate_run,\n",
    "test analyzer imports",
)

# Build an isolated synthetic execution-lock payload in the full synthetic test.
new_tests = replace_once(
    new_tests,
    "            for row in rows:\n",
    "            source_hashes = {\n                relative: f\"{index:064x}\"\n                for index, relative in enumerate(SOURCE_DEPENDENCIES, start=1)\n            }\n            dataset_hashes = {f\"batch{index}.dat\": f\"{index + 100:064x}\" for index in range(1, 11)}\n            execution_lock_info = {\n                \"manifest_sha256\": \"e\" * 64,\n                \"source_sha256\": source_hashes,\n                \"dataset_batch_sha256\": dataset_hashes,\n                \"prediction_checkpoint_sha256\": \"f\" * 64,\n            }\n\n            for row in rows:\n",
    "add synthetic execution-lock fixture",
)
new_tests = replace_once(
    new_tests,
    '                    "run_role": "confirmatory",\n',
    '                    "run_role": "confirmatory",\n                    "status": "completed_full_stream_single_seed",\n',
    "add synthetic completion status",
)
new_tests = replace_once(
    new_tests,
    '                    "steps_processed": 10015,\n',
    '''                    "steps_processed": 10015,
                    "confirmatory_schedule": {
                        "run_number": int(row["run_number"]),
                        "pair_index": int(row["pair_index"]),
                        "pair_id": row["pair_id"],
                        "budget": budget,
                        "seed": seed,
                        "state_mode": mode,
                        "within_pair_order": int(row["within_pair_order"]),
                        "first_mode": row["first_mode"],
                        "output_directory": str(output_dir.resolve()),
                        "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
                        "schedule_sha256": EXPECTED_SCHEDULE_SHA256,
                        "execution_lock_manifest_sha256": execution_lock_info["manifest_sha256"],
                        "source_sha256": source_hashes,
                        "attempt_number": 1,
                    },
                    "command_line": ["synthetic-confirmatory-test"],
                    "run_configuration": {"synthetic": True},
                    "same_seed_pairing": {
                        "dataset_batch_sha256": dataset_hashes,
                        "prediction_checkpoint_sha256": execution_lock_info["prediction_checkpoint_sha256"],
                        "confirmatory_runner_source_sha256": source_hashes["experiments/open_world_progress_state_e5a_confirmatory_v1.py"],
                        "confirmatory_lock_source_sha256": source_hashes["experiments/e5a_v2_confirmatory_lock.py"],
                        "trace_module_source_sha256": source_hashes["src/e5a_v2_trace.py"],
                    },
''',
    "add synthetic per-run provenance payload",
)
new_tests = replace_once(
    new_tests,
    "            report = build_analysis(schedule, root)\n",
    "            report = build_analysis(schedule, root, execution_lock_info=execution_lock_info)\n",
    "pass synthetic execution-lock context",
)

provenance_tests = r'''class RunArtifactProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output_dir = self.root / "run_output"
        self.output_dir.mkdir()
        self.row = {
            "run_number": 1,
            "pair_index": 1,
            "pair_id": "B1000_S53",
            "budget": 1000,
            "seed": 53,
            "state_mode": "baseline",
            "within_pair_order": 1,
            "first_mode": "baseline",
            "output_directory": self.output_dir,
        }
        self.source_hashes = {
            relative: f"{index:064x}"
            for index, relative in enumerate(SOURCE_DEPENDENCIES, start=1)
        }
        self.dataset_hashes = {
            f"batch{index}.dat": f"{index + 100:064x}" for index in range(1, 11)
        }
        self.execution_lock_info = {
            "manifest_sha256": "e" * 64,
            "source_sha256": self.source_hashes,
            "dataset_batch_sha256": self.dataset_hashes,
            "prediction_checkpoint_sha256": "f" * 64,
        }

    def _summary(self):
        return {
            "run_role": "confirmatory",
            "status": "completed_full_stream_single_seed",
            "seed": 53,
            "compute_budget_initial": 1000,
            "full_stream_evaluated": True,
            "full_stream_steps": 10015,
            "steps_processed": 10015,
            "state_representation": {
                "mode": "baseline",
                "base_dimension": 139,
                "actual_dimension": 139,
                "progress_feature_appended": False,
                "progress_definition": "zero-based step_index/(T-1) for T>1; 0 for T=1",
                "progress_horizon": "full learning-stream length, including smoke-prefix runs",
                "compute_normalization_denominator": 10000,
            },
            "heldout_test": {"pooled": {"samples": 2785, "macro_f1_fixed_six": 0.25}},
            "confirmatory_schedule": {
                "run_number": 1,
                "pair_index": 1,
                "pair_id": "B1000_S53",
                "budget": 1000,
                "seed": 53,
                "state_mode": "baseline",
                "within_pair_order": 1,
                "first_mode": "baseline",
                "output_directory": str(self.output_dir.resolve()),
                "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
                "schedule_sha256": EXPECTED_SCHEDULE_SHA256,
                "execution_lock_manifest_sha256": self.execution_lock_info["manifest_sha256"],
                "source_sha256": self.source_hashes,
                "attempt_number": 1,
            },
            "command_line": ["synthetic-test"],
            "run_configuration": {"synthetic": True},
            "same_seed_pairing": {
                "dataset_batch_sha256": self.dataset_hashes,
                "prediction_checkpoint_sha256": self.execution_lock_info["prediction_checkpoint_sha256"],
                "confirmatory_runner_source_sha256": self.source_hashes["experiments/open_world_progress_state_e5a_confirmatory_v1.py"],
                "confirmatory_lock_source_sha256": self.source_hashes["experiments/e5a_v2_confirmatory_lock.py"],
                "trace_module_source_sha256": self.source_hashes["src/e5a_v2_trace.py"],
            },
        }

    def _assert_rejected(self, mutate):
        summary = self._summary()
        mutate(summary)
        summary_path = self.output_dir / "summary.json"
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        with self.assertRaises(AnalysisError):
            load_and_validate_run(self.row, self.execution_lock_info)

    def test_valid_full_stream_provenance_is_accepted(self):
        summary_path = self.output_dir / "summary.json"
        summary_path.write_text(json.dumps(self._summary()), encoding="utf-8")
        result = load_and_validate_run(self.row, self.execution_lock_info)
        self.assertAlmostEqual(result["metric"], 0.25)

    def test_rejects_smoke_prefix_status(self):
        self._assert_rejected(lambda item: item.update(status="completed_smoke_prefix"))

    def test_rejects_missing_confirmatory_schedule_metadata(self):
        self._assert_rejected(lambda item: item.pop("confirmatory_schedule"))

    def test_rejects_mismatched_pair_identity(self):
        self._assert_rejected(lambda item: item["confirmatory_schedule"].update(pair_id="wrong"))

    def test_rejects_mismatched_execution_lock_hash(self):
        self._assert_rejected(
            lambda item: item["confirmatory_schedule"].update(execution_lock_manifest_sha256="0" * 64)
        )

    def test_rejects_modified_source_manifest(self):
        self._assert_rejected(
            lambda item: item["confirmatory_schedule"]["source_sha256"].update(
                {"src/action_manager.py": "0" * 64}
            )
        )

    def test_rejects_dataset_batch_hash_mismatch(self):
        self._assert_rejected(
            lambda item: item["same_seed_pairing"]["dataset_batch_sha256"].update(
                {"batch1.dat": "0" * 64}
            )
        )

    def test_rejects_checkpoint_hash_mismatch(self):
        self._assert_rejected(
            lambda item: item["same_seed_pairing"].update(
                prediction_checkpoint_sha256="0" * 64
            )
        )

    def test_rejects_nonpositive_attempt_number(self):
        self._assert_rejected(
            lambda item: item["confirmatory_schedule"].update(attempt_number=0)
        )

    def test_rejects_runner_source_hash_mirror_mismatch(self):
        self._assert_rejected(
            lambda item: item["same_seed_pairing"].update(
                confirmatory_runner_source_sha256="0" * 64
            )
        )


'''
new_tests = replace_once(
    new_tests,
    'if __name__ == "__main__":\n',
    provenance_tests + 'if __name__ == "__main__":\n',
    "append provenance negative tests",
)

# Syntax-check both in-memory patched sources before touching the originals.
compile(new_analyzer, str(ANALYZER), "exec")
compile(new_tests, str(TESTS), "exec")

stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
backup_dir = Path(tempfile.gettempdir()) / f"OpenWorldAI_E5A_AnalyzerProvenance_Backup_{stamp}"
backup_dir.mkdir(parents=True, exist_ok=False)
shutil.copy2(ANALYZER, backup_dir / ANALYZER.name)
shutil.copy2(TESTS, backup_dir / TESTS.name)

# Write both files only after all anchors and syntax checks passed.
ANALYZER.write_text(new_analyzer, encoding="utf-8", newline="\n")
TESTS.write_text(new_tests, encoding="utf-8", newline="\n")

print("E5A V2 analyzer provenance patch applied.")
print(f"Backup directory: {backup_dir}")
print(f"Analyzer SHA-256: {sha256(ANALYZER)}")
print(f"Statistics test SHA-256: {sha256(TESTS)}")
print("Patched Python syntax: PASS")
print("Frozen protocol and schedule files were not modified.")
print("Runner and execution-lock module were not modified.")
