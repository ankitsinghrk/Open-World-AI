import csv
import hashlib
import json
import re
import sys
from collections.abc import Mapping
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results" / "budget_calibration_e5b"
OUTPUT_DIR = PROJECT_ROOT / "research" / "audits" / "e5b_checkpoint_audit_20261222_v1"

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from open_world_budget_calibration_e5b import state_dict_hash
import open_world_causal_dqn_pilot_v2 as v2


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def valid_sha256(value):
    return isinstance(value, str) and re.fullmatch(
        r"[0-9a-fA-F]{64}", value
    ) is not None


def audit_one(summary_path, template):
    errors = []
    row = {
        "run": str(summary_path.parent.relative_to(RESULTS_DIR)),
        "seed": "",
        "budget_folder": summary_path.parent.parent.name,
        "summary_status": "",
        "checkpoint_bytes": "",
        "checkpoint_file_sha256": "",
        "state_dict_sha256": "",
        "state_dict_keys": "",
        "parameter_count": "",
        "tensor_shapes": "",
        "tensor_dtypes": "",
        "strict_load": "NOT_RUN",
        "forward_pass": "NOT_RUN",
        "initial_hash_recorded": "NO",
        "status": "FAIL",
        "errors": "",
    }

    try:
        with summary_path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
    except Exception as exc:
        row["errors"] = f"Summary read failed: {type(exc).__name__}: {exc}"
        return row

    row["seed"] = summary.get("seed", "")
    row["summary_status"] = summary.get("status", "")

    if summary.get("experiment_id") != "CDQN-BUDGET-CALIBRATION-01-E5B":
        errors.append("Unexpected experiment_id")

    if summary.get("v2_id") != "CDQN-PILOT-01-V2":
        errors.append("Unexpected v2_id")

    if summary.get("status") != "completed_full_stream_single_seed":
        errors.append("Summary does not identify a completed full-stream run")

    learner_config = summary.get("task_learner_configuration") or {}
    if learner_config.get("architecture") != "SmallMLP 128-64-6":
        errors.append("Unexpected task learner architecture")

    initialization = summary.get("task_initialization") or {}
    initial_hash = initialization.get("initial_task_model_sha256")
    if valid_sha256(initial_hash):
        row["initial_hash_recorded"] = "YES"
    else:
        errors.append("Initial model hash missing or malformed")

    artifacts = summary.get("artifacts") or {}
    artifact_value = artifacts.get("task_model")

    if not artifact_value:
        errors.append("Task model path missing from summary")
        model_path = summary_path.parent / "task_model_final.pt"
    else:
        model_path = Path(artifact_value)
        if not model_path.is_absolute():
            model_path = PROJECT_ROOT / model_path

        expected_path = summary_path.parent / "task_model_final.pt"
        if model_path.resolve() != expected_path.resolve():
            errors.append("Recorded checkpoint path does not match run folder")

    if not model_path.is_file():
        errors.append("Checkpoint file does not exist")
        row["errors"] = "; ".join(errors)
        return row

    row["checkpoint_bytes"] = model_path.stat().st_size
    row["checkpoint_file_sha256"] = sha256_file(model_path)

    if row["checkpoint_bytes"] <= 0:
        errors.append("Checkpoint file is empty")
        row["errors"] = "; ".join(errors)
        return row

    try:
        state = torch.load(
            model_path,
            map_location="cpu",
            weights_only=True,
        )

        if not isinstance(state, Mapping):
            raise TypeError("Loaded checkpoint is not a state-dict mapping")

        if not state:
            raise ValueError("Loaded state dictionary is empty")

        if not all(isinstance(key, str) for key in state):
            raise TypeError("State dictionary contains a non-string key")

        if not all(isinstance(value, torch.Tensor) for value in state.values()):
            raise TypeError("State dictionary contains a non-tensor value")

        expected_state = template.state_dict()
        actual_keys = set(state.keys())
        expected_keys = set(expected_state.keys())

        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            extra = sorted(actual_keys - expected_keys)
            raise ValueError(
                f"State-dict key mismatch; missing={missing}; extra={extra}"
            )

        shapes = {}
        dtypes = set()
        parameter_count = 0

        for name, expected_tensor in expected_state.items():
            tensor = state[name]

            if tuple(tensor.shape) != tuple(expected_tensor.shape):
                raise ValueError(
                    f"Shape mismatch for {name}: "
                    f"{tuple(tensor.shape)} != {tuple(expected_tensor.shape)}"
                )

            if tensor.dtype != expected_tensor.dtype:
                raise ValueError(
                    f"Dtype mismatch for {name}: "
                    f"{tensor.dtype} != {expected_tensor.dtype}"
                )

            if tensor.layout != torch.strided:
                raise ValueError(f"Unsupported tensor layout for {name}")

            if not torch.isfinite(tensor).all().item():
                raise ValueError(f"Non-finite values in tensor {name}")

            shapes[name] = list(tensor.shape)
            dtypes.add(str(tensor.dtype))
            parameter_count += tensor.numel()

        row["state_dict_keys"] = len(state)
        row["parameter_count"] = parameter_count
        row["tensor_shapes"] = json.dumps(shapes, sort_keys=True)
        row["tensor_dtypes"] = ";".join(sorted(dtypes))
        row["state_dict_sha256"] = state_dict_hash(state)

        model = v2.base.SmallMLP().cpu()
        model.load_state_dict(state, strict=True)
        row["strict_load"] = "PASS"

        reloaded_hash = state_dict_hash(model.state_dict())
        if reloaded_hash != row["state_dict_sha256"]:
            raise ValueError("State-dict hash changed after strict model loading")

        model.eval()
        input_tensor = torch.zeros(
            (2, 128),
            dtype=next(model.parameters()).dtype,
            device="cpu",
        )

        with torch.inference_mode():
            output = model(input_tensor)

        if tuple(output.shape) != (2, 6):
            raise ValueError(
                f"Unexpected forward-pass output shape: {tuple(output.shape)}"
            )

        if not torch.isfinite(output).all().item():
            raise ValueError("Forward pass produced non-finite output")

        row["forward_pass"] = "PASS"

    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")

    row["errors"] = "; ".join(errors)
    row["status"] = "PASS" if not errors else "FAIL"
    return row


def main():
    if not RESULTS_DIR.is_dir():
        raise FileNotFoundError(f"Results directory not found: {RESULTS_DIR}")

    summary_files = sorted(RESULTS_DIR.rglob("summary.json"))
    checkpoint_files = sorted(RESULTS_DIR.rglob("task_model_final.pt"))

    template = v2.base.SmallMLP().cpu()
    template_shapes = {
        key: list(value.shape)
        for key, value in template.state_dict().items()
    }

    rows = [audit_one(path, template) for path in summary_files]

    csv_path = OUTPUT_DIR / "e5b_checkpoint_audit.csv"
    json_path = OUTPUT_DIR / "e5b_checkpoint_audit_summary.json"

    columns = [
        "run", "seed", "budget_folder", "summary_status",
        "checkpoint_bytes", "checkpoint_file_sha256",
        "state_dict_sha256", "state_dict_keys", "parameter_count",
        "tensor_shapes", "tensor_dtypes", "strict_load",
        "forward_pass", "initial_hash_recorded", "status", "errors",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    passed = sum(row["status"] == "PASS" for row in rows)
    failed = len(rows) - passed

    report = {
        "audit": "E5B task-model checkpoint structural verification",
        "torch_version": torch.__version__,
        "device": "CPU",
        "loading_mode": "torch.load(weights_only=True)",
        "model_architecture": "SmallMLP 128-64-6",
        "expected_state_dict_shapes": template_shapes,
        "expected_parameter_count": sum(
            tensor.numel() for tensor in template.state_dict().values()
        ),
        "summaries_found": len(summary_files),
        "checkpoint_files_found": len(checkpoint_files),
        "checkpoints_passed": passed,
        "checkpoints_failed": failed,
        "audit_status": (
            "PASS"
            if len(summary_files) == 30
            and len(checkpoint_files) == 30
            and passed == 30
            and failed == 0
            else "NEEDS_INVESTIGATION"
        ),
        "important_limitation": (
            "The original E5B summaries record the initial model hash, "
            "but do not record a final model state-dict hash. The final "
            "checkpoint hashes in this audit are newly measured values, "
            "not historical run-time hashes."
        ),
        "csv_report": str(csv_path),
        "rows": rows,
    }

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print("\n========== E5B CHECKPOINT AUDIT ==========")
    print(f"Summaries found:       {len(summary_files)}")
    print(f"Checkpoint files:      {len(checkpoint_files)}")
    print(f"Checkpoints passed:    {passed}")
    print(f"Checkpoints failed:    {failed}")
    print(f"Expected parameters:   {report['expected_parameter_count']}")
    print(f"Audit status:          {report['audit_status']}")

    if failed:
        print("\n========== FAILED RUNS ==========")
        for row in rows:
            if row["status"] != "PASS":
                print(f"{row['run']}: {row['errors']}")

    print("\n========== SAVED REPORTS ==========")
    print(csv_path)
    print(json_path)


if __name__ == "__main__":
    main()
