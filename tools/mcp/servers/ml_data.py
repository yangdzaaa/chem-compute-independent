from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
from copy import deepcopy
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

from chem_compute_core.durable_state import durable_state_payload_sha256
from chem_compute_core.file_output import write_new_text
from chem_compute_ml.dataset_ops import (
    DatasetFreezeRequest,
    DatasetSnapshot,
    freeze_dataset_snapshot,
    validate_frozen_dataset_snapshot,
)
from chem_compute_ml.json_records import parse_json_record
from chem_compute_ml.streaming_candidates import StreamingRequest, screen_file
from chem_mcp_shared import (
    B_DRIVE_MAIN_PYTHON,
    JsonDict,
    ToolSpec,
    local_command_path,
    object_schema,
    run_process,
)
from pydantic import BaseModel, ValidationError

from servers.authorization import (
    AuthorizationTicketRootPolicyError,
    assert_no_reparse_path,
    assert_outside_runtime_roots,
    resolve_project_root,
)

MAIN_PYTHON = str(B_DRIVE_MAIN_PYTHON)


def tools() -> list[ToolSpec]:
    from servers.ml_collected_label_update import tools as collected_label_update_tools
    from servers.ml_label_update import tools as label_update_tools
    from servers.ml_selection_handoff import StreamSelection
    from servers.ml_window_audit import WindowAudit

    stream = _dataset_schema("request", StreamingRequest)
    for name, model in (("selection_structures", StreamSelection), ("window_audit", WindowAudit)):
        extension = _dataset_schema(name, model)
        stream["$defs"].update(extension["$defs"])
        stream["properties"][name] = extension["properties"][name]

    return [
        *label_update_tools(),
        *collected_label_update_tools(),
        ToolSpec(
            name="ml_data_stream_candidates",
            description=(
                "Score a project-local JSONL or SQLite pool with pinned numeric grouped RF exports. "
                "Write resumable scores and a complete ranking JSON to an existing dedicated "
                "project directory. Each row requires sample_id, task_id, source_sha256, "
                "material_id, parent_id, rotation_group and numeric values in features order. "
                "Exact global top K after duplicate, conflict and known-group isolation. "
                "Optional prediction_window selects the inclusive [minimum, maximum] of the mean "
                "prediction in target units before ranking; not a validated confidence interval. "
                "Use next_rank_offset as rank_offset for the next page, holding other filters fixed. "
                "Optional follow_up reviews one candidate per family on a pinned page. "
                "Replay next_call unchanged for more families within the remaining review budget. "
                "With row poscar_path and structure_sha256, replay the same review with top-level "
                "selection_structures.expected_plan_sha256 for selected-only input previews. "
                "Optional selection_structures.previous_selection pins one previous stream result to "
                "recheck excluded static geometries across pages, not to transfer labels. "
                "Optional selection_structures.static_results checks pinned static XML by sample, task, geometry "
                "and mesh, returning separate observations and per-item issues. "
                "Optional window_audit checks declared labels against a complete pinned window review "
                "and the saved training baselines (one model, up to 1000 eligible IDs). "
                "With training compare_baselines, window_audit.compare_nearest compares a same-budget 1NN list. "
                "Set window_audit.observations='static_results' to use selected XML reread in the same call "
                "(total_energy in eV/cell, source and reference vasp.final_energy.v1, matching settings_hash). "
                "No training or dispatch. Repeat a partial request to continue. "
                "Use absolute paths and the artifact_sha256 from grouped_regression_v1."
            ),
            input_schema=stream,
            handler=ml_data_stream_candidates,
            annotations={"readOnlyHint": False, "destructiveHint": False,
                         "idempotentHint": False, "openWorldHint": False},
        ),
        ToolSpec(
            name="ml_data_freeze_dataset",
            description=(
                "训练集划分与分组泄漏检查。对同一终态的样本用 ML Skill site_features.py 先关联末态等价组。 "
                "Validate a project-local CSV and return its frozen ML dataset snapshot, "
                "including independent group leakage and electrochemical provenance checks. "
                "Read-only; does not save the snapshot, train a model or qualify science."
            ),
            input_schema=_dataset_schema("request", DatasetFreezeRequest),
            handler=ml_data_freeze_dataset,
            annotations={
                "readOnlyHint": True,
                "destructiveHint": False,
                "idempotentHint": True,
                "openWorldHint": False,
            },
        ),
        ToolSpec(
            name="ml_data_validate_snapshot",
            description=(
                "Restore a frozen dataset snapshot from JSON, re-read its project-local CSV "
                "and reject content, group or provenance drift. No writes or training."
            ),
            input_schema=_dataset_schema("snapshot", DatasetSnapshot),
            handler=ml_data_validate_snapshot,
            annotations={
                "readOnlyHint": True,
                "destructiveHint": False,
                "idempotentHint": True,
                "openWorldHint": False,
            },
        ),
        ToolSpec(
            name="ml_data_profile",
            description="Return audited ML data tooling availability.",
            input_schema=object_schema({}),
            handler=ml_data_profile,
        ),
        ToolSpec(
            name="ml_data_dvc_version",
            description="Run the audited DVC CLI version command.",
            input_schema=object_schema(
                {"timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300}}
            ),
            handler=ml_data_dvc_version,
        ),
        ToolSpec(
            name="ml_data_dpdata_version",
            description="Probe dpdata version in the audited main Python environment.",
            input_schema=object_schema(
                {"timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300}}
            ),
            handler=ml_data_dpdata_version,
        ),
        ToolSpec(
            name="ml_data_freeze_manifest",
            description="Freeze a nonempty set of local dataset files with SHA256. Keep output outside the input glob.",
            input_schema=object_schema(
                {
                    "dataset_path": {"type": "string"},
                    "output_path": {"type": "string"},
                    "glob": {"type": "string"},
                },
                required=["dataset_path", "output_path"],
            ),
            handler=ml_data_freeze_manifest,
        ),
        ToolSpec(
            name="ml_data_inspect_jsonl_dataset",
            description=(
                "Inspect UTF-8 JSONL object rows. Reject empty datasets, duplicate keys, "
                "nonfinite values and missing required keys. Line numbers start at one."
            ),
            input_schema=object_schema(
                {
                    "path": {"type": "string"},
                    "required_keys": {"type": "array", "items": {"type": "string"}},
                },
                required=["path"],
            ),
            handler=ml_data_inspect_jsonl_dataset,
        ),
    ]


def _dataset_schema(field: str, model: type[BaseModel]) -> JsonDict:
    return deepcopy(_dataset_schema_template(field, model))


@lru_cache(maxsize=128)
def _dataset_schema_template(field: str, model: type[BaseModel]) -> JsonDict:
    request_schema = model.model_json_schema()
    definitions = request_schema.pop("$defs", {})
    schema = object_schema(
        {
            "project_root": {"type": "string", "minLength": 1},
            field: request_schema,
        },
        required=["project_root", field],
    )
    schema["$defs"] = definitions

    def reject_unknown_fields(value: object) -> None:
        if isinstance(value, dict):
            if value.get("type") == "object" and "properties" in value:
                value["additionalProperties"] = False
            for child in value.values():
                reject_unknown_fields(child)
        elif isinstance(value, list):
            for child in value:
                reject_unknown_fields(child)

    reject_unknown_fields(schema)
    return schema


def _dataset_result(operation: str, **values: object) -> JsonDict:
    return {
        "schema_version": "chem.compute.ml.dataset-operation.v1",
        "operation": operation,
        "status": "ok",
        "side_effects_executed": False,
        "side_effect_level": "P0",
        "qualification_ceiling": "fixture_validated_only",
        **values,
    }


def _check_dataset_paths(project: Path, paths: set[str]) -> None:
    if len(paths) != 1:
        raise ValueError("dataset snapshot must bind exactly one CSV source path")
    for value in paths:
        path = Path(value)
        if not path.is_absolute() or ".." in path.parts or not path.is_relative_to(project):
            raise AuthorizationTicketRootPolicyError("ml_dataset_source_path_invalid")
        try:
            assert_no_reparse_path(project, path)
        except AuthorizationTicketRootPolicyError as exc:
            raise AuthorizationTicketRootPolicyError("ml_dataset_source_path_invalid") from exc
        if not path.is_file() or not path.resolve().is_relative_to(project):
            raise AuthorizationTicketRootPolicyError("ml_dataset_source_path_invalid")


def ml_data_stream_candidates(arguments: JsonDict) -> JsonDict:
    from chem_compute_core.execution_mode import (
        ExecutionMode,
        active_execution_mode,
        configured_execution_mode,
    )

    from servers.ml_selection_handoff import (
        StreamSelection,
        stream_selected_structures,
        stream_static_observations,
    )
    from servers.ml_window_audit import WindowAudit, audit_window

    mode = active_execution_mode() or configured_execution_mode()
    result: JsonDict = dict(
        operation="stream_candidates", status="BLOCK", execution_mode=mode.value,
        side_effects_executed=False, side_effect_level="P0", training_executed=False,
        runner_dispatch_permitted=False, independent_validation=False,
        qualification_ceiling="screening_only", origin_authenticated=False,
    )
    if mode not in {ExecutionMode.ASSIST, ExecutionMode.REPRODUCIBLE}:
        return dict(result, blockers=["stream_requires_assist_or_reproducible"])
    try:
        project = resolve_project_root(arguments["project_root"])
        request = StreamingRequest.model_validate(arguments["request"])
        selection = None
        if "selection_structures" in arguments:
            if not (request.follow_up or request.resume_review):
                raise ValueError("stream_requires_nonempty_follow_up")
            selection = StreamSelection.model_validate(arguments["selection_structures"])
        directory = Path(request.checkpoint_dir)
        sources = [Path(request.source_path), *(Path(m.path) for m in request.models)]
        for path in [*sources, directory]:
            if not path.is_absolute() or ".." in path.parts or not path.is_relative_to(project):
                raise ValueError("invalid_stream_project_path")
            assert_no_reparse_path(project, path)
            assert_outside_runtime_roots(path)
        if (directory == project or not directory.is_dir()
                or any(part.startswith(".") for part in directory.relative_to(project).parts)
                or any(p.is_relative_to(directory) or not p.is_file() for p in sources)):
            raise ValueError("invalid_stream_project_path")
        result.update(side_effects_executed=None, side_effect_level="P1_local_write")
        page: JsonDict = screen_file(request)
        if selection:
            page["selection_structures"] = stream_selected_structures(project, page, selection)
            if selection.static_results:
                page["static_observations"] = stream_static_observations(
                    project, page["selection_structures"], selection, selection.static_results,
                )
        if "window_audit" in arguments:
            page["window_audit"] = audit_window(
                project, request, page, WindowAudit.model_validate(arguments["window_audit"]),
            )
        review = page.get("follow_up")
        if review and (
            review["status"] in ("review_only", "no_eligible_family")
            and page["next_rank_offset"] is not None
            and len(review["review_sample_ids"]) < review["budget"]
        ):
            following = request.model_dump(mode="json", exclude_none=True, exclude={"follow_up", "resume_review"})
            following.update(
                rank_offset=page["next_rank_offset"],
                resume_review=dict(
                    previous={k: review[k] for k in ("expected_ranking_file_sha256", "budget", "exclude_sample_ids")},
                    plan_sha256=review["plan_sha256"],
                ),
            )
            page["next_call"] = dict(
                server="ml-data", tool="ml_data_stream_candidates", execution_mode=mode.value,
                arguments=dict(project_root=str(project), request=following),
            )
        return {**result, **page}
    except AuthorizationTicketRootPolicyError as exc:
        return dict(result, blockers=[exc.code])
    except (ValidationError, KeyError, TypeError, AttributeError, IndexError, OverflowError,
            RecursionError, NotImplementedError, OSError, sqlite3.Error) as exc:
        return dict(result, blockers=["stream_input_or_storage_invalid"], error_type=type(exc).__name__)
    except ValueError as exc:
        return dict(result, blockers=[str(exc)[:160]])


def ml_data_freeze_dataset(arguments: JsonDict) -> JsonDict:
    return _dataset_operation(arguments, operation="freeze")


def ml_data_validate_snapshot(arguments: JsonDict) -> JsonDict:
    return _dataset_operation(arguments, operation="validate_snapshot")


def _dataset_operation(arguments: JsonDict, *, operation: str) -> JsonDict:
    try:
        project = resolve_project_root(arguments["project_root"])
        if operation == "freeze":
            request = DatasetFreezeRequest.model_validate_json(
                json.dumps(arguments["request"], allow_nan=False)
            )
            _check_dataset_paths(project, {request.source_path})
            snapshot = freeze_dataset_snapshot(request)
        else:
            snapshot = DatasetSnapshot.model_validate_json(
                json.dumps(arguments["snapshot"], allow_nan=False)
            )
            _check_dataset_paths(project, {record.source_path for record in snapshot.source_hashes})
            snapshot = validate_frozen_dataset_snapshot(snapshot)
        payload = snapshot.model_dump(mode="json")
        return _dataset_result(
            operation,
            snapshot=payload,
            snapshot_sha256=durable_state_payload_sha256(payload),
            split_spec=snapshot.split_spec,
        )
    except AuthorizationTicketRootPolicyError as exc:
        return _dataset_result(operation, status="BLOCK", blockers=[exc.code])
    except ValidationError as exc:
        return _dataset_result(
            operation,
            status="BLOCK",
            blockers=["ml_dataset_validation_failed"],
            validation_errors=exc.errors(
                include_input=False, include_context=False, include_url=False
            ),
        )
    except (ValueError, TypeError) as exc:
        return _dataset_result(
            operation,
            status="BLOCK",
            blockers=["ml_dataset_validation_failed"],
            message=str(exc)[:500],
        )
    except OSError as exc:
        return _dataset_result(
            operation,
            status="BLOCK",
            blockers=["ml_dataset_source_read_failed"],
            exception_type=type(exc).__name__,
        )


def ml_data_profile(_arguments: JsonDict) -> JsonDict:
    return {
        "status": "ok",
        "python": MAIN_PYTHON,
        "commands": {"dvc": local_command_path("dvc"), "dpdata": local_command_path("dpdata")},
        "libraries": {"dpdata": "main-python", "dvc": "main-python", "mlflow": "main-python"},
    }


def ml_data_dvc_version(arguments: JsonDict) -> JsonDict:
    return run_process(
        command=[local_command_path("dvc"), "--version"],
        workdir=tempfile.gettempdir(),
        timeout_seconds=int(arguments.get("timeout_seconds") or 60),
        tool_id="dvc",
        env_id="main-python",
        side_effect_level="P1_local_process",
        qualification_boundary="DVC version command only",
    )


def ml_data_dpdata_version(arguments: JsonDict) -> JsonDict:
    code = """
import json
import dpdata
print(json.dumps({"dpdata": getattr(dpdata, "__version__", "unknown")}))
"""
    return run_process(
        command=[MAIN_PYTHON, "-c", code],
        workdir=tempfile.gettempdir(),
        timeout_seconds=int(arguments.get("timeout_seconds") or 60),
        tool_id="dpdata",
        env_id="main-python",
        side_effect_level="P1_local_process",
        qualification_boundary="dpdata import/version probe only",
    )


def ml_data_freeze_manifest(arguments: JsonDict) -> JsonDict:
    dataset_path = Path(str(arguments["dataset_path"])).resolve()
    output_path = Path(str(arguments["output_path"])).absolute()
    pattern = str(arguments.get("glob") or "**/*")
    if not dataset_path.is_dir():
        return {"status": "blocked", "blockers": ["dataset_directory_missing"]}
    files = []
    for path in dataset_path.glob(pattern):
        if path.is_symlink() or not path.resolve().is_relative_to(dataset_path):
            return {"status": "blocked", "blockers": ["dataset_path_not_confined"]}
        if path.is_file():
            files.append(path)
    if not files:
        return {"status": "blocked", "blockers": ["dataset_glob_empty"]}
    entries = []
    for path in sorted(files):
        entries.append(
            {
                "path": str(path.relative_to(dataset_path)),
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    manifest = {
        "status": "ok",
        "dataset_path": str(dataset_path),
        "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "file_count": len(entries),
        "files": entries,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_new_text(
        output_path, json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {"status": "ok", "manifest_path": str(output_path), "file_count": len(entries)}


def ml_data_inspect_jsonl_dataset(arguments: JsonDict) -> JsonDict:
    path = Path(str(arguments["path"])).resolve()
    required_keys = [str(key) for key in arguments.get("required_keys") or []]
    key_counts: dict[str, int] = {}
    invalid_lines: list[int] = []
    missing_required: dict[str, int] = {key: 0 for key in required_keys}
    row_count = 0
    with path.open("rb") as stream:
        for index, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = parse_json_record(line.decode("utf-8"))
            except (ValueError, RecursionError):
                invalid_lines.append(index)
                continue
            row_count += 1
            for key in row:
                key_counts[key] = key_counts.get(key, 0) + 1
            for key in missing_required:
                if key not in row:
                    missing_required[key] += 1
    return {
        "status": "ok" if row_count and not invalid_lines and not any(missing_required.values()) else "invalid",
        "path": str(path),
        "row_count": row_count,
        "key_counts": key_counts,
        "missing_required": missing_required,
        "invalid_lines": invalid_lines,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
