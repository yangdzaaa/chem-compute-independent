from __future__ import annotations

import json
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from typing import Any

from chem_compute_core.file_output import write_new_text
from chem_mcp_shared import JsonDict, ToolSpec, object_schema


def tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            "qc_workflow_profile",
            "Return QC workflow workbench boundaries.",
            object_schema({}),
            qc_workflow_profile,
        ),
        ToolSpec(
            "qc_workflow_manifest_create",
            "Create a development QC workflow manifest JSON.",
            object_schema(
                {
                    "manifest_path": {"type": "string"},
                    "tasks": {"type": "array", "items": {"type": "object"}},
                    "campaign_id": {"type": "string"},
                },
                required=["manifest_path", "tasks"],
            ),
            qc_workflow_manifest_create,
        ),
        ToolSpec(
            "qc_workflow_manifest_validate",
            "Validate QC workflow manifest shape and lineage refs.",
            object_schema({"manifest_path": {"type": "string"}}, required=["manifest_path"]),
            qc_workflow_manifest_validate,
        ),
        ToolSpec(
            "qc_workflow_next_batch",
            "Select pending, ready or continuable tasks with completed parents. Use a positive batch size.",
            object_schema(
                {"manifest_path": {"type": "string"}, "batch_size": {"type": "integer"}},
                required=["manifest_path"],
            ),
            qc_workflow_next_batch,
        ),
        ToolSpec(
            "qc_workflow_lineage_export",
            "Export parent/child lineage from a QC workflow manifest.",
            object_schema(
                {"manifest_path": {"type": "string"}, "output_path": {"type": "string"}},
                required=["manifest_path", "output_path"],
            ),
            qc_workflow_lineage_export,
        ),
    ]


def qc_workflow_profile(_arguments: JsonDict) -> JsonDict:
    return boundary(
        {
            "role": "development QC workbench",
            "not_owner": "product TaskCenter",
            "tools": [tool.name for tool in tools()],
        },
        status="ok",
        side_effect_level="P0_readonly",
    )


def _present(value):
    return isinstance(value, str) and bool(value.strip())


def _lineage_blockers(tasks):
    if not isinstance(tasks, list):
        return ["tasks_not_list"]
    blockers = []
    parents_by_id = {}
    for index, task in enumerate(tasks):
        if not isinstance(task, dict):
            blockers.append(f"task_{index}_not_object")
            continue
        if not _present(task.get("workdir")):
            blockers.append(f"task_{index}_missing_workdir")
        if "status" in task and not _present(task["status"]):
            blockers.append(f"task_{index}_invalid_status")
        if "metadata" in task and not isinstance(task["metadata"], dict):
            blockers.append(f"task_{index}_invalid_metadata")
        task_id = task.get("task_id")
        if not _present(task_id):
            blockers.append(f"task_{index}_missing_task_id")
            continue
        if task_id in parents_by_id:
            blockers.append(f"task_{index}_duplicate_task_id")
            continue
        parents = task.get("parents", [])
        if (
            not isinstance(parents, list) or not all(map(_present, parents))
            or len(set(parents)) != len(parents)
        ):
            blockers.append(f"task_{index}_invalid_parents")
            continue
        parents_by_id[task_id] = parents
    if not blockers:
        for task_id, parents in parents_by_id.items():
            if any(parent not in parents_by_id for parent in parents):
                blockers.append(f"unknown_parent:{task_id}")
        try:
            TopologicalSorter(parents_by_id).prepare()
        except CycleError:
            blockers.append("lineage_cycle")
    return blockers


def _read_manifest(path):
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return [], ["manifest_unreadable"]
    tasks = manifest.get("tasks") if isinstance(manifest, dict) else None
    return tasks if isinstance(tasks, list) else [], _lineage_blockers(tasks)


def qc_workflow_manifest_create(arguments: JsonDict) -> JsonDict:
    path = Path(str(arguments["manifest_path"])).absolute()
    rows = arguments.get("tasks", [])
    if isinstance(rows, list):
        rows = [
            dict(row, task_id=row.get("task_id", row.get("id"))) if isinstance(row, dict) else row
            for row in rows
        ]
    blockers = _lineage_blockers(rows)
    if blockers:
        return boundary({"blockers": blockers}, status="BLOCK", side_effect_level="P0_readonly")
    tasks = [normalize_task(row) for row in rows]
    manifest = {
        "campaign_id": str(arguments.get("campaign_id") or path.stem),
        "schema": "chem_compute.qc_workflow_manifest.v1",
        "tasks": tasks,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    write_new_text(path, json.dumps(manifest, indent=2), encoding="utf-8")
    return boundary(
        {"manifest_path": str(path), "task_count": len(tasks), "output_refs": [str(path)]},
        status="ok",
        side_effect_level="P1_local_file_write",
    )


def qc_workflow_manifest_validate(arguments: JsonDict) -> JsonDict:
    path = Path(str(arguments["manifest_path"])).resolve()
    tasks, blockers = _read_manifest(path)
    return boundary(
        {
            "manifest_path": str(path),
            "task_count": len(tasks),
            "blockers": blockers,
            "input_refs": [str(path)],
        },
        status="PASS" if not blockers else "BLOCK",
        side_effect_level="P0_readonly",
    )


def qc_workflow_next_batch(arguments: JsonDict) -> JsonDict:
    path = Path(str(arguments["manifest_path"])).resolve()
    rows, blockers = _read_manifest(path)
    batch_size = arguments.get("batch_size", 10)
    if type(batch_size) is not int or batch_size < 1:
        blockers.append("positive_batch_size_required")
    if blockers:
        return boundary(
            {"blockers": blockers, "tasks": [], "input_refs": [str(path)]},
            status="BLOCK", side_effect_level="P0_readonly",
        )
    completed = {
        task["task_id"] for task in rows if str(task.get("status")).lower() == "completed"
    }
    tasks = [
        task
        for task in rows
        if str(task.get("status") or "pending").lower() in {"pending", "ready", "continuable"}
        and completed.issuperset(task.get("parents", []))
    ][:batch_size]
    return boundary(
        {
            "manifest_path": str(path),
            "batch_size": batch_size,
            "tasks": tasks,
            "input_refs": [str(path)],
        },
        status="ok",
        side_effect_level="P0_readonly",
    )


def qc_workflow_lineage_export(arguments: JsonDict) -> JsonDict:
    manifest_path = Path(str(arguments["manifest_path"])).resolve()
    output_path = Path(str(arguments["output_path"])).absolute()
    tasks, blockers = _read_manifest(manifest_path)
    if blockers:
        return boundary(
            {"blockers": blockers, "input_refs": [str(manifest_path)]},
            status="BLOCK", side_effect_level="P0_readonly",
        )
    edges = []
    for task in tasks:
        child = task.get("task_id")
        for parent in task.get("parents") or []:
            edges.append({"parent": parent, "child": child})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_new_text(output_path, json.dumps({"edges": edges}, indent=2), encoding="utf-8")
    return boundary(
        {
            "manifest_path": str(manifest_path),
            "output_path": str(output_path),
            "edge_count": len(edges),
            "output_refs": [str(output_path)],
        },
        status="ok",
        side_effect_level="P1_local_file_write",
    )


def normalize_task(row: dict[str, Any]) -> JsonDict:
    return {
        "task_id": str(row.get("task_id") or row.get("id") or ""),
        "engine": str(row.get("engine") or "gaussian"),
        "workdir": str(row.get("workdir") or ""),
        "input_file": row.get("input_file"),
        "status": str(row.get("status") or "pending"),
        "parents": list(row.get("parents") or []),
        "metadata": dict(row.get("metadata") or {}),
    }


def boundary(payload: JsonDict, *, status: str, side_effect_level: str) -> JsonDict:
    return {
        "status": status,
        "scheduler_completed": None,
        "gaussian_normal_termination": None,
        "scientific_gate_status": "unknown",
        "publication_ready": False,
        "can_promote_to_success": False,
        "side_effect_level": side_effect_level,
        "warnings": payload.pop("warnings", []),
        "blockers": payload.pop("blockers", []),
        "input_refs": payload.pop("input_refs", []),
        "output_refs": payload.pop("output_refs", []),
        "provenance": {"engine": "chem-qc-workflow", "boundary": "development workbench only"},
        **payload,
    }
