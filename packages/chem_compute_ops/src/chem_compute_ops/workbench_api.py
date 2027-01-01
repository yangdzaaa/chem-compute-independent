"""Loopback HTTP adapter for the shared project application and file service."""

from __future__ import annotations

import asyncio
import codecs
import hashlib
import json
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from .workbench_runtime import ProjectionFileStore, ProjectionReadError
from .workbench_service import (
    WorkbenchProject,
    WorkbenchService,
    list_project_tasks,
    monitor_matches,
    monitor_run,
    observation_is_stale,
    sse_encode,
)


def _compact_task_logs(task: Any) -> Any:
    """Drop only tails reproduced in the rendered log; keep detail records intact."""
    logs = task.get("logs") if isinstance(task, dict) else None
    if not isinstance(logs, dict) or not isinstance(logs.get("text"), str) or not isinstance(logs.get("files"), list):
        return task
    rendered = "\n\n" + logs["text"] + "\n\n"
    files = []
    for item in logs["files"]:
        if isinstance(item, dict) and item.get("status") == "observed":
            text = item.get("text")
            if isinstance(text, str) and text and (
                text == logs["text"] or f"\n\n[{item.get('name', '日志')}]\n{text}\n\n" in rendered
            ):
                item = {key: value for key, value in item.items() if key != "text"}
        files.append(item)
    return {**task, "logs": {**logs, "files": files}}


_WRITE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}
_MAX_REQUEST_BYTES = 24 * 1024 * 1024


def _task_output(project: WorkbenchProject, task_id: str, name: str,
                 expected: str, calculation_id: str, *, download: bool = False) -> dict[str, Any] | bytes:
    """Verify the complete task-bound output before returning a preview or a file."""
    from .output_identity import safe_file_identity
    from .project_file_store import ProjectFileError

    def binding() -> tuple[str, int]:
        reader = getattr(project.application, "task", None)
        record = reader(task_id) if callable(reader) else None
        if (not record or record.get("task_id") != task_id
                or record.get("project_root") != str(project.root)
                or record.get("output_origin") not in {"collected", "local_import"}):
            raise KeyError("task_output_unavailable")
        fact = safe_file_identity(record.get("output_identity")).get(name)
        directory = (record.get("context") or {}).get("workdir")
        if not fact or not directory or not isinstance(fact.get("bytes"), int):
            raise KeyError("task_output_unavailable")
        if fact["sha256"] != expected or (record.get("calculation_id") or "") != calculation_id:
            raise ProjectFileError("task_output_changed", status_code=409)
        relative = Path(directory).relative_to(project.root)
        return (relative / name).as_posix(), fact["bytes"]

    path, size = binding()
    if download:
        data: bytes
        data, _, _ = project.files.download(path)
        if len(data) != size or hashlib.sha256(data).hexdigest() != expected or binding() != (path, size):
            raise ProjectFileError("task_output_changed", status_code=409)
        return data
    if size > 128 * 1024 * 1024:
        raise ProjectFileError("preview_size_limit_exceeded", status_code=413)
    digest = hashlib.sha256()
    decoder = codecs.getincrementaldecoder("utf-8")()
    text = ""
    limit = 16384
    with project.files.open_binary(path) as source:
        remaining = size
        while chunk := source.read(min(remaining + 1, 65536)):
            remaining -= len(chunk)
            if remaining < 0:
                raise ProjectFileError("task_output_changed", status_code=409)
            digest.update(chunk)
            if b"\0" in chunk:
                raise ValueError("text_output_required")
            text = (text + decoder.decode(chunk))[-limit:]
        text = (text + decoder.decode(b"", final=True))[-limit:]
    if remaining or digest.hexdigest() != expected or binding() != (path, size):
        raise ProjectFileError("task_output_changed", status_code=409)
    return {"sha256": expected, "bytes": size, "text": text, "truncated": len(text.encode()) < size}


_MOLECULAR_VIEWS = {
    "tables", "trajectory", "orbitals", "scene", "vibration", "ir", "raman", "uv_vis", "export_data",
}


_DOCUMENT_VIEWS = _MOLECULAR_VIEWS | {"plot_export", "slice_export", "render", "animation", "sequence"}


def _analysis_request(project: WorkbenchProject, body: dict[str, Any]) -> dict[str, Any]:
    """Resolve a small, project-bound reference instead of round-tripping scientific arrays."""
    if "document_binding" in body:
        reference = body["document_binding"]
        if (
            not isinstance(reference, dict)
            or reference.get("project_id") != project.id
            or not reference.get("path")
            or reference["path"] != body.get("path")
            or body.get("operation") not in _DOCUMENT_VIEWS
            or "analysis_binding" in body or "document" in body
        ):
            raise ValueError("analysis_document_binding_mismatch")
        # Pass the exact readback to the operation, not a path to reopen after checking.
        loaded = project.analysis.execute({"operation": "load", "path": reference["path"]})
        if not loaded.get("sha256") or loaded["sha256"] != reference.get("sha256"):
            raise ValueError("analysis_document_changed_reopen")
        return {**{key: value for key, value in body.items() if key != "path"}, "document": loaded["document"]}
    if "analysis_binding" not in body:
        return body
    binding = body["analysis_binding"]
    if (
        not isinstance(binding, dict)
        or binding.get("project_id") != project.id
        or not binding.get("analysis_id")
        or binding.get("engine") not in ("gaussian", "orca")
        or body.get("engine", binding["engine"]) != binding["engine"]
        or body.get("operation") not in _MOLECULAR_VIEWS
        or {"task_id", "path", "document", "source_path", "segment_index"}.intersection(body)
    ):
        raise ValueError("analysis_binding_mismatch")
    # Never replay caller-supplied operations or output paths. Re-resolve against
    # the current record or native import cache, and fail closed on any drift.
    selector = {key: binding[key] for key in ("task_id", "source_path", "segment_index") if key in binding}
    if not (selector.get("task_id") or selector.get("source_path")):
        raise ValueError("analysis_binding_source_required")
    imported = "source_path" in selector
    source = project.analysis.execute({
        "operation": "import" if imported else "from_task", "engine": binding["engine"], **selector,
    })
    document = source.get("document" if imported else "result")
    if (
        not isinstance(document, dict) or document.get("analysis_id") != binding["analysis_id"]
        or document.get("engine") != binding["engine"]
    ):
        raise ValueError("analysis_source_changed_reopen")
    return {**body, "engine": binding["engine"], "document": document}


def _run_analysis(project: WorkbenchProject, body: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = project.analysis.execute(_analysis_request(project, body))
    if body.get("operation") not in ("from_task", "import") or body.get("output_path"):
        return result
    document = result.get("document" if body["operation"] == "import" else "result")
    if not isinstance(document, dict) or not document.get("analysis_id"):
        return result
    binding = {"project_id": project.id, "analysis_id": document["analysis_id"], "engine": document["engine"]}
    for key in ("task_id", "segment_index", "source_path"):
        if key in body and (key != "source_path" or body["operation"] == "import"):
            binding[key] = body[key]
    return {**result, "analysis_binding": binding}


def create_workbench_app(service: WorkbenchService) -> Starlette:
    @asynccontextmanager
    async def lifespan(_app: Starlette) -> Any:
        await run_in_threadpool(service.start)
        try:
            yield
        finally:
            await run_in_threadpool(service.close)

    async def health(_request: Request) -> Response:
        return JSONResponse(service.health())

    async def projects(request: Request) -> Response:
        if request.method == "POST":
            payload = await _body(request)
            if set(payload) != {"path"}:
                raise ValueError("project_path_required")
            result = await run_in_threadpool(service.add_project, payload["path"])
            return JSONResponse(result, status_code=201 if result["status"] == "added" else 200)
        items = []
        from .workbench_projection import workbench_projection_path

        mounts_only = request.query_params.get("view") == "mounts"
        for row in service.project_summaries():
            if mounts_only:
                items.append(row)
                continue
            item = {
                **row,
                "title": row["name"],
                "status": "unavailable",
                "empty": True,
                "running_tasks": None,
                "attention_tasks": None,
                "stale": True,
            }
            if row["availability"] != "available":
                items.append(item)
                continue
            try:
                project = service.project(row["project_id"])
                snapshot = await run_in_threadpool(
                    ProjectionFileStore(workbench_projection_path(project.root)).read
                )
                view = snapshot.projection
                item.update(
                    title=view.title,
                    status=view.projection_state,
                    stale=view.stale,
                    empty=not bool(view.tasks or view.raw_results or view.figures),
                    running_tasks=sum(
                        task.status in {"running", "submitted"} for task in view.tasks
                    ),
                    attention_tasks=sum(task.needs_attention for task in view.tasks),
                )
            except (ProjectionReadError, OSError, ValueError, KeyError):
                pass
            items.append(item)
        return JSONResponse(
            {
                "projects": items,
                "schema_version": "chem_compute.ops.workbench_projects.v1",
                "default_project": service.default_project_id(),
                "observed_at": datetime.now(UTC).isoformat(),
                "catalog_errors": list(service.catalog_errors),
            }
        )

    def overview_response(validator: str | None) -> Response:
        # Re-read authority on every poll, including monitor age and source failures.
        # Only the observation clock may differ for a matching page snapshot.
        data = service.task_overview()
        headers = {"Cache-Control": "private, no-store"}
        if not data.get("project_errors"):
            payload = {key: value for key, value in data.items() if key != "observed_at"}
            digest = hashlib.sha256(service.instance_id.encode())
            digest.update(JSONResponse(payload).body)
            tag = f'W/"{digest.hexdigest()}"'
            headers["ETag"] = tag
            headers["X-Workbench-Observed-At"] = data["observed_at"]
            if validator == tag:
                return Response(status_code=304, headers=headers)
        return JSONResponse(data, headers=headers)

    async def task_overview(request: Request) -> Response:
        return await run_in_threadpool(overview_response, request.headers.get("if-none-match"))

    async def configuration(request: Request) -> Response:
        from .workbench_configuration import configuration_snapshot, configure_project

        project = service.project(request.path_params["project_id"])
        if request.method == "GET":
            return JSONResponse(
                await run_in_threadpool(configuration_snapshot, project, service.evidence_root)
            )
        result = await run_in_threadpool(
            configure_project, service, project, request.path_params["action"], await _body(request)
        )
        return JSONResponse(result)

    async def contents(request: Request) -> Response:
        project = service.project(request.path_params["project_id"])
        path = request.path_params.get("path", "")
        store = project.files
        if request.method == "GET":
            if request.query_params.get("download") == "1":
                data, media_type, filename = await run_in_threadpool(store.download, path)

                return Response(
                    data,
                    media_type=media_type,
                    headers={
                        "Content-Disposition": "attachment; filename*=UTF-8''" + quote(filename),
                    },
                )
            result = await run_in_threadpool(
                store.get,
                path,
                content=request.query_params.get("content", "1") != "0",
                type=request.query_params.get("type"),
                format=request.query_params.get("format"),
            )
        elif request.method == "PUT":
            result = await run_in_threadpool(store.save, path, await _body(request))
        elif request.method == "PATCH":
            payload = await _body(request)
            result = await run_in_threadpool(
                store.rename, path, str(payload["path"]), base_sha256=payload.get("base_sha256")
            )
        elif request.method == "DELETE":
            result = await run_in_threadpool(
                store.delete, path, base_sha256=request.query_params.get("base_sha256")
            )
        else:
            payload = await _body(request)
            if payload.get("copy_from"):
                result = await run_in_threadpool(store.copy, str(payload["copy_from"]), path)
            else:
                result = await run_in_threadpool(
                    store.new_untitled,
                    path,
                    type=payload.get("type", "file"),
                    ext=payload.get("ext", ""),
                )
        if request.method != "GET":
            service.emit(
                "file.changed", {"project_id": project.id, "path": path, "hash": result.get("hash")}
            )
        return JSONResponse(result, status_code=201 if request.method == "POST" else 200)

    async def checkpoints(request: Request) -> Response:
        project = service.project(request.path_params["project_id"])
        path = request.path_params["path"]
        checkpoint_id = request.path_params.get("checkpoint_id")
        if checkpoint_id:
            if request.method == "DELETE":
                result = await run_in_threadpool(
                    project.files.delete_checkpoint, path, checkpoint_id
                )
            else:
                payload = await _body(request)
                result = await run_in_threadpool(
                    project.files.restore_checkpoint,
                    path,
                    checkpoint_id,
                    base_sha256=payload.get("base_sha256"),
                )
        elif request.method == "POST":
            result = await run_in_threadpool(project.files.create_checkpoint, path)
        else:
            result = await run_in_threadpool(project.files.list_checkpoints, path)
        return JSONResponse(
            result, status_code=201 if request.method == "POST" and not checkpoint_id else 200
        )

    async def scientific_file(request: Request) -> Response:
        project = service.project(request.path_params["project_id"])
        path = request.path_params["path"]
        engine = request.query_params.get("engine")
        kind = request.path_params["kind"]
        if kind not in {"structures", "parameters"}:
            raise KeyError("unknown_file_resource")
        suffix = "structure" if kind == "structures" else "parameters"
        method = getattr(project.files, ("get_" if request.method == "GET" else "save_") + suffix)
        if request.method == "GET":
            result = await run_in_threadpool(method, path, engine=engine)
        else:
            result = await run_in_threadpool(method, path, await _body(request), engine=engine)
            service.emit(
                "file.changed", {"project_id": project.id, "path": path, "hash": result.get("hash")}
            )
        return JSONResponse(result)

    async def structure_preview(request: Request) -> Response:
        if request.method != "POST":
            return JSONResponse({"error": "post_required"}, status_code=405)
        project = service.project(request.path_params["project_id"])
        method = (
            project.files.preview_conversion
            if request.url.path.endswith("/convert")
            else project.files.preview_structure
        )
        result = await run_in_threadpool(
            method, request.path_params["path"], await _body(request),
            engine=request.query_params.get("engine"),
        )
        return JSONResponse(result)

    async def scientific_analysis(request: Request) -> Response:
        project = service.project(request.path_params["project_id"])
        if project.analysis is None:
            return JSONResponse({"error": "project_analysis_unavailable"}, status_code=503)
        result = await run_in_threadpool(_run_analysis, project, await _body(request))
        return JSONResponse(result)

    async def scientific_plot(request: Request) -> Response:
        from chem_compute_core.scientific_plot import ScientificPlot, SpectrumProcessing

        from .project_plots import ProjectPlotService

        project = service.project(request.path_params["project_id"])
        plots = ProjectPlotService(project.files)
        body = await _body(request)
        operation, path = body["operation"], body.get("path")
        if operation == "save":
            return JSONResponse(plots.save(path, ScientificPlot.model_validate(body["document"]), base_sha256=body.get("base_sha256")))
        if operation == "read_revision":
            # Resolve only through this project's path-scoped revision list.
            # Return the original bytes, not a normalized or restored document.
            raw = await run_in_threadpool(project.files.read_revision, path, body["revision_id"])
            if hashlib.sha256(raw).hexdigest() != body.get("sha256"):
                return JSONResponse({"error": "plot_revision_mismatch"}, status_code=409)
            try:
                await run_in_threadpool(ScientificPlot.model_validate_json, raw)
            except ValueError:
                return JSONResponse({"error": "invalid_plot_revision"}, status_code=400)
            return Response(raw, media_type="application/json", headers={"Cache-Control": "no-store"})
        document, revision = await run_in_threadpool(plots.load, path)
        if operation == "load":
            return JSONResponse({"status": "ok", "document": document.model_dump(mode="json"), "sha256": revision})
        if operation == "process":
            processed = plots.process(document, body["dataset_id"], SpectrumProcessing.model_validate(body["processing"]))
            return JSONResponse(plots.save(path, processed, base_sha256=body.get("base_sha256", revision)))
        if operation in {"preview", "export"}:
            return JSONResponse(await run_in_threadpool(plots.export, document,
                output_stem=body["output_stem"], preview=operation == "preview", formats=body.get("formats")))
        raise ValueError("unknown_scientific_plot_operation")

    async def field_data(request: Request) -> Response:
        if request.method != "POST":
            return JSONResponse({"error": "post_required"}, status_code=405)
        project = service.project(request.path_params["project_id"])
        if project.fields is None:
            return JSONResponse({"error": "project_field_adapter_unavailable"}, status_code=503)
        result = await run_in_threadpool(
            project.fields.read, request.path_params["path"], await _body(request)
        )
        return JSONResponse(result)

    def checked_submission(payload: dict[str, Any], arguments: dict[str, Any]) -> dict[str, Any]:
        versions = [source[key] for source in (payload, arguments)
                    for key in ("checked_version", "expected_check_id") if key in source]
        if not versions:
            return arguments
        version = versions[0]
        if not isinstance(version, str) or not version.strip() or any(value != version for value in versions):
            raise ValueError("invalid_checked_version")
        pinned = {**arguments, "expected_check_id": version}
        pinned.pop("checked_version", None)
        return pinned

    async def tasks(request: Request) -> Response:
        project = service.project(request.path_params["project_id"])
        if request.method == "POST":
            payload = await _body(request)
            action = payload.get("action", "prepare")
            queued_arguments = dict(payload.get("arguments") or {})
            if "engine" in payload:
                queued_arguments["engine"] = payload["engine"]
            task_id = payload.get("task_id")
            if action == "submit":
                queued_arguments = checked_submission(payload, queued_arguments)
            if action == "prepare":
                if ("request_id" in payload
                        and queued_arguments.setdefault("request_id", payload["request_id"]) != payload["request_id"]):
                    raise ValueError("conflicting_request_ids")
                if not task_id and queued_arguments.get("request_id") is not None:
                    delivery = service.operations[project.id].delivery_id(queued_arguments["request_id"])
                    task_id = "workbench-" + delivery[:16]
            queued_task_id = str(task_id or "workbench-" + uuid.uuid4().hex[:16])
            try:
                result = await run_in_threadpool(service.enqueue, project, queued_task_id, action, queued_arguments)
            except ValueError as exc:
                if action != "prepare" or str(exc) != "request_identity_conflict":
                    raise
                return JSONResponse({"error": str(exc), "message": "此请求标识已用于不同的任务或参数。请核对原回执。另建任务时使用新标识。"},
                                    status_code=409)
            return JSONResponse(result, status_code=202)
        task_id = request.path_params.get("task_id")
        history = request.url.path.endswith("/history")
        if task_id:
            arguments = {"view": "history" if history else "full", "task_id": task_id, "limit": 100}
            result = await run_in_threadpool(service.call, project, "tasks", arguments)
        else:
            result = await run_in_threadpool(list_project_tasks, service, project)
            if request.query_params.get("compact_logs") == "1" and isinstance(result.get("tasks"), list):
                result = {**result, "tasks": [_compact_task_logs(task) for task in result["tasks"]]}
        rows = [task for task in result.get("tasks", []) if isinstance(task, dict) and task.get("task_id")]
        detail = result.get("task")
        if isinstance(detail, dict) and detail.get("task_id"):
            rows.append(detail)
        try:
            observations = await run_in_threadpool(
                service.operations[project.id].monitor_records, [task["task_id"] for task in rows],
            )
        except Exception as exc:
            # The observation store is supplementary. Keep authoritative task
            # records visible even when this second query fails.
            result["monitor_error"] = type(exc).__name__
            observations = {}
            for task in rows:
                task["monitor"] = {"stale": True, "status": "unknown", "error": "monitor_read_failed"}
        # Reopening the browser loses its in-memory POST handles. Surface
        # durable receipts without queuing another action or blocking reads.
        try:
            pending = await run_in_threadpool(
                service.operations[project.id].pending_actions,
                {row["task_id"] for row in rows if row.get("available_actions") and not history},
            )
        except Exception as exc:
            result["operation_read_error"] = type(exc).__name__
            pending = {}
        parents = {row["task_id"]: row["calculation_id"] for row in rows
                   if row.get("calculation_id") and not history}
        try:
            uncertain = await run_in_threadpool(service.operations[project.id].uncertain_recoveries, parents)
        except Exception as exc:
            uncertain = {}
            result["recovery_read_error"] = type(exc).__name__
        for task in rows:
            if (parents.get(task["task_id"]) == task.get("calculation_id")
                    and (recovery := uncertain.get(task["task_id"]))):
                task["uncertain_recoveries"] = recovery
            if active := pending.get(task["task_id"]):
                task["pending_operations"] = active
                task["action_reasons"] = {
                    **(task.get("action_reasons") or {}),
                    **{name: "服务已受理该操作。请勿重复发起。可查询状态或刷新任务。" for name in active},
                }
            record = observations.get(task["task_id"])
            scheduler = task.setdefault("scheduler", {})
            observed_at = scheduler.get("observed_at")
            if observed_at or scheduler.get("job_id"):
                # Query failures may retain an older record. A fresh sample
                # with unverified identity still has its own valid timestamp.
                scheduler["stale"] = scheduler.get("query_status") == "failed" or observation_is_stale(
                    observed_at, service.monitor_seconds
                )
            if record and monitor_matches(record.payload, monitor_run(task)):
                task["monitor"] = record.payload
                scheduler.update(
                    {
                        "last_attempt_at": record.payload.get("last_attempt_at"),
                        "last_success_at": record.payload.get("last_success_at"),
                    }
                )
        if task_id:
            return JSONResponse(result)
        # A validator saves transport only. Rebuild the complete list above,
        # including current file checks, monitor age, and operation receipts.
        def list_response() -> Response:
            headers = {"Cache-Control": "private, no-store"}
            response = JSONResponse(result, headers=headers)
            if (
                result.get("status") != "ok" or result.get("has_more")
                or any(result.get(key) for key in ("monitor_error", "operation_read_error", "recovery_read_error"))
                or "authorization" in request.headers or "cookie" in request.headers
            ):
                return response
            scope = (service.instance_id, project.id, str(project.root), request.url.query)
            digest = hashlib.sha256(json.dumps(scope).encode())
            digest.update(response.body)
            tag = f'W/"{digest.hexdigest()}"'
            if request.headers.get("if-none-match") == tag:
                return Response(status_code=304, headers={**headers, "ETag": tag})
            response.headers["ETag"] = tag
            return response

        return await run_in_threadpool(list_response)

    async def task_output(request: Request) -> Response:
        params = request.path_params
        output = await run_in_threadpool(
            _task_output, service.project(params["project_id"]), params["task_id"], params["name"],
            request.query_params.get("sha256", ""), request.query_params.get("calculation_id", ""),
            download=request.query_params.get("download") == "1",
        )
        headers = {"Cache-Control": "no-store"}
        if isinstance(output, bytes):
            headers["Content-Disposition"] = "attachment; filename*=UTF-8''" + quote(Path(params["name"]).name)
            return Response(output, media_type="application/octet-stream", headers=headers)
        return JSONResponse(output, headers=headers)

    async def task_action(request: Request) -> Response:
        project = service.project(request.path_params["project_id"])
        task_id = request.path_params["task_id"]
        action = request.path_params["action"]
        if request.method == "GET":
            if action not in {"status", "logs"}:
                return JSONResponse(
                    {"error": "explicit_post_required"}, status_code=405, headers={"Allow": "POST"}
                )
            result = await run_in_threadpool(service.call, project, action, {"task_id": task_id})
            return JSONResponse(result)
        payload = await _body(request)
        arguments = payload.get("arguments", payload)
        if not isinstance(arguments, dict):
            raise ValueError("arguments_must_be_object")
        if action == "submit":
            arguments = checked_submission(payload, arguments)
        parent = payload.get("parent_calculation_id") if "arguments" in payload else None
        result = await run_in_threadpool(service.enqueue, project, task_id, action, arguments,
                                         parent_calculation_id=parent)
        return JSONResponse(result, status_code=202)

    async def preparations(request: Request) -> Response:
        project = service.project(request.path_params["project_id"])
        rows = await run_in_threadpool(service.operations[project.id].recent_preparations)
        project.assert_identity()
        return JSONResponse(
            {"project_id": project.id, "project_root": str(project.root), "receipts": rows},
            headers={"Cache-Control": "no-store"},
        )

    async def operations(request: Request) -> Response:
        operation_id = request.path_params["operation_id"]
        project_id = request.query_params.get("project_id") or request.query_params.get("project")
        if project_id is not None:
            service.project(project_id)
        stores = (store for store in service.operation_snapshot()
                  if project_id is None or store.project_id == project_id)
        for store in stores:
            operation = await run_in_threadpool(store.get, operation_id)
            if operation:
                return JSONResponse(operation)
        raise KeyError("unknown_operation")

    async def projection(request: Request) -> Response:
        project_id = request.path_params.get("project_id") or request.query_params.get("project")
        selected = project_id or service.default_project_id()
        if selected is None:
            raise KeyError("no_project_selected")
        project = service.project(selected)
        from .workbench_projection import workbench_projection_path

        snapshot = await run_in_threadpool(
            ProjectionFileStore(workbench_projection_path(project.root)).read
        )
        return JSONResponse(snapshot.projection.model_dump(mode="json"))

    async def report(request: Request) -> Response:
        from .workbench_projection import workbench_projection_path
        from .workbench_report import build_workbench_report

        selected = request.query_params.get("project") or service.default_project_id()
        if selected is None:
            raise KeyError("no_project_selected")
        project = service.project(selected)
        snapshot = await run_in_threadpool(
            ProjectionFileStore(workbench_projection_path(project.root)).read
        )
        data = await run_in_threadpool(
            build_workbench_report, snapshot, static_root=service.static_root
        )
        return Response(
            data,
            media_type="text/html",
            headers={
                "Content-Disposition": 'attachment; filename="chem-compute-report.html"',
                "Cache-Control": "no-store",
            },
        )

    async def figures(_request: Request) -> Response:
        from .workbench_projection import figure_capability_registry

        return JSONResponse(figure_capability_registry())

    async def events(request: Request) -> Response:
        async def stream() -> Any:
            cursor = request.headers.get("last-event-id") or request.query_params.get("cursor")
            while not service._stop.is_set():
                if await request.is_disconnected():
                    break
                for event in service.event_snapshot(cursor):
                    cursor = event["id"]
                    yield sse_encode(event)
                yield ": heartbeat\n\n"
                await asyncio.sleep(1)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
            },
        )

    async def static(request: Request) -> Response:
        path = request.path_params.get("path", "")
        if not path:
            path = "workbench.html"
        elif path.startswith("results/"):
            path = path.removeprefix("results/") or "index.html"
        relative = Path(path)
        candidate = service.static_root / relative
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or candidate.is_symlink()
            or not candidate.resolve().is_relative_to(service.static_root)
            or not candidate.is_file()
        ):
            raise KeyError("static_asset_missing")
        return FileResponse(candidate, headers={"Cache-Control": "no-cache"})

    prefix = "/api/projects/{project_id}"
    routes = [
        Route(prefix + "/analysis", scientific_analysis, methods=["POST"]),
        Route(prefix + "/plots", scientific_plot, methods=["POST"]),
        Route("/health", health),
        Route("/api/health", health),
        Route("/api/projects", projects, methods=["GET", "POST"]),
        Route("/projects", projects, methods=["GET", "POST"]),
        Route("/api/tasks", task_overview),
        Route("/report.html", report),
        Route("/figure-capabilities", figures),
        Route("/events", events),
        Route("/api/events", events),
        Route("/projection.json", projection),
        Route(prefix + "/projection", projection),
        Route("/api/operations/{operation_id}", operations),
        Route(prefix + "/preparations/", preparations),
        Route(prefix + "/config", configuration),
        Route(prefix + "/config/", configuration),
        Route(prefix + "/config/{action}", configuration, methods=["POST"]),
        Route(prefix + "/tasks", tasks, methods=["GET", "POST"]),
        Route(prefix + "/tasks/", tasks, methods=["GET", "POST"]),
        Route(prefix + "/tasks/{task_id}/outputs/{name:path}", task_output),
        Route(prefix + "/tasks/{task_id}/history", tasks, name="task_history"),
        Route(prefix + "/tasks/{task_id}", tasks),
        Route(prefix + "/tasks/{task_id}/{action}", task_action, methods=["GET", "POST"]),
        Route(
            prefix + "/contents/{path:path}/checkpoints/{checkpoint_id}",
            checkpoints,
            methods=["POST", "DELETE"],
        ),
        Route(prefix + "/contents/{path:path}/checkpoints", checkpoints, methods=["GET", "POST"]),
        Route(prefix + "/contents", contents, methods=["GET", "POST", "PUT"]),
        Route(
            prefix + "/contents/{path:path}",
            contents,
            methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        ),
        Route(prefix + "/fields/{path:path}", field_data, methods=["GET", "POST"]),
        Route(prefix + "/structures/{path:path}/preview", structure_preview, methods=["GET", "POST"]),
        Route(prefix + "/structures/{path:path}/convert", structure_preview, methods=["GET", "POST"]),
        Route(prefix + "/{kind}/{path:path}", scientific_file, methods=["GET", "PUT"]),
        Route("/{path:path}", static),
    ]
    app = Starlette(routes=routes, lifespan=lifespan)

    async def boundaries(request: Request, call_next: Any) -> Any:
        # Host prevents DNS rebinding; same-origin writes prevent cross-site form/fetch mutations.
        host = request.url.hostname
        if host not in {"127.0.0.1", "localhost", "::1"}:
            return JSONResponse({"error": "loopback_host_required"}, status_code=403)
        if request.method in _WRITE_METHODS:
            origin = request.headers.get("origin")
            if origin and _origin(origin) != _origin(str(request.base_url)):
                return JSONResponse({"error": "same_origin_required"}, status_code=403)
            fetch_site = request.headers.get("sec-fetch-site")
            if fetch_site and fetch_site not in {"same-origin", "none"}:
                return JSONResponse({"error": "same_origin_required"}, status_code=403)
            length = request.headers.get("content-length")
            if length and (not length.isdigit() or int(length) > _MAX_REQUEST_BYTES):
                return JSONResponse({"error": "request_too_large"}, status_code=413)
        try:
            response = await call_next(request)
        except Exception as exc:
            from .project_file_store import ProjectFileError

            if isinstance(exc, ProjectFileError):
                response = JSONResponse(
                    {"error": exc.code, "message": str(exc), "details": exc.details},
                    status_code=exc.status_code,
                )
            elif isinstance(exc, (KeyError, FileNotFoundError, ProjectionReadError)):
                response = JSONResponse({"error": str(exc).strip("'")}, status_code=404)
            elif isinstance(exc, (ValueError, TypeError)):
                response = JSONResponse({"error": str(exc)}, status_code=400)
            else:
                response = JSONResponse(
                    {"error": type(exc).__name__, "message": str(exc)[:500]}, status_code=500
                )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        return response

    app.add_middleware(BaseHTTPMiddleware, dispatch=boundaries)
    return app


def _origin(url: str) -> tuple[str, str | None, int | None]:
    parsed = urlsplit(url)
    return parsed.scheme, parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80)


async def _body(request: Request) -> dict[str, Any]:
    data = bytearray()
    async for chunk in request.stream():
        data.extend(chunk)
        if len(data) > _MAX_REQUEST_BYTES:
            raise ValueError("request_too_large")
    value = json.loads(data) if data else {}
    if not isinstance(value, dict):
        raise ValueError("json_object_required")
    return value
