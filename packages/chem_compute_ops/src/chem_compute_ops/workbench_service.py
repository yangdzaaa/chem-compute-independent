"""Independent local workbench lifecycle and durable operation handles.

The task application and file store are injected.  No MCP client, model, or
Codex process participates in a workbench request.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from typing import Any, Protocol, cast

from chem_compute_core.durable_state import (
    DurableStateKey,
    DurableStateRecord,
    DurableStateStorePort,
    DurableStateWriteRequest,
    DurableStateWriteStatus,
)
from chem_compute_core.local_process import process_is_alive

from chem_compute_ops.task_record_storage import TASK_SCOPE, scheduler_member_fields
from chem_compute_ops.workbench_catalog import is_expired_development_project
from chem_compute_ops.workbench_endpoint import endpoint_fields, review_fields, with_endpoints

OPERATION_SCOPE = "workbench_operation"
OPERATION_SCHEMA = "chem_compute.workbench.operation.v1"
_MOUNT_RETRY_SECONDS = 30.0
TASK_ACTIONS = frozenset(
    {
        "check",
        "prepare",
        "submit",
        "status",
        "logs",
        "cancel",
        "reconcile",
        "recover",
        "collect",
        "analyze",
        "adopt",
    }
)


def monitor_run(task: dict[str, Any]) -> dict[str, Any]:
    """Bind observations to a solver run, independent of display names and list order."""
    context = task.get("context") or {}
    if (task.get("backend") or context.get("backend")) == "local":
        return {"local_run_id": task.get("local_run_id")}
    jobs = task.get("job_ids") or ([task["job_id"]] if task.get("job_id") else [])
    ids = sorted(map(str, jobs))
    run = {"job_ids": ids, "target": task.get("target") or context.get("target")}
    identity = task.get("scheduler_identity") or {}
    stamp = identity.get("submit_time")
    if (identity.get("requeue_verified") is True
            and str(identity.get("job_id")) in ids
            and identity.get("target", run["target"]) == run["target"]):
        # Reconciliation has already verified the new allocation. A raw
        # scheduler timestamp or late identity enrichment is not a requeue.
        from .project_task_actions import valid_submit_time

        if valid_submit_time(stamp):
            run["requeue_submit_time"] = stamp
    return run


def monitor_matches(payload: dict[str, Any], run: dict[str, Any]) -> bool:
    return payload.get("run") == run or ("run" not in payload and "requeue_submit_time" not in run)


def list_project_tasks(service: WorkbenchService, project: WorkbenchProject, *,
                       for_monitor: bool = False) -> dict[str, Any]:
    """Read the durable index once per page, keeping the first (newest) copy of each task."""
    args = {"view": "full", "limit": 100}
    call = service._application_call if for_monitor else service.call
    first = call(project, "tasks", args)
    if not first.get("has_more"):
        return first
    tasks: dict[str, dict[str, object]] = {}
    cursors: set[str] = set()
    page = first
    reason = None
    while True:
        if page.get("status", "ok") != "ok":
            reason = "task_page_unavailable"
            break
        for row in page.get("tasks", []):
            tasks.setdefault(row["task_id"], row)
        if page.get("total") != first.get("total"):
            reason = "task_index_changed"
            break
        if not page.get("has_more"):
            if first.get("total", len(tasks)) != len(tasks):
                reason = "task_index_changed"
            break
        cursor = page.get("next_cursor")
        if not cursor or cursor in cursors or len(cursors) >= first.get("total", 10000):
            reason = "task_cursor_unavailable"
            break
        cursors.add(cursor)
        page = call(project, "tasks", {**args, "cursor": cursor})
    result = dict(first, tasks=list(tasks.values()), has_more=bool(reason), next_cursor=None)
    if reason:
        result.update(status="partial", pagination_status=reason)
    return result


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


class ProjectApplicationPort(Protocol):
    durable_store: DurableStateStorePort
    authority_context: dict[str, Any]

    def call(self, action: str, arguments: dict[str, Any]) -> dict[str, Any]: ...


@dataclass
class WorkbenchProject:
    root: Path
    files: Any
    application: ProjectApplicationPort
    defaults: dict[str, Any] = field(default_factory=dict)
    capabilities: dict[str, Any] = field(default_factory=dict)
    fields: Any = None
    analysis: Any = None

    def __post_init__(self) -> None:
        self.root = self.root.expanduser().resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("project_root_not_directory")
        stat = self.root.stat()
        self.directory_identity = (stat.st_dev, stat.st_ino)
        self.id = "project." + hashlib.sha256(str(self.root).encode()).hexdigest()[:24]

    def assert_identity(self) -> None:
        stat = self.root.stat()
        if self.root.is_symlink() or not self.root.is_dir() or (stat.st_dev, stat.st_ino) != self.directory_identity:
            raise ValueError("project_directory_identity_changed")

    def summary(self) -> dict[str, Any]:
        from .workbench_configuration import public_profile

        return {
            "id": self.id,
            "name": self.root.name,
            "root": str(self.root),
            "backend": self.defaults.get("backend"),
            "target": self.defaults.get("target"),
            "capabilities": self.capabilities,
            "engines": self.capabilities.get("engines", []),
            "profile": public_profile(self),
        }


_RECEIPT_ACTIONS = frozenset({"submit", "cancel", "recover"})


class OperationStore:
    """Use the existing task authority backend, with its existing CAS/history."""

    def __init__(self, store: DurableStateStorePort, project_id: str) -> None:
        self.store = store
        self.project_id = project_id

    def _key(self, operation_id: str) -> DurableStateKey:
        if len(operation_id) != 32 or any(c not in "0123456789abcdef" for c in operation_id):
            raise ValueError("invalid_operation_id")
        return DurableStateKey(
            scope=OPERATION_SCOPE, entity_id=self.project_id + ":" + operation_id
        )

    def _payload(self, record: DurableStateRecord, operation_id: str) -> dict[str, Any]:
        if (
            record.schema_ref != OPERATION_SCHEMA
            or record.key != self._key(operation_id)
            or record.payload.get("operation_id") != operation_id
            or record.payload.get("project_id") != self.project_id
        ):
            raise ValueError("operation_record_identity_mismatch")
        return dict(record.payload)

    def get(self, operation_id: str) -> dict[str, Any] | None:
        record = self.store.read(self._key(operation_id))
        return self._payload(record, operation_id) if record else None

    def delivery_id(self, request_id: object) -> str:
        if not isinstance(request_id, str) or not request_id.strip():
            raise ValueError("invalid_request_id")
        return hashlib.sha256(f"{self.project_id}:{request_id}".encode()).hexdigest()[:32]

    def accept(
        self, action: str, task_id: str, supplied: dict[str, Any], *, allow_new: bool = True,
    ) -> tuple[dict[str, Any], bool]:
        """Claim explicit delivery IDs once, even if the client lost the first response."""
        request_id = supplied.get("request_id")
        operation_id = uuid.uuid4().hex
        identity = None
        # Preparation can be retried idempotently without classifying a
        # failed local preparation as an uncertain scheduler submission.
        if (action in _RECEIPT_ACTIONS or action == "prepare") and request_id is not None:
            operation_id = self.delivery_id(request_id)
            body = json.dumps([action, task_id, supplied], sort_keys=True, separators=(",", ":"))
            identity = hashlib.sha256(body.encode()).hexdigest()

        def replay() -> tuple[dict[str, Any], bool]:
            existing = self.get(operation_id) if identity else None
            if not existing and not allow_new:
                raise RuntimeError("operation_queue_full")
            if (
                not existing or existing.get("request_digest") != identity
                or existing.get("task_id") != task_id or existing.get("action") != action
                or existing.get("request_id") != request_id
            ):
                raise ValueError("request_identity_conflict")
            return existing, False

        if not allow_new:
            return replay()
        now = datetime.now(UTC)
        payload = {
            "operation_id": operation_id, "project_id": self.project_id, "status": "accepted",
            "owner_pid": os.getpid(), "action": action, "task_id": task_id,
            "created_at": now.isoformat(), "updated_at": now.isoformat(), "request_id": request_id,
            "request_digest": identity,
        }
        if action == "recover" and supplied.get("_parent_calculation_id"):
            payload["parent_calculation_id"] = supplied["_parent_calculation_id"]
            payload["new_task_id"] = supplied.get("new_task_id", "workbench-" + operation_id[:16])
        request = DurableStateWriteRequest(
            key=self._key(operation_id), schema_ref=OPERATION_SCHEMA, expected_revision=0,
            payload=payload, recorded_at=now,
        )
        try:
            result = self.store.compare_and_set(request)
        except Exception:
            # No executor has been called yet. Only a matching committed
            # acceptance may advance, and the worker still has to claim it.
            if self.get(operation_id) != payload:
                raise
            return payload, True
        if result.status is DurableStateWriteStatus.CREATED:
            return payload, True
        return replay()

    def transition_accepted(self, operation_id: str, **changes: Any) -> bool:
        """Only one worker or scheduling failure can consume this acceptance."""
        key = self._key(operation_id)
        current = self.store.read(key)
        if current is None:
            raise ValueError("operation_record_missing")
        payload = self._payload(current, operation_id)
        if payload.get("status") != "accepted":
            return False
        now = datetime.now(UTC)
        receipt = self.store.compare_and_set(DurableStateWriteRequest(
            key=key,
            schema_ref=OPERATION_SCHEMA,
            expected_revision=current.revision,
            payload={**payload, **changes, "updated_at": now.isoformat()},
            recorded_at=now,
        ))
        return receipt.status is DurableStateWriteStatus.UPDATED

    def update(self, operation_id: str, **changes: Any) -> dict[str, Any]:
        key = self._key(operation_id)
        for _ in range(8):
            current = self.store.read(key)
            previous = self._payload(current, operation_id) if current else {}
            # A commit can succeed before its acknowledgement is lost.
            # Exception handling and CAS retries must preserve that receipt.
            if previous.get("status") in {"completed", "failed", "uncertain"}:
                return previous
            payload = {
                **previous,
                **changes,
                "operation_id": operation_id,
                "project_id": self.project_id,
                "updated_at": utc_now(),
            }
            result = self.store.compare_and_set(
                DurableStateWriteRequest(
                    key=key,
                    schema_ref=OPERATION_SCHEMA,
                    expected_revision=current.revision if current else 0,
                    payload=payload,
                    recorded_at=datetime.now(UTC),
                )
            )
            if result.status is not DurableStateWriteStatus.CONFLICT:
                return payload
        raise RuntimeError("operation_record_conflict")

    def monitor_records(self, task_ids: list[str]) -> dict[str, DurableStateRecord]:
        """Read selected task observations without fetching unrelated project data."""
        prefix = self.project_id + ":"
        keys = list(dict.fromkeys(prefix + task_id for task_id in task_ids))
        reader = getattr(self.store, "read_scope_recent_page", None)
        if reader is None:
            return {key[len(prefix):]: row for key in keys if (
                row := self.store.read(DurableStateKey(scope="workbench_monitor", entity_id=key))
            )}
        records: dict[str, DurableStateRecord] = {}
        for start in range(0, len(keys), 100):
            batch = keys[start:start + 100]
            rows, _ = reader("workbench_monitor", entity_prefix=prefix, entity_ids=batch,
                             limit=len(batch), include_total=False)
            records.update((row.key.entity_id[len(prefix):], row) for row in rows)
        return records

    def _operation_rows(self, *states: str, action: str | None = None) -> Iterator[Any]:
        prefix = self.project_id + ":"
        page = getattr(self.store, "read_scope_recent_page", None)
        if page is None:
            reader = getattr(self.store, "read_scope", None)
            if reader is not None:
                yield from reader(OPERATION_SCOPE, entity_prefix=prefix, limit=1000)
            return
        for status in states:
            filters = {"status": status}
            if action:
                filters["action"] = action
            before = None
            while True:
                rows, _ = page(OPERATION_SCOPE, entity_prefix=prefix, payload_equals=filters,
                               before=before, limit=100, include_total=False)
                yield from rows
                if len(rows) < 100:
                    break
                before = (rows[-1].recorded_at.isoformat(), rows[-1].key.entity_id)

    def recent_preparations(self) -> list[dict[str, Any]]:
        """Small on-demand receipt index; never send request bodies or engine results."""
        page = getattr(self.store, "read_scope_recent_page", None)
        if page is None:
            raise ValueError("operation_history_unavailable")
        records, _ = page(
            OPERATION_SCOPE, entity_prefix=self.project_id + ":",
            payload_equals={"action": "prepare"}, limit=12, include_total=False,
        )
        rows: list[dict[str, Any]] = []
        for record in records:
            payload = self._payload(record, record.key.entity_id.rsplit(":", 1)[-1])
            if payload.get("action") != "prepare":
                raise ValueError("operation_record_identity_mismatch")
            row = {key: payload[key] for key in ("project_id", "task_id", "action", "status", "updated_at")}
            result = payload.get("result")
            if isinstance(result, dict):
                row["result"] = {
                    key: result[key] for key in ("status", "task_id", "calculation_id", "check_id", "persistence_status")
                    if isinstance(result.get(key), str)
                }
            rows.append(row)
        return rows

    def _unfinished(self) -> Iterator[Any]:
        return self._operation_rows("accepted", "running")

    def _pending_records(self) -> Iterator[tuple[DurableStateRecord, dict[str, Any]]]:
        for record in self._unfinished():
            try:
                payload = self._payload(record, record.key.entity_id.rsplit(":", 1)[-1])
            except ValueError:
                # Leave mismatched or newer records untouched. An explicit
                # get still reports the mismatch without hiding valid peers.
                continue
            if payload.get("status") in {"accepted", "running"}:
                yield record, payload

    def uncertain_recoveries(self, parents: dict[str, str]) -> dict[str, list[dict[str, str]]]:
        """Expose only the expected child and handle for this exact parent calculation."""
        result: dict[str, list[dict[str, str]]] = {}
        if not parents:
            return result
        for record in self._operation_rows("uncertain", action="recover"):
            try:
                payload = self._payload(record, record.key.entity_id.rsplit(":", 1)[-1])
            except ValueError:
                continue
            task, child = payload.get("task_id"), payload.get("new_task_id")
            if (payload.get("action") != "recover" or payload.get("status") != "uncertain"
                    or not isinstance(task, str) or not parents.get(task)
                    or parents[task] != payload.get("parent_calculation_id")
                    or not isinstance(child, str) or not child):
                continue
            result.setdefault(task, []).append({
                "operation_id": payload["operation_id"], "status": "uncertain", "new_task_id": child,
            })
        return result

    def pending_actions(self, task_ids: set[str]) -> dict[str, dict[str, dict[str, str]]]:
        """Project only live receipt handles, never request arguments, PID or results."""
        pending: dict[str, dict[str, dict[str, str]]] = {}
        if not task_ids:
            return pending
        for _, payload in self._pending_records():
            task, action = payload.get("task_id"), payload.get("action")
            if not isinstance(task, str) or task not in task_ids or action not in (
                "submit", "cancel", "collect", "analyze", "recover",
            ):
                continue
            if process_is_alive(payload.get("owner_pid")) is False:
                continue
            pending.setdefault(task, {}).setdefault(action, {
                "operation_id": payload["operation_id"], "status": payload["status"],
            })
        return pending

    def recover(self) -> None:
        # A lost HTTP response must never cause an automatic resubmission.
        for record, payload in self._pending_records():
            if process_is_alive(payload.get("owner_pid")) is not False:
                continue
            # A concurrent completion always wins over this startup snapshot.
            action = payload.get("action")
            self.store.compare_and_set(DurableStateWriteRequest(
                key=record.key, schema_ref=OPERATION_SCHEMA, expected_revision=record.revision,
                recorded_at=datetime.now(UTC), payload={
                    **payload, "updated_at": utc_now(),
                    "status": "uncertain" if action in _RECEIPT_ACTIONS else "failed",
                    "error": {"code": "service_interrupted", "reconcile_required": action in _RECEIPT_ACTIONS},
                },
            ))


class WorkbenchService:
    def __init__(
        self,
        projects: list[WorkbenchProject],
        *,
        stores: dict[str, DurableStateStorePort],
        evidence_root: Path,
        static_root: Path,
        instance_id: str | None = None,
        poll_seconds: float = 2.0,
        monitor_seconds: float = 30.0,
        monitor_deadline_seconds: float | None = None,
        runtime_identity: str = "unversioned",
        project_factory: Callable[[dict[str, Any]], WorkbenchProject] | None = None,
        project_discovery: Callable[[], list[dict[str, Any]]] | None = None,
        project_discovery_errors: list[dict[str, str]] | None = None,
        discovery_seconds: float = 4.0,
    ) -> None:
        self._registry_lock = threading.RLock()
        self._mount_lock = threading.RLock()
        self.projects = {project.id: project for project in projects}
        if len(self.projects) != len(projects):
            raise ValueError("duplicate_workbench_project")
        self.operations = {key: OperationStore(stores[key], key) for key in self.projects}
        self._catalog_rows = {project.id: self._project_row(project) for project in projects}
        self._mount_failures: dict[str, tuple[str, str, float]] = {}
        self.catalog_errors: list[dict[str, str]] = []
        self.project_factory = project_factory
        self.project_discovery = project_discovery
        self._discovery_errors = project_discovery_errors
        self.discovery_seconds = min(5.0, max(3.0, discovery_seconds))
        self._last_discovery = 0.0
        self.evidence_root = evidence_root.resolve(strict=True)
        self.static_root = static_root.resolve(strict=True)
        self.instance_id = instance_id or uuid.uuid4().hex
        self.started_at = utc_now()
        self.runtime_identity = runtime_identity
        self.poll_seconds = max(0.2, poll_seconds)
        self.monitor_seconds = max(1.0, monitor_seconds)
        self.monitor_deadline_seconds = (
            None if monitor_deadline_seconds is None else max(1.0, monitor_deadline_seconds)
        )
        self._monitor_offset = 0
        self.events: deque[dict[str, Any]] = deque(maxlen=512)
        self._event_lock = threading.Lock()
        self._sequence = 0
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        self._monitor_worker: threading.Thread | None = None
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="workbench-operation")
        self._pending = threading.BoundedSemaphore(16)
        self.heartbeat_at = self.started_at

    def project(self, project_id: str) -> WorkbenchProject:
        with self._registry_lock:
            try:
                project = self.projects[project_id]
            except KeyError:
                raise KeyError("unknown_project") from None
        project.assert_identity()
        return project

    def project_snapshot(self) -> tuple[WorkbenchProject, ...]:
        with self._registry_lock:
            return tuple(self.projects.values())

    def operation_snapshot(self) -> tuple[OperationStore, ...]:
        with self._registry_lock:
            return tuple(self.operations.values())

    def default_project_id(self) -> str | None:
        for project in self.project_snapshot():
            try:
                with self._registry_lock:
                    if self._catalog_rows.get(project.id, {}).get("availability") != "available":
                        continue
                project.assert_identity()
                return project.id
            except (OSError, ValueError):
                continue
        return None

    @staticmethod
    def _project_row(project: WorkbenchProject) -> dict[str, Any]:
        return {"id": project.id, "project_id": project.id, "root": str(project.root),
                "project_root": str(project.root), "name": project.root.name,
                "evidence_root": str(getattr(project.application, "authority_context", {}).get(
                    "evidence_root", getattr(project.files, "evidence_root", ""))),
                "availability": "available", "error": None,
                "directory_identity": {"project_root": str(project.root),
                    "device": project.directory_identity[0], "inode": project.directory_identity[1]}}

    def add_project(self, path: str) -> dict[str, Any]:
        """Mount one explicitly selected local directory in the running hub."""
        if self.project_factory is None:
            raise ValueError("workbench_project_factory_unavailable")
        if not isinstance(path, str) or not path.strip():
            raise ValueError("project_path_required")
        declared = Path(path).expanduser()
        if not declared.is_absolute() or declared.is_symlink() or not declared.is_dir():
            raise ValueError("project_path_requires_existing_local_directory")
        root = declared.resolve(strict=True)
        project_id = "project." + hashlib.sha256(str(root).encode()).hexdigest()[:24]
        with self._mount_lock:
            self.discover_projects()
            with self._registry_lock:
                current = self.projects.get(project_id)
                known = self._catalog_rows.get(project_id)
            if current:
                current.assert_identity()
                return {"status": "already_mounted", "project_id": current.id,
                        "project": self.project_summary(current.id)}
            if known and known.get("availability") != "available":
                raise ValueError(str(known.get("error") or "project_directory_unavailable"))
            row = known or {"root": str(root), "project_root": str(root),
                            "availability": "available"}
            mounted = self._mount_project(row, register=True)
            return {"status": "added", "project_id": mounted.id,
                    "project": self.project_summary(mounted.id)}

    def _mount_project(self, row: dict[str, Any], *, register: bool = False) -> WorkbenchProject:
        with self._mount_lock:
            root = Path(row.get("root") or row["project_root"])
            project_id = "project." + hashlib.sha256(str(root).encode()).hexdigest()[:24]
            with self._registry_lock:
                current = self.projects.get(project_id)
            if current is not None:
                current.assert_identity()
                with self._registry_lock:
                    self._catalog_rows[project_id] = dict(row)
                return current
            if row.get("availability", "available") != "available":
                raise ValueError(str(row.get("error") or "project_directory_unavailable"))
            from .project_identity import assert_project_directory

            if row.get("directory_identity"):
                assert_project_directory(root, row["directory_identity"])
            assert self.project_factory is not None
            project = self.project_factory(row)
            project.assert_identity()
            backend = project.application.durable_store
            mounted_row = {**row, **self._project_row(project)}
            if register:
                from .workbench_catalog import register_project

                mounted_row = register_project(backend, project.root,
                    Path(project.application.authority_context["evidence_root"]))
            operation = OperationStore(backend, project.id)
            from .workbench_configuration import restore_profile

            # Readers can select a project as soon as its catalog row is visible.
            # Finish I/O before publishing the three registry entries together.
            restore_profile(self, project, store=backend)
            if self._worker is not None:
                operation.recover()
                project.files.reconcile()
            project.assert_identity()
            with self._registry_lock:
                self.projects[project.id] = project
                self.operations[project.id] = operation
                self._catalog_rows[project.id] = mounted_row
            self.emit("projects.updated", {"project_ids": sorted(item.id for item in self.project_snapshot())})
            return project

    def discover_projects(self) -> None:
        """Read the existing catalog/authority; never crawl project directories."""
        if self.project_discovery is None:
            return
        with self._mount_lock:
            try:
                rows = self.project_discovery()
            except Exception as exc:
                self.catalog_errors = [{"error": str(exc)[:300]}]
                self._last_discovery = time.monotonic()
                self.emit("catalog.error", self.catalog_errors[0])
                return
            self.catalog_errors = list(self._discovery_errors or [])
            before = self.project_summaries()
            for row in rows:
                project_id = row["project_id"]
                if row.get("availability") != "available":
                    with self._registry_lock:
                        self._catalog_rows[project_id] = dict(row)
                    continue
                signature = json.dumps({key: row.get(key) for key in
                    ("root", "evidence_root", "directory_identity")}, sort_keys=True)
                previous_failure = self._mount_failures.get(project_id)
                if (previous_failure and previous_failure[0] == signature
                    and time.monotonic() < previous_failure[2]):
                    with self._registry_lock:
                        self._catalog_rows[project_id] = {**row, "availability": "unavailable",
                                                          "error": previous_failure[1]}
                    continue
                try:
                    self._mount_project(row)
                    self._mount_failures.pop(project_id, None)
                except Exception as exc:
                    self._mount_failures[project_id] = (signature, str(exc)[:300],
                        time.monotonic() + _MOUNT_RETRY_SECONDS)
                    with self._registry_lock:
                        self._catalog_rows[project_id] = {**row, "availability": "unavailable",
                                                          "error": str(exc)[:300]}
            if before != self.project_summaries():
                self.emit("projects.updated", {"project_ids": [row["project_id"] for row in self.project_summaries()]})
            self._last_discovery = time.monotonic()

    def project_summary(self, project_id: str) -> dict[str, Any]:
        with self._registry_lock:
            row = dict(self._catalog_rows[project_id])
            project = self.projects.get(project_id)
        if project is not None and row.get("availability") == "available":
            try:
                project.assert_identity()
                row.update(project.summary(), availability="available", error=None)
            except (OSError, ValueError) as exc:
                row.update(availability="unavailable", error=str(exc)[:300])
        row.setdefault("project_id", row.get("id"))
        row.setdefault("project_root", row.get("root"))
        # Original evidence roots stay in server composition, not in the UI.
        row.pop("evidence_root", None)
        row.pop("directory_identity", None)
        return row

    def project_summaries(self) -> list[dict[str, Any]]:
        with self._registry_lock:
            identifiers = tuple(self._catalog_rows)
        summaries = (self.project_summary(project_id) for project_id in identifiers)
        return [row for row in summaries if not is_expired_development_project(row, self.evidence_root)]

    def task_overview(self, *, limit_per_project: int = 10000) -> dict[str, Any]:
        """Project stored authority fields without source hashing or remote reads."""
        from .project_task_store import _checked_task_payload
        from .workbench_monitor import with_scientific_progress

        rows: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = list(self.catalog_errors)
        for item in self.project_summaries():
            project_id = item["project_id"]
            if item["availability"] != "available":
                errors.append({"project_id": project_id, "project_root": item["root"], "error": item.get("error")})
                continue
            project_rows: list[dict[str, Any]] = []
            requeues: dict[str, dict[str, Any]] = {}
            try:
                project = self.project(project_id)
                operations = self.operations[project_id]
                prefix = hashlib.sha256(str(project.root).encode()).hexdigest() + ":"
                entries = _authority_task_entries(operations.store, prefix, limit_per_project)
                for entry in entries:
                    try:
                        payload = _checked_task_payload(entry.key, entry.payload)
                        raw = payload.get("record") or payload
                        if raw.get("project_root", str(project.root)) != str(project.root):
                            raise ValueError("task_record_project_mismatch")
                    except ValueError as exc:
                        errors.append({"project_id": project_id, "project_root": item["root"], "error": str(exc)})
                        continue
                    row = _task_overview_row(entry.payload, entry.recorded_at.isoformat(), self.monitor_seconds)
                    if row is not None:
                        row = with_scientific_progress(project, operations.store, raw, row)
                        if (raw.get("scheduler_identity") or {}).get("requeue_verified") is True:
                            requeues[row["task_id"]] = monitor_run(raw)
                        project_rows.append({**row, "project_id": project_id, "project_name": item["name"],
                                             "project_root": str(project.root)})
            except Exception as exc:
                errors.append({"project_id": project_id, "project_root": item["root"], "error": str(exc)[:300]})
            if not project_rows:
                continue
            candidates = {row["task_id"] for row in project_rows if row.get("result_step")}
            if candidates:
                try:
                    active = operations.pending_actions(candidates)
                    for row in project_rows:
                        pending = active.get(row["task_id"], {})
                        if "collect" in pending:
                            row["result_step"] = "collecting"
                        elif "analyze" in pending:
                            row["result_step"] = "analyzing"
                except Exception as exc:
                    for row in project_rows:
                        row.pop("result_step", None)
                    errors.append({"project_id": project_id, "project_root": item["root"], "error": str(exc)[:300]})
            # Keep the authority rows usable if optional observations are unavailable.
            try:
                monitors = operations.monitor_records([row["task_id"] for row in project_rows])
                for row in project_rows:
                    monitor = monitors.get(row["task_id"])
                    if monitor is not None and monitor_matches(
                        monitor.payload, requeues.get(row["task_id"]) or monitor_run(row)
                    ):
                        row["monitor"] = dict(monitor.payload)
            except Exception as exc:
                for row in project_rows:
                    row["monitor"] = {"stale": True, "status": "unknown", "error": "monitor_read_failed"}
                errors.append({"project_id": project_id, "project_root": item["root"], "error": str(exc)[:300]})
            rows.extend(project_rows)
        rows.sort(key=lambda row: str(row.get("updated_at") or ""), reverse=True)
        return {"schema_version": "chem_compute.ops.workbench_tasks.v1", "tasks": rows,
                "project_errors": errors, "observed_at": utc_now()}

    def emit(self, event: str, data: dict[str, Any]) -> None:
        with self._event_lock:
            self._sequence += 1
            self.events.append(
                {
                    "id": f"{self.instance_id}:{self._sequence}",
                    "event": event,
                    "data": {**data, "observed_at": utc_now()},
                }
            )

    def event_snapshot(self, cursor: str | None) -> list[dict[str, Any]]:
        with self._event_lock:
            current = f"{self.instance_id}:{self._sequence}"
            if cursor is None or not cursor.startswith(self.instance_id + ":"):
                return [{"id": current, "event": "snapshot", "data": self.health()}]
            try:
                sequence = int(cursor.rsplit(":", 1)[1])
            except ValueError:
                sequence = -1
            if sequence > self._sequence or sequence < self._sequence - len(self.events):
                return [{"id": current, "event": "snapshot", "data": self.health()}]
            remaining = self._sequence - sequence
            if not remaining:
                return []
            # IDs are consecutive within this instance. Walk the requested
            # suffix only, even after the ring has been full for days.
            tail = list(islice(reversed(self.events), remaining))
            tail.reverse()
            return tail

    def health(self) -> dict[str, Any]:
        return {
            "service": "chem-compute-workbench",
            "api_version": "1",
            "instance_id": self.instance_id,
            "runtime_identity": self.runtime_identity,
            "started_at": self.started_at,
            "pid": os.getpid(),
            "heartbeat_at": self.heartbeat_at,
            "status": "stopping" if self._stop.is_set() else "ok",
            "project_ids": sorted(project.id for project in self.project_snapshot()),
            "model_calls": False,
        }

    def arguments(self, project: WorkbenchProject, supplied: dict[str, Any], *, action: str = "",
                  parent_calculation_id: str | None = None) -> dict[str, Any]:
        if action == "collect":
            for source in (supplied, supplied.get("collect_arguments")):
                if not isinstance(source, dict) or "artifact_names" not in source:
                    continue
                names = source["artifact_names"]
                if not isinstance(names, list) or not names or not all(isinstance(n, str) and n.strip() for n in names):
                    raise ValueError("collection_selection_required")
        # Local paths come only from the configured project, never the server filesystem.
        forbidden = {
            "project_root",
            "evidence_root",
            "authorization_ticket",
            "ticket_path",
            "codex_thread_id",
            "background_monitor",
            "project_lease_path",
            "lease_id",
            "module",
            "executable",
            "launcher",
            "mpi_type",
            "mpi_library",
            "jobsub",
            "reviewed_slurm_script",
            "reviewed_slurm_script_sha256",
        }
        if forbidden.intersection(supplied) or any(key.startswith("_") for key in supplied):
            raise ValueError("server_managed_argument")
        supplied = dict(supplied)
        defaults = dict(project.defaults)
        task_reader = getattr(project.application, "task", None)
        if parent_calculation_id is not None and (
            action != "recover" or not isinstance(parent_calculation_id, str)
            or not parent_calculation_id or not supplied.get("task_id") or not callable(task_reader)
        ):
            raise ValueError("recovery_parent_identity_required")
        if supplied.get("task_id") and callable(task_reader):
            record = task_reader(str(supplied["task_id"]))
            if action == "recover" and (blocker := _recovery_blocker(record, parent_calculation_id)):
                raise ValueError(blocker)
            if record:
                from .project_task_store import CONTEXT_FIELDS

                defaults = {**{key: value for key, value in defaults.items() if key not in CONTEXT_FIELDS},
                    **dict.fromkeys(CONTEXT_FIELDS), **record.get("context", {})}
        if supplied.get("input_path"):
            engine = str(supplied.get("engine") or defaults.get("engine") or "").lower()
            field = {
                "md": "tpr_path",
                "gromacs": "tpr_path",
                "ml": "manifest_path",
                "mlip": "manifest_path",
            }.get(engine, "input_file")
            supplied.setdefault(field, supplied.pop("input_path"))
        arguments = {
            **defaults,
            **supplied,
            "project_root": str(project.root),
            "background_monitor": False,
        }
        if action == "recover" and "selective_dynamics_policy" not in supplied:
            # The recovery adapter distinguishes an explicit request to
            # regenerate constraints from the parent's recorded policy.
            arguments.pop("selective_dynamics_policy", None)
        local_paths = {
            "input_file",
            "tpr_path",
            "manifest_path",
            "local_bundle_dir",
            "workdir",
            "source_directory",
        }
        for name in local_paths:
            if supplied.get(name):
                arguments[name] = str(self._local_path(project, str(supplied[name])))
        if "structures" in supplied:
            arguments["structures"] = [
                str(self._local_path(project, str(value))) for value in supplied["structures"]
            ]
        if "input_paths" in supplied:
            arguments["input_paths"] = [
                str(self._local_path(project, str(value))) for value in supplied["input_paths"]
            ]
        return arguments

    @staticmethod
    def _local_path(project: WorkbenchProject, relative: str) -> Path:
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts or "\x00" in relative:
            raise ValueError("project_relative_path_required")
        resolved = (project.root / path).resolve()
        if not resolved.is_relative_to(project.root):
            raise ValueError("project_path_escape")
        return resolved

    def _application_call(
        self, project: WorkbenchProject, action: str, supplied: dict[str, Any]
    ) -> dict[str, Any]:
        project.assert_identity()
        if action == "tasks" and not supplied.get("task_id"):
            # The launch profile may come from the newest job. Only an
            # explicit engine selector should narrow a mixed project listing.
            supplied = {"engine": None, **supplied}
        arguments = self.arguments(project, supplied, action=action)
        return project.application.call(action, arguments)

    def call(
        self, project: WorkbenchProject, action: str, supplied: dict[str, Any]
    ) -> dict[str, Any]:
        result = self._application_call(project, action, supplied)
        if action == "tasks" and supplied.get("view") == "full":
            from .workbench_monitor import with_scientific_progress

            store = self.operations[project.id].store
            result = dict(result)
            if isinstance(result.get("tasks"), list):
                page_states: dict[Path, dict[str, Any]] = {}
                result["tasks"] = [
                    _accounting_actions(with_scientific_progress(project, store, task, task, page_states=page_states))
                    for task in with_endpoints(project.root, store, result["tasks"])
                ]
            if isinstance(task := result.get("task"), dict):
                row = {**task, **endpoint_fields(task), **review_fields(task, task)}
                result["task"] = _accounting_actions(with_scientific_progress(project, store, task, row))
        return result

    def enqueue(
        self, project: WorkbenchProject, task_id: str, action: str, supplied: dict[str, Any],
        *, parent_calculation_id: str | None = None,
    ) -> dict[str, Any]:
        if action not in TASK_ACTIONS:
            raise ValueError("unsupported_task_action")
        supplied = dict(supplied)
        # A check uses the preparation adapter. Preview it by default: writing a
        # new preparation would replace a plan or reject an already bound task.
        arguments = self.arguments(project, {"execute": action != "check", **supplied, "task_id": task_id},
                                   action=action, parent_calculation_id=parent_calculation_id)
        if action == "prepare" and supplied.get("request_id") and arguments.get("engine"):
            # A changed default engine cannot claim the old preparation.
            supplied.setdefault("engine", arguments["engine"])
        if parent_calculation_id:
            # Receipt digest only; never leak a UI identity assertion into engine parameters.
            supplied["_parent_calculation_id"] = parent_calculation_id
        # A single task URL is not a confirmation for the project batch action.
        if action == "cancel" and "tasks" in arguments:
            raise ValueError("single_task_cancel_required")
        store = self.operations[project.id]
        if not self._pending.acquire(blocking=False):
            # Looking up an existing request does not consume executor space.
            return store.accept(action, task_id, supplied, allow_new=False)[0]
        try:
            receipt, accepted = store.accept(action, task_id, supplied)
            if not accepted:
                self._pending.release()
                return receipt
            if parent_calculation_id:
                arguments["_parent_calculation_id"] = parent_calculation_id
            if action == "recover" and "new_task_id" not in supplied:
                # Keep generated child IDs out of the caller's replay digest.
                arguments["new_task_id"] = "workbench-" + receipt["operation_id"][:16]
            try:
                self._executor.submit(self._operate, project, store, receipt["operation_id"], action, arguments)
            except RuntimeError:
                store.transition_accepted(
                    receipt["operation_id"], status="failed", completed_at=utc_now(),
                    error={"code": "operation_not_scheduled", "reconcile_required": False},
                )
                raise
        except Exception:
            self._pending.release()
            raise
        return receipt

    def _operate(
        self,
        project: WorkbenchProject,
        store: OperationStore,
        operation_id: str,
        action: str,
        arguments: dict[str, Any],
    ) -> None:
        try:
            if not store.transition_accepted(operation_id, status="running", started_at=utc_now()):
                return
            self.emit("operation.updated", {"project_id": project.id, "operation_id": operation_id})
            # Another run may have replaced the parent while this request waited.
            parent = arguments.pop("_parent_calculation_id", None)
            read_task = getattr(project.application, "task", None)
            blocker = None
            if action == "recover" and arguments.get("task_id"):
                record = read_task(arguments["task_id"]) if callable(read_task) else None
                blocker = _recovery_blocker(record, parent)
            if blocker:
                result: dict[str, Any] = {"status": "blocked", "blockers": [blocker]}
            else:
                result = project.application.call(action, arguments)
            uncertain = (
                result.get("status") in {"uncertain", "submission_unknown", "cancel_unconfirmed"}
                or result.get("submission_uncertain") is True
                or (action in _RECEIPT_ACTIONS and result.get("persistence_status") == "failed")
            )
            store.update(
                operation_id,
                status="uncertain" if uncertain else "completed",
                result=result,
                completed_at=utc_now(),
            )
            self.emit("task.updated", {"project_id": project.id, "task_id": arguments["task_id"]})
            self.emit("projection.updated", {"project_id": project.id})
        except Exception as exc:
            store.update(
                operation_id,
                status="uncertain" if action in _RECEIPT_ACTIONS else "failed",
                error={"code": type(exc).__name__, "message": str(exc)[:1000],
                       "reconcile_required": action in _RECEIPT_ACTIONS},
                completed_at=utc_now(),
            )
        finally:
            self.emit("operation.updated", {"project_id": project.id, "operation_id": operation_id})
            self._pending.release()

    def start(self) -> None:
        if self._worker:
            return
        self.discover_projects()
        for store in self.operation_snapshot():
            store.recover()
        for project in self.project_snapshot():
            try:
                project.assert_identity()
                project.files.reconcile()
            except (OSError, ValueError) as exc:
                self.emit("project.error", {"project_id": project.id, "code": str(exc)[:300]})
        self._worker = threading.Thread(target=self._watch, name="workbench-observer", daemon=True)
        self._worker.start()
        self._monitor_worker = threading.Thread(
            target=self._monitor, name="workbench-monitor", daemon=True
        )
        self._monitor_worker.start()

    def _watch(self) -> None:
        snapshots: dict[str, dict[str, Any]] = {}
        while not self._stop.is_set():
            self.heartbeat_at = utc_now()
            if time.monotonic() - self._last_discovery >= self.discovery_seconds:
                try:
                    self.discover_projects()
                except Exception as exc:
                    self.emit("catalog.error", {"code": str(exc)[:300]})
            for project in self.project_snapshot():
                try:
                    project.assert_identity()
                    snapshot = project.files.snapshot()
                    previous = snapshots.get(project.id, {})
                    if project.id in snapshots:
                        for path in snapshot.keys() | previous.keys():
                            if snapshot.get(path) != previous.get(path):
                                item = snapshot.get(path, {})
                                self.emit(
                                    "file.changed",
                                    {
                                        "project_id": project.id,
                                        "path": path,
                                        "hash": item.get("hash"),
                                        "deleted": path not in snapshot,
                                    },
                                )
                                if path == ".chem-compute/workbench/projection.json":
                                    self.emit("projection.updated", {"project_id": project.id})
                    snapshots[project.id] = snapshot
                except Exception as exc:
                    self.emit("project.error", {"project_id": project.id, "code": str(exc)[:300]})
            self._stop.wait(self.poll_seconds)

    def _monitor(self) -> None:
        from .workbench_monitor import observe_projects

        while not self._stop.is_set():
            observe_projects(self)
            self._stop.wait(self.monitor_seconds)

    def close(self) -> None:
        self._stop.set()
        if self._worker:
            self._worker.join(timeout=5)
        if self._monitor_worker:
            self._monitor_worker.join(timeout=5)
        # Accepted actions outlive browser connections and finish before clean shutdown.
        self._executor.shutdown(wait=True, cancel_futures=False)


def observation_is_stale(observed_at: Any, monitor_seconds: float) -> bool:
    try:
        age = (datetime.now(UTC) - datetime.fromisoformat(observed_at)).total_seconds()
    except (ValueError, TypeError):
        return True
    return not 0 <= age <= max(90, monitor_seconds * 3)


def _recovery_blocker(record: dict[str, Any] | None, parent: str | None) -> str | None:
    if parent and (record or {}).get("calculation_id") != parent:
        return "recovery_parent_changed"
    if not record or len(record.get("job_ids") or []) < 2:
        return None
    observation = record.get("last_observation") or (record.get("operation_results") or {}).get("status") or {}
    group = scheduler_member_fields(record["job_ids"], observation)
    if (not record.get("scheduler_terminal_confirmed")
            or (record.get("last_observation_attempt") or {}).get("retained_previous")
            or not all(row["terminal"] for row in group["members"])):
        return "scheduler_members_not_terminal_confirmed"
    return None


def _overview_review(record: dict[str, Any]) -> dict[str, Any]:
    """Project only adverse flags from the same bound receipt as the project pane."""
    if not record.get("analysis_id") or not record.get("calculation_id"):
        return {}
    from .project_task_store import task_review

    try:
        op = (record.get("operation_results") or {}).get("analyze") or {}
        data = op.get("analysis_result")
        if (not isinstance(data, dict) or "msd_fit_diagnostics" in data
                or op.get("calculation_id", record["calculation_id"]) != record["calculation_id"]):
            # Leave fit verification (which may read entire series) to the project view.
            return {}
        engine = (record.get("context") or {}).get("engine") or record.get("engine")
        review = task_review(record)
        if review.get("analysis_id") != record["analysis_id"]:
            return {}
        task = {"engine": engine, "review": review}
        checked = review_fields(task, record).get("review", review)
        flags = [flag for flag in checked.get("findings", []) if flag in {
            "not_converged", "convergence_unverified", "electronic_failure", "scf_unconfirmed",
            "termination_incomplete", "check_blocked", "runtime_error", "output_incomplete",
        }]
        if flags or checked.get("source_issue"):
            compact = {"findings": flags}
            if checked.get("source_issue"):
                compact["source_issue"] = checked["source_issue"]
            return {"review": compact}
    except (KeyError, ValueError, TypeError, AttributeError, OverflowError):
        return {"review": {"source_issue": "分析来源未核实。"}}
    return {}


def _accounting_actions(task: dict[str, Any]) -> dict[str, Any]:
    """A recorded exit conflict needs the card's read-only reconciliation, not a cancellation."""
    card = task.get("task_card") or {}
    conflicts = task.get("scheduler_exit_conflicts")
    if (not conflicts or card.get("scheduler_exit_conflicts") != conflicts
            or card.get("next_action") != "reconcile" or task.get("backend") == "local"
            or not set(conflicts).issubset(set(task.get("job_ids") or []))):
        return task
    reasons = dict(task.get("action_reasons") or {})
    reasons.pop("reconcile", None)
    blocked: tuple[str, ...] = ("collect", "recover", "submit")
    if len(conflicts) == len(task["job_ids"]):
        blocked += ("cancel",)
    for action in blocked:
        reasons[action] = "调度状态与退出证据不一致。请先核对作业退出记录。"
    actions = [name for name in task.get("available_actions") or [] if name not in blocked]
    if "reconcile" not in actions:
        actions.append("reconcile")
    return {**task, "available_actions": actions, "action_reasons": reasons}


def _accounted_terminal(record: dict[str, Any]) -> bool:
    # Accounting receipts can be complete without an scontrol snapshot. Do
    # not promote an unbound job, a partial group, or a status string alone.
    jobs = record.get("job_ids") or []
    sample = record.get("last_observation") or {}
    return bool(
        record.get("action") == "reconcile" and record.get("status") == "observed"
        and sample.get("status") == "observed" and (record.get("context") or {}).get("backend") == "remote"
        and not record.get("scheduler_exit_conflicts") and not record.get("submission_uncertain")
        and record.get("scheduler_terminal_confirmed") is True and len(jobs) == 1
        and sample.get("scheduler_terminal_confirmed") is True and sample.get("job_ids") == jobs
        and not sample.get("scheduler") and record.get("calculation_id")
        and (record.get("scheduler_identity") or {}).get("job_id") == jobs[0]
        and record.get("lifecycle_stage") in {"completed", "failed", "timeout", "cancelled", "out_of_memory", "node_fail"}
    )


def _overview_result_step(record: dict[str, Any], scheduler: dict[str, Any]) -> str | None:
    """Use the stored continuation, not an allocation state alone. Never authorize execution."""
    if not record.get("calculation_id") or record.get("submission_uncertain") or record.get("scheduler_exit_conflicts"):
        return None
    if (record.get("context") or {}).get("backend") == "local":
        if (not record.get("local_run_id") or record.get("local_terminal_confirmed") is not True
                or record.get("local_process_status") != "completed"):
            return None
    else:
        jobs = record.get("job_ids") or []
        if not jobs or record.get("scheduler_terminal_confirmed") is not True:
            return None
        if _accounted_terminal(record):
            if record["lifecycle_stage"] != "completed":
                return None
        elif len(jobs) == 1:
            from .remote_slurm_monitor import confirmed_slurm_state

            sample = record.get("last_observation") or {}
            job = str(jobs[0])
            raw = (sample.get("scheduler") or {}).get("jobs", {}).get("lookup_by_job", {}).get(job) or {}
            if (scheduler.get("query_status") != "available" or confirmed_slurm_state(raw) != "COMPLETED"
                    or str(raw.get("JobId") or raw.get("JobID") or job) != job
                    or ("job_ids" in sample and sample["job_ids"] != jobs)):
                return None
        else:
            members = scheduler.get("members") or []
            if len(members) != len(jobs) or not all(
                item.get("observation") == "confirmed" and item.get("state") == "COMPLETED" for item in members
            ):
                return None

    from .project_task_store import task_recovery_card
    from .task_record_storage import incomplete_collection_names

    # Do not supply a filesystem root: this projection needs neither prepared input
    # freshness probes nor a runnable next_call. Keep the bound project digest.
    partial = incomplete_collection_names(record)
    if record.get("analysis_id") and not partial:
        return None
    step = task_recovery_card({**record, "project_root": None})["next_action"]
    if step == "collect":
        if partial:
            return "collect_missing"
        if not record.get("output_identity"):
            return "collect"
    if (step == "analyze" and not partial and record.get("output_origin") == "collected"
            and record.get("output_identity")):
        return "analyze"
    if step == "review" and record.get("action") == "collect" and record.get("status") == "blocked":
        return "review_collection"
    return None


def _task_overview_row(payload: dict[str, Any], recorded_at: str, monitor_seconds: float) -> dict[str, Any] | None:
    """Keep the response small; no input, output, parser-array or log hydration."""
    raw_record = payload.get("record")
    record = raw_record if isinstance(raw_record, dict) else payload
    task_id = record.get("task_id") or payload.get("task_id")
    if not task_id:
        return None
    context = record.get("context") or {}
    observation = record.get("last_observation") or {}
    jobs = record.get("job_ids") or []
    first = str(jobs[0]) if jobs else None
    snapshot = (observation.get("scheduler") or {}).get("jobs") or {}
    raw_job = (snapshot.get("lookup_by_job") or {}).get(first) or {}
    resources = (observation.get("scheduler_resources") or record.get("scheduler_resources") or {}).get(first) or {}
    times = resources.get("time") or {}
    observed_at = observation.get("observed_at")
    attempt = record.get("last_observation_attempt") or {}
    failed = (
        attempt.get("status") in {"unknown", "blocked", "error"}
        and (observation.get("scheduler_identity_verified") is True or not raw_job)
    )
    stale = failed or observation_is_stale(observed_at, monitor_seconds)
    stage = record.get("lifecycle_stage") or record.get("stage") or record.get("status") or "unknown"
    state = raw_job.get("JobState") or "Not provided"
    provenance = {}
    if len(jobs) == 1 and raw_job:
        # Match the project task list: display legacy observations but don't
        # silently count another attempt's state as the current task's.
        error = (snapshot.get("errors_by_job") or {}).get(first)
        verified = observation.get("scheduler_identity_verified") is True and not error
        provenance["query_status"] = "unverified" if not verified else "failed" if failed else "available"
    members = scheduler_member_fields(jobs, observation)
    step = _overview_result_step(record, {**provenance, **members})
    conflicts = record.get("scheduler_exit_conflicts") or {}
    exits = {str(job): {key: conflicts[str(job)].get(key) for key in ("reason", "exit_code")}
             for job in jobs if isinstance(conflicts.get(str(job)), dict)}
    return {"task_id": str(task_id), "title": context.get("display_name") or str(task_id),
            **({"result_step": step} if step else {}),
            **({"scheduler_exit_conflicts": exits} if exits else {}),
            **({"accounting_stage": stage} if _accounted_terminal(record) else {}),
            **endpoint_fields(record), **_overview_review(record),
            "engine": context.get("engine") or record.get("engine"), "backend": context.get("backend"),
            "target": context.get("target"), "task_family": context.get("task_family"),
            "status": record.get("status") or stage, "stage": stage, "task_phase": stage,
            "job_ids": jobs, "job_id": first, "input_revision": record.get("input_revision"),
            **({key: record[key] for key in ("local_run_id", "local_process_status", "local_terminal_confirmed")
                if key in record} if context.get("backend") == "local" else {}),
            "calculation_id": record.get("calculation_id") or payload.get("calculation_id"),
            "updated_at": recorded_at, "observed_at": observed_at, "stale": stale,
            "state_source": "recorded_task_authority", "recorded_state": stage,
            "submission_uncertain": bool(record.get("submission_uncertain")),
            "scientific_qualification_passed": record.get("scientific_qualification_passed") is True,
            "scientific_qualification": record.get("qualification_ceiling") or "not_qualified",
            "blockers": list(record.get("blockers") or []),
            "scheduler": {"state": state, "job_id": first, "cluster": context.get("target"),
                **provenance, **members,
                "observed_at": observed_at, "stale": stale, "source": "recorded_observation",
                "partition": raw_job.get("Partition") or "Not provided", "nodes": raw_job.get("NodeList") or "Not provided",
                "requested": resources.get("requested") or context.get("resources") or "Not provided",
                "allocated": resources.get("allocated") or "Not provided",
                "observed_usage": resources.get("observed_usage") or "Not provided",
                "elapsed": times.get("elapsed") or "Not provided", "submit_time": times.get("submit_utc"),
                "start_time": times.get("start_utc"), "end_time": times.get("end_utc"),
                "time_limit": times.get("time_limit") or "Not provided", "reason": raw_job.get("Reason") or "Not provided",
                "exit_code": raw_job.get("ExitCode") or "Not provided"}}


def _authority_task_entries(store: DurableStateStorePort, prefix: str, limit: int) -> Iterator[Any]:
    reader = getattr(store, "read_scope_page", None)
    if reader is None:
        yield from cast(Any, store).read_scope(TASK_SCOPE, entity_prefix=prefix, limit=limit)
        return
    after, count = prefix, 0
    while True:
        page = reader(TASK_SCOPE, after_entity_id=after, limit=500)
        if not page:
            return
        for record in page:
            identifier = record.key.entity_id
            if not identifier.startswith(prefix):
                return
            if identifier <= after:
                raise ValueError("task_authority_page_invalid")
            if count >= limit:
                raise ValueError("project_task_overview_truncated_at_" + str(limit))
            yield record
            after = identifier
            count += 1
        if len(page) < 500:
            return


def sse_encode(event: dict[str, Any]) -> str:
    return f"id: {event['id']}\nevent: {event['event']}\ndata: {json.dumps(event['data'], ensure_ascii=False)}\n\n"
