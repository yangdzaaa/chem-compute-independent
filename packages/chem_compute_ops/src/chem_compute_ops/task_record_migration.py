"""Idempotent import and verified reads of legacy local task documents."""

from __future__ import annotations

import base64
import hashlib
import json
import zlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

from chem_compute_core.durable_state import DurableStateKey, DurableStateWriteRequest

from chem_compute_ops.task_record_storage import (
    IMPORTED_BLOB_SCOPE,
    IMPORTED_EVENT_SCOPE,
    IMPORTED_FILE_SCOPE,
    parse_task_record_ref,
    task_event,
)

FILE_SCOPE = IMPORTED_FILE_SCOPE
BLOB_SCOPE = IMPORTED_BLOB_SCOPE


def _file_key(project_root: str, path: str) -> DurableStateKey:
    project = hashlib.sha256(project_root.encode()).hexdigest()
    identity = hashlib.sha256(path.encode()).hexdigest()
    return DurableStateKey(scope=FILE_SCOPE, entity_id=project + ":" + identity)


def _put(backend: Any, key: Any, payload: dict[str, Any]) -> Any:
    current = backend.read(key)
    if current and current.payload == payload:
        return False
    receipt = backend.compare_and_set(
        DurableStateWriteRequest(
            key=key,
            schema_ref="chem.compute.legacy-document.v1",
            expected_revision=current.revision if current else 0,
            payload=payload,
            recorded_at=datetime.now(UTC),
        ),
        retain_history=False,
    )
    if receipt.status.value == "conflict":
        raise ValueError("legacy_import_revision_conflict")
    return True


def import_document(
    arguments: dict[str, Any], path: Path, *, task_ids: list[str] | None = None,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Retain original bytes once per hash, plus path/time/task associations."""
    from chem_compute_ops.project_authorization import configured_authorization_context
    from chem_compute_ops.project_task_store import _task_authority_store

    project = str(Path(configured_authorization_context(arguments)["project_root"]).resolve())
    if path.is_symlink() or not path.is_file():
        raise ValueError("legacy_document_not_regular")
    before = path.stat()
    raw = path.read_bytes()
    if path.stat().st_mtime_ns != before.st_mtime_ns:
        raise ValueError("legacy_document_changed_during_import")
    # Accept only actual JSON/JSONL records. Calculation files are never imported here.
    if path.suffix == ".jsonl":
        for line in raw.decode("utf-8-sig").splitlines():
            if line.strip():
                json.loads(line)
    else:
        json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("legacy_document_changed_during_import")
    backend = _task_authority_store(arguments)
    _put(
        backend,
        DurableStateKey(scope=BLOB_SCOPE, entity_id=digest),
        {
            "sha256": digest,
            "bytes": len(raw),
            "encoding": "zlib+base64",
            "content": base64.b64encode(zlib.compress(raw, level=9)).decode("ascii"),
        },
    )
    key = _file_key(project, str(path.absolute()))
    payload = {
        "project_root": project,
        "path": str(path.absolute()),
        "sha256": digest,
        "bytes": len(raw),
        "mtime_ns": before.st_mtime_ns,
        "allocated_bytes": before.st_blocks * 512,
        "task_ids": sorted(set(task_ids or [])),
    }
    changed = _put(backend, key, payload)
    verified = read_imported_document(arguments, str(path.absolute()))
    if verified != raw:
        raise ValueError("legacy_import_readback_mismatch")
    return {
        **payload,
        "record_ref": "chem-file://" + key.entity_id.replace(":", "/"),
        "imported": changed,
    }


def read_imported_document(arguments: dict[str, Any], reference: str) -> bytes:
    from chem_compute_ops.project_authorization import configured_authorization_context
    from chem_compute_ops.project_task_store import _task_authority_store

    project = str(Path(configured_authorization_context(arguments)["project_root"]).resolve())
    if reference.startswith("chem-file://"):
        entity_id = reference.removeprefix("chem-file://").replace("/", ":")
        if entity_id.split(":", 1)[0] != hashlib.sha256(project.encode()).hexdigest():
            raise ValueError("legacy_document_project_mismatch")
        key = DurableStateKey(scope=FILE_SCOPE, entity_id=entity_id)
    else:
        path = str(Path(project) / reference)
        key = _file_key(project, path)
    backend = _task_authority_store(arguments, read_only=True)
    source = backend.read(key)
    if source is None and not reference.startswith("chem-file://"):
        prefix = hashlib.sha256(project.encode()).hexdigest() + ":"
        source = next((row for row in backend.read_scope(FILE_SCOPE, entity_prefix=prefix, limit=10_000)
                       if row.payload.get("current_path") == path), None)
    if source is None:
        raise ValueError("legacy_document_missing")
    blob = backend.read(DurableStateKey(scope=BLOB_SCOPE, entity_id=source.payload["sha256"]))
    if blob is None:
        raise ValueError("legacy_document_blob_missing")
    raw = zlib.decompress(base64.b64decode(blob.payload["content"], validate=True))
    if (
        len(raw) != source.payload["bytes"]
        or hashlib.sha256(raw).hexdigest() != source.payload["sha256"]
    ):
        raise ValueError("legacy_document_integrity")
    return raw


def related_documents(arguments: dict[str, Any]) -> list[dict[str, Any]]:
    """References to migrated session evidence associated with the same task."""
    from chem_compute_ops.project_authorization import configured_authorization_context
    from chem_compute_ops.project_task_store import _task_authority_store

    project = str(Path(configured_authorization_context(arguments)["project_root"]).resolve())
    prefix = hashlib.sha256(project.encode()).hexdigest() + ":"
    return [
        {
            "record_ref": "chem-file://" + row.key.entity_id.replace(":", "/"),
            **{key: row.payload[key] for key in ("path", "sha256", "bytes")},
            **({"path": row.payload["current_path"], "original_path": row.payload["path"]}
               if row.payload.get("current_path") else {}),
        }
        for row in _task_authority_store(arguments, read_only=True).read_scope(
            FILE_SCOPE, entity_prefix=prefix, limit=10_000
        )
        if arguments.get("task_id") in row.payload.get("task_ids", [])
    ]


class LegacySelection(NamedTuple):
    path: Path
    task_id: str | None
    sha256: str
    document_only: bool = False


def preflight_legacy_documents(
    arguments: dict[str, Any], paths: list[Path],
) -> list[LegacySelection]:
    """Validate the entire selection before publishing any event under a task key."""
    from chem_compute_ops.project_task_store import (
        _read_task_record,
        _task_authority_available,
        _task_authority_key,
        _task_authority_store,
        _task_history_records,
        task_directory,
    )

    project = Path(arguments["project_root"]).resolve()
    root_digest = hashlib.sha256(str(project).encode()).hexdigest()
    backend = _task_authority_store(arguments, read_only=True) if _task_authority_available(arguments) else None
    events: dict[tuple[str, str], str] = {}
    planned: list[LegacySelection] = []
    history_checks: dict[str, dict[str, list[int]]] = {}
    for path in dict.fromkeys(paths):
        if path.is_symlink() or not path.is_file():
            raise ValueError("legacy_document_not_regular")
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        saved = backend.read(_file_key(str(project), str(path.absolute()))) if backend else None
        if saved and saved.payload["sha256"] != digest:
            raise ValueError("legacy_import_revision_conflict")
        text = raw.decode("utf-8-sig")
        document = None
        if path.suffix == ".jsonl":
            for line in text.splitlines():
                if line.strip():
                    json.loads(line)
        else:
            document = json.loads(text)
        if not isinstance(document, dict) or document.get("version") != "chem.compute.task.v1":
            planned.append(LegacySelection(path, None, digest, True))
            continue
        record = _read_task_record(path, project, expected_sha256=digest)
        task = record.get("task_id")
        event = record.get("event_id")
        stamp = record.get("recorded_at_ns")
        if (not isinstance(task, str) or not task or not isinstance(event, str) or "/" in task or "/" in event
                or not event or arguments.get("task_id") not in (None, task)
                or type(stamp) is not int or stamp <= 0
                or not isinstance(record.get("action"), str) or not isinstance(record.get("status"), str)
                or not isinstance(record.get("context", {}), dict) or not isinstance(record.get("job_ids", []), list)
                or record.get("project_root_sha256", root_digest) != root_digest):
            raise ValueError("task_authority_event_identity_invalid")
        task_directory(arguments, task_id=task)
        parse_task_record_ref(f"chem-task://{root_digest}/{task}/{event}", str(project))
        if events.setdefault((task, event), digest) != digest:
            raise ValueError("legacy_import_revision_conflict")
        if backend:
            key = _task_authority_key({**arguments, "task_id": task})
            prior = backend.read(DurableStateKey(scope=IMPORTED_EVENT_SCOPE, entity_id=key.entity_id + ":" + event))
            if prior and prior.payload["source_sha256"] != digest:
                raise ValueError("legacy_import_revision_conflict")
            current = backend.read(key)
            if current and current.payload.get("event_id") == event:
                expected = current.payload.get("event_sha256")
                if (expected and expected != digest) or (not expected and current.payload.get("record") != record):
                    raise ValueError("legacy_import_revision_conflict")
            if current and not prior:
                history_checks.setdefault(task, {}).setdefault(event, []).append(len(planned))
        planned.append(LegacySelection(path, task, digest))

    # Legacy event pointers are consulted before native deltas. A stale export
    # must never take over an already-issued chem-task:// revision.
    for task, checks in history_checks.items():
        for native in _task_history_records({**arguments, "task_id": task}, set(checks), project, retained_only=True):
            indices = checks[native["event_id"]]
            item = planned[indices[0]]
            exported = _read_task_record(item.path, project, expected_sha256=item.sha256)
            # Compare the fields native history retains, excluding poll counters.
            if task_event(exported, native)["changes"]:
                raise ValueError("legacy_import_revision_conflict")
            for index in indices:
                planned[index] = planned[index]._replace(document_only=True)
    return planned


def import_task_events(
    arguments: dict[str, Any], paths: list[Path], *, expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Preserve original event IDs/times/hashes and upgrade the current task atomically."""
    from chem_compute_ops.project_authorization import configured_authorization_context
    from chem_compute_ops.project_task_store import (
        TASK_AUTHORITY_SCHEMA,
        _authority_payload,
        _authority_recorded_at,
        _read_task_record,
        _task_authority_key,
        _task_authority_store,
    )

    project = Path(configured_authorization_context(arguments)["project_root"]).resolve()
    backend = _task_authority_store(arguments)
    key = _task_authority_key(arguments)
    current = backend.read(key)
    previous: dict[str, Any] = {}
    imported = 0
    receipts = []
    for path in sorted(paths):
        record = _read_task_record(path, project, expected_sha256=expected_sha256)
        digest = expected_sha256 or hashlib.sha256(path.read_bytes()).hexdigest()
        if not arguments.get("task_id") or record.get("task_id") != arguments["task_id"]:
            raise ValueError("task_authority_event_identity_invalid")
        record.setdefault("project_root_sha256", hashlib.sha256(str(project).encode()).hexdigest())
        record["event_sha256"] = digest
        # Legacy archives are immutable independently of the evolving current task.
        receipts.append(import_document(arguments, path, task_ids=[record["task_id"]], expected_sha256=digest))
        event = task_event(record, previous)
        # Preserve older events when a live task already has a newer current record.
        changed = _put(
            backend,
            DurableStateKey(
                scope=IMPORTED_EVENT_SCOPE, entity_id=key.entity_id + ":" + record["event_id"]
            ),
            {
                **event,
                "source_sha256": record["event_sha256"],
                "source_path": str(path),
            },
        )
        imported += int(changed)
        previous = record
    if previous and (
        current is None
        or int(current.payload.get("event_recorded_at_ns") or 0) <= previous["recorded_at_ns"]
    ):
        receipt = backend.compare_and_set(
            DurableStateWriteRequest(
                key=key,
                schema_ref=TASK_AUTHORITY_SCHEMA,
                expected_revision=current.revision if current else 0,
                payload=_authority_payload(previous),
                recorded_at=_authority_recorded_at(previous),
            ),
            retain_history=False,
        )
        if receipt.status.value == "conflict":
            raise ValueError("legacy_task_current_changed")
    return {"task_id": arguments["task_id"], "events": len(paths), "imported": imported, "documents": receipts}
