"""Monitor persistence in the existing task database; legacy files remain readable."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path

from chem_compute_core.durable_state import DurableStateKey, DurableStateWriteRequest
from chem_compute_ops.sqlite_durable_state_store import DurableStateIntegrityError
from chem_compute_ops.task_record_storage import DB_SCHEMA, TASK_DIRECTORY

SCOPE = "background_monitor"
REGISTRY_SCOPE = "background_monitor_registry"


def authority_backend() -> str:
    """Expose the selected store type without disclosing any connection details."""
    return "postgresql" if (os.environ.get("CHEM_COMPUTE_TASK_AUTHORITY_DSN") or "").strip() else "sqlite"


def lookup_hint(reason: str) -> dict[str, str | bool]:
    if reason in {"monitor_snapshot_missing", "monitor_snapshot_hash_mismatch",
                  "monitor_snapshot_changed_during_read"}:
        return {"calculation_status": "unknown", "retry_submission_permitted": False,
                "next_action": "verify_monitor_binding_and_recheck_existing_jobs"}
    if reason != "monitor_not_found":
        return {}
    return {"monitor_authority": authority_backend(), "next_action": "check_project_evidence_and_authority"}


def database_unavailable(error: DurableStateIntegrityError) -> bool:
    if not os.environ.get("CHEM_COMPUTE_TASK_AUTHORITY_DSN"):
        return False
    from psycopg import OperationalError

    cause = error.__cause__
    if not isinstance(cause, OperationalError):
        return False
    state = cause.sqlstate
    return state is None or state.startswith("08") or state in {"57P01", "57P02", "57P03"}


def _retry_database[**P, T](operation: Callable[P, T]) -> Callable[P, T]:
    @wraps(operation)
    def run(*args: P.args, **kwargs: P.kwargs) -> T:
        for delay in (1, 2, 4):
            try:
                return operation(*args, **kwargs)
            except DurableStateIntegrityError as exc:
                if not database_unavailable(exc):
                    raise
                time.sleep(delay)
        return operation(*args, **kwargs)

    return run


def store(directory: Path, *, read_only: bool = False):
    dsn = (os.environ.get("CHEM_COMPUTE_TASK_AUTHORITY_DSN") or "").strip()
    if dsn:
        from chem_compute_ops.postgresql_durable_state_store import PostgresqlDurableStateStore

        return PostgresqlDurableStateStore(
            dsn=dsn,
            schema=os.environ.get("CHEM_COMPUTE_TASK_AUTHORITY_SCHEMA") or DB_SCHEMA,
            read_only=read_only,
        )
    from chem_compute_ops.sqlite_durable_state_store import SqliteDurableStateStore

    return SqliteDurableStateStore(
        database_path=directory.parent.parent / TASK_DIRECTORY / "authority.sqlite3",
        read_only=read_only,
    )


def prefix(directory: Path) -> str:
    return hashlib.sha256(str(directory.resolve()).encode()).hexdigest() + ":"


def available(directory: Path) -> bool:
    return (
        authority_backend() == "postgresql"
        or (directory.parent.parent / TASK_DIRECTORY / "authority.sqlite3").is_file()
    )


@_retry_database
def read(directory: Path, component: str):
    if available(directory):
        record = store(directory, read_only=True).read(
            DurableStateKey(scope=SCOPE, entity_id=prefix(directory) + component)
        )
        if record is not None:
            return record.payload
    path = directory / component
    if path.is_symlink():
        raise ValueError("monitor_storage_symlink_forbidden")
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def legacy_worker_storage(directory: Path) -> bool:
    """An already-running file-backed worker still needs its stop/ack signals."""
    if not (directory / "state.json").is_file():
        return False
    if not available(directory):
        return True
    return store(directory, read_only=True).read(
        DurableStateKey(scope=SCOPE, entity_id=prefix(directory) + "state.json")
    ) is None


@_retry_database
def write(directory: Path, component: str, payload: dict, *, immutable: bool = False) -> bool:
    backend = store(directory)
    key = DurableStateKey(scope=SCOPE, entity_id=prefix(directory) + component)
    for _ in range(4):
        current = backend.read(key)
        if immutable and current:
            return False
        receipt = backend.compare_and_set(
            DurableStateWriteRequest(
                key=key,
                schema_ref="chem.compute.monitor-storage.v1",
                expected_revision=current.revision if current else 0,
                payload=payload,
                recorded_at=datetime.now(UTC),
            ),
            retain_history=False,
        )
        if receipt.status.value != "conflict":
            return True
    raise ValueError("monitor_storage_revision_conflict")


@_retry_database
def rows(directory: Path, component: str, *, event_ids: list[str] | None = None) -> list[dict]:
    if event_ids == [] or not available(directory):
        return []
    backend = store(directory, read_only=True)
    entity_prefix = prefix(directory) + component
    keys = [entity_prefix + key for key in event_ids] if event_ids else None
    results = []
    before = None
    while True:
        page, _ = backend.read_scope_recent_page(
            SCOPE, entity_prefix=entity_prefix, entity_ids=keys,
            limit=1000, before=before, include_total=False,
        )
        results.extend(item.payload for item in page)
        if len(page) < 1000:
            return results
        last = page[-1]
        before = (last.recorded_at.isoformat(), last.key.entity_id)


@_retry_database
def registry(directory: Path, payload: dict) -> None:
    backend = store(directory)
    key = DurableStateKey(scope=REGISTRY_SCOPE, entity_id=prefix(directory).rstrip(":"))
    current = backend.read(key)
    backend.compare_and_set(
        DurableStateWriteRequest(
            key=key,
            schema_ref="chem.compute.monitor-registry.v1",
            expected_revision=current.revision if current else 0,
            payload=payload,
            recorded_at=datetime.now(UTC),
        ),
        retain_history=False,
    )


@_retry_database
def registered_directories(root: Path) -> list[Path]:
    directory = root / "background-monitors" / "_lookup"
    if not available(directory):
        return []
    backend = store(directory, read_only=True)
    results = []
    after = None
    while True:
        records = backend.read_scope_page(REGISTRY_SCOPE, after_entity_id=after, limit=1000)
        for item in records:
            raw = item.payload.get("monitor_dir")
            if isinstance(raw, str):
                path = Path(raw)
                if path.is_relative_to(root) and ".." not in path.parts:
                    results.append(path)
        if len(records) < 1000:
            return results
        after = records[-1].key.entity_id
