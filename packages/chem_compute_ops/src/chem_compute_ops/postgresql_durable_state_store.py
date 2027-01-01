"""PostgreSQL implementation of the durable state store used by project task records.

Same contract and semantics as ``SqliteDurableStateStore``: one current row per
key, an immutable revision history, and optimistic compare-and-set. It is selected
for the project MCP path when ``CHEM_COMPUTE_TASK_AUTHORITY_DSN`` is configured.

Credentials never appear in the DSN: the password comes from the standard libpq
``PGPASSFILE`` (or ``~/.pgpass``), so nothing secret is logged or stored here.
"""

from __future__ import annotations

import json
import os
import re
import threading
from contextlib import contextmanager
from datetime import datetime
from typing import Any
from urllib.parse import urlsplit

from chem_compute_core._postgresql_connections import lock_schema_initialization
from chem_compute_core.durable_state import (
    DurableStateHistoryLimitExceeded,
    DurableStateKey,
    DurableStateRecord,
    DurableStateWriteReceipt,
    DurableStateWriteRequest,
    DurableStateWriteStatus,
)
from pydantic import ValidationError

from chem_compute_ops.sqlite_durable_state_store import (
    DurableStateIntegrityError,
    _apply_with_binding,
    _payload_json_and_sha256,
    _validate_recent_page,
)
from chem_compute_ops.task_record_storage import DB_SCHEMA

_SCHEMA_RE = re.compile(r"[a-z_][a-z0-9_]{0,62}")
_CONNECTION_POOL_LIMIT = 8
_CONNECTION_POOL_LOCK = threading.Lock()
_CONNECTION_POOLS: dict[tuple[int, str, int], Any] = {}
_FORKED_CONNECTION_POOLS: list[dict[tuple[int, str, int], Any]] = []


def _reset_pool_after_fork() -> None:
    global _CONNECTION_POOLS, _CONNECTION_POOL_LOCK
    # Keep inherited pools alive in the child without touching parent sessions.
    _FORKED_CONNECTION_POOLS.append(_CONNECTION_POOLS)
    _CONNECTION_POOLS = {}
    _CONNECTION_POOL_LOCK = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_pool_after_fork)


def _pool_for(store: PostgresqlDurableStateStore) -> Any:
    key = (os.getpid(), store.dsn, store.connect_timeout)
    with _CONNECTION_POOL_LOCK:
        pool = _CONNECTION_POOLS.get(key)
        if pool is None:
            pool_module = _psycopg_pool()
            pool = pool_module.ConnectionPool(
                conninfo=store.dsn,
                min_size=0,
                max_size=_CONNECTION_POOL_LIMIT,
                timeout=store.connect_timeout,
                check=pool_module.ConnectionPool.check_connection,
                kwargs={
                    "application_name": "chem-compute-durable-state",
                    "connect_timeout": store.connect_timeout,
                },
                open=True,
            )
            _CONNECTION_POOLS[key] = pool
    return pool

def validate_durable_state_dsn(dsn: str) -> str:
    """Accept only a credential-free postgresql:// DSN."""

    parts = urlsplit(dsn)
    if parts.scheme not in {"postgresql", "postgres"} or not parts.hostname or not parts.path:
        raise ValueError("durable_state_dsn_invalid")
    if parts.password:
        raise ValueError("durable_state_dsn_must_not_embed_password")
    if "password" in parts.query.lower():
        raise ValueError("durable_state_dsn_must_not_embed_password")
    return dsn


class PostgresqlDurableStateStore:
    def __init__(
        self,
        *,
        dsn: str,
        schema: str = DB_SCHEMA,
        read_only: bool = False,
        connect_timeout: int = 10,
    ) -> None:
        if not _SCHEMA_RE.fullmatch(schema):
            raise ValueError("durable_state_schema_invalid")
        self.dsn = validate_durable_state_dsn(dsn)
        self.schema = schema
        self.read_only = read_only
        self.connect_timeout = connect_timeout
        if not read_only:
            self._initialize()

    # -- public API (matches SqliteDurableStateStore) ---------------------------

    def read(self, key: DurableStateKey) -> DurableStateRecord | None:
        checked = DurableStateKey.model_validate(key.model_dump(mode="python"))
        row = self._fetchone(
            f"select scope, entity_id, schema_ref, revision, payload_json, payload_sha256, "
            f"recorded_at from {self.schema}.durable_state_records "
            "where scope = %s and entity_id = %s",
            (checked.scope, checked.entity_id),
        )
        return None if row is None else _record_from_row(row, expected_key=checked)

    def read_scope(
        self, scope: str, *, entity_prefix: str | None = None, limit: int = 1000
    ) -> list[DurableStateRecord]:
        if not isinstance(scope, str) or not scope.strip():
            raise ValueError("durable state scope must be non-empty")
        if type(limit) is not int or limit < 1 or limit > 10_000:
            raise ValueError("durable state scope limit invalid")
        if entity_prefix is not None and not isinstance(entity_prefix, str):
            raise ValueError("durable state scope prefix invalid")
        rows = self._fetchall(
            f"select scope, entity_id, schema_ref, revision, payload_json, payload_sha256, "
            f"recorded_at from {self.schema}.durable_state_records "
            "where scope = %s and (%s::text is null or left(entity_id, length(%s::text)) = %s) "
            "order by entity_id limit %s",
            (scope, entity_prefix, entity_prefix, entity_prefix, limit + 1),
        )
        if len(rows) > limit:
            raise ValueError("durable state scope limit exceeded")
        return [
            _record_from_row(row, expected_key=DurableStateKey(scope=row[0], entity_id=row[1]))
            for row in rows
        ]

    def read_scope_page(
        self, scope: str, *, after_entity_id: str | None = None, limit: int = 500
    ) -> list[DurableStateRecord]:
        """Read a bounded keyset page using the existing authority connection."""
        if not isinstance(scope, str) or not scope.strip():
            raise ValueError("durable state scope must be non-empty")
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("durable state page limit invalid")
        if after_entity_id is not None:
            DurableStateKey(scope=scope, entity_id=after_entity_id)
        rows = self._fetchall(
            f"select scope, entity_id, schema_ref, revision, payload_json, payload_sha256, "
            f"recorded_at from {self.schema}.durable_state_records "
            "where scope = %s and (%s::text is null or entity_id > %s) order by entity_id limit %s",
            (scope, after_entity_id, after_entity_id, limit),
        )
        return [
            _record_from_row(
                row, expected_key=DurableStateKey(scope=str(row[0]), entity_id=str(row[1]))
            )
            for row in rows
        ]

    def read_scope_recent_page(
        self, scope: str, *, entity_prefix: str, payload_equals: dict[str, str] | None = None,
        before: tuple[str, str] | None = None, limit: int = 100,
        entity_ids: list[str] | None = None,
        array_overlap: tuple[str, list[str]] | None = None,
        include_total: bool = True,
    ) -> tuple[list[DurableStateRecord], int]:
        """Filter current state before reading a recent, bounded keyset page.

        With include_total=False, the count describes returned rows only.
        """
        _validate_recent_page(scope, entity_prefix, payload_equals, before, limit, array_overlap)
        conditions = ["scope = %s", "left(entity_id, length(%s)) = %s"]
        parameters: list[object] = [scope, entity_prefix, entity_prefix]
        if entity_ids is not None:
            if not 1 <= len(entity_ids) <= 100:
                raise ValueError("invalid entity selection size")
            conditions.append("entity_id = ANY(%s)")
            parameters.append(entity_ids)
        for field, value in (payload_equals or {}).items():
            # A numeric lookalike must not match a string run ID.
            conditions.append("payload_json::jsonb #> %s::text[] = to_jsonb(%s::text)")
            parameters.extend([field.split("."), value])
        if array_overlap is not None:
            field, values = array_overlap
            conditions.append(
                "jsonb_typeof(payload_json::jsonb -> %s::text) = 'array' "
                "and (payload_json::jsonb -> %s::text) ?| %s::text[]"
            )
            parameters.extend([field, field, values])
        filters = " and ".join(conditions)
        boundary = ""
        if before:
            boundary = "(recorded_at::timestamptz, entity_id) < (%s::timestamptz, %s)"
            parameters.extend(before)
        table = f"{self.schema}.durable_state_records"
        if include_total:
            # One statement, one snapshot. Share only matching keys and
            # timestamps; load payloads for this page. Preserve the unpaged
            # count even when the cursor is past the last record.
            rows = self._fetchall(
                f"""
                WITH matched AS (
                    SELECT entity_id, recorded_at::timestamptz AS recorded_at FROM {table} WHERE {filters}
                ), page AS (
                    SELECT entity_id, recorded_at FROM matched
                    {"WHERE " + boundary if boundary else ""}
                    ORDER BY recorded_at DESC, entity_id DESC LIMIT %s
                )
                SELECT r.scope, r.entity_id, r.schema_ref, r.revision, r.payload_json,
                       r.payload_sha256, r.recorded_at, totals.n
                FROM (SELECT count(*) AS n FROM matched) totals
                LEFT JOIN page p ON true
                LEFT JOIN {table} r ON r.scope = %s AND r.entity_id = p.entity_id
                ORDER BY p.recorded_at DESC, p.entity_id DESC
                """,
                (*parameters, limit, scope),
            )
            total = int(rows[0][-1]) if rows else 0
            if rows and rows[0][0] is None:
                return [], total
        else:
            if boundary:
                filters += " and " + boundary
            rows = self._fetchall(
                "select scope, entity_id, schema_ref, revision, payload_json, payload_sha256, "
                f"recorded_at from {table} where {filters} "
                "order by recorded_at::timestamptz desc, entity_id desc limit %s",
                (*parameters, limit),
            )
            total = len(rows)
        records = [
            _record_from_row(row, expected_key=DurableStateKey(scope=row[0], entity_id=row[1]))
            for row in rows
        ]
        return records, total

    def read_revision(self, key: DurableStateKey, revision: int) -> DurableStateRecord | None:
        checked = DurableStateKey.model_validate(key.model_dump(mode="python"))
        if revision < 1:
            raise ValueError("durable state revision must be positive")
        row = self._fetchone(
            f"select scope, entity_id, schema_ref, revision, payload_json, payload_sha256, "
            f"recorded_at from {self.schema}.durable_state_record_history "
            "where scope = %s and entity_id = %s and revision = %s",
            (checked.scope, checked.entity_id, revision),
        )
        return None if row is None else _record_from_row(row, expected_key=checked)

    def compare_and_set(
        self,
        request: DurableStateWriteRequest,
        *,
        binding: DurableStateWriteRequest | None = None,
        retain_history: bool = True,
        history_payload: dict[str, object] | None = None,
    ) -> DurableStateWriteReceipt:
        if self.read_only:
            raise DurableStateIntegrityError("durable state store is read-only")
        checked = DurableStateWriteRequest.model_validate(request.model_dump(mode="python"))
        psycopg = _psycopg()

        def apply(
            checked: DurableStateWriteRequest,
            retain_history: bool,
            history_payload: dict[str, object] | None,
        ) -> DurableStateWriteReceipt:
            select_current = (
                "select scope, entity_id, schema_ref, revision, payload_json, "
                f"payload_sha256, recorded_at from {self.schema}.durable_state_records "
                "where scope = %s and entity_id = %s for update"
            )
            parameters = (checked.key.scope, checked.key.entity_id)
            cursor.execute(select_current, parameters)
            row = cursor.fetchone()
            current = None if row is None else _record_from_row(row, expected_key=checked.key)
            payload_json, requested_sha256 = _payload_json_and_sha256(checked.payload)
            outcome = _existing_outcome(current, checked, requested_sha256)
            if outcome is not None:
                return outcome
            current_revision = 0 if current is None else current.revision
            record = DurableStateRecord(
                key=checked.key,
                schema_ref=checked.schema_ref,
                revision=current_revision + 1,
                payload=checked.payload,
                payload_sha256=requested_sha256,
                recorded_at=checked.recorded_at,
            )
            values = (
                record.key.scope,
                record.key.entity_id,
                record.schema_ref,
                record.revision,
                payload_json,
                record.payload_sha256,
                record.recorded_at.isoformat(),
            )
            if current is None:
                # An absent key has no row to lock. Reread a concurrent
                # winner before classifying this attempt as a replay/conflict.
                cursor.execute(
                    f"insert into {self.schema}.durable_state_records "
                    "(scope, entity_id, schema_ref, revision, payload_json, "
                    "payload_sha256, recorded_at) values (%s,%s,%s,%s,%s,%s,%s) "
                    "on conflict (scope, entity_id) do nothing",
                    values,
                )
                if cursor.rowcount != 1:
                    cursor.execute(select_current, parameters)
                    winner = cursor.fetchone()
                    if winner is None:
                        raise DurableStateIntegrityError("durable state winner unavailable")
                    outcome = _existing_outcome(
                        _record_from_row(winner, expected_key=checked.key), checked, requested_sha256,
                    )
                    if outcome is None:
                        raise DurableStateIntegrityError("durable state winner revision invalid")
                    return outcome
                status = DurableStateWriteStatus.CREATED
            else:
                cursor.execute(
                    f"update {self.schema}.durable_state_records set schema_ref = %s, "
                    "revision = %s, payload_json = %s, payload_sha256 = %s, "
                    "recorded_at = %s where scope = %s and entity_id = %s "
                    "and revision = %s",
                    (*values[2:], record.key.scope, record.key.entity_id, current_revision),
                )
                if cursor.rowcount != 1:
                    raise DurableStateIntegrityError(
                        "durable state compare-and-set lost its row lock"
                    )
                status = DurableStateWriteStatus.UPDATED
            if retain_history:
                history_json, history_sha256 = payload_json, record.payload_sha256
                if history_payload is not None:
                    history = DurableStateRecord.issue(
                        key=record.key, schema_ref=record.schema_ref, revision=record.revision,
                        payload=history_payload, recorded_at=record.recorded_at,
                    )
                    history_json, history_sha256 = _payload_json_and_sha256(history.payload)
                cursor.execute(
                    f"insert into {self.schema}.durable_state_record_history "
                    "(scope, entity_id, schema_ref, revision, payload_json, "
                    "payload_sha256, recorded_at) values (%s,%s,%s,%s,%s,%s,%s)",
                    (*values[:4], history_json, history_sha256, values[6]),
                )
                if cursor.rowcount != 1:
                    raise DurableStateIntegrityError("durable state history was not recorded")
            return DurableStateWriteReceipt(
                status=status, current_revision=record.revision, record=record
            )

        try:
            with (
                self._connect() as connection,
                connection.transaction(),
                connection.cursor() as cursor,
            ):
                return _apply_with_binding(apply, checked, retain_history, history_payload, binding)
        except DurableStateIntegrityError as exc:
            if str(exc) == "durable state database connection closed":
                raise DurableStateIntegrityError("durable state write integrity failure") from exc
            raise
        except (psycopg.Error, ValidationError, TypeError, ValueError) as exc:
            raise DurableStateIntegrityError("durable state write integrity failure") from exc

    def read_task_event_page(
        self, scope: str, *, entity_prefix: str, start_ns: int, end_ns: int,
        before: tuple[int, str], limit: int,
    ) -> list[tuple[str, int, str]]:
        """Locate retained result events, not last writes. The caller replays verified deltas."""
        _validate_recent_page(scope, entity_prefix, None, None, limit)
        return self._fetchall(
            f"""
            with events as (
                select entity_id,
                       coalesce(payload_json::jsonb ->> 'recorded_at_ns',
                                payload_json::jsonb ->> 'event_recorded_at_ns')::bigint as stamp,
                       payload_json::jsonb ->> 'event_id' as event_id
                  from {self.schema}.durable_state_record_history
                 where scope = %s and left(entity_id, length(%s)) = %s
                   and payload_json::jsonb ->> 'action' in ('collect', 'analyze')
            )
            select entity_id, stamp, event_id from events
             where stamp >= %s and stamp < %s and (stamp, entity_id) < (%s, %s)
             order by stamp desc, entity_id desc limit %s
            """,
            (scope, entity_prefix, entity_prefix, start_ns, end_ns, *before, limit),
        )

    def read_history(
        self, key: DurableStateKey, *, limit: int = 10_000
    ) -> list[DurableStateRecord]:
        """Read retained events in revision order; current-only updates leave gaps."""
        if type(limit) is not int or not 1 <= limit <= 100_000:
            raise ValueError("durable state history limit invalid")
        rows = self._fetchall(
            f"select scope, entity_id, schema_ref, revision, payload_json, payload_sha256, "
            f"recorded_at from {self.schema}.durable_state_record_history "
            "where scope = %s and entity_id = %s order by revision limit %s",
            (key.scope, key.entity_id, limit + 1),
        )
        if len(rows) > limit:
            raise DurableStateHistoryLimitExceeded("durable state history limit exceeded")
        return [_record_from_row(row, expected_key=key) for row in rows]

    # -- internals -------------------------------------------------------------

    def _tables_present(self, connection: Any) -> bool:
        (present,) = connection.execute(
            "select count(*) from pg_catalog.pg_class "
            "where relnamespace = (select oid from pg_catalog.pg_namespace where nspname = %s) "
            "and relname in ('durable_state_records', 'durable_state_record_history') "
            "and relkind in ('r', 'p')",
            (self.schema,),
        ).fetchone()
        if present == 1:
            raise DurableStateIntegrityError("durable state tables incomplete")
        return present == 2

    def _initialize(self) -> None:
        psycopg = _psycopg()
        statements = [
            f"create schema if not exists {self.schema}",
            f"""create table if not exists {self.schema}.durable_state_records (
                scope text not null, entity_id text not null, schema_ref text not null,
                revision integer not null check (revision >= 1), payload_json text not null,
                payload_sha256 text not null, recorded_at text not null,
                primary key (scope, entity_id))""",
            f"""create table if not exists {self.schema}.durable_state_record_history (
                scope text not null, entity_id text not null, schema_ref text not null,
                revision integer not null check (revision >= 1), payload_json text not null,
                payload_sha256 text not null, recorded_at text not null,
                primary key (scope, entity_id, revision))""",
        ]
        try:
            with self._connect() as connection, connection.transaction():
                # Warm project opens need neither DDL nor an advisory lock.
                if self._tables_present(connection):
                    return
                lock_schema_initialization(connection, self.schema)
                # A peer may have committed the whole schema while we waited.
                if self._tables_present(connection):
                    return
                for statement in statements:
                    connection.execute(statement)
        except psycopg.Error as exc:
            raise DurableStateIntegrityError(
                "durable state database initialization failed"
            ) from exc

    @contextmanager
    def _connect(self) -> Any:
        pool_module = _psycopg_pool()
        try:
            with _pool_for(self).connection(timeout=self.connect_timeout) as connection:
                yield connection
        except pool_module.PoolTimeout as exc:
            raise DurableStateIntegrityError("durable state database pool timeout") from exc

    def _fetchone(self, query: str, params: tuple[object, ...]) -> tuple[Any, ...] | None:
        rows = self._fetchall(query, params)
        return rows[0] if rows else None

    def _fetchall(self, query: str, params: tuple[object, ...]) -> list[tuple[Any, ...]]:
        psycopg = _psycopg()
        try:
            with self._connect() as connection, connection.transaction():
                if self.read_only:
                    connection.execute("set transaction read only")
                return list(connection.execute(query, params).fetchall())
        except psycopg.errors.UndefinedTable as exc:
            # Only an uninitialized read-only store can safely report no rows.
            # A missing half of a previously written pair must not reset a task.
            if self.read_only:
                try:
                    with self._connect() as connection, connection.transaction():
                        connection.execute("set transaction read only")
                        if not self._tables_present(connection):
                            return []
                        # Initialization committed between the failed lookup
                        # and this probe. Retry only this read, once.
                        return list(connection.execute(query, params).fetchall())
                except psycopg.Error as probe_error:
                    raise DurableStateIntegrityError("durable state read failed") from probe_error
            raise DurableStateIntegrityError("durable state tables incomplete") from exc
        except psycopg.Error as exc:
            raise DurableStateIntegrityError("durable state read failed") from exc


def _psycopg() -> Any:
    try:
        import psycopg
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise DurableStateIntegrityError("psycopg is required for PostgreSQL state") from exc
    return psycopg


def _psycopg_pool() -> Any:
    try:
        import psycopg_pool
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise DurableStateIntegrityError("psycopg-pool is required for PostgreSQL state") from exc
    return psycopg_pool


def _existing_outcome(
    current: DurableStateRecord | None, request: DurableStateWriteRequest, digest: str,
) -> DurableStateWriteReceipt | None:
    if current is not None and current.schema_ref == request.schema_ref and current.payload_sha256 == digest:
        return DurableStateWriteReceipt(
            status=DurableStateWriteStatus.IDEMPOTENT_REPLAY,
            current_revision=current.revision,
            record=current,
        )
    current_revision = current.revision if current else 0
    if current_revision == request.expected_revision:
        return None
    return DurableStateWriteReceipt(
        status=DurableStateWriteStatus.CONFLICT,
        current_revision=current_revision,
        record=current,
        blockers=("revision_conflict",),
    )


def _record_from_row(row: tuple[Any, ...], *, expected_key: DurableStateKey) -> DurableStateRecord:
    try:
        key = DurableStateKey(scope=str(row[0]), entity_id=str(row[1]))
        if key != expected_key:
            raise ValueError("durable state row key mismatch")
        payload = json.loads(str(row[4]))
        if not isinstance(payload, dict):
            raise ValueError("durable state payload must be an object")
        return DurableStateRecord(
            key=key,
            schema_ref=str(row[2]),
            revision=int(row[3]),
            payload=payload,
            payload_sha256=str(row[5]),
            recorded_at=datetime.fromisoformat(str(row[6])),
        )
    except (json.JSONDecodeError, ValidationError, TypeError, ValueError) as exc:
        raise DurableStateIntegrityError("durable state record integrity check failed") from exc


__all__ = ["PostgresqlDurableStateStore", "validate_durable_state_dsn"]
