from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Callable
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from time import sleep
from typing import Any

from chem_compute_core.durable_state import (
    DurableStateBindingConflict,
    DurableStateHistoryLimitExceeded,
    DurableStateKey,
    DurableStateRecord,
    DurableStateWriteReceipt,
    DurableStateWriteRequest,
    DurableStateWriteStatus,
)
from pydantic import ValidationError

_CREATE_TABLE_SQL = """
create table if not exists durable_state_records (
    scope text not null,
    entity_id text not null,
    schema_ref text not null,
    revision integer not null,
    payload_json text not null,
    payload_sha256 text not null,
    recorded_at text not null,
    primary key (scope, entity_id)
)
"""

_CREATE_HISTORY_TABLE_SQL = """
create table if not exists durable_state_record_history (
    scope text not null,
    entity_id text not null,
    schema_ref text not null,
    revision integer not null,
    payload_json text not null,
    payload_sha256 text not null,
    recorded_at text not null,
    primary key (scope, entity_id, revision)
)
"""


class DurableStateIntegrityError(ValueError):
    pass


def _check_existing_tables(connection: sqlite3.Connection) -> None:
    # SQLite publishes the file before the first DDL transaction commits.
    # A fresh database has schema cookie zero. Finish each autocommit probe
    # before sleeping so the writer can take its commit lock. A nonzero
    # cookie with missing tables is damage, not a cold start.
    for attempt in range(12):
        if connection.execute("pragma schema_version").fetchone() != (0,):
            break
        sleep(min(0.001 * 2**attempt, 0.125))
    connection.execute(
        """
        select scope, entity_id, schema_ref, revision, payload_json, payload_sha256, recorded_at
        from durable_state_records
        union all
        select scope, entity_id, schema_ref, revision, payload_json, payload_sha256, recorded_at
        from durable_state_record_history limit 0
        """
    )


def _apply_with_binding(
    apply: Callable[[DurableStateWriteRequest, bool, dict[str, object] | None], DurableStateWriteReceipt],
    request: DurableStateWriteRequest,
    retain_history: bool,
    history_payload: dict[str, object] | None,
    binding: DurableStateWriteRequest | None,
) -> DurableStateWriteReceipt:
    """Both stores hold the primary lock until this transaction exits."""
    result = apply(request, retain_history, history_payload)
    if binding is None or result.status == DurableStateWriteStatus.CONFLICT:
        return result
    checked = DurableStateWriteRequest.model_validate(binding.model_dump(mode="python"))
    if checked.key == request.key or checked.expected_revision != 0:
        raise DurableStateIntegrityError("durable state binding must create a separate key")
    if apply(checked, True, None).status == DurableStateWriteStatus.CONFLICT:
        raise DurableStateBindingConflict("durable state binding already claimed")
    return result


def _ensure_page_index(connection: sqlite3.Connection) -> None:
    # Older authorities may already have a matching index under another name.
    for _, name, _, _, partial in connection.execute("pragma index_list(durable_state_records)"):
        if partial:
            continue
        if name == "durable_state_current_page":
            return
        columns = connection.execute("select name from pragma_index_info(?) order by seqno", (name,))
        if [column for (column,) in columns][:3] == ["scope", "entity_id", "recorded_at"]:
            return
    connection.execute(
        "create index if not exists durable_state_current_page "
        "on durable_state_records(scope, entity_id, recorded_at)"
    )


class SqliteDurableStateStore:
    def __init__(
        self, *, database_path: Path, read_only: bool = False, initialize: bool = True
    ) -> None:
        path = Path(database_path)
        if not path.is_absolute():
            raise ValueError("durable state database path must be absolute")
        self.database_path = path
        self.read_only = read_only
        if read_only or not initialize:
            try:
                with closing(self._connect()) as connection:
                    _check_existing_tables(connection)
            except sqlite3.Error as exc:
                mode = "read-only" if read_only else "existing"
                raise DurableStateIntegrityError(f"durable state {mode} open failed") from exc
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with closing(self._connect(initialize=True)) as connection, connection:
                ready = connection.execute(
                    "select count(*) from sqlite_master where type='table' "
                    "and name in ('durable_state_records', 'durable_state_record_history')"
                ).fetchone()
                if ready == (2,):
                    _ensure_page_index(connection)
                    return
                # Python's sqlite3 does not implicitly start a transaction for
                # DDL. The table and its one-time backfill must commit together.
                connection.execute("begin immediate")
                # Recheck under the write lock. A peer may have finished
                # initialization since the unlocked probe.
                tables = {row[0] for row in connection.execute(
                    "select name from sqlite_master where type='table' "
                    "and name in ('durable_state_records', 'durable_state_record_history')"
                )}
                if "durable_state_record_history" in tables:
                    if "durable_state_records" not in tables:
                        raise DurableStateIntegrityError("durable state tables incomplete")
                    _ensure_page_index(connection)
                    return
                connection.execute(_CREATE_TABLE_SQL)
                connection.execute(_CREATE_HISTORY_TABLE_SQL)
                _ensure_page_index(connection)
                connection.execute(
                    """
                    insert or ignore into durable_state_record_history
                    (scope, entity_id, schema_ref, revision,
                     payload_json, payload_sha256, recorded_at)
                    select scope, entity_id, schema_ref, revision,
                           payload_json, payload_sha256, recorded_at
                    from durable_state_records
                    """
                )
        except sqlite3.Error as exc:
            raise DurableStateIntegrityError(
                "durable state database initialization failed"
            ) from exc

    def read(self, key: DurableStateKey) -> DurableStateRecord | None:
        checked_key = DurableStateKey.model_validate(key.model_dump(mode="python"))
        try:
            with closing(self._connect()) as connection:
                row = connection.execute(
                    """
                    select scope, entity_id, schema_ref, revision,
                           payload_json, payload_sha256, recorded_at
                    from durable_state_records
                    where scope = ? and entity_id = ?
                    """,
                    (checked_key.scope, checked_key.entity_id),
                ).fetchone()
        except sqlite3.Error as exc:
            raise DurableStateIntegrityError("durable state read failed") from exc
        if row is None:
            return None
        return _record_from_row(row, expected_key=checked_key)

    def read_scope(
        self,
        scope: str,
        *,
        entity_prefix: str | None = None,
        limit: int = 1000,
    ) -> list[DurableStateRecord]:
        """Read current records in one scope for projection/recovery rebuilds.

        The method returns only current records, never history, and bounds the
        result so a malformed or unexpectedly large evidence root cannot turn a
        read-only rebuild into an unbounded operation.
        """

        if not isinstance(scope, str) or not scope.strip():
            raise ValueError("durable state scope must be non-empty")
        if type(limit) is not int or limit < 1 or limit > 10_000:
            raise ValueError("durable state scope limit invalid")
        if entity_prefix is not None and not isinstance(entity_prefix, str):
            raise ValueError("durable state scope prefix invalid")
        prefix = entity_prefix
        try:
            with closing(self._connect()) as connection:
                rows = connection.execute(
                    """
                    select scope, entity_id, schema_ref, revision,
                           payload_json, payload_sha256, recorded_at
                    from durable_state_records
                    where scope = ? and (? is null or substr(entity_id, 1, length(?)) = ?)
                    order by entity_id
                    limit ?
                    """,
                    (scope, prefix, prefix, prefix, limit + 1),
                ).fetchall()
        except sqlite3.Error as exc:
            raise DurableStateIntegrityError("durable state scope read failed") from exc
        if len(rows) > limit:
            raise ValueError("durable state scope limit exceeded")
        return [
            _record_from_row(
                row,
                expected_key=DurableStateKey(scope=str(row[0]), entity_id=str(row[1])),
            )
            for row in rows
        ]

    def read_scope_page(
        self, scope: str, *, after_entity_id: str | None = None, limit: int = 500
    ) -> list[DurableStateRecord]:
        """Read a bounded keyset page without truncating large project catalogs."""
        if not isinstance(scope, str) or not scope.strip():
            raise ValueError("durable state scope must be non-empty")
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("durable state page limit invalid")
        if after_entity_id is not None:
            DurableStateKey(scope=scope, entity_id=after_entity_id)
        try:
            with closing(self._connect()) as connection:
                rows = connection.execute(
                    "select scope, entity_id, schema_ref, revision, payload_json, payload_sha256, "
                    "recorded_at from durable_state_records "
                    "where scope = ? and (? is null or entity_id > ?) order by entity_id limit ?",
                    (scope, after_entity_id, after_entity_id, limit),
                ).fetchall()
        except sqlite3.Error as exc:
            raise DurableStateIntegrityError("durable state page read failed") from exc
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
        """Filter current state in SQL before reading a recent, bounded keyset page.

        With include_total=False, the count describes returned rows only.
        """
        _validate_recent_page(scope, entity_prefix, payload_equals, before, limit, array_overlap)
        conditions = ["scope = ?", "substr(entity_id, 1, length(?)) = ?"]
        parameters: list[object] = [scope, entity_prefix, entity_prefix]
        if entity_ids is not None:
            if not 1 <= len(entity_ids) <= 100:
                raise ValueError("invalid entity selection size")
            conditions.append("entity_id in (" + ",".join("?" for _ in entity_ids) + ")")
            parameters.extend(entity_ids)
        for field, value in (payload_equals or {}).items():
            # json_extract renders arrays and objects as text. Only match
            # actual string identifiers, as the PostgreSQL filter does.
            conditions.append("json_type(payload_json, ?) = 'text' and json_extract(payload_json, ?) = ?")
            parameters.extend(["$." + field, "$." + field, value])
        if array_overlap is not None:
            field, values = array_overlap
            marks = ",".join("?" for _ in values)
            conditions.append(
                "json_type(payload_json, ?) = 'array' and exists (select 1 from json_each(payload_json, ?) "
                f"where type = 'text' and value in ({marks}))"
            )
            parameters.extend(["$." + field, "$." + field, *values])
        filters = " and ".join(conditions)
        # Keep logs and analysis payloads out of the keyset sort. The common
        # unfiltered scan uses the covering index, but old read-only stores need
        # no migration. Only join the bounded page back to the original records.
        instant = "(case when substr(recorded_at, -6) = '+00:00' then recorded_at else cc_utc(recorded_at) end)"
        cursor = ""
        page_parameters = parameters.copy()
        if before:
            cursor = "where (stamp, entity_id) < (?, ?)"
            page_parameters.extend([_utc_timestamp(before[0]), before[1]])
        # Count filtered keys in the same CTE instead of parsing every JSON
        # payload again. Keep the cheap unfiltered count on the primary key.
        count_filtered = include_total and bool(payload_equals) and sqlite3.sqlite_version_info >= (3, 25)
        count_column = "count(*) over ()" if count_filtered else "null"
        count_query = "select count(*) from durable_state_records where " + filters
        try:
            with closing(self._connect()) as connection:
                connection.create_function("cc_utc", 1, _utc_timestamp, deterministic=True)
                total = 0
                if include_total:
                    connection.execute("begin")
                    if not count_filtered:
                        total = connection.execute(count_query, parameters).fetchone()[0]
                if entity_ids and len(entity_ids) <= limit and not before and not include_total:
                    # Exact task selections already fit. Avoid revisiting their
                    # overflow pages to load logs we know we will return.
                    query = (
                        "select scope, entity_id, schema_ref, revision, payload_json, payload_sha256, "
                        f"recorded_at from durable_state_records where {filters} "
                        f"order by {instant} desc, entity_id desc limit ?"
                    )
                else:
                    query = f"""
                    with matching as (
                        select scope, entity_id, {instant} as stamp, {count_column} as matched
                        from durable_state_records where {filters}
                    ), page as (
                        select * from matching {cursor}
                        order by stamp desc, entity_id desc limit ?
                    )
                    select r.scope, r.entity_id, r.schema_ref, r.revision, r.payload_json,
                           r.payload_sha256, r.recorded_at, page.matched
                    from page cross join durable_state_records r using(scope, entity_id)
                    order by page.stamp desc, page.entity_id desc
                    """
                rows = connection.execute(query, [*page_parameters, limit]).fetchall()
                if count_filtered:
                    if rows:
                        total = rows[0][-1]
                    elif before:
                        total = connection.execute(count_query, parameters).fetchone()[0]
        except sqlite3.Error as exc:
            raise DurableStateIntegrityError("durable state recent page read failed") from exc
        records = [
            _record_from_row(row, expected_key=DurableStateKey(scope=str(row[0]), entity_id=str(row[1])))
            for row in rows
        ]
        return records, total if include_total else len(records)

    def read_revision(self, key: DurableStateKey, revision: int) -> DurableStateRecord | None:
        """Read an immutable historical revision for a durable state key."""
        checked_key = DurableStateKey.model_validate(key.model_dump(mode="python"))
        if revision < 1:
            raise ValueError("durable state revision must be positive")
        try:
            with closing(self._connect()) as connection:
                row = connection.execute(
                    """
                    select scope, entity_id, schema_ref, revision,
                           payload_json, payload_sha256, recorded_at
                    from durable_state_record_history
                    where scope = ? and entity_id = ? and revision = ?
                    """,
                    (checked_key.scope, checked_key.entity_id, revision),
                ).fetchone()
        except sqlite3.Error as exc:
            raise DurableStateIntegrityError("durable state history read failed") from exc
        if row is None:
            return None
        return _record_from_row(row, expected_key=checked_key)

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
        try:
            connection = self._connect()
        except sqlite3.Error as exc:
            raise DurableStateIntegrityError("durable state write open failed") from exc

        def apply(
            checked: DurableStateWriteRequest,
            retain_history: bool,
            history_payload: dict[str, object] | None,
        ) -> DurableStateWriteReceipt:
            row = connection.execute(
                """
                select scope, entity_id, schema_ref, revision,
                       payload_json, payload_sha256, recorded_at
                from durable_state_records
                where scope = ? and entity_id = ?
                """,
                (checked.key.scope, checked.key.entity_id),
            ).fetchone()
            current = None if row is None else _record_from_row(row, expected_key=checked.key)
            requested_sha256 = _payload_json_and_sha256(checked.payload)[1]
            if (
                current is not None
                and current.schema_ref == checked.schema_ref
                and current.payload_sha256 == requested_sha256
            ):
                return DurableStateWriteReceipt(
                    status=DurableStateWriteStatus.IDEMPOTENT_REPLAY,
                    current_revision=current.revision,
                    record=current,
                )

            current_revision = 0 if current is None else current.revision
            if current_revision != checked.expected_revision:
                return DurableStateWriteReceipt(
                    status=DurableStateWriteStatus.CONFLICT,
                    current_revision=current_revision,
                    record=current,
                    blockers=("revision_conflict",),
                )

            record = DurableStateRecord.issue(
                key=checked.key,
                schema_ref=checked.schema_ref,
                revision=current_revision + 1,
                payload=checked.payload,
                recorded_at=checked.recorded_at,
            )
            payload_json, _ = _payload_json_and_sha256(record.payload)
            if current is None:
                cursor = connection.execute(
                    """
                    insert into durable_state_records
                    (scope, entity_id, schema_ref, revision,
                     payload_json, payload_sha256, recorded_at)
                    values (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.key.scope,
                        record.key.entity_id,
                        record.schema_ref,
                        record.revision,
                        payload_json,
                        record.payload_sha256,
                        record.recorded_at.isoformat(),
                    ),
                )
                if cursor.rowcount != 1:
                    raise DurableStateIntegrityError("durable state creation was not recorded")
                status = DurableStateWriteStatus.CREATED
            else:
                cursor = connection.execute(
                    """
                    update durable_state_records
                    set schema_ref = ?, revision = ?, payload_json = ?,
                        payload_sha256 = ?, recorded_at = ?
                    where scope = ? and entity_id = ? and revision = ?
                    """,
                    (
                        record.schema_ref,
                        record.revision,
                        payload_json,
                        record.payload_sha256,
                        record.recorded_at.isoformat(),
                        record.key.scope,
                        record.key.entity_id,
                        checked.expected_revision,
                    ),
                )
                if cursor.rowcount != 1:
                    raise DurableStateIntegrityError(
                        "durable state compare-and-set lost its transaction lock"
                    )
                status = DurableStateWriteStatus.UPDATED
            history_json, history_sha256 = (
                _payload_json_and_sha256(history_payload)
                if history_payload is not None
                else (payload_json, record.payload_sha256)
            )
            if retain_history:
                cursor = connection.execute(
                    """
                insert into durable_state_record_history
                (scope, entity_id, schema_ref, revision,
                 payload_json, payload_sha256, recorded_at)
                values (?, ?, ?, ?, ?, ?, ?)
                """,
                    (
                        record.key.scope,
                        record.key.entity_id,
                        record.schema_ref,
                        record.revision,
                        history_json,
                        history_sha256,
                        record.recorded_at.isoformat(),
                    ),
                )
                if cursor.rowcount != 1:
                    raise DurableStateIntegrityError("durable state history was not recorded")
            return DurableStateWriteReceipt(
                status=status,
                current_revision=record.revision,
                record=record,
            )

        try:
            connection.execute("begin immediate")
            result = _apply_with_binding(apply, checked, retain_history, history_payload, binding)
            connection.commit()
            return result
        except (DurableStateIntegrityError, DurableStateBindingConflict):
            connection.rollback()
            raise
        except (sqlite3.Error, ValidationError, TypeError, ValueError) as exc:
            connection.rollback()
            raise DurableStateIntegrityError("durable state write integrity failure") from exc
        finally:
            connection.close()

    def read_task_event_page(
        self, scope: str, *, entity_prefix: str, start_ns: int, end_ns: int,
        before: tuple[int, str], limit: int,
    ) -> list[tuple[str, int, str]]:
        """Locate retained result events, not last writes. The caller replays verified deltas."""
        _validate_recent_page(scope, entity_prefix, None, None, limit)
        try:
            with closing(self._connect()) as connection:
                return connection.execute(
                    """
                    with events as (
                        select entity_id,
                               coalesce(json_extract(payload_json, '$.recorded_at_ns'),
                                        json_extract(payload_json, '$.event_recorded_at_ns')) as stamp,
                               json_extract(payload_json, '$.event_id') as event_id
                          from durable_state_record_history
                         where scope = ? and substr(entity_id, 1, length(?)) = ?
                           and json_extract(payload_json, '$.action') in ('collect', 'analyze')
                    )
                    select entity_id, stamp, event_id from events
                     where stamp >= ? and stamp < ? and (stamp, entity_id) < (?, ?)
                     order by stamp desc, entity_id desc limit ?
                    """,
                    (scope, entity_prefix, entity_prefix, start_ns, end_ns, *before, limit),
                ).fetchall()
        except sqlite3.Error as exc:
            raise DurableStateIntegrityError("task event page read failed") from exc

    def read_history(
        self, key: DurableStateKey, *, limit: int = 10_000
    ) -> list[DurableStateRecord]:
        """Read retained events in revision order; current-only updates leave gaps."""
        if type(limit) is not int or not 1 <= limit <= 100_000:
            raise ValueError("durable state history limit invalid")
        try:
            with closing(self._connect()) as connection:
                rows = connection.execute(
                    "select scope, entity_id, schema_ref, revision, payload_json, "
                    "payload_sha256, recorded_at from durable_state_record_history "
                    "where scope = ? and entity_id = ? order by revision limit ?",
                    (key.scope, key.entity_id, limit + 1),
                ).fetchall()
        except sqlite3.Error as exc:
            raise DurableStateIntegrityError("durable state history read failed") from exc
        if len(rows) > limit:
            raise DurableStateHistoryLimitExceeded("durable state history limit exceeded")
        return [_record_from_row(row, expected_key=key) for row in rows]

    def _connect(self, *, initialize: bool = False) -> sqlite3.Connection:
        mode = "ro" if self.read_only else ("rwc" if initialize else "rw")
        return sqlite3.connect(self.database_path.as_uri() + f"?mode={mode}", uri=True, timeout=30.0)


def _utc_timestamp(value: str) -> str:
    timestamp = datetime.fromisoformat(value)
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("durable state page cursor timestamp invalid")
    return timestamp.astimezone(UTC).isoformat()


def _validate_recent_page(scope: Any, entity_prefix: Any, payload_equals: Any, before: Any, limit: Any,
                          array_overlap: Any = None) -> None:
    DurableStateKey(scope=scope, entity_id=entity_prefix)
    if type(limit) is not int or not 1 <= limit <= 1000:
        raise ValueError("durable state page limit invalid")
    if array_overlap is not None:
        field, values = array_overlap
        if (not isinstance(field, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", field)
                or not isinstance(values, list) or not 1 <= len(values) <= 100
                or not all(isinstance(value, str) for value in values)):
            raise ValueError("durable state array filter invalid")
    if payload_equals is not None and (
        not isinstance(payload_equals, dict)
        or any(not isinstance(field, str) or not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*", field
        )
               or not isinstance(value, str) for field, value in payload_equals.items())
    ):
        raise ValueError("durable state page filter invalid")
    if before is not None:
        if not isinstance(before, tuple) or len(before) != 2 or not isinstance(before[0], str):
            raise ValueError("durable state page cursor invalid")
        DurableStateKey(scope=scope, entity_id=before[1])
        _utc_timestamp(before[0])


def _record_from_row(
    row: tuple[object, ...],
    *,
    expected_key: DurableStateKey,
) -> DurableStateRecord:
    try:
        key = DurableStateKey(scope=str(row[0]), entity_id=str(row[1]))
        if key != expected_key:
            raise ValueError("durable state row key mismatch")
        return DurableStateRecord._from_json_payload(
            key=key,
            schema_ref=str(row[2]),
            revision=int(str(row[3])),
            payload_json=str(row[4]),
            payload_sha256=str(row[5]),
            recorded_at=datetime.fromisoformat(str(row[6])),
        )
    except (json.JSONDecodeError, ValidationError, TypeError, ValueError) as exc:
        raise DurableStateIntegrityError("durable state record integrity check failed") from exc


def _payload_json_and_sha256(payload: dict[str, object]) -> tuple[str, str]:
    from hashlib import sha256

    payload_json = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return payload_json, sha256(payload_json.encode("utf-8")).hexdigest()


__all__ = ["DurableStateIntegrityError", "SqliteDurableStateStore"]
