"""A database can suppress a write without raising a driver error."""

import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime

import pytest
from chem_compute_core.durable_state import DurableStateKey
from chem_compute_ops.postgresql_durable_state_store import PostgresqlDurableStateStore
from chem_compute_ops.sqlite_durable_state_store import (
    DurableStateIntegrityError,
    SqliteDurableStateStore,
)

from .test_postgresql_durable_state_store import DSN, _request
from .test_postgresql_durable_state_store import fresh_schema as fresh_schema


@pytest.fixture(params=["sqlite", "postgresql"])
def database(request, tmp_path):
    if request.param == "sqlite":
        return SqliteDurableStateStore(database_path=tmp_path / "state.sqlite")
    return PostgresqlDurableStateStore(dsn=DSN, schema=request.getfixturevalue("fresh_schema"))


@contextmanager
def _suppress(store, table, operation, scope):
    if isinstance(store, SqliteDurableStateStore):
        with closing(sqlite3.connect(store.database_path)) as connection:
            connection.execute(
                f"create trigger suppress_write before {operation} on {table} "
                f"when new.scope = '{scope}' begin select raise(ignore); end"
            )
            try:
                yield
            finally:
                connection.execute("drop trigger suppress_write")
    else:
        import psycopg

        with psycopg.connect(DSN, connect_timeout=10, autocommit=True) as connection:
            connection.execute(
                f"create function {store.schema}.skip_record() returns trigger "
                "language plpgsql as $$begin return null; end;$$"
            )
            connection.execute(
                f"create trigger suppress_write before {operation} on {store.schema}.{table} "
                f"for each row when (new.scope = '{scope}') execute function {store.schema}.skip_record()"
            )
            try:
                yield
            finally:
                connection.execute(f"drop trigger suppress_write on {store.schema}.{table}")


@pytest.mark.parametrize("failure", ["create", "update", "history", "binding", "binding_history"])
def test_ignored_writes_cannot_acknowledge_partial_commits(database, failure):
    store = database
    key = DurableStateKey(scope="attempt", entity_id="test")
    secondary = DurableStateKey(scope="binding", entity_id="job")
    initial = None
    if failure != "create":
        initial = store.compare_and_set(_request(key, 0, {"phase": "reserved"})).record
    write = _request(key, int(initial is not None), {"phase": "submitted"})
    binding = _request(secondary, 0, {"attempt": "test"})
    table = "durable_state_record_history" if failure.endswith("history") else "durable_state_records"
    operation = "update" if failure == "update" else "insert"
    scope = secondary.scope if failure.startswith("binding") else key.scope
    with _suppress(store, table, operation, scope), pytest.raises(DurableStateIntegrityError):
        store.compare_and_set(write, binding=binding)
    assert store.read(key) == initial
    assert store.read_history(key) == ([initial] if initial else [])
    assert store.read(secondary) is None and not store.read_history(secondary)
    committed = store.compare_and_set(write, binding=binding)
    assert store.compare_and_set(write, binding=binding).record == committed.record
    assert store.read_history(key) == ([initial] if initial else []) + [committed.record]
    assert store.read_history(secondary) == [store.read(secondary)]


@pytest.mark.parametrize("include_total", [True, False])
def test_recent_page_uses_instant_across_time_zones_and_microseconds(database, include_total):
    for name, timestamp in (
        ("a", "2026-01-02T00:00:00.000001+00:00"),
        ("b", "2026-01-01T19:00:00.000002-05:00"),
        ("c", "2026-01-02T08:00:00+08:00"),
        ("d", "2026-01-02T00:00:00+00:00"),
    ):
        key = DurableStateKey(scope="tasks", entity_id="p:" + name)
        request = _request(key, 0, {"engine": "vasp"})
        database.compare_and_set(request.model_copy(update={"recorded_at": datetime.fromisoformat(timestamp)}))
    cursor = None
    observed = []
    for _ in range(4):
        rows, count = database.read_scope_recent_page(
            "tasks", entity_prefix="p:", limit=1, before=cursor, include_total=include_total,
        )
        row, = rows
        observed.append(row.key.entity_id)
        assert count == (4 if include_total else 1)
        cursor = (row.recorded_at.isoformat(), row.key.entity_id)
    assert observed == ["p:b", "p:a", "p:d", "p:c"]


def test_filter_ignores_structured_values_that_render_like_identifiers(database):
    for suffix, run_id in (("actual", '["42"]'), ("array", ["42"])):
        key = DurableStateKey(scope="tasks", entity_id="p:" + suffix)
        database.compare_and_set(_request(key, 0, {"context": {"run": run_id}}))
    rows, total = database.read_scope_recent_page(
        "tasks", entity_prefix="p:", payload_equals={"context.run": '["42"]'},
    )
    assert total == 1 and rows[0].key.entity_id == "p:actual"


def test_invalid_selection_never_falls_back_to_unfiltered_or_latest(database):
    key = DurableStateKey(scope="tasks", entity_id="p:1")
    current = database.compare_and_set(_request(key, 0, {"run": "one"})).record
    for scope, selection in ((" ", {}), ("tasks", {"entity_prefix": 1}), ("tasks", {"limit": True})):
        with pytest.raises(ValueError, match="scope"):
            database.read_scope(scope, **selection)
    with pytest.raises(ValueError, match="scope"):
        database.read_scope_page("")
    with pytest.raises(ValueError, match="positive"):
        database.read_revision(key, 0)
    for options in (
        {"limit": 0}, {"payload_equals": {"run": 1}}, {"payload_equals": {"run[*]": "one"}},
        {"entity_ids": []}, {"before": "no"}, {"before": (1, "p:1")},
        {"before": ("2026-01-01", "p:1")},
    ):
        with pytest.raises(ValueError):
            database.read_scope_recent_page("tasks", entity_prefix="p:", **options)
    assert database.read_revision(key, 1) == current
    assert database.read_scope_recent_page(
        "tasks", entity_prefix="p:", before=(current.recorded_at.isoformat(), "p:1"),
    ) == ([], 1)


def test_count_and_page_share_sqlite_snapshot_across_committed_insert(tmp_path, monkeypatch):
    path = tmp_path / "tasks.sqlite"
    writer = SqliteDurableStateStore(database_path=path)
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("pragma journal_mode=wal").fetchone() == ("wal",)
    reader = SqliteDurableStateStore(database_path=path, read_only=True)
    connect = reader._connect
    writes = []

    def trace(sql):
        if "order by" in sql.lower() and not writes:
            key = DurableStateKey(scope="tasks", entity_id="p:later")
            writes.append(writer.compare_and_set(_request(key, 0, {"engine": "vasp"})))

    def traced():
        db = connect()
        db.set_trace_callback(trace)
        return db

    monkeypatch.setattr(reader, "_connect", traced)
    assert reader.read_scope_recent_page("tasks", entity_prefix="p:") == ([], 0)
    assert len(writes) == 1
    assert reader.read_scope_recent_page("tasks", entity_prefix="p:") == ([writes[0].record], 1)
