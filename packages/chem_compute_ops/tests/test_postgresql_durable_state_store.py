"""PostgreSQL durable state store: same contract as the SQLite store.

Runs only when CHEM_COMPUTE_TEST_DURABLE_STATE_DSN points at a credential-free
postgresql:// DSN (password via PGPASSFILE). Each test uses a fresh schema.
"""

from __future__ import annotations

import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import pytest
from chem_compute_core.durable_state import DurableStateKey, DurableStateWriteRequest
from chem_compute_ops.postgresql_durable_state_store import (
    PostgresqlDurableStateStore,
    validate_durable_state_dsn,
)
from chem_compute_ops.sqlite_durable_state_store import DurableStateIntegrityError

DSN = os.environ.get("CHEM_COMPUTE_TEST_DURABLE_STATE_DSN", "").strip()


def test_dsn_with_embedded_password_is_rejected() -> None:
    with pytest.raises(ValueError, match="must_not_embed_password"):
        validate_durable_state_dsn("postgresql://u:secret@localhost:5432/db")
    with pytest.raises(ValueError, match="must_not_embed_password"):
        validate_durable_state_dsn("postgresql://u@localhost:5432/db?password=x")
    with pytest.raises(ValueError, match="dsn_invalid"):
        validate_durable_state_dsn("mysql://u@localhost/db")


def test_invalid_schema_name_is_rejected() -> None:
    with pytest.raises(ValueError, match="schema_invalid"):
        PostgresqlDurableStateStore(dsn="postgresql://u@localhost/db", schema="bad;drop")


@pytest.fixture
def fresh_schema():
    if not DSN:
        pytest.skip("CHEM_COMPUTE_TEST_DURABLE_STATE_DSN not configured")
    import psycopg

    schema = "test_durable_" + uuid.uuid4().hex
    with psycopg.connect(DSN, connect_timeout=10) as connection:
        assert connection.execute("select to_regnamespace(%s)", (schema,)).fetchone() == (None,)
    yield schema
    with psycopg.connect(DSN, connect_timeout=10) as connection:
        connection.execute(f"drop schema if exists {schema} cascade")


@pytest.fixture
def store(fresh_schema):
    return PostgresqlDurableStateStore(dsn=DSN, schema=fresh_schema)


def _request(key, revision, payload):
    return DurableStateWriteRequest(
        key=key,
        schema_ref="test.v1",
        expected_revision=revision,
        payload=payload,
        recorded_at=datetime.now(UTC),
    )


def test_cold_start_serializes_only_one_schema(fresh_schema, monkeypatch):
    import psycopg

    schema = fresh_schema
    other = schema + "_other"
    initialized, release = threading.Event(), threading.Event()
    attempts = []
    execute = psycopg.Connection.execute

    def pause_ddl(connection, statement, *args, **kwargs):
        result = execute(connection, statement, *args, **kwargs)
        if statement == f"create schema if not exists {schema}":
            attempts.append(connection.info.backend_pid)
            initialized.set()
            assert release.wait(10)
        return result

    def open_store(name):
        return PostgresqlDurableStateStore(dsn=DSN, schema=name)

    monkeypatch.setattr(psycopg.Connection, "execute", pause_ddl)
    try:
        with ThreadPoolExecutor(max_workers=3) as workers:
            first = workers.submit(open_store, schema)
            try:
                assert initialized.wait(10)
                peer = workers.submit(open_store, schema)
                independent = workers.submit(open_store, other).result(timeout=5)
                assert not peer.done()
            finally:
                release.set()
            owner = first.result(timeout=10)
            reader = peer.result(timeout=10)
        assert len(attempts) == 1
        key = DurableStateKey(scope="shared", entity_id="item")
        record = owner.compare_and_set(_request(key, 0, {"state": "ok"})).record
        assert reader.read(key) == record
        assert independent.read(key) is None
    finally:
        with psycopg.connect(DSN, connect_timeout=10) as connection:
            connection.execute(f"drop schema if exists {other} cascade")


def test_failed_ddl_rolls_back_releases_lock_and_retries(fresh_schema, monkeypatch):
    import psycopg

    execute = psycopg.Connection.execute

    def fail_history(connection, statement, *args, **kwargs):
        if f"{fresh_schema}.durable_state_record_history (" in str(statement):
            return execute(connection, "select 1/0")
        return execute(connection, statement, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(psycopg.Connection, "execute", fail_history)
        with pytest.raises(DurableStateIntegrityError, match="initialization failed"):
            PostgresqlDurableStateStore(dsn=DSN, schema=fresh_schema)
    with psycopg.connect(DSN, connect_timeout=10) as connection:
        assert connection.execute("select to_regnamespace(%s)", (fresh_schema,)).fetchone() == (None,)
    store = PostgresqlDurableStateStore(dsn=DSN, schema=fresh_schema)
    key = DurableStateKey(scope="retry", entity_id="one")
    receipt = store.compare_and_set(_request(key, 0, {"result": 1}))
    assert store.read_history(key) == [receipt.record]


@pytest.mark.parametrize("same_payload", [True, False])
def test_concurrent_first_write_reports_committed_winner(store, monkeypatch, same_payload):
    import psycopg

    key = DurableStateKey(scope="race", entity_id="one")
    barrier = threading.Barrier(2, timeout=10)
    execute = psycopg.Cursor.execute

    def concurrent_insert(cursor, statement, *args, **kwargs):
        if str(statement).lower().startswith(f"insert into {store.schema}.durable_state_records "):
            barrier.wait()
        return execute(cursor, statement, *args, **kwargs)

    monkeypatch.setattr(psycopg.Cursor, "execute", concurrent_insert)
    with ThreadPoolExecutor(max_workers=2) as workers:
        futures = [
            workers.submit(store.compare_and_set, _request(key, 0, {"value": value}))
            for value in (1, 1 if same_payload else 2)
        ]
        results = [future.result(timeout=15) for future in futures]
    expected = "idempotent_replay" if same_payload else "conflict"
    assert {result.status.value for result in results} == {"created", expected}
    winner = store.read(key)
    assert all(result.current_revision == 1 and result.record == winner for result in results)
    assert store.read_history(key) == [winner]


@pytest.mark.parametrize("table", ["durable_state_records", "durable_state_record_history"])
def test_partial_store_cannot_appear_as_an_empty_project(store, table):
    key = DurableStateKey(scope="integrity", entity_id="task")
    first = store.compare_and_set(_request(key, 0, {"state": "submitted"}))
    reader = PostgresqlDurableStateStore(dsn=DSN, schema=store.schema, read_only=True)
    with store._connect() as connection:
        connection.execute(f"alter table {store.schema}.{table} rename to held")
    try:
        with pytest.raises(DurableStateIntegrityError, match="incomplete"):
            PostgresqlDurableStateStore(dsn=DSN, schema=store.schema)
        with pytest.raises(DurableStateIntegrityError, match="incomplete"):
            if table == "durable_state_records":
                reader.read(key)
            else:
                reader.read_history(key)
    finally:
        with store._connect() as connection:
            connection.execute(f"alter table {store.schema}.held rename to {table}")
    assert reader.read(key) == first.record
    assert reader.read_history(key) == [first.record]


def test_read_only_uninitialized_schema_remains_empty(fresh_schema):
    reader = PostgresqlDurableStateStore(dsn=DSN, schema=fresh_schema, read_only=True)
    key = DurableStateKey(scope="uninitialized", entity_id="missing")
    assert reader.read(key) is None
    assert reader.read_history(key) == []
    assert reader.read_scope_recent_page("uninitialized", entity_prefix="x:") == ([], 0)
    with reader._connect() as connection:
        assert connection.execute("select to_regnamespace(%s)", (fresh_schema,)).fetchone() == (None,)


def test_read_only_probe_racing_first_commit_retries_the_read(fresh_schema, monkeypatch):
    key = DurableStateKey(scope="startup", entity_id="one")
    reader = PostgresqlDurableStateStore(dsn=DSN, schema=fresh_schema, read_only=True)
    probe = reader._tables_present

    def commit_first_write(connection):
        writer = PostgresqlDurableStateStore(dsn=DSN, schema=fresh_schema)
        writer.compare_and_set(_request(key, 0, {"state": "submitted"}))
        return probe(connection)

    monkeypatch.setattr(reader, "_tables_present", commit_first_write)
    assert reader.read(key).payload == {"state": "submitted"}


def test_invalid_history_never_commits_new_current(store):
    key = DurableStateKey(scope="atomic", entity_id="one")
    first = store.compare_and_set(_request(key, 0, {"value": 1}))
    update = _request(key, 1, {"value": 2})
    with pytest.raises(DurableStateIntegrityError):
        store.compare_and_set(update, history_payload={"value": float("nan")})
    assert store.read(key) == first.record
    assert store.read_history(key) == [first.record]
    second = store.compare_and_set(update)
    assert store.read_history(key) == [first.record, second.record]


def test_non_json_keys_never_commit_unreadable_current_or_history(store):
    key = DurableStateKey(scope="evidence", entity_id="nested")
    # Numeric key order differs from the order after JSON decodes keys as text.
    invalid = {"values": {2: "two", 11: "eleven"}}
    with pytest.raises(ValueError, match="keys must be strings"):
        store.compare_and_set(_request(key, 0, invalid))
    assert store.read(key) is None
    with pytest.raises(DurableStateIntegrityError, match="write integrity failure"):
        store.compare_and_set(_request(key, 0, {"ok": True}), history_payload=invalid)
    assert store.read(key) is None
    assert store.read_history(key) == []


def test_compare_and_set_lifecycle(store) -> None:
    key = DurableStateKey(scope="submission_case", entity_id="project:task-1")
    assert store.compare_and_set(_request(key, 0, {"a": 1})).status.value == "created"
    assert store.compare_and_set(_request(key, 1, {"a": 2})).status.value == "updated"
    stale = store.compare_and_set(_request(key, 0, {"a": 3}))
    assert stale.status.value == "conflict"
    assert stale.blockers == ("revision_conflict",)
    replay = store.compare_and_set(_request(key, 2, {"a": 2}))
    assert replay.status.value == "idempotent_replay"
    current = store.read(key)
    assert current is not None and current.revision == 2 and current.payload == {"a": 2}
    assert store.read_revision(key, 1).payload == {"a": 1}
    assert [r.key.entity_id for r in store.read_scope("submission_case", entity_prefix="project:")] == [
        "project:task-1"
    ]


def test_reuses_bounded_pool_across_reads_and_writes(store) -> None:
    import chem_compute_ops.postgresql_durable_state_store as module

    reader = PostgresqlDurableStateStore(dsn=DSN, schema=store.schema, read_only=True)
    pool = module._pool_for(store)
    assert pool is module._pool_for(reader)
    assert pool.max_size == module._CONNECTION_POOL_LIMIT
    task = DurableStateKey(scope="pooled", entity_id="task-1")
    store.compare_and_set(_request(task, 0, {"value": 1}))
    assert reader.read(task).payload == {"value": 1}
    # A warm pool may contain several idle sessions. FIFO checkout need not
    # give adjacent reads and writes the same backend.
    backends = set()
    for index in range(pool.max_size + 1):
        with (reader if index % 2 else store)._connect() as connection:
            backends.add(connection.execute("select pg_backend_pid()").fetchone()[0])
    assert 1 <= len(backends) <= pool.max_size
    next_task = DurableStateKey(scope="pooled", entity_id="task-2")
    assert store.compare_and_set(_request(next_task, 0, {"value": 2})).status.value == "created"


def test_pool_caps_concurrent_mixed_read_modes(store) -> None:
    import chem_compute_ops.postgresql_durable_state_store as module

    worker_count = 24
    active = 0
    maximum_active = 0
    counter_lock = threading.Lock()
    start = threading.Barrier(worker_count)
    failures = []

    def hold_connection(index):
        nonlocal active, maximum_active
        selected_store = store if index % 2 else PostgresqlDurableStateStore(
            dsn=DSN, schema=store.schema, read_only=True
        )
        try:
            start.wait(timeout=5)
            with selected_store._connect() as connection:
                if selected_store.read_only:
                    connection.execute("set transaction read only")
                with counter_lock:
                    active += 1
                    maximum_active = max(maximum_active, active)
                connection.execute("select pg_sleep(0.04)").fetchone()
                with counter_lock:
                    active -= 1
        except Exception as exc:
            failures.append(exc)

    workers = [threading.Thread(target=hold_connection, args=(index,))
               for index in range(worker_count)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=5)
    assert all(not worker.is_alive() for worker in workers)
    assert not failures
    assert 1 < maximum_active <= module._CONNECTION_POOL_LIMIT


def test_pool_timeout_is_mapped_to_storage_error(store, monkeypatch) -> None:
    import chem_compute_ops.postgresql_durable_state_store as module

    pool = module._pool_for(store)
    pool_timeout = module._psycopg_pool().PoolTimeout

    def timeout(*, timeout):
        raise pool_timeout("synthetic pool exhaustion")

    monkeypatch.setattr(pool, "connection", timeout)
    with pytest.raises(DurableStateIntegrityError, match="pool timeout"), store._connect():
        raise AssertionError("timed-out checkout unexpectedly succeeded")


def test_terminated_idle_server_session_is_discarded_and_reopened(store) -> None:
    import chem_compute_ops.postgresql_durable_state_store as module
    import psycopg

    key = DurableStateKey(scope="broken_session", entity_id="task-1")
    store.compare_and_set(_request(key, 0, {"ready": True}))
    with store._connect() as connection:
        pid = connection.execute("select pg_backend_pid()").fetchone()[0]
    with psycopg.connect(DSN, connect_timeout=10) as administrator:
        assert administrator.execute("select pg_terminate_backend(%s)", (pid,)).fetchone()[0]
    try:
        store.read(key)
    except DurableStateIntegrityError:
        assert store.read(key).payload == {"ready": True}
    else:
        assert store.read(key).payload == {"ready": True}
    assert module._pool_for(store).max_size == module._CONNECTION_POOL_LIMIT


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires POSIX fork")
def test_forked_process_uses_private_session_and_parent_session_survives(store) -> None:
    import chem_compute_ops.postgresql_durable_state_store as module

    task = DurableStateKey(scope="fork_reuse", entity_id="task-1")
    store.compare_and_set(_request(task, 0, {"value": 1}))
    assert store.read(task).payload == {"value": 1}
    with store._connect() as parent_connection:
        parent_backend = parent_connection.execute("select pg_backend_pid()").fetchone()[0]
        read_end, write_end = os.pipe()
        child_pid = os.fork()
        if child_pid == 0:
            os.close(read_end)
            try:
                child_record = PostgresqlDurableStateStore(
                    dsn=DSN, schema=store.schema, read_only=True,
                ).read(task)
                os.write(
                    write_end,
                    b"ok" if child_record and child_record.payload == {"value": 1} else b"bad",
                )
                os._exit(0)
            except Exception:
                os.write(write_end, b"error")
                os._exit(1)
        os.close(write_end)
        with os.fdopen(read_end, "rb") as result_pipe:
            result = result_pipe.read()
        _, status = os.waitpid(child_pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0 and result == b"ok"
        assert parent_connection.execute("select pg_backend_pid()").fetchone()[0] == parent_backend
        assert not parent_connection.closed
    assert module._pool_for(store).get_stats()["pool_size"] <= module._CONNECTION_POOL_LIMIT


def test_read_only_store_refuses_writes(store) -> None:
    key = DurableStateKey(scope="submission_case", entity_id="project:task-2")
    store.compare_and_set(_request(key, 0, {"a": 1}))
    reader = PostgresqlDurableStateStore(dsn=DSN, schema=store.schema, read_only=True)
    assert reader.read(key).payload == {"a": 1}
    with pytest.raises(DurableStateIntegrityError):
        reader.compare_and_set(_request(key, 1, {"a": 2}))


def test_scope_limit_is_bounded(store) -> None:
    for index in range(3):
        key = DurableStateKey(scope="bounded", entity_id=f"p:{index}")
        store.compare_and_set(_request(key, 0, {"i": index}))
    with pytest.raises(ValueError, match="limit exceeded"):
        store.read_scope("bounded", limit=2)


def test_scope_pages_use_stable_cursor_across_connections(store) -> None:
    for entity in ("a:1", "a:2", "b:3"):
        store.compare_and_set(
            _request(DurableStateKey(scope="pages", entity_id=entity), 0, {"entity": entity})
        )
    reader = PostgresqlDurableStateStore(dsn=DSN, schema=store.schema, read_only=True)
    first = reader.read_scope_page("pages", limit=2)
    assert [record.key.entity_id for record in first] == ["a:1", "a:2"]
    second = reader.read_scope_page("pages", after_entity_id=first[-1].key.entity_id, limit=2)
    assert [record.key.entity_id for record in second] == ["b:3"]
    assert reader.read_scope_page("pages", after_entity_id="b:3", limit=2) == []
    assert reader.read_scope_page("other") == []
    for limit in (0, 1001, True):
        with pytest.raises(ValueError, match="page limit invalid"):
            reader.read_scope_page("pages", limit=limit)
    with pytest.raises(ValueError, match="normalized"):
        reader.read_scope_page("pages", after_entity_id="bad\n")


def test_recent_pages_filter_before_limit_and_keep_timestamp_ties(store) -> None:
    for entity, engine in (("a:1", "vasp"), ("a:2", "ml"), ("a:3", "vasp"), ("b:4", "vasp")):
        request = _request(DurableStateKey(scope="recent", entity_id=entity), 0, {"engine": engine})
        request = request.model_copy(update={"recorded_at": datetime(2026, 12, 4, tzinfo=UTC)})
        store.compare_and_set(request)
    reader = PostgresqlDurableStateStore(dsn=DSN, schema=store.schema, read_only=True)
    first, total = reader.read_scope_recent_page("recent", entity_prefix="a:", payload_equals={"engine": "vasp"}, limit=1)
    assert total == 2 and [record.key.entity_id for record in first] == ["a:3"]
    second, total = reader.read_scope_recent_page(
        "recent", entity_prefix="a:", payload_equals={"engine": "vasp"},
        before=(first[-1].recorded_at.isoformat(), first[-1].key.entity_id), limit=1,
    )
    assert total == 2 and [record.key.entity_id for record in second] == ["a:1"]
    empty, total = reader.read_scope_recent_page(
        "recent", entity_prefix="a:", payload_equals={"engine": "vasp"},
        before=(second[-1].recorded_at.isoformat(), second[-1].key.entity_id), limit=1,
    )
    assert total == 2 and empty == []


def test_recent_count_and_page_share_one_snapshot(store, monkeypatch):
    key = DurableStateKey(scope="recent", entity_id="x:1")
    store.compare_and_set(_request(key, 0, {"context": {"engine": "vasp"}}))
    reader = PostgresqlDurableStateStore(dsn=DSN, schema=store.schema, read_only=True)
    fetch = reader._fetchall
    calls = []

    def writer_after_query(*args):
        rows = fetch(*args)
        calls.append(len(rows))
        if len(calls) == 1:
            other = DurableStateKey(scope="recent", entity_id="x:2")
            store.compare_and_set(_request(other, 0, {"context": {"engine": "vasp"}}))
        return rows

    monkeypatch.setattr(reader, "_fetchall", writer_after_query)
    rows, count = reader.read_scope_recent_page(
        "recent", entity_prefix="x:", payload_equals={"context.engine": "vasp"},
    )
    assert count == len(rows) == 1
    assert rows[0].key == key and calls == [1]
    rows, count = reader.read_scope_recent_page(
        "recent", entity_prefix="x:", entity_ids=["x:2"], include_total=False,
    )
    assert count == 1 and rows[0].key.entity_id == "x:2"


def test_nested_run_binding_never_matches_numeric_lookalike(store, tmp_path):
    from chem_compute_ops.sqlite_durable_state_store import SqliteDurableStateStore

    for backend in (SqliteDurableStateStore(database_path=tmp_path / "state.db"), store):
        for name, value in (("text", "42"), ("number", 42)):
            key = DurableStateKey(scope="tasks", entity_id="run:" + name)
            backend.compare_and_set(_request(key, 0, {"record": {"context": {"aimd_run_id": value}}}))
        rows, total = backend.read_scope_recent_page(
            "tasks", entity_prefix="run:", payload_equals={"record.context.aimd_run_id": "42"},
        )
        assert [row.key.entity_id for row in rows] == ["run:text"]
        assert total == 1
