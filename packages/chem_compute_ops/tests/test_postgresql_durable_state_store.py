"""PostgreSQL durable state store: same contract as the SQLite store.

Runs only when CHEM_COMPUTE_TEST_DURABLE_STATE_DSN points at a credential-free
postgresql:// DSN (password via PGPASSFILE). Each test uses a fresh schema.
"""

from __future__ import annotations

import os
import threading
import uuid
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
def store():
    if not DSN:
        pytest.skip("CHEM_COMPUTE_TEST_DURABLE_STATE_DSN not configured")
    schema = "test_durable_" + uuid.uuid4().hex[:12]
    created = PostgresqlDurableStateStore(dsn=DSN, schema=schema)
    yield created
    import psycopg

    with psycopg.connect(DSN, connect_timeout=10) as connection:
        connection.execute(f"drop schema if exists {schema} cascade")


def _request(key, revision, payload):
    return DurableStateWriteRequest(
        key=key,
        schema_ref="test.v1",
        expected_revision=revision,
        payload=payload,
        recorded_at=datetime.now(UTC),
    )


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
    with reader._connect() as connection:
        readonly_backend = connection.execute("select pg_backend_pid()").fetchone()[0]
    with store._connect() as connection:
        writable_backend = connection.execute("select pg_backend_pid()").fetchone()[0]
    assert readonly_backend == writable_backend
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
