"""Readers must not initialize a newly visible or damaged authority database."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event

import pytest

from chem_compute_ops import sqlite_durable_state_store as durable

from .test_sqlite_durable_state_store import _key, _write_request

Store = durable.SqliteDurableStateStore


@pytest.mark.parametrize("pause", ["begin immediate", "commit"])
@pytest.mark.parametrize("options", [{"read_only": True}, {"initialize": False}])
def test_initializing_peer_can_commit_while_existing_reader_waits(
    tmp_path, monkeypatch, pause, options,
):
    path = tmp_path / "cold ?# 冷启动.sqlite3"
    paused, release, committed = Event(), Event(), Event()
    connect = Store._connect
    probes = []

    def trace(statement):
        if statement.strip().lower() == pause:
            paused.set()
            release.wait(timeout=5)

    def attach(store, *, initialize=False):
        connection = connect(store, initialize=initialize)
        if initialize:
            connection.set_trace_callback(trace)
        return connection

    def initialize():
        try:
            return Store(database_path=path)
        finally:
            committed.set()

    def wait_for_peer(delay):
        probes.append(delay)
        release.set()
        # Holding a read transaction during backoff would prevent this commit.
        assert committed.wait(timeout=3)

    monkeypatch.setattr(Store, "_connect", attach)
    monkeypatch.setattr(durable, "sleep", wait_for_peer)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(initialize)
        try:
            assert paused.wait(timeout=5) and path.is_file()
            reader = Store(database_path=path, **options)
        finally:
            release.set()
        writer = pending.result(timeout=5)
    assert len(probes) == 1
    assert reader.read(_key()) is None
    result = writer.compare_and_set(_write_request(expected_revision=0, state="created"))
    assert reader.read(_key()) == result.record
    assert reader.read_history(_key()) == [result.record]


@pytest.mark.parametrize("damage", ["blank", "missing", "history_only", "columns", "garbage", "dropped"])
def test_reader_never_repairs_or_swallows_damaged_storage(tmp_path, monkeypatch, damage):
    path = tmp_path / "state.sqlite3"
    if damage == "garbage":
        path.write_bytes(b"invalid database" * 80)
    elif damage == "blank":
        path.touch()
    else:
        with closing(sqlite3.connect(path)) as conn:
            if damage == "columns":
                conn.execute("create table durable_state_records (placeholder int)")
            elif damage == "missing":
                conn.execute(durable._CREATE_TABLE_SQL)
            if damage != "missing":
                conn.execute(durable._CREATE_HISTORY_TABLE_SQL)
            if damage == "dropped":
                conn.execute("drop table durable_state_record_history")
    before = path.read_bytes(), path.stat().st_mtime_ns
    delays = []
    monkeypatch.setattr(durable, "sleep", delays.append)
    with pytest.raises(durable.DurableStateIntegrityError, match="read-only open failed"):
        Store(database_path=path, read_only=True)
    if damage == "blank":
        assert delays and sum(delays) <= 1.0
    else:
        assert not delays
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    assert list(tmp_path.iterdir()) == [path]


def test_lost_current_table_cannot_be_replaced_with_empty_state(tmp_path):
    path = tmp_path / "state.sqlite3"
    store = Store(database_path=path)
    receipt = store.compare_and_set(_write_request(expected_revision=0, state="running"))
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("drop table durable_state_records")
    before = path.read_bytes()
    with pytest.raises(durable.DurableStateIntegrityError, match="incomplete"):
        Store(database_path=path)
    assert path.read_bytes() == before
    assert store.read_history(_key()) == [receipt.record]


@pytest.mark.parametrize("existing", [False, True])
def test_page_index_upgrades_only_on_writable_open_and_preserves_history(tmp_path, existing):
    path = tmp_path / "tasks.sqlite"
    store = Store(database_path=path)
    first = store.compare_and_set(_write_request(expected_revision=0, state="running")).record
    last = store.compare_and_set(_write_request(expected_revision=1, state="failed")).record
    with closing(sqlite3.connect(path)) as db:
        db.execute("drop index durable_state_current_page")
        if existing:
            db.execute("create index previous_page on durable_state_records(scope,entity_id,recorded_at)")
    before = path.read_bytes()
    query = dict(scope=_key().scope, entity_prefix="a", limit=1)
    for opts in ({"read_only": True}, {"initialize": False}):
        assert Store(database_path=path, **opts).read_scope_recent_page(**query) == ([last], 1)
    assert path.read_bytes() == before
    with ThreadPoolExecutor(max_workers=3) as workers:
        reopened = list(workers.map(lambda _: Store(database_path=path), range(3)))
    for instance in reopened:
        assert instance.read_scope_recent_page(**query) == ([last], 1)
        assert instance.read_history(_key()) == [first, last]
    with closing(sqlite3.connect(path)) as db:
        indexes = [row[1] for row in db.execute("pragma index_list(durable_state_records)") if row[3] == "c"]
        assert indexes == ["previous_page" if existing else "durable_state_current_page"]


def test_filtered_page_counts_before_cursor_and_returns_exact_log(tmp_path):
    store = Store(database_path=tmp_path / "tasks.sqlite")
    expected = []
    for suffix, status in (("b", "failed"), ("c", "running"), ("a", "failed")):
        req = _write_request(expected_revision=0, state=status)
        record = store.compare_and_set(req.model_copy(update={
            "key": req.key.model_copy(update={"entity_id": "batch:" + suffix}),
            "payload": {**req.payload, "log": suffix * 32_768},
        })).record
        if status == "failed":
            expected.append(record)
    cursor = None
    for page in ([expected[0]], [expected[1]], []):
        rows, total = store.read_scope_recent_page(
            _key().scope, entity_prefix="batch:", payload_equals={"state": "failed"},
            before=cursor, limit=1,
        )
        assert total == 2 and rows == page
        if rows:
            cursor = rows[0].recorded_at.isoformat(), rows[0].key.entity_id
