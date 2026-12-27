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
