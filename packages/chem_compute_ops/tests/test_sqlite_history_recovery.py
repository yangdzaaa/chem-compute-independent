"""Simulate a rejected history insert on a real, private SQLite database."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier

import pytest
from chem_compute_ops.sqlite_durable_state_store import (
    DurableStateIntegrityError,
    SqliteDurableStateStore,
)

from .test_sqlite_durable_state_store import _key, _write_request


def _interrupt_history(monkeypatch):
    connect = SqliteDurableStateStore._connect

    def deny(action, table, *_):
        if action == sqlite3.SQLITE_INSERT and table == "durable_state_record_history":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def inject(store, **kwargs):
        connection = connect(store, **kwargs)
        connection.set_authorizer(deny)
        return connection

    monkeypatch.setattr(SqliteDurableStateStore, "_connect", inject)


def test_interrupted_migration_retries_backfill_on_concurrent_restart(tmp_path, monkeypatch):
    path = tmp_path / "legacy.sqlite3"
    store = SqliteDurableStateStore(database_path=path)
    created = store.compare_and_set(_write_request(expected_revision=0, state="created"))
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("drop table durable_state_record_history")
    with monkeypatch.context() as patch:
        _interrupt_history(patch)
        with pytest.raises(DurableStateIntegrityError, match="initialization failed"):
            SqliteDurableStateStore(database_path=path)
    gate = Barrier(4, timeout=10)

    def reopen(_):
        gate.wait()
        return SqliteDurableStateStore(database_path=path).read_revision(_key(), 1)

    with ThreadPoolExecutor(max_workers=gate.parties) as pool:
        assert list(pool.map(reopen, range(gate.parties))) == [created.record] * gate.parties


def test_history_insert_failure_rolls_back_cas_before_retry(tmp_path, monkeypatch):
    path = tmp_path / "worker.sqlite3"
    store = SqliteDurableStateStore(database_path=path)
    created = store.compare_and_set(_write_request(expected_revision=0, state="created"))
    change = _write_request(expected_revision=1, state="updated", seconds=1)
    with monkeypatch.context() as patch:
        _interrupt_history(patch)
        with pytest.raises(DurableStateIntegrityError, match="write integrity failure"):
            store.compare_and_set(change)
    peer = SqliteDurableStateStore(database_path=path)
    assert peer.read(_key()) == created.record and peer.read_revision(_key(), 2) is None
    updated = peer.compare_and_set(change)
    assert updated.current_revision == 2 and store.read_revision(_key(), 2) == updated.record
    assert store.compare_and_set(change).record == updated.record


@pytest.mark.parametrize("operation", ["read", "history", "write"])
def test_temporary_storage_loss_does_not_create_empty_database(tmp_path, operation):
    path = tmp_path / "evidence ?#状态.sqlite3"
    store = SqliteDurableStateStore(database_path=path)
    created = store.compare_and_set(_write_request(expected_revision=0, state="created"))
    backup = path.rename(tmp_path / "backup.sqlite3")
    with pytest.raises(DurableStateIntegrityError):
        if operation == "write":
            store.compare_and_set(_write_request(expected_revision=1, state="updated"))
        elif operation == "history":
            store.read_history(_key())
        else:
            store.read(_key())
    assert not path.exists()
    backup.rename(path)
    assert store.read(_key()) == created.record
    assert store.read_history(_key()) == [created.record]
