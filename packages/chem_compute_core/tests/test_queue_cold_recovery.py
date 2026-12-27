"""Queue schema and task data must belong to the same committed snapshot."""

import sqlite3
from contextlib import closing

import pytest
from chem_compute_core.sqlite_queue_consumer import SqliteQueueConsumer, SqliteQueueIntegrityError

from .test_queue_completion_receipts import _spec


@pytest.mark.parametrize("damage", [
    "DROP TABLE queue_tasks",
    "DROP TABLE queue_meta",
    "DELETE FROM queue_meta WHERE key = 'schema_version'",
    "ALTER TABLE queue_tasks RENAME COLUMN record_json TO future_json",
])
def test_cold_open_cannot_reinitialize_partial_queue(tmp_path, damage):
    path = tmp_path / "queue.db"
    queue = SqliteQueueConsumer(database_path=path)
    queue.enqueue_task(_spec("sample"))
    claim = queue.claim_ready_task(task_id="sample", claim_id="awaiting_receipt")
    backup = tmp_path / "snapshot.db"
    with closing(sqlite3.connect(path)) as db, closing(sqlite3.connect(backup)) as snapshot:
        db.backup(snapshot)
        db.execute(damage)
        db.commit()
    damaged = path.read_bytes()
    with pytest.raises(SqliteQueueIntegrityError):
        SqliteQueueConsumer(database_path=path)
    assert path.read_bytes() == damaged
    assert SqliteQueueConsumer(database_path=backup).get_task("sample") == claim


def test_marker_and_row_read_share_one_wal_snapshot(tmp_path, monkeypatch):
    path = tmp_path / "queue.db"
    queue = SqliteQueueConsumer(database_path=path)
    expected = queue.enqueue_task(_spec("sample"))
    with closing(sqlite3.connect(path)) as writer:
        assert writer.execute("PRAGMA journal_mode = WAL").fetchone() == ("wal",)
        verify = queue._assert_schema

        def migrate_after_check(connection):
            verify(connection)
            with writer:
                writer.execute("UPDATE queue_meta SET value='future'")
                writer.execute("DELETE FROM queue_tasks")

        with monkeypatch.context() as patch:
            patch.setattr(queue, "_assert_schema", migrate_after_check)
            assert queue.get_task("sample") == expected
        with pytest.raises(SqliteQueueIntegrityError, match="schema marker drift"):
            queue.get_task("sample")
