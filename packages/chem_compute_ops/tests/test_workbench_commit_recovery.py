"""Async operation receipts across lost acknowledgements and restarts."""

from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from threading import Barrier, BoundedSemaphore

import pytest
from chem_compute_core.durable_state import DurableStateWriteRequest
from chem_compute_ops.postgresql_durable_state_store import PostgresqlDurableStateStore
from chem_compute_ops.sqlite_durable_state_store import SqliteDurableStateStore
from chem_compute_ops.workbench_service import OPERATION_SCHEMA, OperationStore

from . import test_postgresql_durable_state_store as pg
from . import test_workbench_application_http as http

workbench = http.setup
fresh_schema = pg.fresh_schema


def test_busy_executor_still_returns_the_original_claim(workbench):
    service, project, application = workbench
    service._pending = BoundedSemaphore(1)
    args = {"request_id": "same"}
    try:
        first = service.enqueue(project, "task", "submit", args)
        existing = service.enqueue(project, "task", "submit", args)
        assert existing["operation_id"] == first["operation_id"]
        with pytest.raises(ValueError, match="request_identity_conflict"):
            service.enqueue(project, "other", "submit", args)
        with pytest.raises(RuntimeError, match="operation_queue_full"):
            service.enqueue(project, "other", "submit", {"request_id": "new"})
    finally:
        application.gate.set()
        service.close()
    assert len(application.calls) == 1
    assert not list(service.operations[project.id]._unfinished())


def test_missing_acceptance_ack_does_not_dispatch_when_not_persisted(workbench, monkeypatch):
    service, project, application = workbench
    store = service.operations[project.id]
    application.gate.set()

    def offline(request):
        raise TimeoutError("offline")

    with monkeypatch.context() as patch:
        patch.setattr(store.store, "compare_and_set", offline)
        with pytest.raises(TimeoutError, match="offline"):
            service.enqueue(project, "task", "submit", {"request_id": "retry"})
    assert not application.calls
    with pytest.raises(ValueError, match="operation_record_missing"):
        store.transition_accepted("a" * 32, status="running")
    service.enqueue(project, "task", "submit", {"request_id": "retry"})
    service.close()
    assert len(application.calls) == 1


def test_two_postgres_workers_cannot_consume_one_acceptance(fresh_schema):
    def open_store():
        return OperationStore(PostgresqlDurableStateStore(dsn=pg.DSN, schema=fresh_schema), "project")

    first, peer = open_store(), open_store()
    row, accepted = first.accept("submit", "task", {"request_id": "same"})
    assert accepted
    op = row["operation_id"]
    barrier = Barrier(2, timeout=10)

    def consume(store):
        barrier.wait()
        return store.transition_accepted(op, status="running")

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(consume, [first, peer])) == [False, True]
    before = peer.get(op)
    assert before["status"] == "running"
    assert not first.transition_accepted(op, status="failed")
    assert peer.get(op) == before
    final = first.update(op, status="completed", result={"job_id": "7"})
    assert peer.update(op, status="uncertain") == final
    assert open_store().accept("submit", "task", {"request_id": "same"}) == (final, False)
    assert [r.payload["status"] for r in first.store.read_history(first._key(op))] == [
        "accepted", "running", "completed",
    ]


def test_lost_acceptance_ack_does_not_strand_or_duplicate_a_request(workbench, monkeypatch):
    service, project, application = workbench
    application.gate.set()
    store = service.operations[project.id]
    write = store.store.compare_and_set

    def lose_reply(request):
        result = write(request)
        if result.status.value == "created":
            raise TimeoutError("lost acceptance acknowledgement")
        return result

    monkeypatch.setattr(store.store, "compare_and_set", lose_reply)
    supplied = {"request_id": "lost"}
    operation = service.enqueue(project, "task", "submit", supplied)
    peer = service.enqueue(project, "task", "submit", supplied)
    service.close()
    assert peer["operation_id"] == operation["operation_id"]
    assert store.get(operation["operation_id"])["status"] == "completed"
    assert len(application.calls) == 1


def test_executor_rejection_is_visible_on_retry_and_never_runs(workbench, monkeypatch):
    service, project, application = workbench
    supplied = {"request_id": "shutting-down"}

    def reject(*args):
        raise RuntimeError("executor closed")

    with monkeypatch.context() as patch:
        patch.setattr(service._executor, "submit", reject)
        with pytest.raises(RuntimeError, match="executor closed"):
            service.enqueue(project, "task", "submit", supplied)
    existing = service.enqueue(project, "task", "submit", supplied)
    service.close()
    assert existing["status"] == "failed"
    assert existing["error"]["code"] == "operation_not_scheduled"
    assert not application.calls


def test_obsolete_queued_callback_never_runs_after_interruption(workbench, monkeypatch):
    service, project, application = workbench
    store = service.operations[project.id]
    submit = service._executor.submit

    def deliver_late(callback, project_arg, backend, operation_id, action, arguments):
        assert backend is store
        assert store.transition_accepted(operation_id, status="uncertain")
        return submit(callback, project_arg, backend, operation_id, action, arguments)

    monkeypatch.setattr(service._executor, "submit", deliver_late)
    receipt = service.enqueue(project, "task", "cancel", {"request_id": "paused"})
    service.close()
    assert not application.calls
    assert store.get(receipt["operation_id"])["status"] == "uncertain"


@pytest.mark.parametrize("action", ["status", "submit", "cancel"])
def test_committed_completion_survives_lost_acknowledgement(workbench, monkeypatch, action):
    service, project, application = workbench
    application.gate.set()
    store = service.operations[project.id]
    write = store.store.compare_and_set
    commits = []

    def lose_reply(request):
        result = write(request)
        commits.append(request.payload["status"])
        if request.payload["status"] == "completed":
            raise TimeoutError("lost completion acknowledgement")
        return result

    monkeypatch.setattr(store.store, "compare_and_set", lose_reply)
    supplied = {"request_id": "test"}
    operation = service.enqueue(project, "task", action, supplied)
    service.close()
    assert len(application.calls) == 1
    reopened = OperationStore(store.store, project.id)
    reopened.recover()
    final = reopened.get(operation["operation_id"])
    assert final["status"] == "completed" and "error" not in final
    assert final["result"]["action"] == action
    assert commits == ["accepted", "running", "completed"]
    if action != "status":
        assert reopened.accept(action, "task", supplied) == (final, False)


@pytest.mark.parametrize("field", ["project_id", "operation_id", "schema_ref"])
def test_unrelated_operation_is_neither_returned_nor_rewritten(workbench, field):
    service, project, _ = workbench
    store = service.operations[project.id]
    operation, _ = store.accept("submit", "task", {"request_id": "original"})
    identifier = operation["operation_id"]
    key = store._key(identifier)
    payload = {**operation, "owner_pid": None}
    if field != "schema_ref":
        payload[field] = "f" * 32
    store.store.compare_and_set(DurableStateWriteRequest(
        key=key, schema_ref="future.v2" if field == "schema_ref" else OPERATION_SCHEMA,
        payload=payload, expected_revision=1, recorded_at=datetime.now(UTC),
    ))
    saved = store.store.read(key)
    for operation_call in (
        lambda: store.get(identifier),
        lambda: store.accept("submit", "task", {"request_id": "original"}),
        lambda: store.update(identifier, status="running"),
    ):
        with pytest.raises(ValueError, match="operation_record"):
            operation_call()
    good_id = "b" * 32
    store.update(good_id, action="status", status="running")
    store.recover()
    assert store.get(good_id)["status"] == "failed"
    assert store.store.read(key) == saved
    service.close()


def test_recovery_after_process_exit_preserves_unknown_and_completed_work(tmp_path):
    db = tmp_path / "state.db"
    program = """
import os, sys
from chem_compute_ops.sqlite_durable_state_store import SqliteDurableStateStore
from chem_compute_ops.workbench_service import OperationStore

store = OperationStore(SqliteDurableStateStore(database_path=sys.argv[1]), "project")
for request in ("unfinished", "recorded"):
    row, accepted = store.accept("submit", "task", {"request_id": request})
    assert accepted
    store.update(row["operation_id"], status="running")
    if request == "recorded":
        store.update(row["operation_id"], status="completed", result={"job_id": "17"})
os._exit(73)
"""
    child = subprocess.run(
        [sys.executable, "-c", program, os.fspath(db)], timeout=20, check=False,
    )
    assert child.returncode == 73
    store = OperationStore(SqliteDurableStateStore(database_path=db), "project")
    store.recover()
    for request, expected in [("unfinished", "uncertain"), ("recorded", "completed")]:
        row, accepted = store.accept("submit", "task", {"request_id": request})
        assert not accepted and row["status"] == expected
        if expected == "uncertain":
            assert row["error"]["reconcile_required"]
        else:
            assert row["result"] == {"job_id": "17"}
        store.recover()
        assert store.get(row["operation_id"]) == row
