from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from chem_compute_core.contracts import RunnerQueueState
from chem_compute_core.in_memory_queue_consumer import InMemoryQueueConsumer
from chem_compute_core.sqlite_queue_consumer import SqliteQueueConsumer, SqliteQueueIntegrityError

from .test_queue_completion_receipts import _spec


@pytest.fixture(params=["memory", "sqlite"])
def clients(request, tmp_path):
    if request.param == "memory":
        queue = InMemoryQueueConsumer()
        return queue, queue
    path = tmp_path / "worker.sqlite3"
    return SqliteQueueConsumer(database_path=path), SqliteQueueConsumer(database_path=path)


def test_retry_only_exposes_failure_while_waiting_for_redispatch(clients):
    first, peer = clients
    first.enqueue_task(_spec("work"))
    first.mark_dispatched(task_id="work", run_id="run1", runner_profile_ref="local.fixture")
    waiting = peer.mark_failed(task_id="work", failure_message="unavailable")
    assert waiting.retry_count == 1 and waiting.failure_message == "unavailable"
    retried = first.mark_dispatched(
        task_id="work", run_id="run2", runner_profile_ref="local.fixture"
    )
    assert retried.retry_count == 1 and retried.failure_message is None
    assert peer.get_task("work") == retried


@pytest.mark.parametrize("state", [RunnerQueueState.RUNNING, RunnerQueueState.FAILED])
def test_unbound_poll_cannot_activate_or_finish_a_pending_retry(clients, state):
    first, peer = clients
    first.enqueue_task(_spec("work"))
    first.mark_dispatched(task_id="work", run_id="old", runner_profile_ref="local.fixture")
    waiting = peer.mark_failed(task_id="work", failure_message="recoverable")
    with pytest.raises(ValueError, match="queue_attempt_identity_mismatch"):
        first.update_runner_state(task_id="work", runner_state=state)
    assert peer.get_task("work") == waiting
    assert peer.get_ready_tasks() == (waiting,)


@pytest.mark.parametrize("operation", ["cancel", "fail", "poll"])
def test_unresolved_submission_claim_survives_late_mutation(clients, operation):
    first, peer = clients
    first.enqueue_task(_spec("work"))
    claim = first.claim_ready_task(task_id="work", claim_id="uncertain")
    with pytest.raises(ValueError, match="dispatch_claim_conflict"):
        if operation == "cancel":
            peer.cancel_task("work")
        elif operation == "fail":
            peer.mark_failed(task_id="work", failure_message="late")
        else:
            peer.update_runner_state(task_id="work", runner_state=RunnerQueueState.RUNNING)
    assert peer.get_dispatch_claims() == (claim,)
    assert not peer.get_ready_tasks()
    assert first.bind_recovered_dispatch(expected=claim, run_id="accepted").run_id == "accepted"


@pytest.mark.parametrize("operation", ["poll", "retry", "cancelled"])
def test_terminal_attempt_cannot_be_reopened_by_late_result(clients, operation):
    first, peer = clients
    first.enqueue_task(_spec("work"))
    run = first.mark_dispatched(task_id="work", run_id="run", runner_profile_ref="local.fixture")
    identity = dict(task_id="work", expected_run_id="run", expected_attempt_id=run.attempt_id)
    if operation == "cancelled":
        terminal = first.cancel_task(**identity)
    else:
        terminal = first.mark_completed(**identity, evidence_refs=("evidence",))
    with pytest.raises(ValueError, match="queue_attempt_identity_mismatch"):
        if operation == "retry":
            peer.mark_failed(**identity, failure_message="late", retryable=True)
        else:
            peer.update_runner_state(**identity, runner_state=RunnerQueueState.RUNNING)
    assert peer.update_runner_state(**identity, runner_state=terminal.runner_state) == terminal
    assert first.get_task("work") == terminal


def test_concurrent_collection_replays_one_bound_receipt(clients):
    first, peer = clients
    first.enqueue_task(_spec("parent"))
    first.enqueue_task(_spec("child", depends_on=("parent",)))
    run = first.mark_dispatched(task_id="parent", run_id="run", runner_profile_ref="local.fixture")
    identity = dict(task_id="parent", expected_run_id="run", expected_attempt_id=run.attempt_id)
    barrier = Barrier(2, timeout=5)

    def finish(client):
        barrier.wait()
        return client.mark_completed(**identity, evidence_refs=("evidence",))

    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.map(finish, clients)
    assert a == b and a.completion_receipt
    with pytest.raises(ValueError, match="queue_completion_receipt_conflict"):
        first.mark_completed(**identity, evidence_refs=("other",))
    with pytest.raises(ValueError, match="queue_completion_receipt_conflict"):
        peer.mark_completed(
            **identity,
            evidence_refs=("evidence",),
            completion_receipt=a.completion_receipt.model_copy(update={"receipt_id": "other"}),
        )
    assert peer.get_task("parent") == a
    assert [r.spec.task_id for r in first.get_ready_tasks()] == ["child"]


def test_claim_rechecks_parent_evidence_after_listing(clients):
    first, peer = clients
    first.enqueue_task(_spec("parent"))
    first.enqueue_task(_spec("child", depends_on=("parent",)))
    first.mark_dispatched(task_id="parent", run_id="run", runner_profile_ref="local.fixture")
    complete = first.mark_completed(task_id="parent", evidence_refs=("evidence",))
    assert [r.spec.task_id for r in peer.get_ready_tasks()] == ["child"]
    broken = complete.model_copy(update={"produced_evidence_refs": ()})
    if isinstance(first, SqliteQueueConsumer):
        with first._write_transaction() as connection:
            first._store_record(connection, broken)
    else:
        first._tasks["parent"] = broken
    with pytest.raises(ValueError, match="queue_dependency_receipt_invalid"):
        peer.claim_ready_task(task_id="child", claim_id="stale")
    assert first.get_dispatch_claims() == ()


def test_sqlite_child_release_error_rolls_back_parent_and_allows_recollection(tmp_path):
    path = tmp_path / "queue.sqlite3"
    queue = SqliteQueueConsumer(database_path=path)
    queue.enqueue_task(_spec("parent"))
    pending = queue.enqueue_task(_spec("child", depends_on=("parent",)))
    parent = queue.mark_dispatched(
        task_id="parent", run_id="r1", runner_profile_ref="local.fixture"
    )
    with queue._write_transaction() as conn:
        conn.execute(
            "create trigger pause_release before update on queue_tasks when new.task_id='child' "
            "begin select raise(abort, 'unavailable'); end"
        )
    with pytest.raises(SqliteQueueIntegrityError, match="transaction failed"):
        queue.mark_completed(task_id="parent", evidence_refs=("evidence",))
    peer = SqliteQueueConsumer(database_path=path)
    assert peer.get_task("parent") == parent
    assert peer.get_task("child") == pending
    with peer._write_transaction() as conn:
        conn.execute("drop trigger pause_release")
    complete = peer.mark_completed(task_id="parent", evidence_refs=("evidence",))
    assert complete.completion_receipt
    assert queue.mark_completed(task_id="parent", evidence_refs=("evidence",)) == complete
    assert [task.spec.task_id for task in queue.get_ready_tasks()] == ["child"]


@pytest.mark.parametrize(
    "damage",
    [
        {"dispatch_claim_id": "lost"},
        {"dispatch_claim_contract_version": "future"},
    ],
)
def test_sqlite_invalid_claim_stays_unavailable_after_restart(tmp_path, damage):
    path = tmp_path / "queue.sqlite3"
    queue = SqliteQueueConsumer(database_path=path)
    task = queue.enqueue_task(_spec("work"))
    if "dispatch_claim_contract_version" in damage:
        task = queue.claim_ready_task(task_id="work", claim_id="unknown")
    with queue._write_transaction() as conn:
        queue._store_record(conn, task.model_copy(update=damage))
    peer = SqliteQueueConsumer(database_path=path)
    with pytest.raises(SqliteQueueIntegrityError, match="queue dispatch claim"):
        peer.get_ready_tasks()
    with pytest.raises(SqliteQueueIntegrityError, match="queue dispatch claim"):
        peer.claim_ready_task(task_id="work", claim_id="replacement")


@pytest.mark.parametrize("write", [False, True])
def test_sqlite_queue_restart_does_not_replace_temporarily_missing_database(tmp_path, write):
    path = tmp_path / "queue ?#状态.sqlite3"
    queue = SqliteQueueConsumer(database_path=path)
    first = queue.enqueue_task(_spec("work"))
    backup = path.rename(tmp_path / "backup.sqlite3")
    with pytest.raises(SqliteQueueIntegrityError):
        if write:
            queue.claim_ready_task(task_id="work", claim_id="lost")
        else:
            queue.get_task("work")
    assert not path.exists()
    backup.rename(path)
    assert queue.get_task("work") == first
