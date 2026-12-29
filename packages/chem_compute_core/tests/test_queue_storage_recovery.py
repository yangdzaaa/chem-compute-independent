from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier

import pytest
from chem_compute_core.contracts import RunnerQueueState
from chem_compute_core.in_memory_queue_consumer import InMemoryQueueConsumer
from chem_compute_core.sqlite_queue_consumer import SqliteQueueConsumer, SqliteQueueIntegrityError

from .test_queue_completion_receipts import _spec


def _check_replay_after_rejected_actions(queue, spec):
    key = spec.task_id
    original = queue.enqueue_task(spec)
    for select in (queue.get_ready_tasks, queue.get_active_tasks, queue.get_dispatch_claims):
        with pytest.raises(ValueError, match="limit_invalid"):
            select(limit=0)
    with pytest.raises(ValueError, match="identity_required"):
        queue.claim_ready_task(task_id=key, claim_id=" ")
    with pytest.raises(ValueError, match="non-empty"):
        queue.mark_dispatched(task_id=key, run_id=" ", runner_profile_ref=spec.runner_profile_ref)
    with pytest.raises(ValueError):
        queue.mark_completed(task_id=key, evidence_refs=("unconfirmed",))
    missing = "missing"
    for method, fields in (
        (queue.mark_dispatched, {"run_id": "run", "runner_profile_ref": spec.runner_profile_ref}),
        (queue.claim_ready_task, {"claim_id": "missing"}),
        (queue.release_dispatch_claim, {"claim_id": "missing"}),
        (queue.update_runner_state, {"runner_state": RunnerQueueState.RUNNING}),
        (queue.mark_completed, {"evidence_refs": ("unconfirmed",)}),
        (queue.mark_failed, {"failure_message": "stale"}),
        (queue.cancel_task, {}),
    ):
        with pytest.raises(ValueError):
            method(task_id=missing, **fields)
        assert queue.get_task(missing) is None and queue.get_task(key) == original
    claim = queue.claim_ready_task(task_id=key, claim_id="current")
    with pytest.raises(ValueError, match="claim_conflict"):
        queue.release_dispatch_claim(task_id=key, claim_id="stale")
    with pytest.raises(ValueError):
        queue.mark_dispatched(
            task_id=key, run_id="run", runner_profile_ref=spec.runner_profile_ref, claim_id="stale",
        )
    assert queue.get_task(key) == claim
    queue.release_dispatch_claim(task_id=key, claim_id="current")
    with pytest.raises(ValueError):
        queue.mark_dispatched(
            task_id=key, run_id="run", runner_profile_ref=spec.runner_profile_ref, claim_id="current",
        )
    assert not queue.get_dispatch_claims()
    assert [task.spec.task_id for task in queue.get_ready_tasks()] == [key]


def test_rejected_actions_do_not_change_sqlite_ownership(tmp_path):
    _check_replay_after_rejected_actions(SqliteQueueConsumer(database_path=tmp_path / "q"), _spec("job"))


@pytest.mark.parametrize("step", ["enqueue", "claim", "parent", "child"])
def test_suppressed_queue_mutation_cannot_acknowledge_or_release_dependents(tmp_path, step):
    path = tmp_path / "tasks.sqlite3"
    queue = SqliteQueueConsumer(database_path=path)
    spec = _spec("parent")
    with closing(sqlite3.connect(path)) as conn:
        if step == "enqueue":
            conn.execute("create trigger ignore_write before insert on queue_tasks begin select raise(ignore); end")
            with pytest.raises(SqliteQueueIntegrityError, match="write_incomplete"):
                queue.enqueue_task(spec)
            assert queue.get_task("parent") is None
            conn.execute("drop trigger ignore_write")
        ready = queue.enqueue_task(spec)
        if step == "claim":
            conn.execute("create trigger ignore_write before update on queue_tasks begin select raise(ignore); end")
            with pytest.raises(SqliteQueueIntegrityError, match="write_incomplete"):
                queue.claim_ready_task(task_id="parent", claim_id="dispatch")
            assert queue.get_ready_tasks() == (ready,) and not queue.get_dispatch_claims()
            conn.execute("drop trigger ignore_write")
        pending = [queue.enqueue_task(_spec(name, depends_on=("parent",))) for name in ("a", "b")]
        run = queue.mark_dispatched(task_id="parent", run_id="run", runner_profile_ref="local.fixture")
        args = dict(task_id="parent", expected_run_id="run", expected_attempt_id=run.attempt_id,
                    evidence_refs=("result",))
        if step in {"parent", "child"}:
            target = "parent" if step == "parent" else "b"
            conn.execute(
                f"create trigger ignore_write before update on queue_tasks when new.task_id='{target}' "
                "begin select raise(ignore); end"
            )
            with pytest.raises(SqliteQueueIntegrityError, match="write_incomplete"):
                queue.mark_completed(**args)
            reopened = SqliteQueueConsumer(database_path=path)
            assert reopened.get_task("parent") == run
            assert [reopened.get_task(name) for name in ("a", "b")] == pending
            conn.execute("drop trigger ignore_write")
    result = queue.mark_completed(**args)
    assert result.completion_receipt and queue.mark_completed(**args) == result
    assert {row.spec.task_id for row in queue.get_ready_tasks()} == {"a", "b"}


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


def test_ready_descendant_loses_eligibility_after_ancestor_changes(clients):
    first, peer = clients
    for task_id, deps in (("root", ()), ("left", ("root",)), ("right", ("root",))):
        first.enqueue_task(_spec(task_id, depends_on=deps))
        first.mark_dispatched(task_id=task_id, run_id=f"run-{task_id}", runner_profile_ref="local.fixture")
        first.mark_completed(task_id=task_id, evidence_refs=(f"file-{task_id}",))
    first.enqueue_task(_spec("child", depends_on=("left", "right")))
    first.enqueue_task(_spec("independent"))
    root = first.get_task("root")

    def replace(record):
        if isinstance(first, SqliteQueueConsumer):
            with first._write_transaction() as connection:
                first._store_record(connection, record)
        else:
            first._tasks["root"] = record

    for change in (
        {"produced_evidence_refs": ()},
        {"spec": root.spec.model_copy(update={"depends_on_task_ids": ("left",)})},
        {"spec": root.spec.model_copy(update={"depends_on_task_ids": ("missing",)})},
    ):
        assert peer.get_ready_tasks(task_id="child")
        replace(root.model_copy(update=change))
        assert [r.spec.task_id for r in peer.get_ready_tasks()] == ["independent"]
        assert not peer.get_ready_tasks(task_id="child")
        with pytest.raises(ValueError, match="queue_dependency_receipt_invalid"):
            peer.claim_ready_task(task_id="child", claim_id="blocked")
        assert first.get_dispatch_claims() == ()
        replace(root)
    assert peer.claim_ready_task(task_id="child", claim_id="restored").dispatch_claim_id == "restored"


def test_shared_ancestry_checked_once_per_listing(monkeypatch):
    from chem_compute_core import queue_consumer

    queue = InMemoryQueueConsumer()
    for key, parents in (("root", ()), ("left", ("root",)), ("right", ("root",))):
        queue.enqueue_task(_spec(key, depends_on=parents))
        queue.mark_dispatched(task_id=key, run_id=f"run-{key}", runner_profile_ref="local.fixture")
        queue.mark_completed(task_id=key, evidence_refs=(f"out-{key}",))
    for index in range(1001):
        queue.enqueue_task(_spec(f"trial-{index}", depends_on=("left", "right")))

    original = queue_consumer.completion_receipt_blockers
    verified = []

    def count(record, *, dependency_task_id):
        verified.append(dependency_task_id)
        return original(record, dependency_task_id=dependency_task_id)

    monkeypatch.setattr(queue_consumer, "completion_receipt_blockers", count)
    for _ in range(2):
        verified.clear()
        assert len(queue.get_ready_tasks(limit=1001)) == 1001
        assert sorted(verified) == ["left", "right", "root"]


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
