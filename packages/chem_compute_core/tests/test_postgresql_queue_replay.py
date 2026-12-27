"""Exercise lost-claim recovery and heartbeat observation in dedicated schemas."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from chem_compute_core.contracts import RunnerQueueState
from chem_compute_core.in_memory_runner_dispatcher import MockEngineRunner
from chem_compute_core.postgresql_queue_consumer import PostgresqlQueueConsumer

from . import test_real_postgresql_integration as pg


@pytest.mark.skipif(not pg.POSTGRESQL_AVAILABLE, reason="PostgreSQL test database unavailable")
class TestQueueRetry:
    test_schema = pg.TestRealPostgresqlIntegration.test_schema
    test_profile = pg.TestRealPostgresqlIntegration.test_profile
    queue = pg.TestRealPostgresqlIntegration.queue

    def test_rejected_actions_do_not_change_postgres_ownership(self, queue):
        from .test_queue_storage_recovery import _check_replay_after_rejected_actions

        _check_replay_after_rejected_actions(queue, pg._spec())

    def test_suppressed_child_release_rolls_back_siblings_and_completion(self, queue):
        from contextlib import closing

        from chem_compute_core._postgresql_connections import connect_profile

        queue.enqueue_task(pg._spec())
        children = [queue.enqueue_task(pg._spec(name, ("parent",))) for name in ("a", "b")]
        parent = queue.mark_dispatched(task_id="parent", run_id="r1", runner_profile_ref="local.mock")
        args = dict(
            task_id="parent", evidence_refs=("evidence",),
            expected_run_id="r1", expected_attempt_id=parent.attempt_id,
        )
        schema = queue._profile.schema_name
        with closing(connect_profile(queue._profile)) as db, db.cursor() as cursor:
            assert schema.startswith("test_campaign_queue_")
            cursor.execute(
                f"create function {schema}.ignore_release() returns trigger "
                "language plpgsql as $$begin return null; end;$$"
            )
            cursor.execute(
                f"create trigger ignore_release before update on {schema}.queue_tasks "
                f"for each row when (new.task_id='b') execute function {schema}.ignore_release()"
            )
            db.commit()
            with pytest.raises(ValueError, match="queue_dependency_release_incomplete"):
                queue.mark_completed(**args)
            assert queue.get_task("parent") == parent
            assert [queue.get_task(name) for name in ("a", "b")] == children
            cursor.execute(f"drop trigger ignore_release on {schema}.queue_tasks")
            db.commit()
        result = queue.mark_completed(**args)
        assert result.completion_receipt and queue.mark_completed(**args) == result
        assert {row.spec.task_id for row in queue.get_ready_tasks()} == {"a", "b"}

    def test_child_release_db_error_rolls_back_parent_and_allows_recollection(self, queue):
        from contextlib import closing

        from chem_compute_core._postgresql_connections import connect_profile
        from psycopg2.errors import CheckViolation

        queue.enqueue_task(pg._spec())
        pending = queue.enqueue_task(pg._spec("child", ("parent",)))
        parent = queue.mark_dispatched(
            task_id="parent", run_id="r1", runner_profile_ref="local.mock"
        )
        details = dict(
            task_id="parent",
            evidence_refs=("evidence",),
            expected_run_id="r1",
            expected_attempt_id=parent.attempt_id,
        )
        with closing(connect_profile(queue._profile)) as conn, conn.cursor() as cursor:
            cursor.execute(
                "alter table queue_tasks add constraint pause_release "
                "check (task_id <> 'child' or state <> 'ready')"
            )
            conn.commit()
            with pytest.raises(CheckViolation):
                queue.mark_completed(**details)
            assert queue.get_task("parent") == parent
            assert queue.get_task("child") == pending
            cursor.execute("alter table queue_tasks drop constraint pause_release")
            conn.commit()
        completed = queue.mark_completed(**details)
        assert completed.completion_receipt and queue.mark_completed(**details) == completed
        assert [task.spec.task_id for task in queue.get_ready_tasks()] == ["child"]

    @pytest.mark.parametrize("state", [RunnerQueueState.RUNNING, RunnerQueueState.FAILED])
    def test_unbound_poll_cannot_activate_or_finish_a_pending_retry(self, queue, state):
        queue.enqueue_task(pg._spec())
        queue.mark_dispatched(task_id="parent", run_id="old", runner_profile_ref="local.mock")
        waiting = queue.mark_failed(task_id="parent", failure_message="recoverable")
        with pytest.raises(ValueError, match="queue_attempt_identity_mismatch"):
            queue.update_runner_state(task_id="parent", runner_state=state)
        assert queue.get_task("parent") == waiting
        assert queue.get_ready_tasks() == (waiting,)

    def test_claim_release_and_stale_failure_across_connections(self, queue):
        queue.enqueue_task(pg._spec())
        peer = PostgresqlQueueConsumer(
            profile=queue._profile,
            connection_pool_size=0,
            authorization_ticket_resolver=pg._queue_ticket,
        )
        barrier = Barrier(2, timeout=10)

        def claim(client):
            barrier.wait()
            try:
                return client.claim_ready_task(task_id="parent", claim_id="unconfirmed")
            except ValueError as error:
                assert str(error) == "dispatch_claim_conflict"
                return None

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(claim, (queue, peer)))
        assert results.count(None) == 1
        with pytest.raises(ValueError, match="dispatch_claim_conflict"):
            peer.release_dispatch_claim(task_id="parent", claim_id="other")
        assert not queue.get_ready_tasks()
        peer.release_dispatch_claim(task_id="parent", claim_id="unconfirmed")
        first = queue.mark_dispatched(
            task_id="parent", run_id="r1", runner_profile_ref="local.mock"
        )
        prior = dict(task_id="parent", expected_run_id="r1", expected_attempt_id=first.attempt_id)
        retry = peer.mark_failed(**prior, failure_message="recoverable")
        assert retry.retry_count == 1 and not retry.attempt_id and not retry.run_id
        second = peer.mark_dispatched(
            task_id="parent", run_id="r2", runner_profile_ref="local.mock"
        )
        assert second.failure_message is None
        with pytest.raises(ValueError, match="queue_attempt_identity_mismatch"):
            queue.mark_failed(**prior, failure_message="late", retryable=False)
        assert queue.get_task("parent") == second
        final = queue.mark_failed(
            task_id="parent",
            expected_run_id="r2",
            expected_attempt_id=second.attempt_id,
            failure_message="final",
            retryable=False,
        )
        assert final.is_terminal and final.failure_message == "final"
        assert (
            peer.update_runner_state(task_id="parent", runner_state=RunnerQueueState.FAILED)
            == final
        )
        assert not peer.get_ready_tasks()

    def test_heartbeat_recovery_preserves_reserved_capacity(self, queue):
        owner, peer = pg._registry(queue._profile), pg._registry(queue._profile)
        runner = MockEngineRunner(engine_family="vasp", max_concurrent=1)
        owner.register_runner(runner_id="runner", engine_family="vasp", runner=runner)
        submitted = owner.dispatch_task(pg._request())
        assert submitted.run_id
        with pg.psycopg2.connect(pg.TEST_DSN) as conn, conn.cursor() as cursor:
            cursor.execute(
                f"UPDATE {queue._profile.schema_name}.runner_registrations "
                "SET last_heartbeat=now()-interval '30 minutes' WHERE runner_id='runner'"
            )
        assert peer.cleanup_stale_runners() == 1
        assert peer.cleanup_stale_runners() == 0
        assert not owner.get_capabilities(engine_family="vasp")
        owner.update_runner_heartbeat(runner_id="runner")
        assert peer.get_capabilities(engine_family="vasp")[0].available_capacity == 0
        with pytest.raises(ValueError, match="not in terminal"):
            owner.collect_artifacts(run_id=submitted.run_id)
        runner.advance_to_completed(submitted.run_id)
        assert owner.get_runner_status(run_id=submitted.run_id).is_terminal
        assert peer.get_capabilities(engine_family="vasp")[0].available_capacity == 1
        assert peer.recover_dispatch(pg._request()) == submitted
