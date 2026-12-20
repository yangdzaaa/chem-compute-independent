"""Real PostgreSQL integration tests for Campaign Queue.

This test module runs against a real PostgreSQL instance to verify that
PostgreSQL-backed queue consumer and runner registry implementations work correctly.

Set CHEM_COMPUTE_TEST_DURABLE_STATE_DSN to an isolated test database.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from urllib.parse import urlunsplit

import pytest

# Skip the module (instead of failing collection) when psycopg2 is not installed.
psycopg2 = pytest.importorskip("psycopg2")

from chem_compute_core.authorization import AuthorizationTicketModel, SideEffectLevel
from chem_compute_core.contracts import (
    DomainRef,
    RunnerQueueState,
    SecretRef,
    SecretScope,
)
from chem_compute_core.metadata_store import (
    MetadataStoreBackend,
    MetadataStoreProfile,
    StoragePlane,
)
from chem_compute_core.postgresql_queue_consumer import PostgresqlQueueConsumer
from chem_compute_core.queue_consumer import (
    QueueTaskPriority,
    QueueTaskSpec,
    QueueTaskState,
)

# Only probe the explicitly configured test database.
TEST_DSN = os.environ.get("CHEM_COMPUTE_TEST_DURABLE_STATE_DSN", "").strip()
TEST_PARAMETERS = psycopg2.extensions.parse_dsn(TEST_DSN) if TEST_DSN else {}
try:
    if not TEST_DSN:
        raise RuntimeError("PostgreSQL test DSN not configured")
    conn = psycopg2.connect(TEST_DSN, connect_timeout=3)
    conn.close()
    POSTGRESQL_AVAILABLE = True
except Exception:
    POSTGRESQL_AVAILABLE = False


def _queue_ticket(ref: DomainRef) -> AuthorizationTicketModel:
    return AuthorizationTicketModel(
        authorization_ticket_id=ref.ref_id,
        approval_decision_ref="decision.postgresql.fixture",
        side_effect_level=SideEffectLevel.P1,
        allowed_actions=["queue.enqueue", "queue.dispatch"],
        runner_profile_refs=["local.mock"],
        resource_limits={"max_cpus": 1, "max_walltime_minutes": 5},
        target_environment="test",
        stop_conditions=["Only mutate this test schema; never submit an engine job."],
        expires_at=datetime.now(UTC) + timedelta(hours=1),
    )


@pytest.mark.skipif(
    not POSTGRESQL_AVAILABLE,
    reason="Configured PostgreSQL test database unavailable",
)
class TestRealPostgresqlIntegration:
    """Real PostgreSQL integration tests for queue and runner."""

    @pytest.fixture
    def test_schema(self) -> str:
        """Generate unique test schema name."""
        timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
        return f"test_campaign_queue_{timestamp}"

    @pytest.fixture
    def test_profile(self, test_schema: str, monkeypatch: pytest.MonkeyPatch) -> MetadataStoreProfile:
        """Create test metadata store profile for PostgreSQL."""
        # Set environment variables for SecretRef
        monkeypatch.setenv("CHEM_COMPUTE_TEST_DB_USER", TEST_PARAMETERS.get("user", "postgres"))
        monkeypatch.setenv("CHEM_COMPUTE_TEST_DB_PASSWORD", TEST_PARAMETERS.get("password", ""))
        host = TEST_PARAMETERS.get("host", "localhost")
        authority = f"[{host}]" if ":" in host else host
        authority += ":" + TEST_PARAMETERS.get("port", "5432")

        return MetadataStoreProfile(
            profile_id="test.postgresql.queue.real",
            backend=MetadataStoreBackend.POSTGRESQL,
            database_uri=urlunsplit(("postgresql", authority, "/" + TEST_PARAMETERS["dbname"], "", "")),
            authorization_ref="auth.test.postgresql.real",
            target_environment="test",
            storage_plane=StoragePlane.POSTGRESQL,
            local_only=False,
            shared_infrastructure_allowed=False,
            persistent_write_scope="postgresql_schema_only",
            requested_side_effect_level=SideEffectLevel.P4,
            schema_name=test_schema,
            username_secret_ref=SecretRef(
                secret_id="test.postgres.user",
                env_var="CHEM_COMPUTE_TEST_DB_USER",
                scope=SecretScope.LOCAL_DEV,
                description="Test PostgreSQL username",
            ),
            password_secret_ref=SecretRef(
                secret_id="test.postgres.password",
                env_var="CHEM_COMPUTE_TEST_DB_PASSWORD",
                scope=SecretScope.LOCAL_DEV,
                description="Test PostgreSQL password",
            ),
            ssl_mode="disable",
        )

    @pytest.fixture
    def queue(self, test_profile: MetadataStoreProfile) -> PostgresqlQueueConsumer:
        """Create PostgreSQL queue consumer with test profile."""
        queue = PostgresqlQueueConsumer(profile=test_profile, authorization_ticket_resolver=_queue_ticket)
        try:
            yield queue
        finally:
            for connection in queue._connections:
                connection.close()
            with psycopg2.connect(TEST_DSN) as connection, connection.cursor() as cursor:
                cursor.execute(psycopg2.sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(psycopg2.sql.Identifier(test_profile.schema_name)))

    def test_postgresql_queue_enqueue_and_fetch(
        self,
        queue: PostgresqlQueueConsumer,
    ) -> None:
        """Test basic enqueue and fetch operations."""
        auth_ref = DomainRef(ref_type="authorization", ref_id="auth.test.001")
        decision_ref = DomainRef(
            ref_type="research_decision", ref_id="decision.test.001"
        )

        # Enqueue a task
        spec = QueueTaskSpec(
            task_id="pg-test-task-001",
            campaign_id="pg-campaign-001",
            graph_id="pg-graph-001",
            node_id="pg-node-001",
            engine_family="vasp",
            runner_profile_ref="local.mock",
            task_payload={"input": "test_data"},
            authorization_ref=auth_ref,
            decision_package_ref=decision_ref,
            priority=QueueTaskPriority.NORMAL,
        )

        record = queue.enqueue_task(spec)

        # Verify record
        assert record.spec.task_id == "pg-test-task-001"
        assert record.state == QueueTaskState.READY
        assert record.spec.campaign_id == "pg-campaign-001"

        # Fetch ready tasks
        ready_tasks = queue.get_ready_tasks(limit=10)
        assert len(ready_tasks) == 1
        assert ready_tasks[0].spec.task_id == "pg-test-task-001"

    def test_postgresql_queue_state_transitions(
        self,
        queue: PostgresqlQueueConsumer,
    ) -> None:
        """Test task state transitions: READY -> DISPATCHED -> RUNNING -> COMPLETED."""
        auth_ref = DomainRef(ref_type="authorization", ref_id="auth.test.002")
        decision_ref = DomainRef(
            ref_type="research_decision", ref_id="decision.test.002"
        )

        # Enqueue task
        spec = QueueTaskSpec(
            task_id="pg-test-task-002",
            campaign_id="pg-campaign-002",
            graph_id="pg-graph-002",
            node_id="pg-node-002",
            engine_family="gaussian",
            runner_profile_ref="local.mock",
            task_payload={"calculation": "opt"},
            authorization_ref=auth_ref,
            decision_package_ref=decision_ref,
        )

        queue.enqueue_task(spec)

        # Mark as dispatched
        dispatched = queue.mark_dispatched(
            task_id="pg-test-task-002",
            run_id="run-002",
            runner_profile_ref="local.mock",
        )

        # Update runner state to RUNNING
        queue.update_runner_state(
            task_id="pg-test-task-002",
            runner_state=RunnerQueueState.RUNNING,
            expected_run_id=dispatched.run_id,
            expected_attempt_id=dispatched.attempt_id,
        )

        # Mark as completed
        queue.mark_completed(
            task_id="pg-test-task-002",
            evidence_refs=("evidence.001", "evidence.002"),
            expected_run_id=dispatched.run_id,
            expected_attempt_id=dispatched.attempt_id,
        )

        # Verify final state (get_ready_tasks should not return completed tasks)
        ready_tasks = queue.get_ready_tasks(limit=10)
        completed_ids = [t.spec.task_id for t in ready_tasks]
        assert "pg-test-task-002" not in completed_ids

    def test_postgresql_queue_dependency_resolution(
        self,
        queue: PostgresqlQueueConsumer,
    ) -> None:
        """Test dependency resolution: dependent task waits for prerequisite."""
        auth_ref = DomainRef(ref_type="authorization", ref_id="auth.test.003")
        decision_ref = DomainRef(
            ref_type="research_decision", ref_id="decision.test.003"
        )

        # Enqueue prerequisite task
        prereq_spec = QueueTaskSpec(
            task_id="pg-test-task-prereq",
            campaign_id="pg-campaign-003",
            graph_id="pg-graph-003",
            node_id="pg-node-prereq",
            engine_family="vasp",
            runner_profile_ref="local.mock",
            task_payload={},
            authorization_ref=auth_ref,
            decision_package_ref=decision_ref,
        )
        queue.enqueue_task(prereq_spec)

        # Enqueue dependent task
        dependent_spec = QueueTaskSpec(
            task_id="pg-test-task-dependent",
            campaign_id="pg-campaign-003",
            graph_id="pg-graph-003",
            node_id="pg-node-dependent",
            engine_family="vasp",
            runner_profile_ref="local.mock",
            task_payload={},
            authorization_ref=auth_ref,
            decision_package_ref=decision_ref,
            depends_on_task_ids=("pg-test-task-prereq",),
        )
        queue.enqueue_task(dependent_spec)

        # Get ready tasks - should only return prerequisite
        ready_tasks = queue.get_ready_tasks(limit=10)
        ready_ids = [t.spec.task_id for t in ready_tasks]
        assert "pg-test-task-prereq" in ready_ids
        assert "pg-test-task-dependent" not in ready_ids

        # Complete prerequisite
        dispatched = queue.mark_dispatched(
            task_id="pg-test-task-prereq",
            run_id="run-prereq",
            runner_profile_ref="local.mock",
        )
        queue.update_runner_state(
            task_id="pg-test-task-prereq",
            runner_state=RunnerQueueState.RUNNING,
            expected_run_id=dispatched.run_id,
            expected_attempt_id=dispatched.attempt_id,
        )
        queue.mark_completed(
            task_id="pg-test-task-prereq",
            evidence_refs=("evidence.prereq",),
            expected_run_id=dispatched.run_id,
            expected_attempt_id=dispatched.attempt_id,
        )

        # Now dependent task should be ready
        ready_tasks = queue.get_ready_tasks(limit=10)
        ready_ids = [t.spec.task_id for t in ready_tasks]
        assert "pg-test-task-dependent" in ready_ids
        late = queue.enqueue_task(dependent_spec.model_copy(update={"task_id": "late"}))
        assert late.state == QueueTaskState.READY
        assert queue.get_ready_tasks(task_id="late", limit=1) == (late,)

    def test_scope_recovery_and_idle_connections(self, queue):
        from psycopg2.extensions import TRANSACTION_STATUS_IDLE

        spec = QueueTaskSpec(
            task_id="first", campaign_id="other", graph_id="graph", node_id="n",
            engine_family="vasp", runner_profile_ref="local.mock", task_payload={},
            authorization_ref=DomainRef(ref_type="authorization", ref_id="auth.first"),
            decision_package_ref=DomainRef(ref_type="research_decision", ref_id="decision.test"),
        )
        queue.enqueue_task(spec)
        target = queue.enqueue_task(spec.model_copy(update={
            "task_id": "second", "campaign_id": "target",
            "authorization_ref": DomainRef(ref_type="authorization", ref_id="auth.second"),
            "enqueued_at": datetime.now(UTC),
        }))
        queue.get_task("second")
        assert all(c.get_transaction_status() == TRANSACTION_STATUS_IDLE for c in queue._connections)
        queue._connections[-1].close()
        assert queue.get_ready_tasks(campaign_id="target", limit=1) == (target,)
        with pytest.raises(ValueError, match="dispatch_runner_profile_mismatch"):
            queue.mark_dispatched(task_id="second", run_id="wrong", runner_profile_ref="wrong")
        observed = queue.claim_ready_task(task_id="second", claim_id="claim")
        assert queue.get_dispatch_claims(engine_family="orca") == ()
        assert queue.get_dispatch_claims(campaign_id="target") == (observed,)
        with pytest.raises(ValueError, match="recovery_claim_snapshot_changed"):
            queue.bind_recovered_dispatch(
                expected=observed.model_copy(update={"retry_count": 1}), run_id="accepted",
            )
        recovered = queue.bind_recovered_dispatch(expected=observed, run_id="accepted")
        assert recovered.run_id == "accepted" and recovered.state == QueueTaskState.DISPATCHED

    def test_dispatchable_limit_skips_expired_authority(self, queue):
        spec = QueueTaskSpec(
            task_id="first", campaign_id="batch", graph_id="graph", node_id="n",
            engine_family="vasp", runner_profile_ref="local.mock", task_payload={},
            authorization_ref=DomainRef(ref_type="authorization", ref_id="auth.one"),
            decision_package_ref=DomainRef(ref_type="research_decision", ref_id="decision.test"),
        )
        queue.enqueue_task(spec)
        valid = queue.enqueue_task(spec.model_copy(update={
            "task_id": "second", "enqueued_at": datetime.now(UTC),
            "authorization_ref": DomainRef(ref_type="authorization", ref_id="auth.two"),
        }))
        peer = PostgresqlQueueConsumer(
            profile=queue._profile, connection_pool_size=0,
            authorization_ticket_resolver=lambda ref: _queue_ticket(ref) if ref.ref_id == "auth.two" else None,
        )
        assert peer.get_ready_tasks(limit=1) == (valid,)
        with pytest.raises(ValueError):
            peer.claim_ready_task(task_id="first", claim_id="revoked")
        assert queue.get_task("first").dispatch_claim_id is None

    def test_concurrent_parents_release_one_successor(self, queue, monkeypatch):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        spec = QueueTaskSpec(
            task_id="child", campaign_id="batch", graph_id="graph", node_id="child",
            engine_family="vasp", runner_profile_ref="local.mock", task_payload={},
            authorization_ref=DomainRef(ref_type="authorization", ref_id="auth.one"),
            decision_package_ref=DomainRef(ref_type="research_decision", ref_id="decision.test"),
            depends_on_task_ids=("p1", "p2"),
        )
        for parent in spec.depends_on_task_ids:
            queue.enqueue_task(spec.model_copy(update={
                "task_id": parent, "node_id": parent, "depends_on_task_ids": (),
            }))
            queue.mark_dispatched(task_id=parent, run_id="run." + parent, runner_profile_ref="local.mock")
        queue.enqueue_task(spec)
        assert queue.get_active_tasks(campaign_id="other", limit=1) == ()
        assert len(queue.get_active_tasks(campaign_id="batch", graph_id="graph")) == 2
        barrier = Barrier(2, timeout=10)
        check = queue._check_and_update_dependents

        def simultaneous_check(cursor, parent):
            barrier.wait()
            check(cursor, parent)

        monkeypatch.setattr(queue, "_check_and_update_dependents", simultaneous_check)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(queue.mark_completed, task_id=key, evidence_refs=("output." + key,))
                for key in spec.depends_on_task_ids
            ]
            for future in futures:
                future.result(timeout=15)
        assert [task.spec.task_id for task in queue.get_ready_tasks()] == ["child"]

    def test_registry_dispatch_and_reconnect_with_original_claim(self, queue, monkeypatch):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event

        from chem_compute_core.in_memory_runner_dispatcher import MockEngineRunner
        from chem_compute_core.postgresql_runner_registry import PostgresqlRunnerRegistry
        from chem_compute_core.runner_dispatcher import RunnerDispatchReceipt, RunnerDispatchRequest

        connect = psycopg2.connect

        def isolated_connect(**kwargs):
            assert kwargs["port"] == int(TEST_PARAMETERS["port"])
            assert kwargs["database"] == TEST_PARAMETERS["dbname"]
            assert kwargs["user"] == TEST_PARAMETERS["user"]
            return connect(**kwargs)

        def registry():
            return PostgresqlRunnerRegistry(
                profile=queue._profile, connection_pool_size=0,
                authorization_ticket_resolver=lambda ref: _queue_ticket(ref).model_copy(update={
                    "allowed_actions": ["run.submit"], "side_effect_level": SideEffectLevel.P3,
                }),
            )

        with monkeypatch.context() as patch:
            patch.setattr(psycopg2, "connect", isolated_connect)
            owner, other = registry(), registry()
            runner = MockEngineRunner(engine_family="vasp", max_concurrent=1)
            other.register_runner(
                runner_id="unrelated", engine_family="vasp", runner=MockEngineRunner(engine_family="vasp"),
            )
            owner.register_runner(runner_id="local", engine_family="vasp", runner=runner)
            request = RunnerDispatchRequest(
                task_id="job", campaign_id="batch", engine_family="vasp", runner_profile_ref="local.mock",
                task_payload={"input": "test"}, dispatch_claim_id="claim", queue_task_spec_sha256="a" * 64,
                authorization_ref=DomainRef(ref_type="authorization", ref_id="auth.run"),
                decision_package_ref=DomainRef(ref_type="research_decision", ref_id="decision.run"),
            )
            submit = runner.submit_task
            started, release = Event(), Event()

            def held_submit(**kwargs):
                started.set()
                assert release.wait(10)
                return submit(**kwargs)

            patch.setattr(runner, "submit_task", held_submit)
            with ThreadPoolExecutor(max_workers=1) as pool:
                pending = pool.submit(owner.dispatch_task, request)
                try:
                    assert started.wait(10)
                    assert other.dispatch_task(request).failure_kind == "submission_uncertain"
                finally:
                    release.set()
                result = pending.result(timeout=10)
            assert isinstance(result, RunnerDispatchReceipt)
            assert other.recover_dispatch(request) == result
            with pytest.raises(ValueError, match="dispatch_claim_identity_conflict"):
                other.recover_dispatch(request.model_copy(update={"task_payload": {"input": "changed"}}))
            assert other.dispatch_task(request) == result
            assert other.dispatch_task(request.model_copy(update={"task_id": "wrong"})).failure_kind == "submission_uncertain"
            assert len(runner._runs) == 1
            runner.advance_to_completed(result.run_id)
            assert owner.get_runner_status(run_id=result.run_id).is_terminal
            assert owner.collect_artifacts(run_id=result.run_id)
            assert owner.get_runner_status(run_id=result.run_id).is_terminal
            assert any(c.available_capacity == 1 for c in owner.get_capabilities(engine_family="vasp"))

    def test_postgresql_queue_metrics(
        self,
        queue: PostgresqlQueueConsumer,
    ) -> None:
        """Test queue metrics reporting."""
        auth_ref = DomainRef(ref_type="authorization", ref_id="auth.test.004")
        decision_ref = DomainRef(
            ref_type="research_decision", ref_id="decision.test.004"
        )

        # Enqueue multiple tasks
        for i in range(5):
            spec = QueueTaskSpec(
                task_id=f"pg-test-task-metrics-{i:03d}",
                campaign_id="pg-campaign-metrics",
                graph_id="pg-graph-metrics",
                node_id=f"pg-node-{i:03d}",
                engine_family="vasp",
                runner_profile_ref="local.mock",
                task_payload={},
                authorization_ref=auth_ref,
                decision_package_ref=decision_ref,
            )
            queue.enqueue_task(spec)

        # Get metrics
        metrics = queue.get_metrics()
        total_tasks = (
            metrics.pending_count
            + metrics.ready_count
            + metrics.dispatched_count
            + metrics.running_count
            + metrics.completed_count
            + metrics.failed_count
            + metrics.blocked_count
        )
        assert total_tasks >= 5
        assert metrics.ready_count >= 5


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
