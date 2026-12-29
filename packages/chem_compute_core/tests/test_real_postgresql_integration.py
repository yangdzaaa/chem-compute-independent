"""Real PostgreSQL integration tests for Campaign Queue.

This test module runs against a real PostgreSQL instance to verify that
PostgreSQL-backed queue consumer and runner registry implementations work correctly.

Set CHEM_COMPUTE_TEST_DURABLE_STATE_DSN to an isolated test database.
"""

from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Barrier
from urllib.parse import urlunsplit
from uuid import uuid4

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
from chem_compute_core.in_memory_runner_dispatcher import MockEngineRunner
from chem_compute_core.metadata_store import (
    MetadataStoreBackend,
    MetadataStoreProfile,
    StoragePlane,
)
from chem_compute_core.postgresql_queue_consumer import PostgresqlQueueConsumer
from chem_compute_core.postgresql_runner_registry import PostgresqlRunnerRegistry
from chem_compute_core.queue_consumer import (
    QueueTaskPriority,
    QueueTaskSpec,
    QueueTaskState,
)
from chem_compute_core.runner_dispatcher import (
    RunnerDispatchReceipt,
    RunnerDispatchRequest,
    RunnerResponseBindingError,
    RunnerSubmissionRejectedError,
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


def _spec(task_id="parent", dependencies=()):
    return QueueTaskSpec(
        task_id=task_id, campaign_id="batch", graph_id="graph", node_id=task_id,
        engine_family="vasp", runner_profile_ref="local.mock", task_payload={},
        authorization_ref=DomainRef(ref_type="authorization", ref_id="auth.one"),
        decision_package_ref=DomainRef(ref_type="research_decision", ref_id="decision.test"),
        depends_on_task_ids=dependencies,
    )


def _registry(profile):
    return PostgresqlRunnerRegistry(
        profile=profile, connection_pool_size=0,
        authorization_ticket_resolver=lambda ref: _queue_ticket(ref).model_copy(update={
            "allowed_actions": ["run.submit"], "side_effect_level": SideEffectLevel.P3,
        }),
    )


def _request():
    return RunnerDispatchRequest(
        task_id="job", campaign_id="batch", engine_family="vasp", runner_profile_ref="local.mock",
        task_payload={"input": "test"}, dispatch_claim_id="claim", queue_task_spec_sha256="a" * 64,
        authorization_ref=DomainRef(ref_type="authorization", ref_id="auth.run"),
        decision_package_ref=DomainRef(ref_type="research_decision", ref_id="decision.run"),
    )


def _exit_after_submit(profile, phase):
    """Only the subprocess runs this fixture. Bypass finally and client cleanup."""
    class InterruptingRunner(MockEngineRunner):
        def submit_task(self, **kwargs):
            run_id = super().submit_task(**kwargs)
            print(run_id, flush=True)
            if phase == "before_receipt":
                os._exit(73)
            return run_id

    registry = _registry(profile)
    registry.register_runner(
        runner_id="local", engine_family="vasp",
        runner=InterruptingRunner(engine_family="vasp", max_concurrent=1),
    )
    assert isinstance(registry.dispatch_task(_request()), RunnerDispatchReceipt)
    os._exit(73)


@pytest.mark.skipif(
    not POSTGRESQL_AVAILABLE,
    reason="Configured PostgreSQL test database unavailable",
)
class TestRealPostgresqlIntegration:
    """Real PostgreSQL integration tests for queue and runner."""

    @pytest.fixture
    def test_schema(self) -> str:
        """Generate unique test schema name."""
        return f"test_campaign_queue_{uuid4().hex}"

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
        with psycopg2.connect(TEST_DSN) as connection, connection.cursor() as cursor:
            cursor.execute("SELECT to_regnamespace(%s)", (test_profile.schema_name,))
            assert cursor.fetchone() == (None,)
        queue = PostgresqlQueueConsumer(profile=test_profile, authorization_ticket_resolver=_queue_ticket)
        try:
            yield queue
        finally:
            for connection in queue._connections:
                connection.close()
            with psycopg2.connect(TEST_DSN) as connection, connection.cursor() as cursor:
                cursor.execute(psycopg2.sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(psycopg2.sql.Identifier(test_profile.schema_name)))

    def test_profile_timeout_and_connection_recovery(self, queue):
        timed = PostgresqlQueueConsumer(
            profile=queue._profile.model_copy(update={"statement_timeout_ms": 1000}),
            authorization_ticket_resolver=_queue_ticket,
        )
        try:
            timed.enqueue_task(_spec())
            with psycopg2.connect(TEST_DSN) as other, other.cursor() as cur:
                cur.execute(f"SELECT * FROM {timed._profile.schema_name}.queue_tasks FOR UPDATE")
                conn = timed._connections[-1]
                with conn.cursor() as probe:
                    probe.execute("SELECT setting FROM pg_settings WHERE name = 'statement_timeout'")
                    assert probe.fetchone() == ("1000",)
                conn.rollback()
                with pytest.raises(psycopg2.errors.QueryCanceled):
                    timed.claim_ready_task(task_id="parent", claim_id="timeout")
            assert timed.get_task("parent").dispatch_claim_id is None
            claim = timed.claim_ready_task(task_id="parent", claim_id="new")
            assert claim.dispatch_claim_id == "new"
            with pytest.raises(ValueError, match="dispatch_claim_conflict"):
                timed.mark_failed(task_id="parent", failure_message="stale", retryable=True)
            assert timed.get_task("parent") == claim
        finally:
            for conn in timed._connections:
                conn.close()

    @pytest.mark.parametrize("operation", ["cancel", "poll"])
    def test_unresolved_claim_cannot_be_discarded_by_late_status(self, queue, operation):
        queue.enqueue_task(_spec())
        claimed = queue.claim_ready_task(task_id="parent", claim_id="pending")
        with pytest.raises(ValueError, match="dispatch_claim_conflict"):
            if operation == "cancel":
                queue.cancel_task("parent")
            else:
                queue.update_runner_state(task_id="parent", runner_state=RunnerQueueState.FAILED)
        assert queue.get_dispatch_claims() == (claimed,)

    def test_claim_rechecks_parent_receipt_after_listing(self, queue):
        queue.enqueue_task(_spec())
        queue.enqueue_task(_spec("child", ("parent",)))
        queue.mark_dispatched(task_id="parent", run_id="run", runner_profile_ref="local.mock")
        queue.mark_completed(task_id="parent", evidence_refs=("result",))
        assert queue.get_ready_tasks()[0].spec.task_id == "child"
        with psycopg2.connect(TEST_DSN) as other, other.cursor() as cur:
            cur.execute(
                f"UPDATE {queue._profile.schema_name}.queue_tasks SET produced_evidence_refs = '[]' "
                "WHERE task_id = 'parent'"
            )
        assert not queue.get_ready_tasks()
        with pytest.raises(ValueError, match="dependency"):
            queue.claim_ready_task(task_id="child", claim_id="late")
        assert not queue.get_dispatch_claims()

    @pytest.mark.parametrize("via", ["parent", "middle"])
    def test_rebound_output_cannot_release_a_child_until_receipt_restored(self, queue, via):
        queue.enqueue_task(_spec())
        if via == "middle":
            queue.enqueue_task(_spec("middle", ("parent",)))
        queue.enqueue_task(_spec("child", (via,)))
        queue.enqueue_task(_spec("other"))
        queue.mark_dispatched(task_id="parent", run_id="run", runner_profile_ref="local.mock")
        parent = queue.mark_completed(task_id="parent", evidence_refs=("result",))
        if via == "middle":
            queue.mark_dispatched(task_id="middle", run_id="next", runner_profile_ref="local.mock")
            queue.mark_completed(task_id="middle", evidence_refs=("downstream",))
        assert queue.get_ready_tasks(task_id="child")

        def replace_output(name):
            with psycopg2.connect(TEST_DSN) as other, other.cursor() as cur:
                cur.execute(
                    f"UPDATE {queue._profile.schema_name}.queue_tasks "
                    "SET produced_evidence_refs = jsonb_build_array(%s::text), "
                    "completion_receipt = jsonb_set(completion_receipt, '{output_refs}', "
                    "jsonb_build_array(%s::text)) WHERE task_id = 'parent'",
                    (name, name),
                )

        replace_output("different")
        assert [r.spec.task_id for r in queue.get_ready_tasks()] == ["other"]
        assert not queue.get_ready_tasks(task_id="child")
        with pytest.raises(ValueError, match="dependency"):
            queue.claim_ready_task(task_id="child", claim_id="late")
        assert not queue.get_dispatch_claims()
        replace_output("result")
        assert queue.get_task("parent") == parent
        assert {r.spec.task_id for r in queue.get_ready_tasks()} == {"other", "child"}
        if via == "middle":
            with psycopg2.connect(TEST_DSN) as other, other.cursor() as cur:
                cur.execute(
                    f"UPDATE {queue._profile.schema_name}.queue_tasks "
                    "SET depends_on_task_ids = jsonb_build_array('middle'::text) WHERE task_id = 'parent'"
                )
            assert [r.spec.task_id for r in queue.get_ready_tasks()] == ["other"]
            with pytest.raises(ValueError, match="dependency"):
                queue.claim_ready_task(task_id="child", claim_id="cycle")
            assert not queue.get_dispatch_claims()

    @pytest.mark.parametrize("kind", ["queue", "registry"])
    def test_warm_open_does_not_repeat_ddl_under_active_worker(self, queue, monkeypatch, kind):
        profile = queue._profile.model_copy(update={"statement_timeout_ms": 1000})
        if kind == "queue":
            queue.enqueue_task(_spec())
            table = "queue_tasks"
        else:
            _registry(profile).get_capabilities(engine_family="vasp")
            table = "runner_dispatches"
        calls = []
        connect = psycopg2.connect

        def count_connect(**kwargs):
            calls.append(kwargs["database"])
            return connect(**kwargs)

        with connect(TEST_DSN) as holder, holder.cursor() as cursor:
            cursor.execute(f"SELECT 1 FROM {profile.schema_name}.{table} FOR UPDATE")
            with monkeypatch.context() as patch:
                patch.setattr(psycopg2, "connect", count_connect)
                if kind == "queue":
                    peer = PostgresqlQueueConsumer(profile=profile, connection_pool_size=0)
                    assert peer.get_metrics().ready_count == 1
                else:
                    assert _registry(profile).get_capabilities(engine_family="vasp") == ()
        assert calls == [TEST_PARAMETERS["dbname"]]

    def test_concurrent_schema_creation(self, queue):
        from chem_compute_ops.postgresql_durable_state_store import PostgresqlDurableStateStore

        barrier = Barrier(4, timeout=10)

        def start(index):
            barrier.wait()
            if index >= 2:
                state = PostgresqlDurableStateStore(dsn=TEST_DSN, schema=queue._profile.schema_name)
                return tuple(state.read_scope("test"))
            if index % 2:
                return _registry(queue._profile).get_capabilities(engine_family="vasp")
            return PostgresqlQueueConsumer(
                profile=queue._profile, connection_pool_size=0,
            ).get_ready_tasks()

        with ThreadPoolExecutor(max_workers=4) as pool:
            assert list(pool.map(start, range(4))) == [()] * 4

    def test_concurrent_enqueue_preserves_duplicate_contract(self, queue, monkeypatch):
        spec = _spec()
        barrier = Barrier(2, timeout=10)
        dependencies = queue._dependencies

        def synchronize(*args, **kwargs):
            barrier.wait()
            return dependencies(*args, **kwargs)

        def insert():
            try:
                return queue.enqueue_task(spec).state
            except ValueError as exc:
                assert str(exc) == "Task parent already exists"
                return "duplicate"

        monkeypatch.setattr(queue, "_dependencies", synchronize)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(insert) for _ in range(2)]
            assert {f.result(timeout=15) for f in futures} == {QueueTaskState.READY, "duplicate"}
        assert queue.get_metrics().ready_count == 1

    def test_completion_replay_and_late_observations(self, queue):
        queue.enqueue_task(_spec())
        queue.enqueue_task(_spec("child", ("parent",)))
        active = queue.mark_dispatched(task_id="parent", run_id="run", runner_profile_ref="local.mock")
        identity = dict(task_id="parent", expected_run_id="run", expected_attempt_id=active.attempt_id)
        barrier = Barrier(2, timeout=10)

        def finish():
            barrier.wait()
            return queue.mark_completed(**identity, evidence_refs=("output",))

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(finish) for _ in range(2)]
            first, second = [f.result(timeout=15) for f in futures]
        assert first == second
        assert first.completion_receipt.output_refs == ("output",)
        with pytest.raises(ValueError, match="conflict"):
            queue.mark_completed(**identity, evidence_refs=("other",))
        with pytest.raises(ValueError, match="conflict"):
            queue.mark_completed(
                **identity, evidence_refs=("output",),
                completion_receipt=first.completion_receipt.model_copy(update={"receipt_id": "other"}),
            )
        assert queue.get_task("parent") == first
        assert [row.spec.task_id for row in queue.get_ready_tasks()] == ["child"]

    @pytest.mark.parametrize("operation", ["running", "retry", "cancelled"])
    def test_terminal_evidence_cannot_be_reopened(self, queue, operation):
        queue.enqueue_task(_spec())
        active = queue.mark_dispatched(task_id="parent", run_id="run", runner_profile_ref="local.mock")
        identity = dict(task_id="parent", expected_run_id="run", expected_attempt_id=active.attempt_id)
        if operation == "cancelled":
            terminal = queue.cancel_task(**identity)
        else:
            terminal = queue.mark_completed(**identity, evidence_refs=("result",))
        with pytest.raises(ValueError, match="queue_attempt_identity_mismatch"):
            if operation == "retry":
                queue.mark_failed(**identity, failure_message="late", retryable=True)
            else:
                queue.update_runner_state(**identity, runner_state=RunnerQueueState.RUNNING)
        assert queue.get_task("parent") == terminal

    @pytest.mark.parametrize("failure", ["lost_reply", "lost_connection", "rejected"])
    def test_dispatch_boundary_with_no_receipt(self, queue, monkeypatch, failure):
        registry = _registry(queue._profile)
        runner = MockEngineRunner(engine_family="vasp", max_concurrent=1)
        registry.register_runner(runner_id="local", engine_family="vasp", runner=runner)
        request = _request()
        submit = runner.submit_task
        connect = registry._get_connection
        connections = []

        def capture():
            connections.append(connect())
            return connections[-1]

        def interrupted(**kwargs):
            if failure == "rejected":
                raise RunnerSubmissionRejectedError("no side effects")
            run_id = submit(**kwargs)
            if failure == "lost_reply":
                raise TimeoutError("lost acknowledgement")
            connections[-1].close()
            return run_id

        with monkeypatch.context() as patch:
            patch.setattr(registry, "_get_connection", capture)
            patch.setattr(runner, "submit_task", interrupted)
            result = registry.dispatch_task(request)
        peer = _registry(queue._profile)
        assert peer.recover_dispatch(request) is None
        capacity, = peer.get_capabilities(engine_family="vasp")
        if failure == "rejected":
            assert result.failure_kind == "submission_rejected"
            assert capacity.available_capacity == 1
            assert isinstance(registry.dispatch_task(request), RunnerDispatchReceipt)
        else:
            assert result.failure_kind == "submission_uncertain"
            assert peer.dispatch_task(request).failure_kind == "submission_uncertain"
            assert capacity.available_capacity == 0
            # Simulate a restarted worker with an empty local run cache.
            replacement = MockEngineRunner(engine_family="vasp", max_concurrent=1)
            peer.register_runner(runner_id="local", engine_family="vasp", runner=replacement)
            assert peer.dispatch_task(request).failure_kind == "submission_uncertain"
            assert peer.get_capabilities(engine_family="vasp")[0].available_capacity == 0
            assert not replacement._runs
        assert len(runner._runs) == 1

    @pytest.mark.parametrize("table", ["runner_registrations", "runner_dispatch_intents"])
    def test_failed_reservation_rolls_back_before_submission_and_can_retry(self, queue, table):
        registry = _registry(queue._profile)
        runner = MockEngineRunner(engine_family="vasp", max_concurrent=1)
        registry.register_runner(runner_id="local", engine_family="vasp", runner=runner)
        schema = queue._profile.schema_name
        check = "current_load = 0" if table == "runner_registrations" else "false"
        with psycopg2.connect(TEST_DSN) as db, db.cursor() as cur:
            cur.execute(f"ALTER TABLE {schema}.{table} ADD CONSTRAINT hold CHECK ({check})")
        failure = registry.dispatch_task(_request())
        assert failure.failure_kind == "runner_unavailable" and failure.retryable
        assert not runner._runs and schema not in failure.failure_message
        assert registry.get_capabilities(engine_family="vasp")[0].available_capacity == 1
        with psycopg2.connect(TEST_DSN) as db, db.cursor() as cur:
            cur.execute(f"ALTER TABLE {schema}.{table} DROP CONSTRAINT hold")
        assert isinstance(registry.dispatch_task(_request()), RunnerDispatchReceipt)
        assert len(runner._runs) == 1

    @pytest.mark.parametrize("stage", ["insert", "clear_intent", "commit", "legacy_update"])
    def test_post_submit_sql_failure_preserves_uncertainty(self, queue, stage, monkeypatch):
        registry = _registry(queue._profile)
        runner = MockEngineRunner(engine_family="vasp", max_concurrent=1)
        registry.register_runner(runner_id="local", engine_family="vasp", runner=runner)
        schema = queue._profile.schema_name
        request = _request()
        with psycopg2.connect(TEST_DSN) as db, db.cursor() as cur:
            if stage == "legacy_update":
                request = request.model_copy(update={"dispatch_claim_id": None, "queue_task_spec_sha256": None})
                cur.execute(f"ALTER TABLE {schema}.runner_registrations ADD CHECK (current_load = 0)")
            elif stage == "insert":
                cur.execute(f"ALTER TABLE {schema}.runner_dispatches ADD CHECK (false)")
            elif stage == "clear_intent":
                cur.execute(
                    f"CREATE TABLE {schema}.hold_claim (claim text REFERENCES "
                    f"{schema}.runner_dispatch_intents(dispatch_claim_id))"
                )
                submit = runner.submit_task

                def hold_claim(**kwargs):
                    run_id = submit(**kwargs)
                    with psycopg2.connect(TEST_DSN) as other, other.cursor() as observer:
                        observer.execute(f"INSERT INTO {schema}.hold_claim VALUES (%s)", (request.dispatch_claim_id,))
                    return run_id

                monkeypatch.setattr(runner, "submit_task", hold_claim)
            else:
                cur.execute(f"CREATE TABLE {schema}.allowed_run (id text PRIMARY KEY)")
                cur.execute(
                    f"ALTER TABLE {schema}.runner_dispatches ADD FOREIGN KEY (run_id) "
                    f"REFERENCES {schema}.allowed_run(id) DEFERRABLE INITIALLY DEFERRED"
                )
        outcome = registry.dispatch_task(request)
        assert outcome.failure_kind == "submission_uncertain" and not outcome.retryable
        assert schema not in outcome.failure_message
        with psycopg2.connect(TEST_DSN) as db, db.cursor() as cur:
            cur.execute(f"SELECT count(*) FROM {schema}.runner_dispatches")
            assert cur.fetchone() == (0,)
            cur.execute(f"SELECT count(*) FROM {schema}.runner_dispatch_intents")
            assert cur.fetchone() == ((0,) if stage == "legacy_update" else (1,))
            if stage == "clear_intent":
                cur.execute(f"SELECT claim FROM {schema}.hold_claim")
                assert cur.fetchone() == (request.dispatch_claim_id,)
        if request.dispatch_claim_id:
            assert registry.dispatch_task(request).failure_kind == "submission_uncertain"
            assert registry.get_capabilities(engine_family="vasp")[0].available_capacity == 0
        assert len(runner._runs) == 1

    @pytest.mark.parametrize("phase", ["before_receipt", "after_receipt"])
    def test_fresh_process_never_resubmits_after_worker_exit(self, queue, phase):
        worker = subprocess.run(
            [
                sys.executable, "-c",
                "import sys; from test_real_postgresql_integration import MetadataStoreProfile, _exit_after_submit; "
                "_exit_after_submit(MetadataStoreProfile.model_validate_json(sys.stdin.read()), sys.argv[1])",
                phase,
            ],
            cwd=Path(__file__).parent, input=queue._profile.model_dump_json(),
            capture_output=True, text=True, timeout=45,
        )
        assert worker.returncode == 73, worker.stderr
        run_id = worker.stdout.strip()
        assert run_id
        replacement = MockEngineRunner(engine_family="vasp", max_concurrent=1)
        peer = _registry(queue._profile)
        peer.register_runner(runner_id="local", engine_family="vasp", runner=replacement)
        saved = peer.recover_dispatch(_request())
        attempt = peer.dispatch_task(_request())
        if phase == "before_receipt":
            assert saved is None and attempt.failure_kind == "submission_uncertain"
        else:
            assert saved == attempt and saved.run_id == run_id
        assert not replacement._runs
        assert peer.get_capabilities(engine_family="vasp")[0].available_capacity == 0

    @pytest.mark.parametrize("lost_at", ["runner_reply", "queue_binding"])
    def test_campaign_recovery_across_workers(self, queue, monkeypatch, lost_at):
        from chem_compute_campaign import CampaignDagNodeSpec, CampaignQueueOrchestrator

        nodes = tuple(
            CampaignDagNodeSpec(
                node_id=name, engine_family="vasp", owner_package="chem_compute_vasp",
                node_type="compute_task", task_ref_id=f"task.{name}", task_ref_type="local_test_task",
                depends_on=dependencies,
            )
            for name, dependencies in (("parent", ()), ("child", ("parent",)))
        )
        for node in nodes:
            queue.enqueue_task(_spec(node.node_id, node.depends_on))
        registry = _registry(queue._profile)
        runner = MockEngineRunner(engine_family="vasp", max_concurrent=1)
        registry.register_runner(runner_id="local", engine_family="vasp", runner=runner)
        campaign = CampaignQueueOrchestrator(queue_consumer=queue, runner_dispatcher=registry)
        submit = runner.submit_task

        def interrupt(**kwargs):
            if lost_at == "runner_reply":
                submit(**kwargs)
            raise OSError("interrupted")

        with monkeypatch.context() as patch:
            if lost_at == "runner_reply":
                patch.setattr(runner, "submit_task", interrupt)
                failure, = campaign.dispatch_ready_tasks(campaign_id="batch")
                assert failure.failure_kind == "submission_uncertain"
            else:
                patch.setattr(queue, "mark_dispatched", interrupt)
                with pytest.raises(OSError, match="interrupted"):
                    campaign.dispatch_ready_tasks(campaign_id="batch")
        run_id, = runner._runs
        runner.advance_to_completed(run_id)
        peer = _registry(queue._profile)
        peer.register_runner(runner_id="local", engine_family="vasp", runner=runner)
        restored = CampaignQueueOrchestrator(
            queue_consumer=PostgresqlQueueConsumer(
                profile=queue._profile, connection_pool_size=0, authorization_ticket_resolver=_queue_ticket,
            ),
            runner_dispatcher=peer,
        )
        report, = restored.reconcile_active_tasks(campaign_id="batch", graph_id="graph", nodes=nodes)
        assert len(runner._runs) == 1
        if lost_at == "runner_reply":
            assert report.disposition == "needs_attention"
            assert queue.get_task("parent").dispatch_claim_id
            assert queue.get_task("child").state == QueueTaskState.PENDING
            failure, = restored.dispatch_ready_tasks(campaign_id="batch")
            assert failure.failure_kind == "dispatch_conflict"
            assert failure.task_id == "parent"
            assert list(runner._runs) == [run_id]
        else:
            assert report.disposition == "reconciled_completed"
            assert queue.get_task("parent").completion_receipt.run_id == run_id
            assert queue.get_task("child").state == QueueTaskState.READY
            assert peer.get_capabilities(engine_family="vasp")[0].available_capacity == 1
            child, = restored.dispatch_ready_tasks(campaign_id="batch")
            assert isinstance(child, RunnerDispatchReceipt)
            assert child.task_id == "child" and child.run_id != run_id
            assert len(runner._runs) == 2
            assert peer.get_capabilities(engine_family="vasp")[0].available_capacity == 0

    @pytest.mark.parametrize("phase", ["reservation", "receipt"])
    def test_committed_dispatch_survives_lost_commit_ack(self, queue, monkeypatch, phase):
        registry = _registry(queue._profile)
        runner = MockEngineRunner(engine_family="vasp", max_concurrent=1)
        registry.register_runner(runner_id="local", engine_family="vasp", runner=runner)
        request = _request()
        connect = registry._get_connection

        class DropAcknowledgement:
            def __init__(self):
                self.connection = connect()

            def __getattr__(self, name):
                return getattr(self.connection, name)

            def commit(self):
                self.connection.commit()
                if phase == "reservation" or runner._runs:
                    self.connection.close()
                    raise psycopg2.OperationalError("lost commit acknowledgement")

        monkeypatch.setattr(registry, "_get_connection", DropAcknowledgement)
        assert registry.dispatch_task(request).failure_kind == "submission_uncertain"
        peer = _registry(queue._profile)
        saved = peer.recover_dispatch(request)
        if phase == "reservation":
            assert saved is None and not runner._runs
            assert peer.dispatch_task(request).failure_kind == "submission_uncertain"
            assert peer.get_capabilities(engine_family="vasp")[0].available_capacity == 0
            return
        assert isinstance(saved, RunnerDispatchReceipt)
        assert peer.dispatch_task(request) == saved
        assert list(runner._runs) == [saved.run_id]
        with psycopg2.connect(TEST_DSN) as conn, conn.cursor() as cur:
            cur.execute(
                f"UPDATE {queue._profile.schema_name}.runner_dispatches "
                "SET engine_family = 'other' WHERE run_id = %s", (saved.run_id,),
            )
        with pytest.raises(ValueError, match="identity_conflict"):
            peer.recover_dispatch(request)

    def test_artifact_replay_survives_reconnect_and_collection_failure(self, queue, monkeypatch):
        registry = _registry(queue._profile)
        runner = MockEngineRunner(engine_family="vasp", max_concurrent=1)
        registry.register_runner(runner_id="local", engine_family="vasp", runner=runner)
        dispatch = registry.dispatch_task(_request())
        assert isinstance(dispatch, RunnerDispatchReceipt)
        run = dispatch.run_id
        runner.advance_to_completed(run)
        assert registry.get_runner_status(run_id=run).is_terminal
        calls = []

        def collect(run_id):
            calls.append(run_id)
            if len(calls) == 1:
                raise OSError("read interrupted")
            return (f"result-{len(calls)}",)

        monkeypatch.setattr(runner, "collect_artifacts", collect)
        with pytest.raises(OSError, match="interrupted"):
            registry.collect_artifacts(run_id=run)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(registry.collect_artifacts, run_id=run) for _ in range(2)]
            assert [f.result(timeout=15) for f in futures] == [("result-2",)] * 2
        assert calls == [run, run]
        assert _registry(queue._profile).collect_artifacts(run_id=run) == ("result-2",)
        # Older rows lack a digest. Only matching live evidence can bind one.
        with psycopg2.connect(TEST_DSN) as conn, conn.cursor() as cur:
            cur.execute(
                f"UPDATE {queue._profile.schema_name}.runner_dispatches "
                "SET collection_sha256 = NULL WHERE run_id = %s", (run,),
            )
        with pytest.raises(RunnerResponseBindingError, match="collection_identity"):
            registry.collect_artifacts(run_id=run)
        assert calls == [run] * 3
        monkeypatch.setattr(runner, "collect_artifacts", lambda run_id: ("result-2",))
        assert registry.collect_artifacts(run_id=run) == ("result-2",)
        assert _registry(queue._profile).collect_artifacts(run_id=run) == ("result-2",)
        with psycopg2.connect(TEST_DSN) as conn, conn.cursor() as cur:
            cur.execute(
                f"UPDATE {queue._profile.schema_name}.runner_dispatches "
                "SET evidence_refs = %s WHERE run_id = %s", ('["other-run"]', run),
            )
        with pytest.raises(RunnerResponseBindingError, match="collection_identity"):
            registry.collect_artifacts(run_id=run)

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
        from threading import Event

        connect = psycopg2.connect

        def isolated_connect(**kwargs):
            assert kwargs["port"] == int(TEST_PARAMETERS["port"])
            assert kwargs["database"] == TEST_PARAMETERS["dbname"]
            assert kwargs["user"] == TEST_PARAMETERS["user"]
            return connect(**kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(psycopg2, "connect", isolated_connect)
            owner, other = _registry(queue._profile), _registry(queue._profile)
            runner = MockEngineRunner(engine_family="vasp", max_concurrent=1)
            other.register_runner(
                runner_id="unrelated", engine_family="vasp", runner=MockEngineRunner(engine_family="vasp"),
            )
            owner.register_runner(runner_id="local", engine_family="vasp", runner=runner)
            request = _request()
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
