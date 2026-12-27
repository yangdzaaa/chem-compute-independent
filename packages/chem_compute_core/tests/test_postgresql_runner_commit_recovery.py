"""Zero-row SQL writes must not advance a runner's durable lifecycle."""

from contextlib import closing, contextmanager

import pytest
from chem_compute_core.in_memory_runner_dispatcher import MockEngineRunner
from chem_compute_core.runner_dispatcher import (
    RunnerDispatchFailure,
    RunnerDispatchReceipt,
    RunnerResponseBindingError,
)

from . import test_real_postgresql_integration as pg


@contextmanager
def _interrupt_write(queue, table, operation, *, restoring=False, drift=False):
    schema = queue._profile.schema_name
    assert schema.startswith("test_campaign_queue_")
    assert table in {"runner_registrations", "runner_dispatches", "runner_dispatch_intents", "queue_tasks"}
    assert operation in {"INSERT", "UPDATE"}
    with closing(pg.psycopg2.connect(pg.TEST_DSN)) as db, db.cursor() as cur:
        body = "NEW.dispatch_claim_id := 'unrelated'; RETURN NEW;" if drift else "RETURN NULL;"
        cur.execute(
            f"CREATE FUNCTION {schema}.drop_write() RETURNS trigger "
            f"LANGUAGE plpgsql AS $$BEGIN {body} END;$$"
        )
        condition = "WHEN (NEW.current_load > OLD.current_load)" if restoring else ""
        cur.execute(
            f"CREATE TRIGGER drop_write BEFORE {operation} ON {schema}.{table} "
            f"FOR EACH ROW {condition} EXECUTE FUNCTION {schema}.drop_write()"
        )
        db.commit()
        try:
            yield
        finally:
            cur.execute(f"DROP TRIGGER drop_write ON {schema}.{table}")
            db.commit()


def _capacity(registry):
    caps, = registry.get_capabilities(engine_family="vasp")
    return caps.current_load, caps.available_capacity


@pytest.mark.skipif(not pg.POSTGRESQL_AVAILABLE, reason="PostgreSQL test database unavailable")
class TestRunnerWriteRecovery:
    test_schema = pg.TestRealPostgresqlIntegration.test_schema
    test_profile = pg.TestRealPostgresqlIntegration.test_profile
    queue = pg.TestRealPostgresqlIntegration.queue

    @pytest.mark.parametrize("retryable", [True, False])
    def test_interrupted_queue_failure_retains_attempt(self, queue, retryable):
        queue.enqueue_task(pg._spec())
        current = queue.mark_dispatched(task_id="parent", run_id="original", runner_profile_ref="local.mock")
        args = dict(task_id="parent", expected_attempt_id=current.attempt_id, expected_run_id="original",
                    failure_message="interrupted", retryable=retryable)
        with _interrupt_write(queue, "queue_tasks", "UPDATE"):
            with pytest.raises(ValueError, match="queue_failure_write_incomplete"):
                queue.mark_failed(**args)
            assert queue.get_task("parent") == current
        updated = queue.mark_failed(**args)
        assert updated.failure_message == "interrupted"
        assert queue.get_task("parent") == updated

    @pytest.fixture
    def ready(self, queue):
        registry = pg._registry(queue._profile)
        runner = MockEngineRunner(engine_family="vasp", max_concurrent=2)
        registry.register_runner(runner_id="local", engine_family="vasp", runner=runner)
        return registry, runner

    @pytest.mark.parametrize("restoring", [False, True])
    def test_restarted_runner_cannot_reset_busy_capacity(self, queue, ready, restoring):
        registry, _ = ready
        receipt = registry.dispatch_task(pg._request())
        peer = pg._registry(queue._profile)
        replacement = MockEngineRunner(engine_family="vasp", max_concurrent=2)
        with _interrupt_write(queue, "runner_registrations", "UPDATE", restoring=restoring):
            with pytest.raises(RunnerResponseBindingError, match="write_incomplete"):
                peer.register_runner(runner_id="local", engine_family="vasp", runner=replacement)
            assert not peer._runner_cache
            assert _capacity(peer) == (1, 1)
        peer.register_runner(runner_id="local", engine_family="vasp", runner=replacement)
        assert _capacity(peer) == (1, 1)
        assert peer.dispatch_task(pg._request()) == receipt
        assert not replacement._runs

    @pytest.mark.parametrize(("table", "drift"), [
        ("runner_dispatch_intents", False),
        ("runner_dispatch_intents", True),
        ("runner_registrations", False),
    ])
    def test_missing_reservation_is_retryable_without_submitting(self, queue, ready, table, drift):
        registry, runner = ready
        op = "INSERT" if table == "runner_dispatch_intents" else "UPDATE"
        with _interrupt_write(queue, table, op, drift=drift):
            failure = registry.dispatch_task(pg._request())
            assert not runner._runs
            assert isinstance(failure, RunnerDispatchFailure)
            assert failure.retryable and failure.failure_kind == "runner_unavailable"
            assert _capacity(registry) == (0, 2)
        receipt = registry.dispatch_task(pg._request())
        assert isinstance(receipt, RunnerDispatchReceipt)
        assert pg._registry(queue._profile).recover_dispatch(pg._request()) == receipt
        assert _capacity(registry) == (1, 1)
        assert len(runner._runs) == 1

    @pytest.mark.parametrize("drift", [False, True])
    def test_missing_receipt_keeps_reservation_across_restart(self, queue, ready, drift):
        registry, runner = ready
        with _interrupt_write(queue, "runner_dispatches", "INSERT", drift=drift):
            first = registry.dispatch_task(pg._request())
        peer = pg._registry(queue._profile)
        replacement = MockEngineRunner(engine_family="vasp", max_concurrent=2)
        peer.register_runner(runner_id="local", engine_family="vasp", runner=replacement)
        assert peer.recover_dispatch(pg._request()) is None
        retry = peer.dispatch_task(pg._request())
        assert len(runner._runs) == 1 and not replacement._runs
        assert first.failure_kind == retry.failure_kind == "submission_uncertain"
        assert _capacity(peer) == (1, 1)

    @pytest.mark.parametrize("table", ["runner_dispatches", "runner_registrations"])
    def test_terminal_marker_and_capacity_are_indivisible(self, queue, ready, table):
        registry, runner = ready
        receipt = registry.dispatch_task(pg._request())
        runner.advance_to_completed(receipt.run_id)
        with _interrupt_write(queue, table, "UPDATE"):
            with pytest.raises(RunnerResponseBindingError, match="write_incomplete"):
                registry.get_runner_status(run_id=receipt.run_id)
            assert _capacity(registry) == (1, 1)
            with pytest.raises(ValueError, match="not in terminal"):
                registry.collect_artifacts(run_id=receipt.run_id)
        for _ in range(2):
            assert registry.get_runner_status(run_id=receipt.run_id).is_terminal
            assert _capacity(registry) == (0, 2)

    def test_incomplete_collection_cannot_be_acknowledged(self, queue, ready):
        registry, runner = ready
        receipt = registry.dispatch_task(pg._request())
        run_id = receipt.run_id
        runner.advance_to_completed(run_id)
        assert registry.get_runner_status(run_id=run_id).is_terminal
        with (
            _interrupt_write(queue, "runner_dispatches", "UPDATE"),
            pytest.raises(RunnerResponseBindingError, match="write_incomplete"),
        ):
            registry.collect_artifacts(run_id=run_id)
        refs = registry.collect_artifacts(run_id=run_id)
        assert refs and pg._registry(queue._profile).collect_artifacts(run_id=run_id) == refs
