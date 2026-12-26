"""A rejected CAS must not claim a job, including across processes/backends."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from chem_compute_core.contracts import DomainRef
from chem_compute_core.durable_state import DurableStateKey
from chem_compute_core.execution_lifecycle import (
    ExecutionActionKind,
    ExecutionAttemptRecord,
    ExecutionLifecycleStage,
)
from chem_compute_ops.persistent_task_authority import (
    EXECUTION_ATTEMPT_SCOPE,
    EXECUTION_JOB_BINDING_SCOPE,
    PersistentTaskAuthorityIntegrityError,
)

from .test_authority_chain_replay import reopen as reopen
from .test_persistent_task_authority import _bundle, _execution_attempt_common, _write_snapshot
from .test_postgresql_durable_state_store import fresh_schema as fresh_schema


@pytest.fixture
def attempts(reopen):
    authority = reopen()
    package, campaign, graph, admission, transition, explanation = _bundle()
    authority.write_research_decision_package(package)
    snapshot = _write_snapshot(
        authority, package, campaign, graph, admission, transition, explanation
    )
    node = next(node for node in graph.nodes if node.is_executable)
    common = _execution_attempt_common(graph, package, admission, node, snapshot)

    def submit(attempt_id, job_id, *, prepare=True):
        fields = {**common, "attempt_ref": DomainRef(ref_id=attempt_id, ref_type="execution_attempt")}
        if prepare:
            authority.write_execution_attempt(ExecutionAttemptRecord.issue(
                **fields, action_kind=ExecutionActionKind.PREPARE,
                action_id=attempt_id + ".prepare", idempotency_key=attempt_id + ".prepare",
                stage=ExecutionLifecycleStage.PREPARED,
            ))
        return ExecutionAttemptRecord.issue(
            **fields, action_kind=ExecutionActionKind.SUBMIT,
            action_id=attempt_id + ".submit", idempotency_key=attempt_id + ".submit",
            previous_stage=ExecutionLifecycleStage.PREPARED,
            stage=ExecutionLifecycleStage.SUBMITTED,
            run_ref=DomainRef(ref_id="run." + job_id, ref_type="run"),
            scheduler_job_ref=DomainRef(ref_id=job_id, ref_type="scheduler_job"),
        )

    return submit


def _key(job_id):
    return DurableStateKey(scope=EXECUTION_JOB_BINDING_SCOPE, entity_id=job_id)


def test_rejected_revision_cannot_reserve_scheduler_job(reopen, attempts):
    stale = attempts("attempt.a", "job.one")
    result = reopen().write_execution_attempt(stale, expected_revision=0)
    assert result.status.value == "conflict"
    assert reopen().store.read(_key("job.one")) is None
    assert not reopen().store.read_history(_key("job.one"))
    winner = attempts("attempt.b", "job.one")
    assert reopen().write_execution_attempt(winner, expected_revision=1).current_revision == 2
    assert reopen().write_execution_attempt(winner, expected_revision=1).status.value == "idempotent_replay"
    assert len(reopen().store.read_history(_key("job.one"))) == 1


def test_concurrent_different_jobs_reserve_only_the_winning_revision(
    reopen, attempts, monkeypatch,
):
    submissions = [
        attempts("attempt.shared", "job.a"),
        attempts("attempt.shared", "job.b", prepare=False),
    ]
    barrier = Barrier(2)
    clients = [reopen(), reopen()]

    def write(index):
        authority = clients[index]
        validate = authority._validate_execution_attempt_update

        def synchronize(current, updated):
            validate(current, updated)
            barrier.wait(timeout=10)

        monkeypatch.setattr(authority, "_validate_execution_attempt_update", synchronize)
        return authority.write_execution_attempt(submissions[index], expected_revision=1)

    with ThreadPoolExecutor(max_workers=2) as pool:
        receipts = list(pool.map(write, (0, 1)))
    assert sorted(result.status.value for result in receipts) == ["conflict", "updated"]
    winner = reopen().read_execution_attempt("attempt.shared")
    for attempt in submissions:
        binding = reopen().store.read(_key(attempt.scheduler_job_ref.ref_id))
        assert (binding is not None) == (winner == attempt)
    history = reopen().read_execution_attempt_history("attempt.shared")
    assert len(history) == 2 and history[-1] == winner


def test_claimed_job_rolls_back_losing_attempt_revision(reopen, attempts):
    accepted = attempts("attempt.a", "job.shared")
    rejected = attempts("attempt.b", "job.shared")
    assert reopen().write_execution_attempt(accepted, expected_revision=1).status.value == "updated"
    with pytest.raises(PersistentTaskAuthorityIntegrityError, match="scheduler job is already bound"):
        reopen().write_execution_attempt(rejected, expected_revision=1)
    key = DurableStateKey(scope=EXECUTION_ATTEMPT_SCOPE, entity_id="attempt.b")
    assert reopen().store.read(key).revision == 1
    assert len(reopen().store.read_history(key)) == 1
    assert reopen().read_execution_attempt("attempt.a") == accepted
