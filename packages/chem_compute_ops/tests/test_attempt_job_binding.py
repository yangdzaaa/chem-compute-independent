"""A rejected CAS must not claim a job, including across processes/backends."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from threading import Barrier

import pytest
from chem_compute_core.contracts import DomainRef
from chem_compute_core.durable_state import (
    DurableStateKey,
    DurableStateWriteRequest,
    durable_state_payload_sha256,
)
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


@pytest.mark.parametrize(("field", "value", "reason"), [
    ("admission.authorization_ticket_refs", [], "authorization"),
    ("admission.authorization_ticket_refs", "authorization-ticket.persisted.fixture.2", "authorization"),
    ("admission.authorization_ticket_refs", ["other"], "authorization"),
    ("admission.task_node_refs", "substring", "node is not admitted"),
    ("admission.task_node_refs", [], "node is not admitted"),
    ("admission.admission_state", "blocked", "requires an admitted"),
    ("admission.admission_id", "another", "admission reference"),
    ("admission.task_graph_ref", "another", "admission graph"),
    ("admission.operator", "other", "admission revision"),
    ("admission.entered_at", "not-a-time", "admission revision"),
    ("component_revisions.admission", 100, "admission revision"),
    ("task_graph.task_graph_id", "other", "graph reference"),
    ("task_graph.nodes", [], "missing or ambiguous"),
    ("task_graph.nodes", None, "nodes are missing"),
    ("node.is_executable", False, "not executable"),
    ("node.task_ref_id", "other", "task reference"),
    ("node.task_ref_type", "other", "task reference"),
    ("task_graph.research_decision_package_ref", "other", "decision package"),
    ("research_decision_package.research_decision_package_id", "other", "persisted package"),
])
def test_imported_snapshot_must_preserve_executable_admission_and_task(reopen, field, value, reason):
    authority = reopen()
    package, campaign, graph, admission, transition, explanation = _bundle()
    authority.write_research_decision_package(package)
    original = _write_snapshot(authority, package, campaign, graph, admission, transition, explanation)
    node = next(node for node in graph.nodes if node.is_executable)
    record = original.record
    envelope = deepcopy(record.payload)
    snapshot = envelope["object"]
    group, name = field.split(".")
    target = (next(n for n in snapshot["task_graph"]["nodes"] if n["node_id"] == node.node_id)
              if group == "node" else snapshot[group])
    target[name] = node.node_id + ".other" if value == "substring" else value
    envelope["object_sha256"] = durable_state_payload_sha256(snapshot)
    imported = authority.store.compare_and_set(DurableStateWriteRequest(
        key=record.key, schema_ref=record.schema_ref, expected_revision=record.revision,
        payload=envelope, recorded_at=record.recorded_at,
    ))
    assert imported.current_revision == 2
    attempt = ExecutionAttemptRecord.issue(
        **_execution_attempt_common(graph, package, admission, node, imported),
        action_kind=ExecutionActionKind.PREPARE, action_id="prepare", idempotency_key="prepare",
        stage=ExecutionLifecycleStage.PREPARED,
    )
    with pytest.raises(PersistentTaskAuthorityIntegrityError, match=reason):
        reopen().write_execution_attempt(attempt)
    assert reopen().read_execution_attempt(attempt.attempt_ref.ref_id) is None
    assert reopen().read_task_center_admission(admission.admission_id, revision=1) == admission


@pytest.mark.parametrize("same_key", [False, True])
def test_malformed_companion_rolls_back_primary_and_history(reopen, same_key):
    from chem_compute_ops.sqlite_durable_state_store import DurableStateIntegrityError

    from .test_postgresql_durable_state_store import _request

    key = DurableStateKey(scope=EXECUTION_ATTEMPT_SCOPE, entity_id="attempt.primary")
    binding = _request(key if same_key else _key("job.new"), 0 if same_key else 1, {"job": 1})
    with pytest.raises(DurableStateIntegrityError, match="must create a separate key"):
        reopen().store.compare_and_set(_request(key, 0, {"primary": 1}), binding=binding)
    store = reopen().store
    for target in (key, binding.key):
        assert store.read(target) is None and store.read_history(target) == []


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


@pytest.mark.parametrize("append_observation", [False, True])
def test_consistent_checksums_cannot_join_unrelated_attempt_histories(
    reopen, attempts, append_observation,
):
    attempt_id = "attempt.fork"
    accepted = attempts(attempt_id, "job.confirmed")
    different = attempts(attempt_id, "job.other", prepare=False)
    authority = reopen()

    def request_for(attempt):
        return authority._write_request(
            scope=EXECUTION_ATTEMPT_SCOPE, entity_id=attempt_id,
            schema_ref=attempt.contract_version, object_type="ExecutionAttemptRecord",
            payload=attempt.model_dump(mode="json"), expected_revision=1, recorded_at=None,
        )

    # The database API supports alternate history payloads for task deltas.
    # An execution attempt must instead describe the same run across revisions.
    authority.store.compare_and_set(
        request_for(accepted), history_payload=request_for(different).payload
    )
    if append_observation:
        from .test_persistent_task_authority import _advance_execution

        observed = _advance_execution(
            accepted, action=ExecutionActionKind.OBSERVE, stage=ExecutionLifecycleStage.OBSERVED,
        )
        authority.write_execution_attempt(observed, expected_revision=2)
    with pytest.raises(PersistentTaskAuthorityIntegrityError, match=r"cannot drift|history.*current"):
        reopen().read_execution_attempt_history(attempt_id)


@pytest.mark.parametrize("mode", ["single", "limited", "invalid"])
def test_attempt_history_falls_back_only_for_batch_limits(reopen, attempts, monkeypatch, mode):
    attempt_id = "attempt.long"
    submitted = attempts(attempt_id, "job.long")
    authority = reopen()
    authority.write_execution_attempt(submitted, expected_revision=1)
    store_type = type(authority.store)
    batch = store_type.read_history

    def limited(store, key):
        # Use the native limit check with two rows instead of writing 10,001.
        return batch(store, key, limit=0 if mode == "invalid" else 1)

    monkeypatch.setattr(store_type, "read_history", None if mode == "single" else limited)
    if mode == "invalid":
        with pytest.raises(ValueError, match="limit invalid"):
            authority.read_execution_attempt_history(attempt_id)
        return
    history = authority.read_execution_attempt_history(attempt_id)
    assert len(history) == 2 and history[-1] == submitted


def test_history_excludes_append_after_observing_tip(reopen, attempts, monkeypatch):
    attempt_id = "attempt.racing"
    submitted = attempts(attempt_id, "job.racing")
    authority = reopen()
    store_type = type(authority.store)
    batch = store_type.read_history

    def append_then_read(store, key):
        assert reopen().write_execution_attempt(submitted, expected_revision=1).current_revision == 2
        return batch(store, key)

    with monkeypatch.context() as patch:
        patch.setattr(store_type, "read_history", append_then_read)
        first = authority.read_execution_attempt_history(attempt_id)
    assert len(first) == 1 and first[0].stage == ExecutionLifecycleStage.PREPARED
    assert reopen().read_execution_attempt_history(attempt_id) == (*first, submitted)


def test_missing_attempt_revision_stops_history(reopen, attempts):
    proposed = attempts("attempt.gap", "job.gap")
    authority = reopen()
    update = authority._write_request(
        scope=EXECUTION_ATTEMPT_SCOPE, entity_id="attempt.gap",
        schema_ref=proposed.contract_version, object_type="ExecutionAttemptRecord",
        payload=proposed.model_dump(mode="json"), expected_revision=1, recorded_at=None,
    )
    authority.store.compare_and_set(update, retain_history=False)
    with pytest.raises(PersistentTaskAuthorityIntegrityError, match="missing revision"):
        reopen().read_execution_attempt_history("attempt.gap")
