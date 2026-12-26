"""P0 crash recovery with new adapters on SQLite and the isolated PostgreSQL schema."""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from threading import Barrier

import pytest
from chem_compute_core.durable_state import DurableStateWriteStatus
from chem_compute_ops.persistent_task_authority import TASK_CENTER_SCOPE
from chem_compute_ops.postgresql_durable_state_store import PostgresqlDurableStateStore

from chem_compute_ops import (
    PersistentTaskAuthority,
    PersistentTaskAuthorityIntegrityError,
    SqliteDurableStateStore,
    authority_snapshot_ref,
)

from .test_persistent_task_authority import _admission_request, _bundle
from .test_postgresql_durable_state_store import DSN
from .test_postgresql_durable_state_store import fresh_schema as fresh_schema


@pytest.fixture(params=["sqlite", "postgresql"])
def reopen(request, tmp_path):
    if request.param == "postgresql":
        schema = request.getfixturevalue("fresh_schema")

        def store():
            return PostgresqlDurableStateStore(dsn=DSN, schema=schema)
    else:

        def store():
            return SqliteDurableStateStore(database_path=tmp_path / "authority.sqlite3")

    return lambda: PersistentTaskAuthority(store=store())


@pytest.mark.parametrize(
    "interrupt", ["write_state_transition", "write_state_explanation", "write_authority_snapshot"]
)
def test_reopen_interrupted_authority_chain_without_new_revisions(reopen, monkeypatch, interrupt):
    package, campaign, graph, admission, _, _ = _bundle()
    request = _admission_request(package, campaign, graph, admission)
    first = reopen()
    first.write_research_decision_package(package)

    def crash(*args, **kwargs):
        raise OSError("connection interrupted")

    monkeypatch.setattr(first, interrupt, crash)
    with pytest.raises(PersistentTaskAuthorityIntegrityError, match="write failed"):
        first.write_task_center_authority_chain(request)
    prior = first.read_task_center_admission(admission.admission_id)
    recovered = reopen().write_task_center_authority_chain(request)
    assert recovered.admission == prior
    replay = reopen().write_task_center_authority_chain(request)
    assert replay.snapshot_receipt.record == recovered.snapshot_receipt.record
    for receipt in (
        replay.admission_receipt,
        replay.transition_receipt,
        replay.explanation_receipt,
        replay.snapshot_receipt,
    ):
        assert receipt.status == DurableStateWriteStatus.IDEMPOTENT_REPLAY
        assert receipt.current_revision == 1
    for override in (
        {"admission_entered_at": prior.entered_at + timedelta(seconds=1)},
        {"expected_admission_revision": 2},
    ):
        with pytest.raises(
            PersistentTaskAuthorityIntegrityError, match="admission write conflicted"
        ):
            reopen().write_task_center_authority_chain(request, **override)
    with pytest.raises(PersistentTaskAuthorityIntegrityError, match="admission write conflicted"):
        reopen().write_task_center_authority_chain(request.model_copy(update={"operator": "peer"}))


def test_concurrent_chain_recovery_persists_one_snapshot(reopen):
    package, campaign, graph, admission, _, _ = _bundle()
    request = _admission_request(package, campaign, graph, admission)
    reopen().write_research_decision_package(package)
    gate = Barrier(3, timeout=10)

    def persist(_):
        authority = reopen()
        gate.wait()
        return authority.write_task_center_authority_chain(request)

    with ThreadPoolExecutor(max_workers=gate.parties) as pool:
        results = list(pool.map(persist, range(gate.parties)))
    assert sum(r.snapshot_receipt.status == DurableStateWriteStatus.CREATED for r in results) == 1
    assert all(r.snapshot_receipt.record == results[0].snapshot_receipt.record for r in results)


def test_snapshot_records_revision_of_validated_value_during_concurrent_update(reopen, monkeypatch):
    package, campaign, graph, admission, _, _ = _bundle()
    request = _admission_request(package, campaign, graph, admission)
    writer, peer = reopen(), reopen()
    writer.write_research_decision_package(package)
    original = writer.write_task_center_authority_chain(request)
    read = writer.store.read
    calls = []

    def advance_after_read(key):
        record = read(key)
        calls.append(key.scope)
        if key.scope == TASK_CENTER_SCOPE and calls.count(key.scope) == 1:
            current = peer.write_task_center_admission(
                request.model_copy(update={"operator": "peer"}), expected_revision=1
            )
            assert current.current_revision == 2
        return record

    monkeypatch.setattr(writer.store, "read", advance_after_read)
    receipt = writer.write_authority_snapshot(
        research_decision_package=package,
        campaign_spec=campaign,
        task_graph=graph,
        admission=original.admission,
        transition=original.transition,
        explanation=original.explanation,
    )
    assert receipt.status == DurableStateWriteStatus.IDEMPOTENT_REPLAY
    assert receipt.record == original.snapshot_receipt.record
    assert calls.count(TASK_CENTER_SCOPE) == 1
    assert peer.read_task_center_admission(request.admission_id).operator == "peer"


def test_explicit_snapshot_identity_never_falls_back_to_latest(reopen):
    package, campaign, graph, admission, _, _ = _bundle()
    writer = reopen()
    writer.write_research_decision_package(package)
    request = _admission_request(package, campaign, graph, admission)
    writer.write_task_center_authority_chain(request)
    reader = reopen()

    def read(reference):
        return reader.read_authority_snapshot(
            admission.admission_id,
            snapshot_ref=reference,
            package_model_type=type(package),
            campaign_model_type=type(campaign),
            task_graph_model_type=type(graph),
        )

    ref = authority_snapshot_ref(admission.admission_id, 1)
    for revision in (True, 1.0, 0, 2**63):
        with pytest.raises(ValueError):
            authority_snapshot_ref(admission.admission_id, revision)
    assert read(ref) == read(None)
    assert read(authority_snapshot_ref(admission.admission_id, 2)) is None
    for invalid in (
        "",
        "stale",
        ref[:-2],
        ref[:-1] + "0",
        ref[:-1] + "01",
        ref[:-1] + "+1",
        ref[:-1] + "²",
        ref[:-1] + str(2**63),
        authority_snapshot_ref("other", 1),
    ):
        with pytest.raises(PersistentTaskAuthorityIntegrityError):
            read(invalid)


@pytest.mark.parametrize("field", ["revision", "key"])
def test_component_history_must_return_the_referenced_revision(reopen, monkeypatch, field):
    package, campaign, graph, admission, _, _ = _bundle()
    writer = reopen()
    writer.write_research_decision_package(package)
    writer.write_task_center_authority_chain(
        _admission_request(package, campaign, graph, admission)
    )
    reader = reopen()
    read_revision = reader.store.read_revision

    def wrong_revision(key, revision):
        record = read_revision(key, revision)
        if key.scope == TASK_CENTER_SCOPE:
            wrong = (
                revision + 1
                if field == "revision"
                else key.model_copy(update={"entity_id": "peer"})
            )
            return record.model_copy(update={field: wrong})
        return record

    monkeypatch.setattr(reader.store, "read_revision", wrong_revision)
    with pytest.raises(PersistentTaskAuthorityIntegrityError, match=f"{field} mismatch"):
        reader.read_authority_snapshot(
            admission.admission_id,
            package_model_type=type(package),
            campaign_model_type=type(campaign),
            task_graph_model_type=type(graph),
        )
