"""Cold state reads must enforce the same identity and boundary as writes."""

from datetime import UTC, datetime

import pytest
from chem_compute_core.durable_state import DurableStateWriteRequest, durable_state_payload_sha256
from chem_compute_core.state_center import (
    StateTransitionRequest,
    build_state_explanation,
    record_state_transition,
)
from chem_compute_ops.persistent_task_authority import (
    PersistentTaskAuthority,
    PersistentTaskAuthorityIntegrityError,
)
from chem_compute_ops.sqlite_durable_state_store import SqliteDurableStateStore

from .test_persistent_task_authority import _admission_request, _bundle


def _authority(tmp_path):
    return PersistentTaskAuthority(store=SqliteDurableStateStore(database_path=tmp_path / "tasks.db"))


def test_cold_explanation_reads_complete_scoped_identifier(tmp_path):
    authority = _authority(tmp_path)
    package, campaign, graph, admission, _, _ = _bundle()
    admission_id = "sample:attempt:2"
    request = _admission_request(package, campaign, graph, admission).model_copy(
        update={"admission_id": admission_id}
    )
    authority.write_research_decision_package(package)
    authority.write_task_center_admission(request)
    actual = authority.read_task_center_admission(admission_id)
    transition = record_state_transition(StateTransitionRequest(
        transition_id="prepare", authoritative_ref=actual.task_graph_ref,
        state_family="task_graph", previous_state="validated", current_state="persistence_pending",
        actor="test", next_actions=actual.next_actions, blockers=actual.blockers,
        metadata={"admission_id": admission_id}, evidence_refs=actual.evidence_expectation_refs,
    ))
    explanation = build_state_explanation(transition)
    written = authority.write_state_explanation(explanation)
    key = written.record.key.entity_id
    assert key.endswith(":" + admission_id)
    assert _authority(tmp_path).read_state_explanation(key) == explanation


@pytest.mark.parametrize(("kind", "changes"), [
    ("explanation", {"metadata": {"admission_id": "wrong-scope"}}),
    ("explanation", {"current_state": "blocked", "next_actions": []}),
    ("explanation", {"current_state": "scientific_conclusion"}),
    ("transition", {"current_state": "final_success"}),
    ("transition", {"transition_state": "blocked"}),
])
def test_cold_state_rejects_inconsistent_import_but_preserves_prior(tmp_path, kind, changes):
    authority = _authority(tmp_path)
    transition = record_state_transition(StateTransitionRequest(
        transition_id="t", authoritative_ref="task:current", state_family="task",
        previous_state="new", current_state="validated", actor="test",
    ))
    if kind == "explanation":
        original = build_state_explanation(transition)
        saved = authority.write_state_explanation(original)
    else:
        original = transition
        saved = authority.write_state_transition(original)
    record = saved.record
    obj = {**record.payload["object"], **changes}
    imported = authority.store.compare_and_set(DurableStateWriteRequest(
        key=record.key, schema_ref=record.schema_ref, expected_revision=record.revision,
        payload={**record.payload, "object": obj, "object_sha256": durable_state_payload_sha256(obj)},
        recorded_at=datetime.now(UTC),
    ))
    reopened = _authority(tmp_path)
    read = reopened.read_state_explanation if kind == "explanation" else reopened.read_state_transition
    with pytest.raises(PersistentTaskAuthorityIntegrityError):
        read(record.key.entity_id)
    assert read(record.key.entity_id, revision=1) == original
    assert reopened.store.read(record.key) == imported.record
