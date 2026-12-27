"""Replay labels are checked against typed, recomputed outcomes and actual deltas."""

import pytest
from test_structure_review import _fixture

from chem_compute_core import StructureReviewReplayDocument, reduce_structure_review


@pytest.mark.parametrize(
    ("name", "outcome", "status"),
    [
        ("complete_pass", "pass", "accepted"),
        ("high_finding_fail", "fail", "blocked"),
        ("missing_backend_blocked", "handoff_incomplete", "blocked"),
        ("stale_receipt", "pass", "stale"),
    ],
)
def test_review_reduction_and_consumption_are_independent(name, outcome, status):
    replay = StructureReviewReplayDocument.model_validate(_fixture(name + ".json"))
    receipt = reduce_structure_review(replay.reduction_request())
    assert receipt.outcome.value == outcome
    assert replay.expected.consumption_status.value == status
    assert not receipt.scientific_success and not receipt.execution_authorized


@pytest.mark.parametrize(
    "field", ["review_subject_sha256", "canonical_semantic_sha256", "runtime_fingerprint_sha256"]
)
@pytest.mark.parametrize("fixture", ["complete_pass", "stale_receipt"])
def test_changed_field_cannot_describe_a_noop(field, fixture):
    raw = _fixture(fixture + ".json")
    raw.update(changed_field=field, replacement_sha256=raw["resolved_request"][field])
    with pytest.raises(ValueError, match="changed field"):
        StructureReviewReplayDocument.model_validate(raw)


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("schema_version", "2"),
        ("required_backend_ids", ["only-one"]),
        ("task_family", "unsupported"),
        ("task_intent", "unrelated"),
        ("provided_backend_ids", ["unavailable"]),
        ("required_reviewer_roster", ["other"]),
        ("required_view_ids", ["TOP"]),
        ("expected_outcome", "fail"),
        ("expected_consumption_status", "stale"),
        ("subject_manifest_sha256", "e" * 64),
        ("raw_source_sha256", "1" * 64),
        ("expected_blocker", "missing"),
        ("majority_pass_count", 0),
        ("changed_field", "runtime_fingerprint_sha256"),
        ("replacement_sha256", "b" * 64),
    ],
)
def test_replay_cannot_relabel_inputs_or_vote_outcomes(field, replacement):
    raw = _fixture("complete_pass.json")
    raw[field] = replacement
    with pytest.raises(ValueError, match="replay"):
        StructureReviewReplayDocument.model_validate(raw)


def test_current_snapshot_reference_and_finding_bindings_are_not_interchangeable():
    raw = _fixture("complete_pass.json")
    raw["consumption_request"]["current_evidence_ref"]["ref_id"] = "other"
    with pytest.raises(ValueError, match="consumption reference"):
        StructureReviewReplayDocument.model_validate(raw)
    other = _fixture("complete_pass.json")
    other["finding"] = _fixture("high_finding_fail.json")["finding"]
    with pytest.raises(ValueError, match="finding metadata"):
        StructureReviewReplayDocument.model_validate(other)
