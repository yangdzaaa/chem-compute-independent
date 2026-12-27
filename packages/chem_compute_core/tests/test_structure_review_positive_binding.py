"""Isolated protocol passes never confer a production review or execution authority."""

from datetime import UTC, datetime, timedelta
from hashlib import sha256

import pytest
from _mcp_test_helpers import portable_test_binding
from test_structure_review import _consume, _current_evidence
from test_structure_review_geometry_preview import _PREPARE, _preview_router
from test_structure_review_recovery import _offline_service
from test_structure_review_transport_integrity import _isolated_setup
from tools.mcp.structure_review_runtime_acceptance_protocol import (
    _validate_installed_mcp_prepare_response,
)

from chem_compute_core import (
    DomainRef,
    StructureReviewConsumptionRequest,
    canonical_model_sha256,
    consume_structure_review_receipt,
)


def _check_snapshot(store, receipt, subject, candidate, *, checked_at=None):
    current = _current_evidence(receipt).model_copy(
        update={
            "review_subject_sha256": sha256(subject.read_bytes()).hexdigest(),
            "input_candidate_sha256": sha256(candidate.read_bytes()).hexdigest(),
        }
    )
    object_type = "structure_review_current_evidence"
    ref = store.write(
        content=current,
        object_type=object_type,
        schema_id=f"schema.{object_type}",
        schema_version="1.0.0",
        revision="1",
    )
    snapshot = store.resolve(ref, object_type, "1.0.0")

    class SnapshotResolver:
        def resolve(self, requested, expected_type, expected_version):
            assert (requested, expected_type, expected_version) == (ref, object_type, "1.0.0")
            return snapshot

    # The check timestamp must follow the signed read, including its freshness window.
    request = StructureReviewConsumptionRequest(
        current_evidence_ref=ref, checked_at=checked_at or datetime.now(UTC)
    )
    return consume_structure_review_receipt(receipt, request, SnapshotResolver())


def test_isolated_pass_requires_current_project_files(tmp_path):
    if portable_test_binding():
        pytest.skip("test-only identity factory excluded from installations")
    subject = tmp_path / "POSCAR"
    candidate = tmp_path / "CONTCAR"
    original = b"Si\n1\n0 2.7 2.7\n2.7 0 2.7\n2.7 2.7 0\nSi\n2\nDirect\n0 0 0\n0.25 0.25 0.25\n"
    changed = original.replace(b"0.25", b"0.24")
    subject.write_bytes(original)
    candidate.write_bytes(original)
    _isolated_setup(tmp_path, datetime.now(UTC))
    args = dict(
        request_id="isolated-fixture-only",
        project_root=str(tmp_path),
        invocation_kind="manual",
        review_subject_locator=str(subject),
        input_candidate_locator=str(candidate),
    )
    factory = "test_structure_review_recovery:_offline_service"
    with _preview_router(tmp_path, factory=factory) as invoke:
        response, prepared = invoke(_PREPARE, args)
        checked = _validate_installed_mcp_prepare_response(response)
        assert checked["image_count"] == 8 and not prepared["execution_authorized"]
        outputs = [
            dict(
                reviewer_role=role,
                outcome="pass",
                findings=[],
                limitations=["Isolated protocol fixture only. No independent decision or release."],
            )
            for role in checked["reviewer_roles"]
        ]
    with _preview_router(tmp_path, factory=factory) as invoke:

        def finalize():
            return invoke(
                "structure_review_finalize_vasp",
                dict(
                    project_root=str(tmp_path),
                    preparation_ref=prepared["preparation_ref"],
                    reviewer_outputs=outputs,
                ),
            )[1]

        for path in (subject, candidate):
            path.write_bytes(changed)
            blocked = finalize()
            assert blocked["status"] == "blocked" and not blocked["review_receipt_ref"]
            assert blocked["blockers"] == ["structure_review_input_changed"]
            path.write_bytes(original)
        candidate.unlink()
        assert finalize()["blockers"] == ["structure_review_input_changed"]
        candidate.write_bytes(original)
        result = finalize()
    assert result["status"] == "ok" and result["outcome"] == "pass", result["blockers"]
    assert not result["execution_authorized"] and not result["scientific_success"]
    store = _offline_service(tmp_path)._store
    ref = DomainRef.model_validate(result["review_receipt_ref"])
    receipt = store.resolve(ref, "structure_review_receipt", "1.0.0").content
    assert receipt.model_dump(mode="json") == result["review_receipt"]
    assert receipt.resolved_request.request_id == result["request_id"] == args["request_id"]
    assert ref.ref_id.endswith(canonical_model_sha256(receipt))
    resolved = receipt.resolved_request
    assert (
        resolved.input_candidate_sha256
        == resolved.review_subject_sha256
        == sha256(original).hexdigest()
    )
    verdict = _check_snapshot(store, receipt, subject, candidate)
    assert verdict.status == "accepted", verdict.blockers
    # An unrelated fixture issuer cannot vouch for even byte-identical input.
    foreign = _consume(receipt, _current_evidence(receipt), checked_at=datetime.now(UTC))
    assert foreign.status == "untrusted" and "current_evidence_untrusted" in foreign.blockers
    expired = _check_snapshot(
        store, receipt, subject, candidate, checked_at=receipt.valid_until + timedelta(seconds=1)
    )
    assert expired.status == "stale" and "receipt_expired" in expired.blockers
    candidate.write_bytes(changed)
    drift = _check_snapshot(store, receipt, subject, candidate)
    assert drift.status == "stale" and "input_candidate_sha256_changed" in drift.blockers
