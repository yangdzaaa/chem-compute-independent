"""Recorded smoke replay uses real local stores and synthetic source documents."""

from hashlib import sha256

import pytest
from chem_compute_core.evidence_store import EvidencePackageReadRequest
from chem_compute_core.object_store import ArtifactStoreIntegrityError
from chem_compute_ops.recorded_smoke_backfill import (
    RecordedSmokeBackfillIntegrityError,
    RecordedSmokeBackfillReceipt,
    RecordedSmokeBackfillService,
)
from pydantic import ValidationError

from .test_recorded_smoke_backfill import _context


def _reopen(context):
    service = context.service
    return RecordedSmokeBackfillService(
        artifact_store=service.artifact_store, profile=service.profile,
        namespace_policy=service.namespace_policy, allowed_source_roots=service.allowed_source_roots,
        source_registry_path=context.source_registry_path,
        expected_source_registry_sha256=context.source_registry_sha256,
    )


def test_readback_recovers_after_evidence_ack_loss(tmp_path, monkeypatch):
    ctx = _context(tmp_path)
    results = []
    write = ctx.service.evidence_store.write

    def lose_ack(request):
        results.append(write(request))
        raise TimeoutError("ack lost")

    monkeypatch.setattr(ctx.service.evidence_store, "write", lose_ack)
    with pytest.raises(TimeoutError):
        ctx.service.backfill(ctx.request)
    before = {path: sha256(path.read_bytes()).hexdigest()
              for path in ctx.store_root.rglob("*") if path.is_file()}
    reopened = _reopen(ctx)
    # A blind write cannot recover an immutable object. Reopen using the
    # storage receipt captured at the commit boundary, including its manifest.
    with pytest.raises(ArtifactStoreIntegrityError, match="prior manifest hash"):
        reopened.backfill(ctx.request)
    recovered = reopened.evidence_store.read(EvidencePackageReadRequest(storage_ref=results[0].storage_ref))
    assert recovered.storage_ref == results[0].storage_ref
    assert recovered.integrity_verified and recovered.projection.read_only
    assert [r.ref_id for r in recovered.projection.citation_refs if r.ref_type == "compute_run"] == [
        ctx.request.source_run_id
    ]
    assert recovered.projection.claim_release_performed is False
    assert before == {path: sha256(path.read_bytes()).hexdigest()
                      for path in ctx.store_root.rglob("*") if path.is_file()}


@pytest.mark.parametrize("field", ["manifest_uri", "manifest_version_id", "object_version_id"])
def test_different_readback_location_cannot_publish_evidence(tmp_path, monkeypatch, field):
    ctx = _context(tmp_path)
    read = ctx.service.artifact_store.read

    def misbound(request):
        return read(request).model_copy(update={field: "unrelated"})

    monkeypatch.setattr(ctx.service.artifact_store, "read", misbound)
    with pytest.raises(RecordedSmokeBackfillIntegrityError, match="identity"):
        ctx.service.backfill(ctx.request)
    assert not list(ctx.store_root.rglob("provenance"))
    assert not list(ctx.store_root.rglob("evidence"))


def test_reloaded_receipt_cannot_mix_valid_objects_or_task_identity(tmp_path):
    ctx = _context(tmp_path)
    valid = ctx.service.backfill(ctx.request)
    serialized = valid.model_dump()
    assert RecordedSmokeBackfillReceipt.model_validate(serialized) == valid
    for field, value in [
        ("source_task_id", "unrelated"),
        ("source_run_id", "foreign"),
        ("source_authorization_id", "other"),
        ("source_manifest_ref", serialized["source_registry_ref"]),
        ("artifact_store_read_receipts", serialized["artifact_store_read_receipts"][::-1]),
        ("output_refs", serialized["input_refs"]),
        ("input_refs", serialized["log_refs"]),
        ("log_refs", serialized["output_refs"]),
        ("authorization_receipt_ref", serialized["artifact_store_receipts"][0]["authorization_receipt_ref"]),
    ]:
        assert value != serialized[field]
        with pytest.raises(ValidationError, match="identity"):
            RecordedSmokeBackfillReceipt.model_validate({**serialized, field: value})
