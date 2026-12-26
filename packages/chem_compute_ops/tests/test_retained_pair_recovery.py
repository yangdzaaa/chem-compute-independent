"""Check recovery with a fresh adapter between each exact-version operation."""

from __future__ import annotations

from datetime import timedelta

import pytest
from botocore.exceptions import ReadTimeoutError

from chem_compute_core import ArtifactStoreIntegrityError, ObjectStoreRollbackRequest
from chem_compute_ops import S3ArtifactStoreAdapter

from .test_s3_artifact_store import (
    CONTENT_SHA256,
    OBJECT_KEY,
    _client_error,
    _InMemoryS3Client,
    _namespace_policy,
    _profile,
    _ticket,
    _write_request,
)


@pytest.fixture
def retained():
    return _profile(), _InMemoryS3Client(), _ticket()


def _store(retained):
    profile, client, ticket = retained
    return S3ArtifactStoreAdapter(
        profile,
        ticket=ticket,
        operator="codex.test",
        purpose="retained pair fault recovery",
        client_factory=lambda *_: client,
        secret_resolver=lambda _: "fixture-only",
    )


def _undo(profile, receipt):
    return ObjectStoreRollbackRequest(
        profile=profile,
        namespace_policy=_namespace_policy(),
        object_key=OBJECT_KEY,
        expected_sha256=CONTENT_SHA256,
        expected_manifest_sha256=receipt.manifest_sha256,
        object_version_id=receipt.object_version_id,
        manifest_version_id=receipt.manifest_version_id,
        bypass_governance_retention=True,
    )


def test_retry_after_object_commit_before_manifest(retained, monkeypatch):
    profile, client, ticket = retained
    request = _write_request(profile, ticket)
    put = client.put_object
    versions = []

    def interrupt(**kwargs):
        if versions:
            raise ConnectionError("manifest not sent")
        result = put(**kwargs)
        versions.append(result["VersionId"])
        return result

    with monkeypatch.context() as patch:
        patch.setattr(client, "put_object", interrupt)
        with pytest.raises(ConnectionError):
            _store(retained).write(request)
    for change in ({"producing_run_id": "other"}, {"idempotency_key": "other"}):
        with pytest.raises(ArtifactStoreIntegrityError):
            _store(retained).write(request.model_copy(update=change))
    recovered = _store(retained).write(request)
    assert recovered.object_version_id == versions[0] and recovered.retention_verified
    assert _store(retained).rollback(_undo(profile, recovered)).status == "rolled_back"


def test_missing_prior_pair_cannot_be_recreated_as_a_retry(retained):
    profile, _, ticket = retained
    request = _write_request(profile, ticket)
    written = _store(retained).write(request)
    assert _store(retained).rollback(_undo(profile, written)).status == "rolled_back"
    replay = request.model_copy(
        update={"expected_existing_manifest_sha256": written.manifest_sha256}
    )
    with pytest.raises(ArtifactStoreIntegrityError):
        _store(retained).write(replay)


@pytest.mark.parametrize("lost_at", [1, 2])
def test_put_timeout_recovers_only_confirmed_versions(retained, monkeypatch, lost_at):
    profile, client, ticket = retained
    put = client.put_object
    versions = []

    def interrupt(**kwargs):
        result = put(**kwargs)
        versions.append(result["VersionId"])
        if len(versions) == lost_at:
            raise ReadTimeoutError(endpoint_url="http://localhost")
        return result

    monkeypatch.setattr(client, "put_object", interrupt)
    request = _write_request(profile, ticket)
    written = _store(retained).write(request)
    assert written.retention_verified
    assert versions == [written.object_version_id, written.manifest_version_id]
    assert _store(retained).rollback(_undo(profile, written)).status == "rolled_back"


def test_timeout_cannot_publish_manifest_until_retention_is_confirmed(retained, monkeypatch):
    profile, client, ticket = retained
    request = _write_request(profile, ticket)
    put, retention = client.put_object, client.get_object_retention
    calls = []

    def interrupt(**kwargs):
        calls.append(kwargs["Key"])
        response = put(**kwargs)
        if len(calls) == 1:
            raise ReadTimeoutError(endpoint_url="http://localhost")
        return response

    def drift(**kwargs):
        result = retention(**kwargs)
        return {
            "Retention": {
                **result["Retention"],
                "RetainUntilDate": request.retain_until + timedelta(days=1),
            }
        }

    with monkeypatch.context() as patch:
        patch.setattr(client, "put_object", interrupt)
        patch.setattr(client, "get_object_retention", drift)
        with pytest.raises(ArtifactStoreIntegrityError, match="retention timestamp mismatch"):
            _store(retained).write(request)
    assert len(calls) == 1
    recovered = _store(retained).write(request)
    assert _store(retained).rollback(_undo(profile, recovered)).status == "rolled_back"


@pytest.mark.parametrize("lost_at", [1, 2])
def test_delete_response_lost_after_commit_checks_each_exact_version(
    retained, monkeypatch, lost_at
):
    profile, client, ticket = retained
    written = _store(retained).write(_write_request(profile, ticket))
    delete = client.delete_object
    calls = []

    def interrupt(**kwargs):
        calls.append(kwargs["VersionId"])
        result = delete(**kwargs)
        if len(calls) == lost_at:
            raise ReadTimeoutError(endpoint_url="http://localhost")
        return result

    monkeypatch.setattr(client, "delete_object", interrupt)
    result = _store(retained).rollback(_undo(profile, written))
    assert result.status == "rolled_back" and result.rollback_performed
    assert calls == [written.object_version_id, written.manifest_version_id]
    assert result.deleted_version_ids == tuple(reversed(calls))


def test_second_delete_failure_preserves_verified_manifest_for_retry(retained, monkeypatch):
    profile, client, ticket = retained
    written = _store(retained).write(_write_request(profile, ticket))
    request = _undo(profile, written)
    delete = client.delete_object
    seen = []

    def interrupt(**kwargs):
        if seen:
            raise _client_error("ServiceUnavailable", "DeleteObject")
        seen.append(kwargs["VersionId"])
        return delete(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(client, "delete_object", interrupt)
        partial = _store(retained).rollback(request)
    assert partial.status == "failed"
    assert partial.deleted_version_ids == (written.object_version_id,)
    with pytest.raises(ArtifactStoreIntegrityError):
        _store(retained).rollback(request.model_copy(update={"expected_manifest_sha256": "0" * 64}))
    finished = _store(retained).rollback(request)
    assert finished.status == "rolled_back" and finished.rollback_performed
    assert finished.deleted_version_ids == (written.manifest_version_id,)


def test_unexpected_version_response_blocks_rollback_and_closes_stream(retained, monkeypatch):
    profile, client, ticket = retained
    written = _store(retained).write(_write_request(profile, ticket))
    request = _undo(profile, written)
    get = client.get_object
    bodies = []

    def wrong_version(**kwargs):
        response = get(**kwargs)
        body = response["Body"]
        # botocore closes its underlying HTTP stream, not the IOBase wrapper.
        bodies.append(getattr(body, "_raw_stream", body))
        return dict(response, VersionId="unexpected")

    with monkeypatch.context() as patch:
        patch.setattr(client, "get_object", wrong_version)
        with pytest.raises(ArtifactStoreIntegrityError, match="version"):
            _store(retained).rollback(request)
    assert bodies and all(body.closed for body in bodies)
    assert _store(retained).rollback(request).status == "rolled_back"
