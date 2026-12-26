"""Ordinary project files use immutable content keys without retention."""

from base64 import b64encode
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace

import pytest
from botocore.exceptions import ClientError, ReadTimeoutError
from chem_compute_ops.s3_artifact_store import S3FileTransfer

from chem_compute_core import ArtifactStoreIntegrityError

from .test_s3_artifact_store import _client_error


class _Bucket:
    def __init__(self):
        self.data = {}
        self.meta = SimpleNamespace(region_name="us-east-1")

    def create_bucket(self, **kwargs):
        raise _client_error("BucketAlreadyOwnedByYou", "CreateBucket")

    def head_bucket(self, **kwargs):
        return {}

    def get_object(self, *, Bucket, Key):
        if Key not in self.data:
            raise _client_error("NoSuchKey", "GetObject")
        return {"Body": BytesIO(self.data[Key])}

    def put_object(self, *, Key, Body, IfNoneMatch, ChecksumSHA256=None, **kwargs):
        assert IfNoneMatch == "*"
        if Key in self.data:
            raise _client_error("PreconditionFailed", "PutObject")
        content = Body.read()
        checksum = b64encode(sha256(content).digest()).decode("ascii")
        if ChecksumSHA256 is not None and checksum != ChecksumSHA256:
            raise _client_error("BadDigest", "PutObject")
        self.data[Key] = content
        return {}


@pytest.fixture
def transfer():
    return S3FileTransfer(_Bucket(), "private")


@pytest.mark.parametrize("digest", ["bad", "", "A" * 64])
def test_invalid_digest_is_rejected_before_bucket_creation(tmp_path, digest):
    with pytest.raises(ArtifactStoreIntegrityError, match="project_object_hash_invalid"):
        S3FileTransfer(None, "private").put_file(
            tmp_path / "missing", key="key", expected_sha256=digest
        )


def test_other_owner_bucket_conflict_is_not_retried_as_owned(transfer, monkeypatch):
    def missing(**kwargs):
        raise _client_error("404", "HeadBucket")

    def conflict(**kwargs):
        raise _client_error("BucketAlreadyExists", "CreateBucket")

    monkeypatch.setattr(transfer.client, "head_bucket", missing)
    monkeypatch.setattr(transfer.client, "create_bucket", conflict)
    with pytest.raises(ClientError, match="BucketAlreadyExists"):
        transfer.ensure_bucket()


def test_bucket_created_by_concurrent_peer_is_rechecked(transfer, tmp_path, monkeypatch):
    source = tmp_path / "payload"
    source.write_bytes(b"concurrent first use")
    digest = sha256(source.read_bytes()).hexdigest()
    head = transfer.client.head_bucket
    missed = []

    def stale(**kwargs):
        if not missed:
            missed.append(1)
            raise _client_error("404", "HeadBucket")
        return head(**kwargs)

    monkeypatch.setattr(transfer.client, "head_bucket", stale)
    transfer.put_file(source, key=digest, expected_sha256=digest)
    transfer.verify(digest, digest)


def test_source_changed_after_hash_does_not_poison_immutable_name(transfer, tmp_path):
    source = tmp_path / "source"
    content = b"intended content"
    digest = sha256(content).hexdigest()
    source.write_bytes(b"changed during upload")
    with pytest.raises((ClientError, ArtifactStoreIntegrityError)):
        transfer.put_file(source, key=digest, expected_sha256=digest)
    source.write_bytes(content)
    transfer.put_file(source, key=digest, expected_sha256=digest)
    transfer.put_file(source, key=digest, expected_sha256=digest)
    transfer.verify(digest, digest)


def test_upload_timeout_checks_bytes_without_sending_twice(transfer, tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.write_bytes(b"confirmed remotely")
    digest = sha256(source.read_bytes()).hexdigest()
    put = transfer.client.put_object
    calls = []

    def lost(**kwargs):
        calls.append(kwargs["Key"])
        put(**kwargs)
        raise ReadTimeoutError(endpoint_url="http://localhost")

    monkeypatch.setattr(transfer.client, "put_object", lost)
    transfer.put_file(source, key=digest, expected_sha256=digest)
    assert calls == [digest]
    transfer.verify(digest, digest)
