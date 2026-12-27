"""Interleavings between independent Qdrant publishers and rollback retries."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException

from chem_compute_core import VectorIndexRollbackRequest
from chem_compute_ops import QdrantVectorIndexAdapter

from .test_qdrant_vector_index import _profile, _rebuild_request, _rollback_command, _ticket


@pytest.fixture
def publishers(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    profile = _profile(collection_alias="recovery_" + uuid4().hex)
    client = QdrantClient(":memory:")
    snapshots = {}

    def snapshot(collection_name, wait=True):
        item = models.SnapshotDescription(
            name=uuid4().hex, creation_time="2026-07-18T06:00:00Z", size=512, checksum="test"
        )
        snapshots.setdefault(collection_name, []).append(item)
        return item

    monkeypatch.setattr(client, "create_snapshot", snapshot)
    monkeypatch.setattr(client, "list_snapshots", lambda name: snapshots.get(name, []))
    try:
        yield profile, client, client
    finally:
        client.close()


def _adapter(profile, client, plan=None):
    commands = [_rollback_command(plan.replacement_collection_name)] if plan else None
    return QdrantVectorIndexAdapter(
        profile,
        ticket=_ticket(allowed_commands=commands),
        operator="codex.test",
        purpose="recover interrupted publication",
        client_factory=lambda *_: client,
    )


def _rollback(profile, client, plan):
    request = VectorIndexRollbackRequest(
        profile=profile, plan=plan, operator="codex.test", purpose="recover deletion"
    )
    return _adapter(profile, client, plan).rollback(request)


def _fail(**_):
    raise ResponseHandlingException(ConnectionError("reply lost"))


def test_duplicate_readback_never_substitutes_for_missing_point(publishers, monkeypatch):
    profile, client, _ = publishers
    retrieve = client.retrieve

    def duplicate(**kwargs):
        records = retrieve(**kwargs)
        return [records[0], records[0]]

    with monkeypatch.context() as patch:
        patch.setattr(client, "retrieve", duplicate)
        failed = _adapter(profile, client).rebuild(_rebuild_request(profile, version=1))
        assert failed.status == "failed" and not failed.alias_switched
        assert any("qdrant_unexpected_point" in item for item in failed.blockers)
    assert _adapter(profile, client).rebuild(_rebuild_request(profile, version=1)).status == "rebuilt"


@pytest.mark.parametrize("scale", [1.0e-300, 1.0e300])
def test_cosine_readback_preserves_direction_before_float32_conversion(publishers, scale):
    profile, client, _ = publishers
    original = _rebuild_request(profile, version=1)
    record = original.records[0].model_copy(update={"embedding": (scale * 3, scale * 4, 0.0)})
    request = original.model_copy(update={"records": (record, *original.records[1:])})
    result = _adapter(profile, client).rebuild(request)
    assert result.status == "rebuilt"
    points, _ = client.scroll(collection_name=result.active_collection_name, with_vectors=True)
    point, = [p for p in points if p.payload["vector_id"] == record.vector_id]
    assert point.vector == pytest.approx([0.6, 0.8, 0.0], abs=1e-6)


@pytest.mark.parametrize("bad", [0.0, float("nan"), float("inf")])
def test_invalid_cosine_embedding_cannot_publish_an_alias(publishers, bad):
    profile, client, _ = publishers
    request = _rebuild_request(profile, version=1)
    record = request.records[0].model_copy(update={"embedding": (bad, 0.0, 0.0)})
    result = _adapter(profile, client).rebuild(request.model_copy(update={"records": (record,)}))
    assert "invalid_cosine_embedding" in result.blockers
    assert not result.alias_switched and not result.rebuild_performed
    assert not any(c.name.startswith(profile.collection_name) for c in client.get_collections().collections)


@pytest.mark.parametrize("lost", ["publish", "rollback", "delete"])
def test_lost_reply_reconciles_without_repeating_alias_update(publishers, monkeypatch, lost):
    profile, client, peer = publishers
    method = "delete_collection" if lost == "delete" else "update_collection_aliases"
    original = getattr(client, method)
    calls = []

    def lose_reply(**kwargs):
        calls.append(1)
        assert original(**kwargs)
        _fail()

    with monkeypatch.context() as patch:
        if lost == "publish":
            patch.setattr(client, method, lose_reply)
        first = _adapter(profile, client).rebuild(_rebuild_request(profile, version=1))
        assert first.status == "rebuilt" and first.rollback_plan is not None
    if lost != "publish":
        monkeypatch.setattr(client, method, lose_reply)
    assert _rollback(profile, client, first.rollback_plan).replacement_collection_deleted
    assert calls == [1]
    assert _rollback(profile, peer, first.rollback_plan).idempotent_replay


@pytest.mark.parametrize("stale", ["initial", "intermediate"])
def test_republishing_retained_index_invalidates_prior_plans(publishers, stale):
    profile, client, peer = publishers
    initial = _rebuild_request(profile, version=1)
    first = _adapter(profile, client).rebuild(initial)
    second = _adapter(profile, peer).rebuild(_rebuild_request(profile, version=2))
    latest = _adapter(profile, client).rebuild(initial)
    assert latest.status == "rebuilt"
    assert latest.active_collection_name == first.active_collection_name
    prior = first if stale == "initial" else second
    rejected = _rollback(profile, peer, prior.rollback_plan)
    assert rejected.status == "failed" and not rejected.rollback_performed
    assert peer.count(collection_name=profile.collection_name, exact=True).count == 2
    assert _rollback(profile, peer, latest.rollback_plan).replacement_collection_deleted
    assert peer.count(collection_name=second.active_collection_name, exact=True).count == 2


@pytest.mark.parametrize("different_roots", [False, True])
def test_other_publisher_cannot_enter_checked_alias_switch(
    publishers, monkeypatch, tmp_path, different_roots
):
    profile, client, peer = publishers
    publish = client.update_collection_aliases
    other = []

    def interleave(**kwargs):
        monkeypatch.setattr(client, "update_collection_aliases", publish)
        if different_roots:
            monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "other-project"))
        with ThreadPoolExecutor(max_workers=1) as pool:
            other.append(
                pool.submit(
                    _adapter(profile, peer).rebuild, _rebuild_request(profile, version=2)
                ).result(timeout=10)
            )
        return publish(**kwargs)

    monkeypatch.setattr(client, "update_collection_aliases", interleave)
    first = _adapter(profile, client).rebuild(_rebuild_request(profile, version=1))
    assert first.status == "rebuilt"
    assert other[0].blockers == ("qdrant_publication_busy",)
    assert not other[0].rebuild_performed
    assert _rollback(profile, peer, first.rollback_plan).replacement_collection_deleted


def test_rollback_resumes_after_switch_without_republishing(publishers, monkeypatch):
    profile, client, peer = publishers
    first = _adapter(profile, client).rebuild(_rebuild_request(profile, version=1))
    with monkeypatch.context() as patch:
        patch.setattr(client, "delete_collection", _fail)
        failed = _rollback(profile, client, first.rollback_plan)
    assert failed.status == "failed" and failed.alias_switched
    resumed = _rollback(profile, peer, first.rollback_plan)
    assert resumed.status == "rolled_back" and resumed.rollback_performed
    assert resumed.replacement_collection_deleted and not resumed.alias_switched
    assert _rollback(profile, peer, first.rollback_plan).idempotent_replay


def test_old_plan_cannot_remove_recreated_identical_index(publishers):
    profile, client, peer = publishers
    request = _rebuild_request(profile, version=1)
    first = _adapter(profile, client).rebuild(request)
    assert _rollback(profile, client, first.rollback_plan).replacement_collection_deleted
    new = _adapter(profile, peer).rebuild(request)
    rejected = _rollback(profile, client, first.rollback_plan)
    assert rejected.status == "failed" and not rejected.rollback_performed
    assert peer.count(collection_name=profile.collection_name, exact=True).count == 2
    assert _rollback(profile, peer, new.rollback_plan).replacement_collection_deleted


def test_staging_retry_recovers_only_its_empty_unpublished_index(publishers, monkeypatch):
    profile, client, peer = publishers
    request = _rebuild_request(profile, version=1)
    with monkeypatch.context() as patch:
        patch.setattr(client, "upsert", _fail)
        staged = _adapter(profile, client).rebuild(request)
    assert staged.status == "failed" and staged.rebuild_performed
    result = _adapter(profile, peer).rebuild(request)
    assert result.status == "rebuilt"
    assert peer.count(collection_name=profile.collection_name, exact=True).count == 2
    assert _rollback(profile, peer, result.rollback_plan).replacement_collection_deleted
