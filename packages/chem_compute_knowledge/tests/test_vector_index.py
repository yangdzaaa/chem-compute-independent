from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from chem_compute_core.contracts import SecretRef, SecretScope

from chem_compute_core import AuthorizationTicketModel, SideEffectLevel
from chem_compute_knowledge import (
    VectorIndexDistance,
    VectorIndexRecord,
    VectorIndexWriteRequest,
    VectorIndexWriteStatus,
    build_local_vector_index_profile,
    build_qdrant_vector_index_profile,
    read_local_vector_index_records,
    write_local_vector_index_records,
)


def test_local_vector_index_writes_and_reads_authorized_records(tmp_path: Path) -> None:
    profile = build_local_vector_index_profile(
        profile_id="vector.local.sys-t0065",
        index_path=str(tmp_path / "vectors.jsonl"),
        collection_name="knowledge-fixture",
        dimension=3,
        provider_id="vector-provider.local-jsonl",
        authorization_ref="auth.sys-t0065-local-vector-index-20260712",
    )

    receipt = write_local_vector_index_records(
        VectorIndexWriteRequest(
            profile=profile,
            records=(
                VectorIndexRecord(
                    vector_id="chunk.alpha",
                    embedding=(0.1, 0.2, 0.3),
                    metadata={"source": "dry-run"},
                    source_ref="artifact.sha256.alpha",
                    artifact_receipt_refs=("artifact.sha256.alpha",),
                ),
            ),
            authorization_ticket=_ticket(profile.profile_id),
            operator="yangz / Codex",
            purpose="SYS-T0065 local vector index validation",
            idempotency_key="vector.local.sys-t0065:chunk.alpha",
        )
    )

    assert receipt.status == VectorIndexWriteStatus.STORED
    assert receipt.record_ids == ("chunk.alpha",)
    assert receipt.shared_infrastructure_touched is False
    assert (tmp_path / "vectors.jsonl").exists()
    stored = read_local_vector_index_records(profile)
    assert [record.vector_id for record in stored] == ["chunk.alpha"]
    assert stored[0].embedding == (0.1, 0.2, 0.3)


def test_vector_index_write_requires_authorization_ticket(tmp_path: Path) -> None:
    profile = build_local_vector_index_profile(
        profile_id="vector.local.sys-t0065",
        index_path=str(tmp_path / "vectors.jsonl"),
        collection_name="knowledge-fixture",
        dimension=3,
        provider_id="vector-provider.local-jsonl",
        authorization_ref="auth.sys-t0065-local-vector-index-20260712",
    )

    receipt = write_local_vector_index_records(
        VectorIndexWriteRequest(
            profile=profile,
            records=(
                VectorIndexRecord(
                    vector_id="chunk.alpha",
                    embedding=(0.1, 0.2, 0.3),
                    metadata={"source": "dry-run"},
                    source_ref="artifact.sha256.alpha",
                ),
            ),
            authorization_ticket=None,
            operator="yangz / Codex",
            purpose="SYS-T0065 local vector index denial validation",
            idempotency_key="vector.local.sys-t0065:chunk.alpha",
        )
    )

    assert receipt.status == VectorIndexWriteStatus.DENIED
    assert "missing_authorization_ticket" in receipt.blockers
    assert not (tmp_path / "vectors.jsonl").exists()


def test_qdrant_vector_index_write_is_denied_without_adapter_or_local_profile() -> None:
    profile = build_qdrant_vector_index_profile(
        profile_id="vector.qdrant.sys-t0065",
        index_uri="https://qdrant.example.invalid:6333",
        collection_name="knowledge-prod",
        dimension=3,
        distance=VectorIndexDistance.COSINE,
        provider_id="vector-provider.qdrant",
        authorization_ref="auth.sys-t0065-local-vector-index-20260712",
        target_environment="shared-qdrant",
        api_key_secret_ref=SecretRef(
            secret_id="secret.qdrant.sys-t0065",
            env_var="CHEM_COMPUTE_QDRANT_API_KEY",
            scope=SecretScope.PRODUCTION,
        ),
        shared_infrastructure_allowed=True,
    )

    receipt = write_local_vector_index_records(
        VectorIndexWriteRequest(
            profile=profile,
            records=(
                VectorIndexRecord(
                    vector_id="chunk.alpha",
                    embedding=(0.1, 0.2, 0.3),
                    metadata={"source": "dry-run"},
                    source_ref="artifact.sha256.alpha",
                ),
            ),
            authorization_ticket=None,
            operator="yangz / Codex",
            purpose="SYS-T0065 shared vector index denial validation",
            idempotency_key="vector.qdrant.sys-t0065:chunk.alpha",
        )
    )

    assert receipt.status == VectorIndexWriteStatus.DENIED
    assert "missing_authorization_ticket" in receipt.blockers
    assert "qdrant_adapter_not_implemented" in receipt.blockers
    assert "shared_infrastructure_write_blocked" in receipt.blockers
    assert receipt.shared_infrastructure_touched is False


def test_vector_index_write_rejects_dimension_mismatch(tmp_path: Path) -> None:
    profile = build_local_vector_index_profile(
        profile_id="vector.local.sys-t0065",
        index_path=str(tmp_path / "vectors.jsonl"),
        collection_name="knowledge-fixture",
        dimension=3,
        provider_id="vector-provider.local-jsonl",
        authorization_ref="auth.sys-t0065-local-vector-index-20260712",
    )

    receipt = write_local_vector_index_records(
        VectorIndexWriteRequest(
            profile=profile,
            records=(
                VectorIndexRecord(
                    vector_id="chunk.bad",
                    embedding=(0.1, 0.2),
                    metadata={"source": "dry-run"},
                    source_ref="artifact.sha256.bad",
                ),
            ),
            authorization_ticket=_ticket(profile.profile_id),
            operator="yangz / Codex",
            purpose="SYS-T0065 local vector index validation",
            idempotency_key="vector.local.sys-t0065:chunk.bad",
        )
    )

    assert receipt.status == VectorIndexWriteStatus.DENIED
    assert "embedding_dimension_mismatch:chunk.bad" in receipt.blockers
    assert not (tmp_path / "vectors.jsonl").exists()


def _local_batch(path: Path, *names: str) -> VectorIndexWriteRequest:
    profile = build_local_vector_index_profile(
        profile_id="vector.local", index_path=str(path), collection_name="research",
        dimension=2, provider_id="local", authorization_ref="fixture",
    ).model_copy(update={"max_vectors": 3})
    return VectorIndexWriteRequest(
        profile=profile,
        records=tuple(VectorIndexRecord(vector_id=n, embedding=(0, 1), source_ref=n) for n in names),
        authorization_ticket=_ticket(profile.profile_id), operator="test", purpose="test",
        idempotency_key=",".join(names),
    )


@pytest.mark.parametrize("field", ["provider_id", "collection_name"])
def test_same_dimension_different_vector_space_cannot_reuse_file(tmp_path, field):
    path = tmp_path / "index.jsonl"
    first = _local_batch(path, "a")
    assert write_local_vector_index_records(first).status == VectorIndexWriteStatus.STORED
    original = path.read_bytes()
    other = first.profile.model_copy(update={field: "other"})
    with pytest.raises(ValueError, match="vector_index_profile_mismatch"):
        read_local_vector_index_records(other)
    for name in ("a", "b"):
        request = _local_batch(path, name).model_copy(update={"profile": other})
        assert "vector_index_profile_mismatch" in write_local_vector_index_records(request).blockers
    assert path.read_bytes() == original


def test_mixed_age_index_preserves_unknown_origin_and_checks_later_bindings(tmp_path):
    path = tmp_path / "vectors.jsonl"
    old = _local_batch(path, "a")
    original = old.records[0].model_dump_json().encode()
    path.write_bytes(original)
    request = _local_batch(path, "b")
    assert write_local_vector_index_records(request).status == VectorIndexWriteStatus.STORED
    assert path.read_bytes().startswith(original + b"\n")
    assert read_local_vector_index_records(old.profile) == old.records + request.records
    with pytest.raises(ValueError, match="vector_index_profile_mismatch"):
        read_local_vector_index_records(old.profile.model_copy(update={"provider_id": "other"}))


def test_concurrent_vector_batch_replay_is_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "index.jsonl"
    requests = [_local_batch(path, "a", other) for other in ("b", "c")] * 3
    with ProcessPoolExecutor(max_workers=3) as pool:
        receipts = list(pool.map(write_local_vector_index_records, requests))
    assert all(r.status == VectorIndexWriteStatus.STORED for r in receipts)
    assert sorted(r.vector_id for r in read_local_vector_index_records(requests[0].profile)) == ["a", "b", "c"]
    original = path.read_bytes()
    assert "vector_count_exceeds_profile_limit" in write_local_vector_index_records(_local_batch(path, "d")).blockers
    assert path.read_bytes() == original


def test_vector_conflict_corrupt_tail_and_bad_embedding_leave_original_intact(tmp_path: Path) -> None:
    path = tmp_path / "index.jsonl"
    req = _local_batch(path, "a")
    write_local_vector_index_records(req)
    original = path.read_bytes()
    for embedding in [(0, 2), (float("nan"), 1)]:
        changed = req.records[0].model_copy(update={"embedding": embedding})
        batch = req.model_copy(update={"records": (*_local_batch(path, "b").records, changed)})
        assert write_local_vector_index_records(batch).status == VectorIndexWriteStatus.DENIED
        assert path.read_bytes() == original
    path.write_bytes(original + b'{"vector_id":')
    assert write_local_vector_index_records(_local_batch(path, "b")).status == VectorIndexWriteStatus.DENIED
    assert path.read_bytes() == original + b'{"vector_id":'


def test_interrupted_vector_publication_preserves_snapshot_and_removes_stage(tmp_path, monkeypatch):
    path = tmp_path / "index.jsonl"
    write_local_vector_index_records(_local_batch(path, "a"))
    original = path.read_bytes().rstrip(b"\n")
    path.write_bytes(original)
    before = set(tmp_path.iterdir())
    batch = _local_batch(path, "b")

    def fail_publish(staged, destination):
        assert destination == path and staged.read_bytes().startswith(original + b"\n")
        raise OSError("interrupted publish")

    with monkeypatch.context() as patch:
        patch.setattr("chem_compute_knowledge.vector_index.os.replace", fail_publish)
        with pytest.raises(OSError, match="interrupted publish"):
            write_local_vector_index_records(batch)
    assert set(tmp_path.iterdir()) == before and path.read_bytes() == original
    assert write_local_vector_index_records(batch).status == VectorIndexWriteStatus.STORED
    assert [r.vector_id for r in read_local_vector_index_records(batch.profile)] == ["a", "b"]


def test_historical_repeat_is_one_hit_and_malformed_coordinates_are_rejected(tmp_path):
    path = tmp_path / "vectors.jsonl"
    batch = _local_batch(path, "a")
    line = batch.records[0].model_dump_json() + "\n"
    path.write_text(line * 2)
    assert read_local_vector_index_records(batch.profile) == batch.records
    for embedding in ("[0]", "[1,2]", "[NaN,2]"):
        original = line + '{"vector_id":"a","source_ref":"a","embedding":' + embedding + '}'
        path.write_text(original)
        with pytest.raises(ValueError):
            read_local_vector_index_records(batch.profile)
        assert write_local_vector_index_records(batch).status == VectorIndexWriteStatus.DENIED
        assert path.read_text() == original


def _ticket(profile_id: str) -> AuthorizationTicketModel:
    return AuthorizationTicketModel(
        authorization_ticket_id="ticket.sys-t0065.local-vector-index",
        approval_decision_ref="approval.sys-t0065.local-vector-index",
        side_effect_level=SideEffectLevel.P3,
        allowed_actions=["vector_index.write"],
        runner_profile_refs=[profile_id],
        resource_limits={"vector_count": 10, "storage_bytes": 4096},
        target_environment="local",
        stop_conditions=["pytest temp vector writes only"],
        expires_at=datetime.now(UTC) + timedelta(hours=1),
    )
