from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

from chem_compute_core.authorization import validate_authorization_ticket_for_side_effect
from chem_compute_core.contracts import GateResult, GateStatus, Severity
from chem_compute_core.file_lock import project_file_lock
from chem_compute_core.vector_index import (
    VectorIndexBackend,
    VectorIndexProfile,
    VectorIndexRecord,
    VectorIndexWriteReceipt,
    VectorIndexWriteRequest,
    VectorIndexWriteStatus,
)
from pydantic_core import from_json

from chem_compute_core import StoragePlane


def write_local_vector_index_records(
    request: VectorIndexWriteRequest,
) -> VectorIndexWriteReceipt:
    serialized_records = tuple(_record_json(record, request.profile) for record in request.records)
    storage_bytes = sum(len(line.encode("utf-8")) + 1 for line in serialized_records)
    blockers = _vector_write_blockers(request)
    authorization_gate = validate_authorization_ticket_for_side_effect(
        request.authorization_ticket,
        action="vector_index.write",
        target_environment="local",
        operator=request.operator,
        purpose=request.purpose,
        runner_profile_ref=request.profile.profile_id,
        requested_resources={
            "vector_count": len(request.records),
            "storage_bytes": storage_bytes,
        },
    )
    blockers.extend(authorization_gate.blockers)

    if blockers:
        return _denied_receipt(request, blockers, authorization_gate)

    index_path = _local_index_path(request.profile)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with project_file_lock(index_path):
        if index_path.is_symlink():
            return _denied_receipt(request, ["vector_index_symlink"], authorization_gate)
        pending = {record.vector_id: record for record in request.records}
        count = 0
        try:
            for record in _validated_records(index_path, request.profile):
                count += 1
                requested = pending.pop(record.vector_id, None)
                if requested is not None and requested != record:
                    return _denied_receipt(
                        request, [f"vector_id_conflict:{record.vector_id}"], authorization_gate,
                    )
        except _ProfileMismatch:
            return _denied_receipt(request, ["vector_index_profile_mismatch"], authorization_gate)
        except ValueError:
            return _denied_receipt(request, ["invalid_existing_vector_index"], authorization_gate)
        additions = [
            text for record, text in zip(request.records, serialized_records, strict=True)
            if record.vector_id in pending
        ]
        if additions:
            if count + len(additions) > request.profile.max_vectors:
                return _denied_receipt(request, ["vector_count_exceeds_profile_limit"], authorization_gate)
            _publish_index(index_path, additions)

    return VectorIndexWriteReceipt(
        status=VectorIndexWriteStatus.STORED,
        profile_id=request.profile.profile_id,
        collection_name=request.profile.collection_name,
        record_ids=tuple(record.vector_id for record in request.records),
        vector_count=len(request.records),
        dimension=request.profile.dimension,
        index_uri=request.profile.index_uri,
        authorization_gate=authorization_gate,
        source_refs=tuple(record.source_ref for record in request.records),
    )


def _publish_index(path: Path, additions: list[str]) -> None:
    # Readers see a complete generation. Keep legacy bytes, including metadata
    # outside the current record model, without rewriting their JSON structure.
    staged = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            staged = Path(handle.name)
            if path.exists():
                with path.open("rb") as source:
                    shutil.copyfileobj(source, handle)
                    if source.tell():
                        source.seek(-1, os.SEEK_END)
                        if source.read(1) != b"\n":
                            handle.write(b"\n")
            for text in additions:
                handle.write((text + "\n").encode())
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(staged, path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def read_local_vector_index_records(profile: VectorIndexProfile) -> tuple[VectorIndexRecord, ...]:
    return tuple(_validated_records(_local_index_path(profile), profile))


class _ProfileMismatch(ValueError):
    pass


def _validated_records(path: Path, profile: VectorIndexProfile) -> Iterator[VectorIndexRecord]:
    """Keep only offsets for duplicate checks, even for high-dimensional indexes."""
    if not path.exists():
        return
    offsets: dict[str, int] = {}
    with path.open("rb") as handle:
        offset = 0
        while line := handle.readline():
            start = offset
            offset += len(line)
            if not line.strip():
                continue
            # Legacy JSONL rows have no binding. Never infer their provenance on append.
            raw = from_json(line)
            if isinstance(raw, dict) and "_vector_space" in raw and raw["_vector_space"] != [
                profile.provider_id, profile.collection_name
            ]:
                raise _ProfileMismatch("vector_index_profile_mismatch")
            record = VectorIndexRecord.model_validate(raw)
            if len(record.embedding) != profile.dimension or not all(map(math.isfinite, record.embedding)):
                raise ValueError(f"invalid embedding: {record.vector_id}")
            if record.vector_id in offsets:
                handle.seek(offsets[record.vector_id])
                if VectorIndexRecord.model_validate_json(handle.readline()) != record:
                    raise ValueError(f"conflicting vector: {record.vector_id}")
                handle.seek(offset)
                continue
            offsets[record.vector_id] = start
            yield record


def _vector_write_blockers(request: VectorIndexWriteRequest) -> list[str]:
    blockers: list[str] = []
    profile = request.profile
    if profile.backend != VectorIndexBackend.LOCAL_JSONL:
        blockers.append("qdrant_adapter_not_implemented")
    if profile.shared_infrastructure_allowed:
        blockers.append("shared_infrastructure_write_blocked")
    if profile.storage_plane != StoragePlane.QDRANT:
        blockers.append("wrong_storage_plane")
    if profile.persistent_write_scope != "local_vector_index_only":
        blockers.append("persistent_write_scope_not_local")
    if len(request.records) > profile.max_vectors:
        blockers.append("vector_count_exceeds_profile_limit")
    seen: set[str] = set()
    for record in request.records:
        if record.vector_id in seen:
            blockers.append(f"duplicate_vector_id:{record.vector_id}")
        seen.add(record.vector_id)
        if len(record.embedding) != profile.dimension:
            blockers.append(f"embedding_dimension_mismatch:{record.vector_id}")
        elif not all(map(math.isfinite, record.embedding)):
            blockers.append(f"nonfinite_embedding:{record.vector_id}")
    return blockers


def _denied_receipt(
    request: VectorIndexWriteRequest,
    blockers: list[str],
    authorization_gate: GateResult,
) -> VectorIndexWriteReceipt:
    if authorization_gate.status == GateStatus.PASS:
        gate = GateResult(
            gate_id="knowledge.vector_index.write",
            status=GateStatus.FAIL,
            severity=Severity.HIGH,
            message="Vector index write denied.",
            evidence_refs=authorization_gate.evidence_refs,
            blockers=blockers,
            recommendations=[
                "Use an authorized local vector index profile before writing vectors."
            ],
        )
    else:
        gate = authorization_gate.model_copy(update={"blockers": blockers})
    return VectorIndexWriteReceipt(
        status=VectorIndexWriteStatus.DENIED,
        profile_id=request.profile.profile_id,
        collection_name=request.profile.collection_name,
        vector_count=0,
        dimension=request.profile.dimension,
        authorization_gate=gate,
        blockers=tuple(blockers),
        source_refs=tuple(record.source_ref for record in request.records),
        persistent_write_scope=request.profile.persistent_write_scope,
    )


def _record_json(record: VectorIndexRecord, profile: VectorIndexProfile) -> str:
    payload = record.model_dump(mode="json")
    payload["_vector_space"] = [profile.provider_id, profile.collection_name]
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _local_index_path(profile: VectorIndexProfile) -> Path:
    if profile.backend != VectorIndexBackend.LOCAL_JSONL:
        raise ValueError("local vector index reads require local_jsonl profile")
    return Path(profile.index_uri.removeprefix("file://"))
