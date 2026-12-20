from __future__ import annotations

import json
import math
import os
import tempfile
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

from chem_compute_core import StoragePlane


def write_local_vector_index_records(
    request: VectorIndexWriteRequest,
) -> VectorIndexWriteReceipt:
    serialized_records = tuple(_record_json(record) for record in request.records)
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
        existing = index_path.read_bytes() if index_path.exists() else b""
        known: dict[str, VectorIndexRecord] = {}
        try:
            for line in existing.splitlines():
                if not line.strip():
                    continue
                record = VectorIndexRecord.model_validate_json(line)
                if (len(record.embedding) != request.profile.dimension
                        or not all(map(math.isfinite, record.embedding))
                        or known.setdefault(record.vector_id, record) != record):
                    raise ValueError("invalid existing vector")
        except ValueError:
            return _denied_receipt(request, ["invalid_existing_vector_index"], authorization_gate)
        additions = []
        for record, text in zip(request.records, serialized_records, strict=True):
            if record.vector_id not in known:
                additions.append(text)
            elif known[record.vector_id] != record:
                return _denied_receipt(request, [f"vector_id_conflict:{record.vector_id}"], authorization_gate)
        if additions:
            if len(known) + len(additions) > request.profile.max_vectors:
                return _denied_receipt(request, ["vector_count_exceeds_profile_limit"], authorization_gate)
            _publish_index(index_path, existing, additions)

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


def _publish_index(path: Path, existing: bytes, additions: list[str]) -> None:
    # Readers see a complete generation. Keep legacy bytes, including metadata
    # outside the current record model, without rewriting their JSON structure.
    staged = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            staged = Path(handle.name)
            handle.write(existing)
            if existing and not existing.endswith(b"\n"):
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
    index_path = _local_index_path(profile)
    if not index_path.exists():
        return ()
    records: list[VectorIndexRecord] = []
    with index_path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(VectorIndexRecord(**json.loads(line)))
    return tuple(records)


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


def _record_json(record: VectorIndexRecord) -> str:
    return json.dumps(record.model_dump(mode="json"), sort_keys=True)


def _local_index_path(profile: VectorIndexProfile) -> Path:
    if profile.backend != VectorIndexBackend.LOCAL_JSONL:
        raise ValueError("local vector index reads require local_jsonl profile")
    return Path(profile.index_uri.removeprefix("file://"))
