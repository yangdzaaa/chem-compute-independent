from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import get_type_hints

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from chem_compute_core import (
    PROVENANCE_STORE_CONTRACT_VERSION,
    AuthorizationTicketModel,
    DomainRef,
    ObjectStoreNamespacePolicy,
    ProvenanceGraph,
    ProvenanceGraphEdge,
    ProvenanceGraphNode,
    ProvenanceGraphReadReceipt,
    ProvenanceGraphReadRequest,
    ProvenanceGraphWriteReceipt,
    ProvenanceGraphWriteRequest,
    ProvenanceNodeRole,
    ProvenanceRelation,
    ProvenanceStore,
    ResultPackage,
    SideEffectLevel,
    build_local_object_store_profile,
    canonical_provenance_graph_bytes,
    reconstruct_result_package,
)
from chem_compute_ops import ArtifactBackedProvenanceStore, LocalArtifactStoreAdapter


@pytest.fixture
def local_roundtrip(tmp_path):
    profile = build_local_object_store_profile(
        profile_id="local.graph", base_path=str(tmp_path / "store"), authorization_ref="local",
    )
    store = ArtifactBackedProvenanceStore(
        artifact_store=LocalArtifactStoreAdapter(profile),
        profile=profile,
        namespace_policy=ObjectStoreNamespacePolicy(
            namespace_id="project", allowed_prefixes=("provenance/",), max_object_bytes=16384,
        ),
    )
    request = ProvenanceGraphWriteRequest(
        graph=_graph(), producer_ref="analysis", producing_run_id="run.one",
        authorization_ticket=AuthorizationTicketModel(
            authorization_ticket_id="ticket.local", approval_decision_ref="approval.local",
            side_effect_level=SideEffectLevel.P3, allowed_actions=["object_store.write"],
            runner_profile_refs=[profile.profile_id], resource_limits={"storage_bytes": 16384},
            target_environment="local", stop_conditions=["fixture only"],
            expires_at=datetime.now(UTC) + timedelta(hours=1),
        ),
        operator="test", purpose="local readback", idempotency_key="graph.one",
    )
    written = store.write(request)
    loaded = store.read(ProvenanceGraphReadRequest(storage_ref=written.storage_ref))
    return written, loaded


@pytest.mark.parametrize("field", ["profile_id", "namespace_id", "manifest_sha256"])
def test_storage_identity_survives_receipt_serialization(local_roundtrip, field):
    for receipt in local_roundtrip:
        payload = receipt.model_dump()
        assert type(receipt).model_validate(payload) == receipt
        payload["artifact_store_receipt"][field] = "a" * 64
        with pytest.raises(ValidationError):
            type(receipt).model_validate(payload)


@pytest.mark.parametrize("change", ["bytes", "run", "size", "lineage", "graph", "unverified"])
def test_readback_rejects_disconnected_evidence(local_roundtrip, change):
    _, loaded = local_roundtrip
    payload = loaded.model_dump()
    store = payload["artifact_store_receipt"]
    if change == "bytes":
        store["content"] = b"x" * len(store["content"])
    elif change == "run":
        store["artifact_receipt"]["producing_run_id"] = "run.other"
    elif change == "size":
        store["artifact_receipt"]["byte_size"] += 1
    elif change == "lineage":
        payload["result_lineage"]["result_package"]["limitations"] = ["different"]
    elif change == "graph":
        payload["graph"]["result_state"] = "changed"
    else:
        store["integrity_verified"] = False
    with pytest.raises(ValidationError):
        ProvenanceGraphReadReceipt.model_validate(payload)


def test_write_receipt_cannot_assert_storage_without_matching_manifest(local_roundtrip):
    written, _ = local_roundtrip
    for field, value in (("manifest_uri", None), ("byte_size", 0), ("blockers", ("blocked",))):
        payload = written.artifact_store_receipt.model_dump()
        payload[field] = value
        with pytest.raises(ValidationError):
            type(written.artifact_store_receipt).model_validate(payload)


def test_retention_attestation_requires_both_bound_versions(local_roundtrip):
    for bundle in local_roundtrip:
        receipt = bundle.artifact_store_receipt
        payload = receipt.model_dump()
        payload["retention_verified"] = True
        with pytest.raises(ValidationError, match="retention"):
            type(receipt).model_validate(payload)
        payload.update(
            object_uri="s3://bucket/data?versionId=data%2B1",
            manifest_uri="s3://bucket/manifest?versionId=meta-1",
            object_version_id="data+1", manifest_version_id="meta-1",
            retention_mode="GOVERNANCE", retain_until=datetime(2035, 1, 1, tzinfo=UTC),
        )
        payload["artifact_receipt"]["uri"] = payload["object_uri"]
        assert type(receipt).model_validate(payload).retention_verified
        for field, replacement in (
            ("object_version_id", "data+2"), ("manifest_version_id", "meta-2"),
            ("retain_until", datetime(2035, 1, 1)), ("retention_mode", None),
        ):
            with pytest.raises(ValidationError, match="retention"):
                type(receipt).model_validate(payload | {field: replacement})


def test_provenance_store_contract_is_versioned_round_trip_port() -> None:
    assert (
        PROVENANCE_STORE_CONTRACT_VERSION
        == "chem_compute_core.provenance_store.v1"
    )
    assert hasattr(ProvenanceStore, "write")
    assert hasattr(ProvenanceStore, "read")
    assert get_type_hints(ProvenanceStore.write) == {
        "request": ProvenanceGraphWriteRequest,
        "return": ProvenanceGraphWriteReceipt,
    }
    assert get_type_hints(ProvenanceStore.read) == {
        "request": ProvenanceGraphReadRequest,
        "return": ProvenanceGraphReadReceipt,
    }


def test_provenance_graph_canonical_round_trip_reconstructs_result_package() -> None:
    graph = _graph()
    canonical = canonical_provenance_graph_bytes(graph)
    reordered = ProvenanceGraph(
        graph_id=graph.graph_id,
        result_package_id=graph.result_package_id,
        result_state=graph.result_state,
        limitations=list(graph.limitations),
        nodes=list(reversed(graph.nodes)),
        edges=list(reversed(graph.edges)),
    )

    assert canonical == canonical_provenance_graph_bytes(reordered)
    assert canonical.endswith(b"\n")
    assert ProvenanceGraph.model_validate_json(canonical).graph_id == graph.graph_id

    lineage = reconstruct_result_package(graph)

    assert isinstance(lineage.result_package, ResultPackage)
    assert lineage.result_package.result_package_id == "result.pkg.001"
    assert lineage.result_package.result_state == "completed"
    assert lineage.result_package.evidence_refs == [_ref("evidence.pkg.001", "evidence_package")]
    assert lineage.result_package.claim_refs == [_ref("claim.001", "claim")]
    assert lineage.input_refs == (_ref("artifact.input.001", "artifact"),)
    assert lineage.output_refs == (_ref("artifact.output.001", "artifact"),)
    assert lineage.log_refs == (_ref("artifact.log.001", "artifact"),)
    assert lineage.validation_refs == (_ref("gate.output.001", "gate_result"),)
    assert lineage.authorization_receipt_refs == (
        _ref("authorization.receipt.v1." + "a" * 64, "authorization_receipt"),
    )
    assert lineage.producing_node_refs == (_ref("task_node.compute.001", "task_node"),)


def test_provenance_graph_revalidates_nested_refs_at_trust_boundaries() -> None:
    graph = _graph()
    input_node = next(
        node for node in graph.nodes if node.role == ProvenanceNodeRole.INPUT
    )
    input_node.ref.ref_id = "artifact.mutated.after.validation"

    with pytest.raises(ValidationError, match="orphan provenance source"):
        canonical_provenance_graph_bytes(graph)
    with pytest.raises(ValidationError, match="orphan provenance source"):
        reconstruct_result_package(graph)


def test_provenance_graph_rejects_malformed_authorization_receipt_ref() -> None:
    payload = _graph().model_dump()
    authorization_node = next(
        node
        for node in payload["nodes"]
        if node["role"] == ProvenanceNodeRole.AUTHORIZATION_RECEIPT
    )
    authorization_node["ref"]["ref_id"] = "authorization.receipt.invalid"

    with pytest.raises(ValidationError, match="authorization receipt ref_id"):
        ProvenanceGraph.model_validate(payload)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("duplicate_node", "provenance graph nodes must be unique"),
        ("duplicate_edge", "provenance graph edges must be unique"),
        ("orphan_source", "orphan provenance source"),
        ("cycle", "cyclic provenance graph"),
    ],
)
def test_provenance_graph_rejects_duplicate_orphan_and_cyclic_lineage(
    mutation: str,
    message: str,
) -> None:
    graph = _graph()
    payload = graph.model_dump()

    if mutation == "duplicate_node":
        payload["nodes"].append(payload["nodes"][1])
    elif mutation == "duplicate_edge":
        payload["edges"].append(payload["edges"][0])
    elif mutation == "orphan_source":
        payload["nodes"] = [
            node
            for node in payload["nodes"]
            if node["ref"]["ref_id"] != "artifact.input.001"
        ]
    else:
        payload["edges"].append(
            ProvenanceGraphEdge(
                source_ref=_ref("result.pkg.001", "result_package"),
                target_ref=_ref("artifact.input.001", "artifact"),
                relation=ProvenanceRelation.OUTPUT,
            ).model_dump()
        )

    with pytest.raises(ValidationError, match=message):
        ProvenanceGraph.model_validate(payload)


def test_provenance_graph_schema_tracks_external_serialization_contract() -> None:
    schema_path = (
        Path(__file__).resolve().parents[3]
        / "schemas"
        / "provenance_graph.schema.json"
    )
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(_graph().model_dump(mode="json"))
    assert schema["$id"] == PROVENANCE_STORE_CONTRACT_VERSION
    assert schema["properties"]["contract_version"]["const"] == (
        PROVENANCE_STORE_CONTRACT_VERSION
    )
    assert set(schema["required"]) == set(ProvenanceGraph.model_fields)
    assert set(schema["$defs"]["ProvenanceNodeRole"]["enum"]) == {
        role.value for role in ProvenanceNodeRole
    }
    assert set(schema["$defs"]["ProvenanceRelation"]["enum"]) == {
        relation.value for relation in ProvenanceRelation
    }
    assert schema["additionalProperties"] is False


@pytest.mark.parametrize(
    "mutation",
    [
        "duplicate_node",
        "missing_required_role",
        "wrong_role_ref_type",
        "wrong_relation_ref_type",
        "malformed_authorization_receipt",
    ],
)
def test_provenance_graph_schema_rejects_invalid_public_payloads(
    mutation: str,
) -> None:
    schema_path = (
        Path(__file__).resolve().parents[3]
        / "schemas"
        / "provenance_graph.schema.json"
    )
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    payload = _graph().model_dump(mode="json")

    if mutation == "duplicate_node":
        payload["nodes"].append(payload["nodes"][1])
    elif mutation == "missing_required_role":
        payload["nodes"] = [
            node for node in payload["nodes"] if node["role"] != "validation"
        ]
        payload["edges"] = [
            edge for edge in payload["edges"] if edge["relation"] != "validation"
        ]
    elif mutation == "wrong_role_ref_type":
        input_node = next(node for node in payload["nodes"] if node["role"] == "input")
        input_node["ref"]["ref_type"] = "gate_result"
    elif mutation == "wrong_relation_ref_type":
        input_edge = next(
            edge for edge in payload["edges"] if edge["relation"] == "input"
        )
        input_edge["relation"] = "validation"
    else:
        authorization_node = next(
            node
            for node in payload["nodes"]
            if node["role"] == "authorization_receipt"
        )
        authorization_node["ref"]["ref_id"] = "authorization.receipt.invalid"

    errors = list(Draft202012Validator(schema).iter_errors(payload))

    assert errors, f"schema accepted invalid provenance graph mutation: {mutation}"


def _graph() -> ProvenanceGraph:
    result_ref = _ref("result.pkg.001", "result_package")
    role_refs = (
        (ProvenanceNodeRole.INPUT, _ref("artifact.input.001", "artifact")),
        (ProvenanceNodeRole.OUTPUT, _ref("artifact.output.001", "artifact")),
        (ProvenanceNodeRole.LOG, _ref("artifact.log.001", "artifact")),
        (ProvenanceNodeRole.VALIDATION, _ref("gate.output.001", "gate_result")),
        (
            ProvenanceNodeRole.AUTHORIZATION_RECEIPT,
            _ref("authorization.receipt.v1." + "a" * 64, "authorization_receipt"),
        ),
        (
            ProvenanceNodeRole.PRODUCING_NODE,
            _ref("task_node.compute.001", "task_node"),
        ),
        (
            ProvenanceNodeRole.EVIDENCE,
            _ref("evidence.pkg.001", "evidence_package"),
        ),
        (ProvenanceNodeRole.CLAIM, _ref("claim.001", "claim")),
    )
    nodes = [
        ProvenanceGraphNode(ref=result_ref, role=ProvenanceNodeRole.RESULT_PACKAGE),
        *(ProvenanceGraphNode(ref=ref, role=role) for role, ref in role_refs),
    ]
    edges = [
        ProvenanceGraphEdge(
            source_ref=ref,
            target_ref=result_ref,
            relation=ProvenanceRelation(role.value),
        )
        for role, ref in role_refs
    ]
    return ProvenanceGraph(
        graph_id="provenance.graph.001",
        result_package_id=result_ref.ref_id,
        result_state="completed",
        limitations=["local persisted lineage candidate only"],
        nodes=nodes,
        edges=edges,
    )


def _ref(ref_id: str, ref_type: str) -> DomainRef:
    return DomainRef(ref_id=ref_id, ref_type=ref_type)
