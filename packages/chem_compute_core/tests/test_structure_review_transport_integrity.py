"""Negative-only protocol acceptance with a disposable local identity."""

import json
import os
import sys
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
from _mcp_test_helpers import ROOT, portable_test_binding
from test_structure_review_factory import _settings
from test_structure_review_geometry_preview import _PREPARE, _preview_router, _sample
from test_structure_review_recovery import _FixtureProtector, _offline_service
from test_structure_review_runtime_deployment import _installed_prepare_response
from tools.mcp import structure_review_factory as runtime
from tools.mcp import structure_review_runtime_acceptance_protocol as protocol

from chem_compute_core import DomainRef, EvidenceInvalidError


@pytest.mark.parametrize(
    "damage", ["duplicate_ref", "missing_id", "wrong_kind", "router_failed", "invalid_blockers"]
)
def test_prepare_evidence_must_be_addressable_and_consistent(damage):
    response = _installed_prepare_response()
    raw = response["result"]
    envelope = raw["structuredContent"]
    result = envelope["result"]
    first = result["images"][0]
    if damage == "duplicate_ref":
        first["artifact_ref"] = result["images"][1]["artifact_ref"]
    elif damage == "missing_id":
        first["artifact_ref"]["ref_id"] = " "
    elif damage == "wrong_kind":
        first["artifact_ref"]["ref_type"] = "structure_review_receipt"
    elif damage == "router_failed":
        envelope["call_status"] = "error"
    else:
        result["blockers"] = "unreadable"
    raw["content"][0]["text"] = json.dumps(envelope)
    with pytest.raises(protocol.StructureReviewDeploymentError):
        protocol._validate_installed_mcp_prepare_response(response)


def _isolated_setup(root, now):
    identity = runtime.Ed25519SigningIdentity.create(
        root / "test-key.json", protector=_FixtureProtector(), clock=lambda: now
    )
    settings = _settings(root, now)
    runtime.write_signed_runtime_config(
        root / "test-config.json", runtime.issue_signed_runtime_config(settings, identity)
    )
    return settings


def test_stale_config_cannot_be_used_even_with_valid_signature(tmp_path):
    _isolated_setup(tmp_path, datetime.now(UTC) - timedelta(days=21))
    with pytest.raises(
        runtime.StructureReviewBootstrapError, match="structure_review_runtime_config_stale"
    ):
        _offline_service(tmp_path)


def test_restart_before_negative_finalize_and_verify_receipt(tmp_path):
    if portable_test_binding():
        pytest.skip("test-only identity factory excluded from installations")
    poscar = _sample(tmp_path)
    _isolated_setup(tmp_path, datetime.now(UTC))
    factory = "test_structure_review_recovery:_offline_service"
    with _preview_router(tmp_path, factory=factory) as invoke:
        request = dict(
            request_id="isolated-block",
            project_root=str(tmp_path),
            invocation_kind="manual",
            review_subject_locator=str(poscar),
        )
        _, one_shot = invoke("structure_review_vasp", request)
        assert one_shot["blockers"] == ["structure_review_requires_prepare_finalize"]
        response, prepared = invoke(_PREPARE, request)
        checked = protocol._validate_installed_mcp_prepare_response(response)
        assert checked["image_count"] == 8
    arguments = dict(
        project_root=str(tmp_path),
        preparation_ref=prepared["preparation_ref"],
        reviewer_outputs=[
            dict(
                reviewer_role=role,
                outcome="block",
                findings=[],
                limitations=["Isolated protocol check only. No independent review or release."],
            )
            for role in checked["reviewer_roles"]
        ],
    )
    with _preview_router(tmp_path, factory=factory) as invoke:
        finalize = "structure_review_finalize_vasp"
        bad = {**prepared["preparation_ref"], "ref_id": "missing-preparation"}
        _, rejected = invoke(finalize, {**arguments, "preparation_ref": bad})
        assert rejected["status"] == "blocked" and not rejected.get("review_receipt_ref")
        response, final = invoke(finalize, arguments)
        assert final["status"] == "ok", final.get("blockers")
        accepted = protocol._validate_installed_mcp_finalize_response(response)
        assert accepted["outcome"] == "fail" and not accepted["scientific_success"]
        assert final["request_id"] == request["request_id"]
        assert all(
            any(role in item for item in final["blockers"]) for role in checked["reviewer_roles"]
        )
    store = _offline_service(tmp_path)._store
    ref = DomainRef.model_validate(accepted["review_receipt_ref"])
    resolved = store.resolve(ref, "structure_review_receipt", "1.0.0")
    assert resolved.content.model_dump(mode="json") == final["review_receipt"]
    with pytest.raises(EvidenceInvalidError):
        store.resolve(ref, "structure_review_receipt", "0.0.0")
    raw = response["result"]
    envelope = raw["structuredContent"]
    for key, value in (("review_packet_sha256", "f" * 64), ("image_bindings", [])):
        with pytest.raises(protocol.StructureReviewDeploymentError, match="review packet mismatch"):
            protocol._validate_installed_mcp_finalize_response(
                response,
                prepared={**checked, key: value},
                request_id=request["request_id"],
                subject_sha256=sha256(poscar.read_bytes()).hexdigest(),
            )
    receipt = envelope["result"]["review_receipt"]
    receipt["resolved_request"]["request_id"] = "different-request"
    raw["content"][0]["text"] = json.dumps(envelope)
    with pytest.raises(protocol.StructureReviewDeploymentError):
        protocol._validate_installed_mcp_finalize_response(response)
    receipt["resolved_request"]["request_id"] = request["request_id"]
    for bad_ref in (
        {"ref_type": "structure_review_receipt"},
        {"ref_type": "structure_review_receipt", "ref_id": " "},
    ):
        envelope["result"]["review_receipt_ref"] = bad_ref
        raw["content"][0]["text"] = json.dumps(envelope)
        with pytest.raises(protocol.StructureReviewDeploymentError):
            protocol._validate_installed_mcp_finalize_response(response)


def test_source_sdk_acceptance_with_isolated_identity(tmp_path, monkeypatch):
    if portable_test_binding():
        pytest.skip("requires the source tree")
    _isolated_setup(tmp_path, datetime.now(UTC))
    plan = SimpleNamespace(
        task_id="TASK-0105",
        acceptance_scenario="single_structure",
        installation_root=ROOT,
        acceptance_project_root=tmp_path,
        main_python_executable=Path(sys.executable),
        package_names=tuple(item.parent.name for item in sorted((ROOT / "packages").glob("*/src"))),
    )
    original = protocol._installed_mcp_server_parameters

    def isolated_parameters(plan):
        params = original(plan)
        params.env.update(
            {
                "CHEM_COMPUTE_STRUCTURE_REVIEW_SERVICE_FACTORY": "test_structure_review_recovery:_offline_service",
                "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
                "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
                "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
                "PYTHONPATH": os.pathsep.join(
                    [
                        str(Path(__file__).parent),
                        params.env["PYTHONPATH"],
                        os.getenv("PYTHONPATH", ""),
                    ]
                ),
                **{
                    k: os.environ[k]
                    for k in (
                        "TMPDIR",
                        "COVERAGE_PROCESS_START",
                        "OMP_NUM_THREADS",
                        "VECLIB_MAXIMUM_THREADS",
                    )
                    if k in os.environ
                },
            }
        )
        return params

    monkeypatch.setattr(protocol, "_installed_mcp_server_parameters", isolated_parameters)
    result = protocol._run_installed_mcp_prepare_acceptance(plan, None)
    assert result["prepare"]["image_count"] == 8
    assert result["finalize"]["outcome"] == "fail"
    assert not result["acceptance_review_is_scientific_decision"]
    with pytest.raises(FileExistsError):
        protocol._run_installed_mcp_prepare_acceptance(plan, None)


def test_isolated_ordered_neb_negative_receipt_survives_runtime_reconstruction(
    tmp_path, monkeypatch, capsys
):
    """Run only the block-decision branch. No qualification or barrier analysis."""
    monkeypatch.syspath_prepend(str(ROOT / "tools" / "mcp"))
    from tools.mcp import structure_review_runtime_acceptance as check

    _isolated_setup(tmp_path, datetime.now(UTC))
    monkeypatch.setattr(check, "WindowsDpapiProtector", _FixtureProtector)
    monkeypatch.setattr(check, "build_structure_review_service", _offline_service)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "isolated-acceptance",
            "--project-root",
            str(tmp_path),
            "--config",
            str(tmp_path / "test-config.json"),
            "--identity",
            str(tmp_path / "test-key.json"),
            "--task-id",
            "TASK-0105",
            "--scenario",
            "ordered_neb",
        ],
    )
    assert check.main() == 0
    payload = json.loads(capsys.readouterr().out.splitlines()[-1])
    state = payload["automatic_lifecycle"]
    assert state["review_receipt_count"] == 1 and state["idempotent_replay"]
    assert state["final_outcome"] == "fail" and state["model_api_requests"] == 0
    assert not state["barrier_qualification_performed"]
    assert not state["execution_authorized"] and not state["scientific_success"]
