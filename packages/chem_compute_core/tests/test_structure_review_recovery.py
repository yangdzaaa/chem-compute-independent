"""Isolated deployment failure cases. No reviewer decisions or installed credentials."""

from __future__ import annotations

import base64
import json
from datetime import UTC, datetime, timedelta
from hashlib import sha256

import pytest
from _mcp_test_helpers import import_structure_server, portable_test_binding
from test_structure_review_factory import _Protector as _FixtureProtector
from test_structure_review_factory import _settings
from test_structure_review_geometry_preview import _PREPARE, _preview_router, _sample
from test_structure_review_runtime_deployment import (
    _NOW,
    _installed_prepare_response,
    _materialization_inputs,
    _Protector,
    _runtime_rebinding_inputs,
)
from tools.mcp import structure_review_factory as runtime
from tools.mcp import structure_review_runtime_deployment as deployment
from tools.mcp.structure_review_runtime_installation_state import inspect_independent_installation


def _materialize(inputs, *, acl=lambda _path: None, protector=None):
    plan, report, authorization = inputs
    return deployment.materialize_runtime(
        plan=plan,
        report=report,
        authorization=authorization,
        expected_preflight_sha256=authorization.preflight_sha256,
        protector=protector or _Protector(),
        now=_NOW + timedelta(minutes=2),
        acl_restrictor=acl,
    )


@pytest.mark.parametrize("bad", [b"not json", b"[]", b"{}", b"\xff"])
def test_bad_install_manifest_leaves_fresh_install_retryable(tmp_path, bad):
    inputs = _materialization_inputs(tmp_path)
    plan = inputs[0]
    valid = plan.install_manifest_path.read_bytes()
    plan.install_manifest_path.write_bytes(bad)
    with pytest.raises(deployment.StructureReviewDeploymentError, match="manifest"):
        _materialize(inputs)
    assert set(plan.installation_root.iterdir()) == {plan.install_manifest_path}
    plan.install_manifest_path.write_bytes(valid)
    installed = _materialize(inputs)
    assert installed.identity_path.is_file() and installed.runtime_config_path.is_file()


def test_acl_failure_preserves_inputs_and_does_not_block_retry(tmp_path):
    inputs = _materialization_inputs(tmp_path)
    plan = inputs[0]

    def deny(path):
        assert path.is_file()
        raise PermissionError("test ACL failure")

    with pytest.raises(PermissionError, match="test ACL failure"):
        _materialize(inputs, acl=deny)
    assert set(plan.installation_root.iterdir()) == {plan.install_manifest_path}
    installed = _materialize(inputs)
    assert not installed.identity_reused
    old_identity = installed.identity_path.read_bytes()
    old_config = installed.runtime_config_path.read_bytes()
    with pytest.raises(FileExistsError):
        _materialize(inputs)
    assert installed.identity_path.read_bytes() == old_identity
    assert installed.runtime_config_path.read_bytes() == old_config


def test_manifest_drift_during_first_install_cannot_be_signed(tmp_path):
    inputs = _materialization_inputs(tmp_path)
    plan = inputs[0]
    valid = plan.install_manifest_path.read_bytes()

    def drift(_path):
        plan.install_manifest_path.write_bytes(b"{}")

    with pytest.raises(deployment.StructureReviewDeploymentError, match="manifest"):
        _materialize(inputs, acl=drift)
    assert set(plan.installation_root.iterdir()) == {plan.install_manifest_path}
    plan.install_manifest_path.write_bytes(valid)
    assert _materialize(inputs).runtime_config_path.is_file()


def test_existing_config_directory_is_never_claimed(tmp_path):
    inputs = _materialization_inputs(tmp_path)
    root = inputs[0].installation_root
    config = root / "config"
    config.mkdir()
    prior = config / "preserve"
    prior.write_bytes(b"prior")
    with pytest.raises(FileExistsError):
        _materialize(inputs)
    assert prior.read_bytes() == b"prior"
    assert not (root / "identity").exists()


def _offline_service(project_root):
    # Test-local key protection only. The actual renderer, packet and evidence
    # store run in the source server with no model client or reviewer outputs.
    identity = runtime.Ed25519SigningIdentity.load(
        project_root / "test-key.json", protector=_FixtureProtector()
    )
    document = runtime.load_signed_runtime_config(project_root / "test-config.json", identity)
    runtime.validate_installed_runtime(document.settings)
    return runtime._compose_service(
        document.settings,
        identity,
        runtime.resolve_structure_review_project_paths(project_root),
        client=None,
    )


def test_real_packet_readback_and_preview_isolation(tmp_path):
    if portable_test_binding():
        pytest.skip("the test-only service factory is intentionally absent from the installation")
    source = _sample(tmp_path)
    now = datetime.now(UTC)
    identity = runtime.Ed25519SigningIdentity.create(
        tmp_path / "test-key.json", protector=_FixtureProtector(), clock=lambda: now
    )
    settings = _settings(tmp_path, now)
    runtime.write_signed_runtime_config(
        tmp_path / "test-config.json", runtime.issue_signed_runtime_config(settings, identity)
    )
    args = dict(
        request_id="offline-packet",
        invocation_kind="manual",
        project_root=str(tmp_path),
        review_subject_locator=str(source),
    )
    paths = runtime.resolve_structure_review_project_paths(tmp_path)
    with _preview_router(
        tmp_path, factory="test_structure_review_recovery:_offline_service"
    ) as run:
        preview = dict(args, mode="geometry_preview", preview_system_kind="adsorption")
        _, unsigned = run(_PREPARE, preview)
        assert unsigned["status"] == "geometry_preview" and unsigned["preparation_ref"] is None
        assert not paths.state_root.exists()
        response, prepared = run(_PREPARE, args)
        assert prepared["status"] == "prepared_for_codex_review", prepared.get("blockers")
        receipt = deployment._validate_installed_mcp_prepare_response(response)
        assert receipt["image_count"] == 8 and len(receipt["reviewer_roles"]) == 3
        assert not prepared["execution_authorized"] and not prepared.get("review_receipt_ref")
        assert not any(paths.render_work_root.iterdir())
    from chem_compute_ops.codex_host_structure_reviewer import CodexHostStructureReviewerError

    from chem_compute_core import DomainRef, EvidenceNotFoundError, canonical_model_sha256

    recovered = _offline_service(tmp_path)
    ref = DomainRef.model_validate(prepared["preparation_ref"])
    for item in unsigned["geometry"]["images"]:
        unsigned_ref = DomainRef(ref_id=item["sha256"], ref_type=ref.ref_type)
        assert recovered._store.read_lifecycle_state_binding(unsigned_ref) is None
        with pytest.raises(EvidenceNotFoundError):
            recovered.finalize(unsigned_ref, ())
    entry = recovered._store.resolve(ref, "vasp_structure_review_preparation", "1.0.0")
    assert canonical_model_sha256(entry.content.packet) == prepared["review_packet_sha256"]
    assert (
        entry.content.packet.resolved_request.review_subject_sha256
        == sha256(source.read_bytes()).hexdigest()
    )
    with pytest.raises(CodexHostStructureReviewerError, match="reviewer roster mismatch"):
        recovered.finalize(ref, ())


@pytest.mark.parametrize(
    "damage", ["truncated", "released", "empty_ref", "packet_hash", "extra_role"]
)
def test_corrupted_prepare_cannot_be_used_for_acceptance(damage):
    response = _installed_prepare_response()
    raw = response["result"]
    envelope = raw["structuredContent"]
    prepared = envelope["result"]
    if damage == "truncated":
        image = raw["content"][2]
        partial = b"\x89PNG\r\n\x1a\n"
        image["data"] = base64.b64encode(partial).decode("ascii")
        for row in (image["_meta"], prepared["images"][0]):
            row["artifact_sha256"] = sha256(partial).hexdigest()
    elif damage == "released":
        prepared["execution_authorized"] = True
    elif damage == "empty_ref":
        prepared["preparation_ref"]["ref_id"] = ""
    elif damage == "packet_hash":
        prepared["review_packet_sha256"] = "invalid"
    else:
        prepared["reviewer_prompts"].append(None)
    raw["content"][0]["text"] = json.dumps(envelope)
    with pytest.raises(deployment.StructureReviewDeploymentError):
        deployment._validate_installed_mcp_prepare_response(response)


def test_finalize_requires_complete_reviewers_before_loading_service(tmp_path):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    args = {
        "project_root": str(tmp_path),
        "preparation_ref": {"ref_id": "missing", "ref_type": "vasp_structure_review_preparation"},
        "reviewer_outputs": [{}, {}, {}],
    }
    tool = "structure_review_finalize_vasp"
    with start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
        "CHEM_COMPUTE_STRUCTURE_REVIEW_SERVICE_FACTORY": "",
        "CHEM_COMPUTE_STRUCTURE_REVIEW_CONFIG": str(tmp_path / "absent.json"),
    }) as proc:
        initialize_mcp(proc)

        def submit(index):
            return call_mcp_tool(proc, "chem_compute_call_tool", {
                "server": "structure", "tool": tool, "arguments": args,
            }, index)

        error = submit(2)
        assert not error["handler_executed"]
        assert error["error"]["code"] == "schema_validation_failed"
        assert "arguments.reviewer_outputs[2].findings is required" in error["error"]["details"]["schema_errors"]
        roles = ("visual_geometry_reviewer", "vasp_task_family_reviewer", "adversarial_consistency_reviewer")
        args["reviewer_outputs"] = [
            {"reviewer_role": role, "outcome": "block", "findings": []} for role in roles
        ]
        args["reviewer_outputs"][1]["findings"].append({"message": "unbound finding"})
        invalid = submit(3)
        assert not invalid["handler_executed"]
        assert "arguments.reviewer_outputs[1].findings[0].evidence_refs is required" in (
            invalid["error"]["details"]["schema_errors"]
        )
        rejected = import_structure_server().structure_review_finalize_vasp(args)
        assert rejected["blockers"] == ["invalid_structure_review_outputs"]
        assert not rejected["execution_authorized"] and not rejected["review_receipt_ref"]
        args["reviewer_outputs"][1]["findings"].clear()
        valid = submit(4)
        assert valid["handler_executed"] and valid["call_status"] == "ok"
        assert valid["result"]["status"] == "blocked"
        assert not valid["result"]["review_receipt_ref"]
        assert not valid["result"]["execution_authorized"]


def test_preview_cannot_invoke_review_or_finalize_even_without_router_validation(tmp_path):
    structure = import_structure_server()
    source = _sample(tmp_path)
    args = dict(
        request_id="unsigned",
        invocation_kind="manual",
        mode="geometry_preview",
        project_root=str(tmp_path),
        review_subject_locator=str(source),
    )
    assert structure.structure_review_vasp(args)["blockers"] == ["invalid_review_prepare_mode"]
    rejected = structure.structure_review_finalize_vasp(
        {
            "project_root": str(tmp_path),
            "preparation_ref": {"ref_id": "unsigned", "ref_type": "geometry_preview"},
            "reviewer_outputs": [],
        }
    )
    assert rejected["blockers"] == ["invalid_structure_review_preparation_ref"]
    assert not rejected["execution_authorized"] and not rejected["review_receipt_ref"]
    assert not (tmp_path / ".chem-compute").exists()


@pytest.mark.parametrize("updating", [False, True])
def test_partial_config_write_is_retryable_and_keeps_prior_state(tmp_path, monkeypatch, updating):
    if updating:
        inputs = _runtime_rebinding_inputs(
            tmp_path,
            allow_rebinding=True,
            authorize_rebinding=True,
        )[:3]
    else:
        inputs = _materialization_inputs(tmp_path)
    root = inputs[0].installation_root
    config = root / "config" / "structure-review-runtime.json"
    before = {file: file.read_bytes() for file in root.rglob("*") if file.is_file()}

    def fail_sync(_fd):
        raise OSError("test publication interrupted")

    with monkeypatch.context() as scoped:

        def fail_at_publication(_path):
            scoped.setattr(runtime.os, "fsync", fail_sync)

        with pytest.raises(OSError, match="test publication interrupted"):
            _materialize(inputs, acl=fail_at_publication)
    assert {file: file.read_bytes() for file in root.rglob("*") if file.is_file()} == before
    assert _materialize(inputs).runtime_config_path == config
    assert config.is_file()


def test_acl_failure_preserves_replacement_from_another_writer(tmp_path):
    inputs = _materialization_inputs(tmp_path)
    replaced = []

    def replace(path):
        other = path.with_name("other-file")
        other.write_bytes(b"other writer")
        other.replace(path)
        replaced.append(path)
        raise PermissionError("interrupted")

    with pytest.raises(PermissionError, match="interrupted"):
        _materialize(inputs, acl=replace)
    assert replaced[0].read_bytes() == b"other writer"


def test_install_probe_fails_closed_for_changed_or_unreadable_config(tmp_path):
    inputs = _materialization_inputs(tmp_path)
    result = _materialize(inputs)
    root = result.installation_root
    (root / "packages").mkdir(exist_ok=True)
    (root / "tools").mkdir(exist_ok=True)
    config = result.runtime_config_path
    original = config.read_bytes()
    assert (
        inspect_independent_installation(root)["runtime_config_sha256"]
        == sha256(original).hexdigest()
    )
    config.write_bytes(b"\xff")
    assert inspect_independent_installation(root) is None
    config.write_bytes(original)
    redirected = root / "other.config"
    config.rename(redirected)
    config.symlink_to(redirected)
    assert inspect_independent_installation(root) is None
    assert redirected.read_bytes() == original
