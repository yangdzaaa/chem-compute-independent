"""Offline inspection of disposable installation plans, without an install command."""

import json
import shutil
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from test_structure_review_recovery import deployment
from test_structure_review_runtime_deployment import (
    _installed_mcp_response,
    _installed_prepare_response,
    _installed_router_response,
    _materialization_inputs,
)
from tools.mcp import structure_review_runtime_acceptance_protocol as protocol


def _canonical(doc):
    return deployment.canonical_json_bytes(doc.model_dump(mode="json")) + b"\n"


@pytest.mark.parametrize("interrupt", [False, True])
def test_neb_acceptance_restores_the_fixture_on_success_and_error(tmp_path, interrupt):
    path = tmp_path / "OSZICAR"
    original = b"acceptance fixture\n"
    path.write_bytes(original)

    def run():
        with protocol._temporary_neb_drift(path, original) as drifted:
            assert len(drifted) == len(original)
            assert path.read_bytes() == drifted != original
            if interrupt:
                raise TimeoutError("interrupted SDK call")

    if interrupt:
        with pytest.raises(TimeoutError):
            run()
    else:
        run()
    assert path.read_bytes() == original


@pytest.mark.parametrize("condition", ["link", "hardlink", "other", "concurrent"])
def test_neb_drift_never_overwrites_unrelated_data(tmp_path, condition):
    path = tmp_path / "OSZICAR"
    source = tmp_path / "original"
    original = b"reference\n"
    source.write_bytes(original)
    if condition in {"link", "hardlink"}:
        try:
            if condition == "link":
                path.symlink_to(source)
            else:
                path.hardlink_to(source)
        except OSError:
            pytest.skip("links unavailable")
    else:
        path.write_bytes(original if condition == "concurrent" else b"other")
    with (
        pytest.raises(protocol.StructureReviewDeploymentError, match="drift"),
        protocol._temporary_neb_drift(path, original),
    ):
        assert condition == "concurrent"
        path.write_bytes(b"another writer")
    assert source.read_bytes() == original
    if condition == "concurrent":
        assert path.read_bytes() == b"another writer"
    elif condition == "other":
        assert path.read_bytes() == b"other"


def test_neb_acceptance_requests_schema_then_rejects_a_different_task(tmp_path, monkeypatch):
    calls = []

    class Session:
        async def initialize(self):
            return None

        async def call_tool(self, name, arguments, **_kwargs):
            calls.append((name, arguments))
            if name == "chem_compute_list_tools":
                tool = {"name": "vasp_neb_qualify_project"}
                if arguments.get("detail") == "input" and arguments.get("tool") == tool["name"]:
                    tool["inputSchema"] = {"required": ["project_root", "task_ref"]}
                response = _installed_mcp_response({"status": "ok", "tools": [tool]})
            else:
                response = _installed_router_response(
                    {"task_ref": {"ref_type": "calculation_task", "ref_id": "unrelated"}}
                )
            return SimpleNamespace(model_dump=lambda **kwargs: response["result"])

    @asynccontextmanager
    async def streams(*args, **kwargs):
        yield ()

    @asynccontextmanager
    async def session(*args, **kwargs):
        yield Session()

    monkeypatch.setattr(protocol, "stdio_client", streams)
    monkeypatch.setattr(protocol, "ClientSession", session)
    plan = SimpleNamespace(
        installation_root=tmp_path,
        main_python_executable=Path(sys.executable),
        package_names=(),
        acceptance_project_root=tmp_path,
        task_id="TASK-0105",
        acceptance_scenario="ordered_neb_qualification",
    )
    with pytest.raises(protocol.StructureReviewDeploymentError, match="task mismatch"):
        protocol._run_installed_mcp_prepare_acceptance(plan, None)
    assert [name for name, _ in calls] == ["chem_compute_list_tools", "chem_compute_call_tool"]
    assert not (tmp_path / "tasks").exists()


@pytest.mark.parametrize("failure", ["missing_evidence", "simulated", "router_error"])
def test_neb_acceptance_needs_handler_execution_and_typed_evidence(failure):
    task = {"ref_type": "calculation_task", "ref_id": "acceptance"}
    response = _installed_router_response(
        {"task_ref": task, "status": "internal_review_candidate", "blockers": []}
    )
    raw = response["result"]
    envelope = raw["structuredContent"]
    if failure == "simulated":
        envelope["handler_executed"] = False
    elif failure == "router_error":
        envelope["call_status"] = "error"
    raw["content"][0]["text"] = json.dumps(envelope)
    reason = "evidence mismatch" if failure == "missing_evidence" else "router status mismatch"
    with pytest.raises(protocol.StructureReviewDeploymentError, match=reason):
        protocol._validate_installed_neb_project_qualification_response(
            response, expect_blocked=False, expected_task_ref=task
        )


@pytest.mark.parametrize(
    "change",
    ["swapped_caption", "unbound_text", "missing_caption", "metadata", "numeric_digest", "schema"],
)
def test_visible_review_caption_and_schema_must_describe_the_bound_view(change):
    response = _installed_prepare_response()
    result = response["result"]
    content = result["content"]
    envelope = result["structuredContent"]
    packet = envelope["result"]
    if change == "swapped_caption":
        content[1]["text"] = content[3]["text"]
    elif change == "unbound_text":
        content.append({"type": "text", "text": "unbound commentary"})
    elif change == "missing_caption":
        del content[1]
    elif change == "metadata":
        content[1]["_meta"] = content[3]["_meta"]
    elif change == "numeric_digest":
        packet["review_packet_sha256"] = int("1" * 64)
    else:
        packet["output_schema"] = {"type": "string"}
    content[0]["text"] = json.dumps(envelope)
    with pytest.raises(deployment.StructureReviewDeploymentError):
        deployment._validate_installed_mcp_prepare_response(response)


def test_bound_preflight_files_and_fresh_process_recheck(tmp_path, monkeypatch):
    plan, report, auth = _materialization_inputs(tmp_path)

    def collect(bound):
        assert bound == plan
        return deployment.StructureReviewPreflightProbe(
            source_commit=report.source_commit,
            source_dirty_tree_sha256=report.source_dirty_tree_sha256,
            source_files=report.source_files,
            python_runtimes=(
                deployment.PythonRuntimeObservation(
                    runtime_id="main",
                    executable=bound.main_python_executable,
                    versions=bound.main_runtime_requirements,
                ),
                deployment.PythonRuntimeObservation(
                    runtime_id="ovito",
                    executable=bound.ovito_python_executable,
                    versions=bound.ovito_runtime_requirements,
                ),
            ),
            installation_root_exists=False,
            legacy_bridge_detected=False,
            api_credential_present=False,
        )

    monkeypatch.setattr(deployment, "collect_preflight_probe", collect)
    monkeypatch.setattr(deployment, "_verify_powershell_harnesses", lambda plan: None)
    p = tmp_path / "plan.json"
    out = tmp_path / "report.json"
    arg = tmp_path / "authorization.yaml"
    arg.write_text(yaml.safe_dump(auth.model_dump(mode="json")))
    assert deployment.load_deployment_authorization(arg) == auth
    p.write_bytes(_canonical(plan))
    cmd = ["preflight", "--plan", str(p), "--output", str(out)]
    assert deployment.main(cmd) == 0
    assert deployment.load_preflight_report(out) == report
    assert deployment.main(cmd) == 1
    assert out.read_bytes() == _canonical(report)
    for path, load in [
        (p, deployment.load_deployment_plan),
        (out, deployment.load_preflight_report),
    ]:
        path.write_bytes(path.read_bytes() + b" ")
        with pytest.raises(deployment.StructureReviewDeploymentError, match="canonical"):
            load(path)
        path.write_bytes(b"{}")
        with pytest.raises(deployment.StructureReviewDeploymentError, match="invalid"):
            load(path)
    arg.write_text("wrong: [broken")
    with pytest.raises(deployment.StructureReviewDeploymentError, match="invalid"):
        deployment.load_deployment_authorization(arg)


@pytest.mark.parametrize("target", ["source", "installed"])
def test_redirected_payload_with_same_content_is_not_part_of_bound_snapshot(tmp_path, target):
    plan, report, _ = _materialization_inputs(tmp_path)
    for item in report.source_files:
        dest = plan.installation_root / item.relative_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(plan.source_root / item.relative_path, dest)
    assert len(deployment._verify_installed_mcp_hashes(plan, report)) == len(report.source_files)
    deployment._verify_source_snapshot(plan, report.source_files)
    root = plan.installation_root if target == "installed" else plan.source_root
    path = root / report.source_files[0].relative_path
    other = root / "external-copy.py"
    path.rename(other)
    try:
        path.symlink_to(other)
    except OSError:
        pytest.skip("symlinks unavailable on this platform")
    with pytest.raises(deployment.StructureReviewDeploymentError, match="redirected"):
        if target == "installed":
            deployment._verify_installed_mcp_hashes(plan, report)
        else:
            deployment._verify_source_snapshot(plan, report.source_files)


def test_real_interpreter_probe_and_failed_readback(tmp_path, monkeypatch):
    package = (("ase", "3.0"), ("missing-structure-module-fixture", "1.0"))
    probe = deployment._probe_python_runtime
    observed = probe("main", Path(sys.executable), package)
    assert dict(observed.versions)["ase"]
    assert dict(observed.versions)["missing-structure-module-fixture"] is None
    assert all(v is None for _, v in probe("main", tmp_path / "absent", package).versions)

    def malformed(*args, **kwargs):
        return deployment.subprocess.CompletedProcess(args, 0, stdout=json.dumps({"versions": []}))

    monkeypatch.setattr(deployment.subprocess, "run", malformed)
    with pytest.raises(deployment.StructureReviewDeploymentError, match="invalid output"):
        probe("main", Path(sys.executable), package)
