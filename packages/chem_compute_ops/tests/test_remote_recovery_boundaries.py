"""Recovery from conflicting receipts and remotely changed project dependencies."""

import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
from chem_compute_ops.project_execution import ProjectExecutionRuntime
from chem_compute_ops.project_remote_inputs import scoped_paths
from chem_compute_ops.remote_log_tail import decode_remote_log_tails

from chem_compute_ops import production_submission_staging as staging
from chem_compute_ops import project_execution, project_remote_inputs

from .test_production_submission_staging import _session
from .test_project_application import application as application
from .test_project_efficiency import analysis_fixture
from .test_project_remote_receipts import _collection, _observation
from .test_staging_interruption import _stage

_FAULTS = [{"stderr_truncated": True}, {"failure_class": "disconnect"}, {"blockers": ["lost"]}]


@pytest.mark.parametrize("fault", [*_FAULTS, {"exit_code": None}, {"exit_code": False}, {}])
def test_owner_must_be_verified(fault):
    receipt = {"status": "completed", "stdout": "me", "exit_code": 0, **fault}
    if fault.get("exit_code", 0) is None:
        del receipt["exit_code"]
    runtime = ProjectExecutionRuntime(executor=lambda **kw: receipt)
    assert runtime._observed_owner({"target": "fixture"}) == (None if fault else "me")


@pytest.mark.parametrize("fault", [*_FAULTS, {}])
def test_incomplete_tail_does_not_override_scheduler_observation(monkeypatch, fault):
    frame = {"schema": "chem.compute.log-tail.v1", "files": [{"name": "stdout", "status": "missing"}]}
    receipt = dict(status="completed", exit_code=0, stdout=json.dumps(frame), **fault)
    result = _observation(monkeypatch, log=receipt)
    assert result["logs"][0]["status"] == ("unavailable" if fault else "missing")
    assert result["scheduler_terminal_confirmed"]


@pytest.mark.parametrize("fault", _FAULTS)
def test_incomplete_manifest_refuses_copy(application, monkeypatch, fault):
    runtime, args, _ = _collection(application, monkeypatch, **fault)
    monkeypatch.setattr(runtime, "transfer", lambda **kw: pytest.fail("unverified manifest"))
    result = runtime.collect(args, ["water.log"], require_terminal=False)
    assert result["status"] == "blocked" and not result.get("output_collected")


@pytest.mark.parametrize("fault", _FAULTS)
def test_conflicting_transfer_receipt_retains_verified_bytes(application, monkeypatch, fault):
    runtime, args, data = _collection(application, monkeypatch)
    calls = []

    def copy(**request):
        calls.append(request["tool_id"])
        Path(request["expected_outputs"][0]).write_bytes(data)
        return dict(status="completed", exit_code=0, **fault)

    monkeypatch.setattr(runtime, "transfer", copy)
    partial = runtime.collect(args, ["water.log"], require_terminal=False)
    assert partial["status"] == "partial" and partial["integrity_passed"]
    assert not partial["scientific_qualification_passed"]
    retry = runtime.collect(args, ["water.log"], require_terminal=False)
    assert retry["status"] == "collected" and retry["artifacts"][0]["reused"]
    assert calls == ["scp"]


@pytest.mark.parametrize("root", ["/", "//", "/.", "/root/..", "/root/./dir"])
def test_ambiguous_staging_root_is_rejected(root):
    with pytest.raises(ValueError):
        scoped_paths({"target": "fixture", "remote_root": root}, root.rstrip("/") + "/task")


@pytest.mark.parametrize("name", ["/inputs", "/inputs/./a", "/inputs//a", "/inputs/a/", "/inputs2/a"])
def test_dependency_aliases_are_rejected_before_io(name):
    runtime = ProjectExecutionRuntime(executor=lambda **kw: pytest.fail("unchecked read"))
    with pytest.raises(ValueError, match="remote_input_dependency"):
        runtime.inspect_dependencies({"target": "fixture"}, [name], ["/inputs"])


@pytest.mark.skipif(os.name != "posix", reason="local bash guard")
def test_direct_dependencies_checked_again_before_submission(tmp_path, monkeypatch):
    root = tmp_path.resolve() / "inputs with space"
    nested = root / "models"
    nested.mkdir(parents=True)
    paths = [root / "a.xyz", root / "b.xyz", nested / "weights"]
    for label, path in enumerate(paths):
        path.write_bytes(bytes([label]))
    calls = []

    def read(**request):
        calls.append(request["tool_id"])
        assert request["tool_id"] == "project-artifact-manifest"
        command = shlex.split(request["remote_command"])
        assert command[:2] == ["bash", "-lc"]
        proc = subprocess.run(
            ["bash", "--noprofile", "--norc", "-c", command[2]], cwd=root,
            env={"PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]},
            capture_output=True, timeout=5, text=True, check=False,
        )
        return dict(status="completed", stdout=proc.stdout, exit_code=proc.returncode)

    runtime = ProjectExecutionRuntime(executor=read)
    args = dict(target="fixture", project_root=str(tmp_path), remote_root=str(root), remote_workdir=str(root))
    identity = runtime.inspect_dependencies(args, list(map(str, paths)), [str(root)])
    assert len(calls) == 2
    assert identity == {str(p): {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                                 "bytes": 1} for p in paths}
    assert runtime._manifest(args, ["a.xyz"], 10)["status"] == "blocked"
    source = tmp_path / "run"
    source.write_bytes(b"inputs")
    plan = {"check_id": "revision", "local_bundle_dir": str(tmp_path),
            "source_input_identity": {source.name: project_execution.file_identity(source)},
            "configuration_sha256": project_execution._signature(project_execution.resource_configuration(args)),
            "check": {"can_submit": True, "remote_input_identity": identity,
                      "remote_dependency_roots": [str(root)]}}
    monkeypatch.setattr(project_execution, "latest_task", lambda _: {"preparation_plan": plan})
    assert runtime.check_prepared(args)[0] is None
    paths[0].write_bytes(b"x")
    assert runtime.check_prepared(args)[0]["check_stale"]
    paths[0].unlink()
    assert runtime.check_prepared(args)[0]["status"] == "blocked"
    paths[0].symlink_to(paths[1])
    assert runtime.check_prepared(args)[0]["status"] == "blocked"
    paths[0].unlink()
    paths[0].write_bytes(b"\0")
    assert runtime.check_prepared(args)[0] is None


@pytest.mark.parametrize("fault", ["ambiguous_name", "lost", "contradiction", "timeout"])
def test_pending_upload_requires_exact_acknowledgment_before_retry(tmp_path, monkeypatch, fault):
    session, context, _, executor, uploader, _ = _session(tmp_path)
    original = uploader.upload_bytes
    execute = executor.run

    def send(**request):
        receipt = original(**request)
        if fault == "contradiction":
            return staging.UploadNotStarted(return_code=0)
        if fault == "timeout":
            return staging.UploadNotStarted(return_code=1, timed_out=True)
        if fault == "lost":
            raise ConnectionError("acknowledgment lost")
        return receipt

    def read(**request):
        result = execute(**request)
        if request["command"][0] == "sha256sum":
            return staging.RemoteCommandResult(return_code=0, stdout=result.stdout.replace("\n", " \n"))
        return result

    with monkeypatch.context() as patch:
        patch.setattr(uploader, "upload_bytes", send)
        patch.setattr(executor, "run", read)
        with pytest.raises((ValueError, ConnectionError)):
            _stage(session)
    first = context.expected_staged_manifest.files[0].label
    assert session._load_attempt(session._attempt_path()).payload.pending_upload == first
    saved = executor.remote_content[first]
    executor.remote_content[first] = saved[:-1]
    with pytest.raises(ValueError, match="hash mismatch"):
        _stage(session)
    assert len(uploader.calls) == 1 and not session._descriptor_path().exists()
    executor.remote_content[first] = saved
    staged = _stage(session)
    assert staged.manifest == context.expected_staged_manifest
    assert _stage(session) == staged
    assert [label for _, label in uploader.calls] == [item.label for item in staged.manifest.files]


def test_cached_progress_requires_a_typed_log_version():
    previous = {"name": "stdout", "status": "observed", "file_version": [1, 2, 12, 1, 4],
                "size_bytes": 12, "mtime_ns": 1, "text": "cached"}

    def decode(version):
        frame = {"schema": "chem.compute.log-tail.v1", "files": [
            {"name": "stdout", "status": "not_modified", "file_version": version}]}
        return decode_remote_log_tails(json.dumps(frame), names=["stdout"], previous=[previous])

    assert decode(previous["file_version"])[0]["reused"]
    with pytest.raises(ValueError, match="log_tail_response_invalid"):
        decode([1, 2, 12, True, 4])
    previous["size_bytes"] = 0
    with pytest.raises(ValueError, match="log_tail_response_invalid"):
        decode(previous["file_version"])


@pytest.mark.parametrize("budget", [0, True, 1.9, "12"])
def test_stage_byte_budget_is_exact(tmp_path, budget):
    source = tmp_path / "input"
    source.write_bytes(b"A")
    args = dict(target="fixture", project_root=str(tmp_path), remote_root="/project",
                remote_workdir="/project/task", max_input_file_bytes=budget)
    with pytest.raises(ValueError, match="local_input_byte_budget_invalid"):
        project_remote_inputs.stage_new_remote_files(
            args, None, {"A": source}, engine="vasp", action="prepare_inputs")


def test_frozen_content_is_bound_to_each_requested_name(tmp_path, monkeypatch):
    source = tmp_path / "input"
    source.write_bytes(b"A")
    args = dict(target="fixture", project_root=str(tmp_path), remote_root="/project",
                remote_workdir="/project/task", execute=True)
    contents = {"A": b"first", "B": b"second"}

    def read(args, executor, command, **kwargs):
        output = "".join(f"__CHEM_INPUT__\t{key}\t{len(data)}\t{hashlib.sha256(data).hexdigest()}\n"
                         for key, data in contents.items())
        return dict(status="completed", stdout=output, execution_record={"status": "ok"})

    monkeypatch.setattr(project_remote_inputs, "mutation", read)
    result = project_remote_inputs.stage_new_remote_files(
        args, None, {"A": source, "B": source}, engine="vasp", action="prepare_inputs", contents=contents)
    assert result["readback_verified"]
    assert result["input_identity"]["B"]["sha256"] == hashlib.sha256(b"second").hexdigest()


@pytest.mark.parametrize("fault", ["gone", "escaped", "linked_parent", "bad_size", "bad_identity"])
def test_analysis_never_reads_an_unbound_output(application, fault):
    _, runtime, args, output, parser, calls = analysis_fixture(application)
    identity = project_execution.file_identity(output)
    name = output.name
    if fault == "gone":
        output.unlink()
    elif fault == "escaped":
        name = "../" + output.parent.name + "/" + name
    elif fault == "linked_parent":
        (output.parent / "alias").symlink_to(output.parent, target_is_directory=True)
        name = "alias/" + name
    elif fault == "bad_size":
        identity["bytes"] += 1
    else:
        identity.pop("sha256")
    result = runtime.analyze(args, parser, collection={"output_identity": {name: identity}})
    assert result["status"] == "blocked" and not calls
    assert result["blockers"] == ["collected_output_identity_changed:" + name]


def test_disappearance_during_analysis_requires_recollection(application):
    _, runtime, args, output, parser, calls = analysis_fixture(application)
    saved = output.read_bytes()

    def interrupted(*args):
        result = parser(*args)
        output.unlink()
        return result

    blocked = runtime.analyze(args, interrupted)
    assert blocked["blockers"] == ["output_changed_during_analysis:" + output.name]
    assert not blocked.get("output_parsed") and not blocked.get("scientific_qualification_passed")
    output.write_bytes(saved)
    recovered = runtime.analyze(args, parser)
    assert recovered["output_parsed"] and not recovered["analysis_reused"] and len(calls) == 2
    assert not recovered["scientific_qualification_passed"]


def test_retained_drift_stops_recovery_before_io_and_prevents_readback(tmp_path):
    session, context, store, executor, uploader, _ = _session(tmp_path)
    labels = [item.label for item in context.expected_staged_manifest.files]
    store.fail_once_label = labels[1]
    with pytest.raises(ValueError, match="retained write interrupted"):
        _stage(session)
    first = labels[0]
    saved = store.content[first]
    store.content[first] = saved + b"x"
    with pytest.raises(ValueError, match="readback hash mismatch"):
        _stage(session)
    assert not executor.calls and not uploader.calls and not session._descriptor_path().exists()
    store.content[first] = saved
    staged = _stage(session)
    assert store.retain_calls.count(first) == 1
    assert [item for _, item in uploader.calls] == labels
    store.content[first] = b""
    with pytest.raises(ValueError, match="retained readback drift"):
        session.readback(staged_locator=staged.staged_locator)
    store.content[first] = saved
    assert session.readback(staged_locator=staged.staged_locator).manifest == staged.manifest
    shifted = staged.remote_execution_binding.model_copy(update={"remote_workdir": "/test/other"})
    with pytest.raises(ValueError, match="manifest binding mismatch"):
        session.resolve_manifest(shifted)
    assert session.resolve_manifest(staged.remote_execution_binding) == staged.manifest


@pytest.mark.parametrize("conflict", ["duplicate", "raw_id"])
def test_ambiguous_allocation_cannot_supply_progress(monkeypatch, conflict):
    args = dict(target="fixture", job_ids=["123"], execute=True, remote_workdir="/project/task",
                remote_root="/project", include_logs=True)
    monkeypatch.setattr(project_execution, "latest_task", lambda _: {
        "submission_uncertain": True, "scheduler_identity": {
            "owner": "me", "job_id": "123", "workdir": "/project/task", "target": "fixture",
            "submit_time": "2026-12-01T01:02:03",
        },
    })
    tools = []

    def run(**request):
        tool = request["tool_id"]
        tools.append(tool)
        if "scontrol" in tool:
            return dict(status="failed", exit_code=1, stderr="Invalid job id specified")
        account = "123|123|job|COMPLETED|0:0|n|/project/task|me|2026-12-01T01:02:03\n"
        payload = ("JobID|JobIDRaw|JobName|State|ExitCode|NodeList|WorkDir|User|Submit\n" +
                   (account * 2 if conflict == "duplicate" else account.replace("123|123", "123|456")))
        return dict(status="completed", exit_code=0, stdout=payload)

    observed = ProjectExecutionRuntime(executor=run).observe(args, ["stdout"])
    assert not observed["scheduler_terminal_confirmed"] and not observed["scheduler_identity_verified"]
    assert observed["submission_uncertain"] and not observed["retry_permitted"]
    assert observed["next_action"] == "reconcile"
    assert "project-log-tail" not in tools and not observed.get("logs")


def test_manifest_drift_at_final_readback_does_not_repeat_transfers(tmp_path, monkeypatch):
    session, context, _, executor, uploader, _ = _session(tmp_path)
    labels = [item.label for item in context.expected_staged_manifest.files]
    execute = executor.run

    def drift(**request):
        receipt = execute(**request)
        if request["command"] == ["sha256sum", *labels]:
            return staging.RemoteCommandResult(return_code=0, stdout="0" * 64 + receipt.stdout[64:])
        return receipt

    with monkeypatch.context() as patch:
        patch.setattr(executor, "run", drift)
        with pytest.raises(ValueError, match="remote staging manifest hash mismatch"):
            _stage(session)
    assert not session._descriptor_path().exists()
    assert _stage(session).manifest == context.expected_staged_manifest
    assert [item for _, item in uploader.calls] == labels
