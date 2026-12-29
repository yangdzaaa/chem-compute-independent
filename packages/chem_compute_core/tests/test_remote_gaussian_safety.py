"""Cancellation, private staging and recovery over a synthetic scheduler."""

import json
import os
import shlex
import subprocess
import sys

import pytest
from _mcp_router_helpers import load_mcp_module
from chem_compute_ops.project_authorization import authorization_create_project_lease
from chem_compute_ops.project_remote_inputs import stage_new_remote_files


@pytest.fixture
def gaussian():
    return load_mcp_module("mcp_gaussian_observation")


@pytest.mark.parametrize("fault", ["normal", "timeout", "truncated", "nonzero", "missing", "bool"])
def test_layout_writes_are_private_and_need_complete_results(tmp_path, monkeypatch, fault):
    layout = load_mcp_module("mcp_remote_layout")
    monkeypatch.setenv("CHEM_REMOTE_PROJECT_ROOTS", json.dumps({"fixture.invalid": str(tmp_path)}))
    monkeypatch.setattr(layout, "admit_remote_mutation", lambda *a, **kw: (None, {}))
    calls = []

    def run(**kw):
        calls.append(kw["target"])
        if fault == "missing":
            return None
        assert "umask 077" in kw["remote_command"]
        return dict(status="completed", exit_code={"nonzero": 1, "bool": False}.get(fault, 0),
                    timed_out=fault == "timeout", stdout_truncated=fault == "truncated")

    r = layout.remote_task_materialize_dirs(
        dict(target="fixture.invalid", remote_root=str(tmp_path), engine="gaussian", logical_task_id="check"),
        process_executor=None, remote_executor=run,
    )
    assert r["status"] == ("ok" if fault == "normal" else "BLOCK")
    assert calls == ["fixture.invalid"]


@pytest.mark.parametrize("fault", ["ok", "timeout", "nonzero", "truncated", "unset", "missing"])
def test_scratch_probe_resolves_only_the_exact_environment_marker(tmp_path, monkeypatch, gaussian, fault):
    path = tmp_path / "scratch dir"
    path.mkdir()
    monkeypatch.setenv("GAUSS_SCRDIR", str(path))
    if fault == "unset":
        monkeypatch.delenv("GAUSS_SCRDIR")

    def probe(**kw):
        script = shlex.split(kw["remote_command"])[2]
        result = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=5)
        if fault == "missing":
            return None
        return dict(status="completed", stdout=result.stdout, exit_code=1 if fault == "nonzero" else result.returncode,
                    timed_out=fault == "timeout", stderr_truncated=fault == "truncated")

    monkeypatch.setattr(gaussian, "run_remote_process", probe)
    checked = gaussian.remote_gaussian_scratch_check({})
    if fault == "ok":
        assert checked["status"] == "ok" and checked["resolved_scratch"] == str(path)
    else:
        assert checked["status"] == "BLOCK" and not checked.get("resolved_scratch")


@pytest.mark.skipif(os.name != "posix", reason="remote POSIX script")
def test_stage_creates_private_files_without_changing_existing_directories(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    root = tmp_path / "remote"
    root.mkdir()
    root.chmod(0o750)
    work = root / "calculations" / "helium_01"
    source = project / "he.gjf"
    source.write_text("synthetic")
    readlink = tmp_path / "readlink"
    readlink.write_text(f"#!{sys.executable}\nimport os,sys\nprint(os.path.realpath(sys.argv[-1]))\n")
    readlink.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    args = dict(project_root=str(project), target="fixture.invalid", remote_root=str(root),
                remote_workdir=str(work), engine="gaussian", execute=True)
    lease = authorization_create_project_lease(dict(
        args, engines=["gaussian"], allowed_operations=["prepare"], resource_budget="nodes<=1",
        walltime_budget="00:02:00", ttl_seconds=600,
    ))

    def execute(**request):
        run = subprocess.run(["bash", "-c", "umask 002\n" + request["stdin_text"]],
                             capture_output=True, text=True, timeout=5)
        if run.returncode:
            pytest.fail(f"{run.returncode} {run.stderr}")
        return dict(status="completed", stdout=run.stdout, exit_code=run.returncode)

    for n in range(2):
        result = stage_new_remote_files(dict(args, project_lease_path=lease["lease_path"],
                                             _stream_remote_script=True), execute,
                                        {source.name: source}, engine="gaussian", action="prepare_inputs")
        assert result["readback_verified"] and result["transfer_summary"]["reused_files"] == n, result
        assert (work / source.name).read_bytes() == source.read_bytes()
        assert root.stat().st_mode & 0o777 == 0o750
        assert work.stat().st_mode & 0o777 == 0o700
        assert (work / source.name).stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("fault", ["ok", "timeout", "nonzero", "missing", "bool", "truncated"])
def test_cancel_request_is_not_a_terminal_state(gaussian, monkeypatch, fault):
    result = dict(status="completed", exit_code={"bool": False, "nonzero": 1}.get(fault, 0),
                  timed_out=fault == "timeout", stdout_truncated=fault == "truncated")
    monkeypatch.setattr(gaussian, "remote_scheduler", lambda _: None if fault == "missing" else result)
    reply = gaussian.remote_cancel_own_gaussian_job({"job_id": "123", "remote_workdir": "/test/work"})
    assert reply["status"] == ("cancel_requested" if fault == "ok" else "cancel_unconfirmed")
    assert reply["scheduler_terminal_confirmed"] is False and not reply["scheduler_completed"]
    assert reply["next_action"] == "reconcile" and reply["retry_permitted"] is False


@pytest.mark.parametrize("changes", [
    {"dry_run": False}, {"fixture_job_detail_stdout": "JobId=123 WorkDir=/test"},
    {"fixture_job_detail_stdout": "JobId=123 JobState=PENDING"},
    {"fixture_job_detail_stdout": "JobId=123 JobState=PENDING WorkDir=/test\nJobId=123 JobState=FAILED WorkDir=/test"},
])
def test_rehome_requires_an_unambiguous_preview(gaussian, changes):
    args = dict(job_id="123", dry_run=True, target_node="x", target_partition="f",
                fixture_job_detail_stdout="JobId=123 JobState=PENDING WorkDir=/test")
    result = gaussian.remote_rehome_own_pending_gaussian_job({**args, **changes})
    assert result["status"] == "BLOCK" and result["blockers"]
    assert not result.get("remote_scheduler_mutation_executed")


@pytest.mark.parametrize("fault", ["alias", "parent", "truncated", "timeout", "empty", "nonzero", "root"])
def test_cleanup_never_expands_authorized_scope(gaussian, monkeypatch, fault):
    path = {"parent": "/home/test/.scratch/../123", "root": "/home/test"}.get(fault, "/home/test/.scratch/123")
    resolved = "/home/test/.scratch/456" if fault == "alias" else path
    probe = dict(status="completed", exit_code=int(fault == "nonzero"), path=resolved,
                 timed_out=fault == "timeout", stdout_truncated=fault == "truncated")
    monkeypatch.setattr(gaussian, "validate_gaussian_authorization", lambda *a, **kw: {"status": "authorized"})
    monkeypatch.setattr(gaussian, "resolve_remote_shell_path", lambda *a, **kw: None if fault == "empty" else probe)
    monkeypatch.setattr(gaussian, "run_remote_process", lambda **kw: pytest.fail("must not delete"))
    result = gaussian.remote_gaussian_cleanup_scratch({"scratch_path": path})
    assert result["status"] == "BLOCK" and result["blockers"]


@pytest.mark.parametrize("fault", ["marker_missing", "missing", "nonzero", "timeout", "truncated", "ok"])
def test_cleanup_needs_removal_readback(gaussian, monkeypatch, fault):
    path = "/fixture/task/.scratch/901"
    monkeypatch.setattr(gaussian, "validate_gaussian_authorization", lambda *a, **kw: {"status": "authorized"})
    monkeypatch.setattr(gaussian, "resolve_remote_shell_path",
                        lambda *a, **kw: dict(status="completed", exit_code=0, path=path))

    def fake(**kw):
        script = shlex.split(kw["remote_command"])[2]
        assert script.index('test ! -L "$leaf"') < script.index("rmdir") < script.index('test ! -e "$leaf"')
        if fault != "missing":
            return dict(status="completed", exit_code=int(fault == "nonzero"), timed_out=fault == "timeout",
                        stdout_truncated=fault == "truncated",
                        stdout="" if fault == "marker_missing" else "scratch_removed\n")

    monkeypatch.setattr(gaussian, "run_remote_process", fake)
    result = gaussian.remote_gaussian_cleanup_scratch({"scratch_path": path})
    assert (result["status"] == "ok") == result["cleanup_confirmed"] == (fault == "ok")


@pytest.mark.parametrize(("call_status", "inner", "expected"), [
    ("ok", "cancel_requested", "cancel_requested"),
    ("failed", "cancel_requested", "cancel_unconfirmed"),
    ("failed", None, "cancel_unconfirmed"),
    ("ok", "cancel_unconfirmed", "cancel_unconfirmed"),
    ("ok", "BLOCK", "BLOCK"),
])
def test_gaussian_cancel_delegates_exact_identity(tmp_path, monkeypatch, call_status, inner, expected):
    lifecycle = load_mcp_module("mcp_lifecycle_record")
    ticket = tmp_path / "ticket.yaml"
    ticket.touch()
    args = dict(target="fixture.invalid", scheduler="pbs", job_id="123.test",
                pbs_ctime="Tue Nov 10 07:08:09 2026", remote_workdir="/fixture/task",
                remote_root="/fixture", authorization_ticket_path=str(ticket))

    def delegate(**kwargs):
        assert kwargs["arguments"] == args
        return {"call_status": call_status, "result": {"status": inner}}

    monkeypatch.setattr(lifecycle, "lifecycle_delegate_tool", delegate)
    result = lifecycle.chem_compute_real_run_cancel(dict(args, engine="gaussian", execute=True))
    assert result["status"] == expected and result["scheduler_terminal_confirmed"] is False
    assert result["retry_permitted"] is False and result["claim_release_performed"] is False
    assert result["next_action"] == ("review" if expected == "BLOCK" else "reconcile")


@pytest.mark.parametrize("fault", ["missing", "timeout", "truncated", "nonzero", "ok"])
def test_observations_do_not_promote_failed_receipts(gaussian, monkeypatch, fault):
    from _mcp_router_cases import gaussian_probe_stdout

    def reply(stdout):
        if fault != "missing":
            return dict(status="completed", exit_code=int(fault == "nonzero"), stdout=stdout,
                        timed_out=fault == "timeout", stdout_truncated=fault == "truncated")

    monkeypatch.setattr(gaussian, "remote_scheduler", lambda _: reply("123|p|g|test|RUNNING|0:01|1|q|/test"))
    monkeypatch.setattr(gaussian, "run_remote_process", lambda **_: reply(gaussian_probe_stdout(["g16"])))
    expected = "ok" if fault == "ok" else "BLOCK"
    module = gaussian.remote_gaussian_module_probe({"utilities": ["g16"]})
    assert module["status"] == expected
    assert (module["probe_status"] == "probe_ok") == (fault == "ok")
    observed = gaussian.remote_gaussian_status({"job_name": "g"})
    assert observed["status"] == expected and observed["scheduler_completed"] is None


def test_gaussian_queue_retains_valid_rows_without_certifying_absence(gaussian):
    bad = gaussian.remote_gaussian_status({"fixture_stdout": "MALFORMED"})
    assert bad["status"] == "BLOCK" and bad["parse_failure_count"] == 1
    mixed = gaussian.remote_gaussian_status({"fixture_stdout": "123|p|g|test|RUNNING|0:01|1|q|/test\ntruncated"})
    assert mixed["status"] == "partial_ok" and mixed["parse_failure_count"] == 1
    assert [job["job_id"] for job in mixed["jobs"]] == ["123"]
    assert mixed["scheduler_completed"] is None
