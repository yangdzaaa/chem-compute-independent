"""Exercise Gaussian utility scripts without contacting a scheduler."""

import importlib
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
from _mcp_test_helpers import import_vasp_server


@pytest.fixture
def remote(tmp_path, monkeypatch):
    import_vasp_server()
    monkeypatch.setenv("CHEM_REMOTE_PROJECT_ROOT", str(tmp_path))
    ticket = tmp_path / "ticket.yaml"
    ticket.write_text(f"target: cluster\nremote_paths: [{tmp_path}]\nallowed_commands: [formchk, cubegen]\n")
    return dict(backend="remote", target="cluster", workdir=str(tmp_path),
                authorization_ticket_path=str(ticket))


def test_no_remote_conversion_clobber_or_success_without_artifact(tmp_path, remote, monkeypatch):
    module = importlib.import_module("servers.gaussian_checkpoint_tools")
    (tmp_path / "a.chk").write_text("fixture")
    dest = tmp_path / "a.fchk"
    args = dict(**remote, chk_path="a.chk", fchk_path="a.fchk")
    script = 'module() { :; }\nformchk() { printf converted > "$2"; }\n'

    def local(**kwargs):
        program = shlex.split(kwargs["remote_command"])[-1]
        if sys.platform == "darwin":
            # macOS ln has no GNU -T. This fixture uses regular files only.
            program = program.replace("ln -T -- ", "ln ")
        result = subprocess.run(["bash", "-c", script + program], cwd=tmp_path,
                                capture_output=True, text=True, timeout=5)
        return {"status": "failed" if result.returncode else "completed", "exit_code": result.returncode,
                "stdout": result.stdout, "stderr": result.stderr}

    monkeypatch.setattr(module, "run_remote_process", local)
    assert module.gaussian_formchk(args)["status"] == "completed"
    assert dest.read_text() == "converted"
    dest.write_text("previous result")
    assert module.gaussian_formchk(args)["status"] != "completed"
    assert dest.read_text() == "previous result"
    script = 'module() { :; }\nformchk() { :; }\n'
    assert module.gaussian_formchk(dict(args, fchk_path="missing.fchk"))["status"] != "completed"
    assert not (tmp_path / "missing.fchk").exists()
    assert not list(tmp_path.glob(".g16-*"))
    script = 'module() { :; }\nformchk() { printf converted > "$2"; }\n'
    (tmp_path / "nested").mkdir()
    (tmp_path / "indirect").symlink_to(tmp_path / "nested", target_is_directory=True)
    assert module.gaussian_formchk(dict(args, fchk_path="indirect/new.fchk"))["status"] != "completed"
    assert not (tmp_path / "nested/new.fchk").exists()


def test_output_scope_checked_before_remote_execution(tmp_path, remote, monkeypatch):
    module = importlib.import_module("servers.gaussian_checkpoint_tools")
    monkeypatch.setattr(module, "run_remote_process", lambda **kw: pytest.fail("must stay local"))
    result = module.gaussian_formchk(dict(remote, chk_path="a.chk", fchk_path=str(tmp_path.parent / "x.fchk")))
    assert "authorization_remote_path_out_of_scope" in result["blockers"]


def test_local_output_uses_workdir_and_never_overwrites_a_racing_writer(tmp_path, monkeypatch):
    import_vasp_server()
    module = importlib.import_module("servers.gaussian_checkpoint_tools")
    (tmp_path / "a.chk").write_text("checkpoint")
    dest = tmp_path / "a.fchk"
    args = dict(workdir=str(tmp_path), chk_path="a.chk", fchk_path="a.fchk")
    monkeypatch.setattr(module, "local_command_path", lambda _: "/fixture/formchk")

    def convert(**kw):
        inp, out = (Path(kw["workdir"]) / arg for arg in kw["command"][1:])
        assert inp.read_text() == "checkpoint"
        if mode == "race":
            dest.write_text("other")
        if mode != "missing":
            out.write_text("converted")
        return dict(status="completed", exit_code=0)

    monkeypatch.setattr(module, "run_process", convert)
    mode = "missing"
    assert "utility_output_missing" in module.gaussian_formchk(args)["blockers"]
    mode = "race"
    assert "output_path_exists" in module.gaussian_formchk(args)["blockers"]
    assert dest.read_text() == "other"
    mode = "ok"
    dest = tmp_path / "fresh.fchk"
    receipt = module.gaussian_formchk(dict(args, fchk_path="fresh.fchk"))
    assert receipt["status"] == "completed"
    assert receipt["artifacts"] == [{"path": str(dest), "exists": True, "size": 9}]
    assert dest.read_text() == "converted"
    assert not list(tmp_path.glob(".g16-*"))


@pytest.mark.parametrize("record,normal,done", [
    ("73|test|FAILED|1:0|cn5", True, False),
    ("73|test|RUNNING|0:0|cn5", True, False),
    ("73.batch|test|COMPLETED|0:0|cn5", True, False),
    ("73|test|COMPLETED|0:0|cn5", False, True),
    ("73|test|COMPLETED|0:0|cn5", True, True),
])
def test_smoke_checks_allocation_and_log_separately(tmp_path, remote, monkeypatch, record, normal, done):
    module = importlib.import_module("servers.gaussian_smoke_tools")
    monkeypatch.setattr(module, "validate_gaussian_smoke_authorization", lambda _: {"status": "authorized"})
    workdir = tmp_path / "smoke"
    out = f"JOB_ID=73\n{record}\nWORKDIR={workdir}\n"
    if normal:
        out += " Normal termination of Gaussian 16\n"

    def run(**kwargs):
        return dict(status="completed", exit_code=0, stdout=out)

    monkeypatch.setattr(module, "run_remote_process", run)
    args = dict(remote, workdir=str(workdir), node="cn5")
    result = module.gaussian_remote_slurm_smoke(args)
    assert result["scheduler_completed"] is done
    assert result["gaussian_normal_termination"] is normal
    assert (result["status"] == "ok") == (done and normal)
    assert not result["can_promote_to_success"]


def test_plan_is_never_an_execution_or_a_replacement_for_an_unverified_job(tmp_path, remote):
    module = importlib.import_module("servers.gaussian_batch_tools")
    row = f"JobId=73 JobName=g16 UserId=operator(101) WorkDir={tmp_path}/oh "
    args = dict(remote, job_id="73", target_partition="cpu", target_node="cn5", dry_run=True)
    for state in ("", "JobState=FAILED", "JobState=RUNNING"):
        blocked = module.remote_rehome_own_pending_gaussian_job(dict(args, fixture_job_detail_stdout=row + state))
        assert blocked["status"] == "BLOCK" and not blocked["plan"]["scheduler_actions"]
    args["fixture_job_detail_stdout"] = row + "JobState=PENDING"
    planned = module.remote_rehome_own_pending_gaussian_job(args)
    assert planned["status"] == "planned" and not planned["execution_performed"]
    assert not planned["plan"]["supersedes_job_ids"]
    attempted = module.remote_rehome_own_pending_gaussian_job(dict(args, dry_run=False))
    assert attempted["status"] == "BLOCK" and not attempted["execution_performed"]
