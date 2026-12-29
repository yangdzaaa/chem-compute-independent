"""Gaussian-specific scheduler wrappers. No network calls."""

import os
import subprocess

import pytest
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from jsonschema import validate


@pytest.mark.parametrize(("scheduler", "text", "expected"), [
    ("slurm", "warning: 2 cpus\nSubmitted batch job 871\r\n", "871"),
    ("slurm", "sbatch: Submitted batch job 871\n", "871"),
    ("slurm", "warning: 2 cpus", None),
    ("slurm", "2026", None),
    ("slurm", "Submitted batch job 1\nSubmitted batch job 2", None),
    ("slurm", "Submitted batch job 871x", None),
    ("pbs", "871.server.example\n", "871.server.example"),
    ("pbs", "871\n", "871"),
    ("pbs", "warning: 2 cpus", None),
])
def test_receipt_requires_one_scheduler_record(monkeypatch, scheduler, text, expected):
    module = load_mcp_module("mcp_gaussian_submission")
    monkeypatch.setattr(module, "validate_gaussian_authorization", lambda *a, **k: {"status": "authorized"})
    monkeypatch.setattr(module, "resolve_remote_shell_path",
                        lambda *a, **k: {"status": "completed", "path": "/project/run"})
    monkeypatch.setattr(module, "run_remote_process",
                        lambda **k: {"status": "completed", "exit_code": 0, "stdout": text})
    result = module.remote_submit_gaussian_job(
        {"workdir": "/project/run", "input_file": "water.gjf"}, scheduler=scheduler,
    )
    assert result["job_id"] == expected
    if expected:
        assert result["status"] == "submitted"
    else:
        assert result["status"] == "REVIEW" and result["resubmission_permitted"] is False
        assert "scheduler_receipt_unconfirmed" in result["blockers"]


@pytest.mark.parametrize("fields", [{"status": "failed"}, {"stdout_truncated": True}, {"exit_code": 1}])
def test_truncated_or_unsuccessful_receipt_requires_reconciliation(fields):
    module = load_mcp_module("mcp_gaussian_submission")
    result = {"status": "completed", "stdout": "Submitted batch job 871", **fields}
    assert module._confirmed_job_id(result) is None


def test_unconfirmed_fixture_creates_no_local_submission_files(tmp_path):
    from types import SimpleNamespace

    module = load_mcp_module("mcp_gaussian_submission")
    admission = SimpleNamespace(raw_workdir=tmp_path, script_name="run.sh", provenance_name="run.json")
    result = module._submit_local_canonical_gaussian(
        {"fixture_sbatch_stdout": "warning: 2 cpu"}, admission, None, SimpleNamespace(script_text="test"),
    )
    assert result["status"] == "REVIEW"
    assert not list(tmp_path.iterdir())


def test_reserved_cpus_are_not_immediately_available_even_on_mixed_nodes():
    module = load_mcp_module("mcp_gaussian_resources")
    scripts = load_mcp_module("mcp_gaussian_scripts")
    reserved = dict(node="a", state="mixed", cpus="24", cpu_state="20/4/0/24",
                    effective_cpus=20, schedulable_idle_cpus=0)
    legacy = dict(node="b", state="mixed", cpus="48", cpu_state="46/2/0/48")
    idle = dict(node="c", state="idle", cpus="32", cpu_state="0/32/0/32",
                effective_cpus=28, schedulable_idle_cpus=28)

    def select(rows, queue=False, **resources):
        return module.select_gaussian_submit_node(
            dict(authorized_nodes=["a", "b", "c"], queue_allowed=queue, resources=resources),
            backend="local", family="sp", target="fixture", scheduler_snapshot=(rows, [], {"status": "fixture"}),
        )

    assert select([reserved], cpus_per_task=1)["status"] == "blocked"
    unknown = dict(idle, effective_cpus=None, schedulable_idle_cpus=None)
    assert select([unknown], cpus_per_task=1)["cpu_availability"] == "unverified"
    assert select([dict(legacy, schedulable_idle_cpus=2), unknown], cpus_per_task=1)["node"] == "b"
    assert select([dict(idle, effective_cpus=0)], True, cpus_per_task=1)["status"] == "blocked"
    assert select([reserved], True, cpus_per_task=1)["pending_submission"] is True
    assert select([reserved], True, cpus_per_task=1)["cpu_availability"] == "queue_only"
    assert select([reserved], True, cpus_per_task=21)["status"] == "blocked"
    assert select([legacy], slurm_allocated_cpus=3)["status"] == "blocked"
    assert select([legacy], cpus_per_task=1, exclusive=True)["status"] == "blocked"
    assert select([reserved, legacy], True, cpus_per_task=2)["node"] == "b"
    strategy = select([reserved, idle], True)
    assert strategy["node"] == "c" and not strategy["pending_submission"]
    assert scripts.build_gaussian_submit_runtime({}, strategy, family="sp")["cpus_per_task"] == 28


def test_unpinned_script_executes_in_slurm_submission_directory(tmp_path):
    module = load_mcp_module("mcp_gaussian_scripts")
    script = module.gaussian_scheduler_script(
        scheduler="slurm", job_name="water", input_file="water.gjf",
        module="gaussian", executable="cat",
    )
    assert "--nodelist=" not in script and "--chdir=$" not in script
    work = tmp_path / "with spaces"
    work.mkdir()
    (work / "water.gjf").write_text("water\n")
    result = subprocess.run(
        ["bash", "-c", "module() { :; }\n" + script], cwd=tmp_path, capture_output=True,
        env={**os.environ, "HOME": str(tmp_path), "SLURM_SUBMIT_DIR": str(work),
             "USER": "fixture", "SLURM_JOB_ID": "7712"},
    )
    assert result.returncode == 0, result.stderr
    assert (work / "water.log").read_text() == "water\n"
    assert list(work.glob(".g16-*")) == []


def test_submit_preview_skill_through_source_router(tmp_path):
    request = skill_example("chem-gaussian-real-compute-runbook", "remote_submit_gaussian_slurm",
                            case="unbound_node")
    args = request["arguments"]
    assert args["backend"] == "local" and args["dry_run"] is True
    ticket = tmp_path / "preview.yaml"
    ticket.write_text("purpose: local dry run only\n")
    args.update(workdir=str(tmp_path), authorization_ticket_path=str(ticket))
    (tmp_path / "water.gjf").write_text("# HF/STO-3G\n\nwater\n\n0 1\nO 0 0 0\nH 0 0 1\nH 1 0 0\n\n")
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
        "CHEM_COMPUTE_AUTHORIZATION_TICKET_ROOT": str(tmp_path),
    })
    try:
        initialize_mcp(process)
        assert request["server"] in call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["servers"]
        schema = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": request["server"], "tool": request["tool"], "detail": "input",
        }, 3)["tools"][0]["inputSchema"]
        validate(args, schema)
        result = call_mcp_tool(process, "chem_compute_call_tool", request, 4)["result"]
        assert result["status"] == "dry_run", result
        assert not (tmp_path / "gaussian.sbatch").exists()
        assert "--nodelist" not in result["submission"]["command_preview"]
        assert 'cd -- "$SLURM_SUBMIT_DIR"' in result["submission"]["script_text"]
        for number, resources in enumerate(({"cpus": 1}, {}), 5):
            args["resources"] = {**resources, "nprocshared": 2}
            validate(args, schema)
            blocked = call_mcp_tool(process, "chem_compute_call_tool", request, number)["result"]
            assert blocked["status"] == "BLOCK"
            assert "nprocshared_exceeds_cpus_per_task" in blocked["blockers"]
        args["resources"] = {"cpus": 2, "nprocshared": 2}
        result = call_mcp_tool(process, "chem_compute_call_tool", request, 7)["result"]
        assert result["status"] == "dry_run"
        assert "--cpus-per-task=2" in result["submission"]["script_text"]
    finally:
        process.stdin.close()
        process.wait(timeout=15)


def test_explicit_scratch_collision_preserves_prior_checkpoint(tmp_path):
    module = load_mcp_module("mcp_gaussian_scripts")
    scratch = tmp_path / "scratch"
    prior = scratch / "fixture" / "7712"
    prior.mkdir(parents=True)
    (prior / "prior.chk").write_bytes(b"previous")
    (tmp_path / "water.gjf").write_text("water\n")
    script = module.gaussian_scheduler_script(
        scheduler="slurm", job_name="water", input_file="water.gjf",
        module="gaussian", executable="cat", scratch_root=str(scratch),
    )
    result = subprocess.run(
        ["bash", "-c", "module() { :; }\n" + script], cwd=tmp_path, capture_output=True,
        env={**os.environ, "SLURM_SUBMIT_DIR": str(tmp_path), "USER": "fixture", "SLURM_JOB_ID": "7712"},
    )
    assert result.returncode != 0
    assert (prior / "prior.chk").read_bytes() == b"previous"
    assert not (tmp_path / "water.log").exists()
