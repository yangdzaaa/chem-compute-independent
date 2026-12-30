"""Public MCP contracts, with private process stubs or explicit preview fixtures only."""

import os

import pytest
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from jsonschema import validate
from test_project_mcp_gaussian import write_gaussian_submit_scope_ticket
from test_remote_offline_routes import CLUSTER, TARGET
from test_remote_offline_routes import router as router


@pytest.mark.skipif(os.name != "posix", reason="isolated POSIX client fixture")
@pytest.mark.parametrize("scheduler,original,fault,hints", [
    ("slurm", "echo 'Submitted batch job 78'", "echo 'Submitted batch job 78'; echo 'Submitted batch job 81'",
     ["78", "81"]),
    ("pbs", "echo 78.local", "echo 78.local; echo 'qsub: error: disconnected' >&2", ["78.local"]),
    ("slurm", "echo 'Submitted batch job 78'", "echo 'Submitted batch job 78'; return 1", ["78"]),
    ("pbs", "echo 78.local", "return 1", []),
])
def test_unconfirmed_submission_over_stdio(router, scheduler, original, fault, hints):
    call, local, remote = router
    driver = local.parent / "driver"
    script = driver.read_text()
    assert script.count(original) == 1
    driver.write_text(script.replace(original, fault))
    work = remote / "test" / "water"
    work.mkdir(parents=True)
    (work / "water.gjf").write_text("# HF/STO-3G\n\nwater\n\n0 1\nO 0 0 0\nH 0 0 1\nH 1 0 0\n\n")
    ticket = call("authorization", "authorization_create_ticket", target=TARGET,
                  purpose=f"Isolated Gaussian validation in {work}", operator="fixture",
                  resource_budget="max_nodes=1 max_ntasks=1 max_walltime=00:10:00", walltime_budget="00:10:00",
                  allowed_commands=["submit_slurm", "submit_pbs"], expected_artifacts=[],
                  stop_condition=f"Stop outside {work}")
    args = dict(workdir=str(work), backend="remote", input_file="water.gjf",
                resources={"ntasks": 1, "walltime": "00:10:00"},
                authorization_ticket_path=ticket["ticket_path"])
    first = call(CLUSTER, f"remote_submit_gaussian_{scheduler}", **args)
    assert first["status"] == "REVIEW" and first.get("job_id") is None
    assert first["unconfirmed_job_ids"] == hints and first["next_action"] == "reconcile"
    assert not first["retry_permitted"] and first["submission_uncertain"]
    other = "pbs" if scheduler == "slurm" else "slurm"
    second = call(CLUSTER, f"remote_submit_gaussian_{other}", **args)
    assert second["submission_uncertain"] and not second["resubmission_permitted"]
    assert (work.parent / "dispatches").read_text().splitlines() == [scheduler]


@pytest.mark.skipif(os.name != "posix", reason="isolated POSIX client fixture")
def test_pbs_preview_from_skill(router):
    call, local, _ = router
    request = skill_example("chem-gaussian-real-compute-runbook", "remote_submit_gaussian_pbs", case="unbound_node")
    args = request["arguments"]
    assert args["backend"] == "local" and args["dry_run"] is True
    ticket = local / "preview.yaml"
    ticket.write_text("purpose: local dry run only\n")
    args.update(workdir=str(local), authorization_ticket_path=str(ticket))
    (local / "water.gjf").write_text("# HF/STO-3G\n\nwater\n\n0 1\nO 0 0 0\nH 0 0 1\nH 1 0 0\n\n")
    result = call(request["server"], request["tool"], **args)
    assert result["status"] == "dry_run" and result["scheduler_completed"] is False
    assert result["submission"]["command_preview"].startswith("qsub ")
    assert "#PBS -l walltime=00:03:00" in result["submission"]["script_text"]
    args["resources"].update(cpus_per_task=2, nprocshared=2, mem_per_cpu="1.5GB", walltime="1-02:03:04")
    result = call(request["server"], request["tool"], **args)
    assert result["status"] == "dry_run" and result["runtime"]["cpus_per_task"] == 2
    lines = result["submission"]["script_text"].splitlines()
    assert "#PBS -l nodes=1:ppn=2" in lines and "#PBS -q compute" in lines
    assert "#PBS -l walltime=26:03:04" in lines and result["runtime"]["walltime"] == "26:03:04"
    assert "#PBS -l mem=3072mb" in lines
    for changes in ({"time": "00:03:00"}, {"walltime": "00:60:00"}, {"dependency": "afterok:5"},
                    {"partition": "other\n#PBS -q compute"}, {"walltime": "00:00:00"}):
        rejected = call(request["server"], request["tool"],
                        **{**args, "resources": {**args["resources"], **changes}})
        assert rejected["status"] == "BLOCK" and not rejected.get("scheduler_request_sent")
    assert not (local / "gaussian.pbs").exists()


@pytest.mark.skipif(os.name != "posix", reason="isolated POSIX client fixture")
@pytest.mark.parametrize("scheduler", ["slurm", "pbs"])
def test_dispatch_checks_actual_script_against_ticket_before_writing(router, scheduler):
    call, _, remote = router
    work = remote / "test" / "water"
    work.mkdir(parents=True)
    (work / "water.gjf").write_text("%nprocshared=2\n# HF/STO-3G\n\nwater\n\n0 1\nO 0 0 0\nH 0 0 1\nH 1 0 0\n\n")
    ticket = call("authorization", "authorization_create_ticket", target=TARGET,
                  purpose=f"Isolated Gaussian validation in {work}", operator="fixture",
                  resource_budget="max_nodes=1 max_ntasks=2 max_walltime=00:04:00", walltime_budget="00:04:00",
                  allowed_commands=["submit_" + scheduler], expected_artifacts=[], stop_condition=f"Stop outside {work}")
    args = dict(workdir=str(work), backend="remote", input_file="water.gjf",
                authorization_ticket_path=ticket["ticket_path"])
    script = work / ("gaussian.pbs" if scheduler == "pbs" else "gaussian.sbatch")
    tool = "remote_submit_gaussian_" + scheduler
    for resource in ({}, {"time": "00:05:00"}, {"cpus_per_task": 3, "time": "00:03:00"}):
        refused = call(CLUSTER, tool, **args, resources=resource)
        assert refused["status"] == "BLOCK" and not refused.get("scheduler_request_sent")
        assert not script.exists() and not (work.parent / "dispatches").exists()
    submitted = call(CLUSTER, tool, **args, resources={
        "cpus": 2, "ntasks": 1, "nprocshared": 2, "time": "00:03:00", "node": "cpu5",
    })
    assert submitted["status"] == "submitted", submitted
    lines = script.read_text().splitlines()
    if scheduler == "pbs":
        assert "#PBS -l nodes=cpu5:ppn=2" in lines and "#PBS -l walltime=00:03:00" in lines
    else:
        assert "#SBATCH --cpus-per-task=2" in lines and "#SBATCH --time=00:03:00" in lines
    assert (work.parent / "dispatches").read_text().splitlines() == [scheduler]


def test_canonical_compact_receipt_does_not_mix_jobs(tmp_path, monkeypatch):
    work = str(tmp_path.resolve() / "h2")
    monkeypatch.setenv("CHEM_COMPUTE_AUTHORIZATION_TICKET_ROOT", str(tmp_path))
    tool = "remote_submit_canonical_gaussian_task"
    args = dict(
        backend="remote", target=TARGET, workdir=work, input_file="h2.gjf", logical_task_id="h2",
        authorization_ticket_path=str(write_gaussian_submit_scope_ticket(tmp_path, scope=work, target=TARGET)),
        authorized_nodes=["cn7"], partition_candidates=["cpu"],
        resources=dict(nodes=1, ntasks=1, cpus_per_task=2, gaussian_nprocshared=2, mem="1GB", partition="cpu"),
        fixture_sinfo_stdout="cn7|idle|2|0/2/0/2|cpu\n",
        fixture_preflight_stdout=f"__WORKDIR__|{work}\nh2.gjf\n",
        fixture_link0_text="%nprocshared=2\n%mem=1GB\n#p hf/sto-3g sp\n",
        fixture_sbatch_stdout="Submitted batch job 18\n",
    )
    row = (
        "JobId=18 JobName=h2 JobState=RUNNING Partition=cpu NodeList=cn7 NumNodes=1 "
        "NumCPUs=2 NumTasks=1 MinCPUsNode=2 OverSubscribe=NO "
        f"Command={work}/chem_compute_gaussian_submit.sbatch WorkDir={work}\n"
    )
    other = row.replace("JobId=18", "JobId=19")
    with start_mcp_server("compute", fixture_evidence_root=tmp_path, env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
        "CHEM_COMPUTE_AUTHORIZATION_TICKET_ROOT": str(tmp_path),
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "", "CHEM_COMPUTE_COMMAND_SSH": "/usr/bin/false",
    }) as server:
        initialize_mcp(server)
        schema = call_mcp_tool(server, "chem_compute_list_tools", {
            "server": CLUSTER, "tool": tool, "detail": "input",
        }, 2)["tools"][0]["inputSchema"]
        for index, rows in enumerate([row, other, row + other, other + row], 3):
            args.update(fixture_scontrol_stdout=rows)
            validate(args, schema)
            result = call_mcp_tool(server, "chem_compute_call_tool", {
                "server": CLUSTER, "tool": tool, "arguments": args,
            }, index)["result"]
            assert result["status"] == ("submitted" if rows == row else "REVIEW"), result.get("blockers")
            assert result["job_id"] == "18" and result["payload_mode"] == "compact"
            assert result["submission_simulated"] and result.get("scheduler_accepted") is not True
            assert not result["scheduler_completed"] and not result["can_promote_to_success"]
            if rows != row:
                assert "post_submit_job_id_mismatch" in result["blockers"]
                assert result["next_action"] == "reconcile" and not result["retry_permitted"]
        for index, (operation, blocker) in enumerate([
            ("cancel", "project_submit_lease_scope_required"),
            ("submit", "simulated_submission_cannot_bind_project_lease"),
        ], 7):
            scoped = dict(args, project_lease_path=str(tmp_path / "nonexistent.lease.yaml"), project_operation=operation)
            validate(scoped, schema)
            result = call_mcp_tool(server, "chem_compute_call_tool", {
                "server": CLUSTER, "tool": tool, "arguments": scoped,
            }, index)["result"]
            assert result["status"] == "BLOCK" and blocker in result["blockers"]
            assert not result["scheduler_request_sent"]
        assert not list(tmp_path.rglob("*.project-execution.jsonl"))


@pytest.mark.skipif(os.name != "posix", reason="isolated POSIX client fixture")
@pytest.mark.parametrize("scheduler,job,command", [("slurm", "78", "scancel"), ("pbs", "78.test", "qdel")])
def test_cancel_receipts_over_stdio(router, scheduler, job, command):
    call, local, remote = router
    work = remote / "cancel"
    work.mkdir()
    driver = local.parent / "driver"
    source = driver.read_text()
    anchor = '    if "acquire_submit_lock" in cmd:'
    assert source.count(anchor) == 1
    # Inspect the generated request only. Never evaluate the cancel command.
    driver.write_text(source.replace(anchor, '''    if "cancel" in cmd:
        assert str(root / "cancel") in cmd
        assert ("squeue --local" in cmd and "scancel" in cmd) or ("qstat" in cmd and "qdel" in cmd)
        with (root / "requests").open("a") as record:
            print("cancel", file=record)
        sys.exit(int((root / "exit").read_text()))
''' + anchor))
    timestamp = {"pbs_ctime": "Tue Nov 10 07:08:09 2026"} if scheduler == "pbs" else {}
    admission = load_mcp_module("mcp_remote_admission")
    candidate = admission.canonical_remote_mutation_command(
        "remote_scheduler", scheduler_command=command, args=[job], workdir=str(work), **timestamp,
        timeout_seconds=30, resources={"nodes": 1}, expected_artifacts=[],
    )
    ticket = call("authorization", "authorization_create_ticket", target=TARGET,
                  purpose=f"Private cancel recorder for {work}", operator="fixture",
                  resource_budget="max_nodes=1 max_ntasks=1 max_walltime=00:10:00", walltime_budget="00:10:00",
                  allowed_commands=[candidate], expected_artifacts=[], stop_condition=f"Stop outside {work}")
    args = dict(scheduler=scheduler, remote_workdir=str(work), timeout_seconds=30, resources={"nodes": 1},
                authorization_ticket_path=ticket["ticket_path"], **timestamp)
    tool = "remote_cancel_own_gaussian_job"
    wrong = call(CLUSTER, tool, job_id=job.replace("78", "79"), **args)
    assert wrong["status"] == "BLOCK" and not (remote / "requests").exists()
    (remote / "exit").write_text("255")
    result = call(CLUSTER, tool, job_id=job, **args)
    assert result["status"] == "cancel_unconfirmed", result.get("blockers")
    assert result["execution"]["exit_code"] == 255 and not result["scheduler_terminal_confirmed"]
    assert result["next_action"] == "reconcile" and not result["retry_permitted"]
    assert (remote / "requests").read_text().splitlines() == ["cancel"]
