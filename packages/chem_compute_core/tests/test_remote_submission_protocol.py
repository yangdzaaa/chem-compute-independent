"""Exercise the cluster facade in isolated stdio with no live transport or scheduler."""

import hashlib
import json
import os
import sys

import pytest
from _mcp_test_helpers import (
    skill_example,
    vasp_submit_preflight_refs,
    write_minimal_vasp_input_set,
)
from test_cluster_jobsub import cluster as cluster
from test_remote_offline_routes import CLUSTER, TARGET
from test_remote_offline_routes import router as router
from test_vasp_submission import submission_case as submission_case

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX offline scheduler fixture")


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_preflight_and_immutable_stage_recover_with_same_inputs(router):
    call, local, remote = router
    work = local / "campaign" / "fixture_relax"
    write_minimal_vasp_input_set(work)
    (work / "INCAR").write_text("ENCUT=400\nEDIFF=1E-5\nIBRION=2\nNSW=3\n")
    request = skill_example("chem-vasp-real-compute-runbook", "preflight_vasp_submission_strategy",
                            case="cpu_availability")
    args = dict(request["arguments"], workdir=str(work), campaign_root=str(work.parent),
                logical_task_id=work.name, naming_policy="preserve",
                **vasp_submit_preflight_refs("fixture-relax", workdir=work, task_family="relax"))
    conflict = f"123|short|another|fixture|RUNNING|0:01|1|node-a|{work}\n"
    busy = call(CLUSTER, request["tool"], **dict(args, fixture_squeue_stdout=conflict))
    assert not busy["can_submit"] and "existing_active_job_same_workdir" in busy["blocking_reasons"]
    assert busy["active_job_conflict"]["jobs"][0]["job_id"] == "123"
    ready = call(CLUSTER, request["tool"], **args)
    assert ready["can_submit"] and not ready["blocking_reasons"], ready["blocking_reasons"]
    assert (ready["selected_node"], ready["selected_partition"]) == ("node-a", "short")
    assert ready["node_strategy"]["cpu_availability"] == "unknown"
    assert ready["validation_evidence"]["family_check"]["mode"] == "preflight"

    dest = remote / "fixture_relax"
    stage = dict(backend="local", local_bundle_dir=ready["workdir"], remote_workdir=str(dest))
    retired = call(CLUSTER, "remote_stage_vasp_input_bundle", **stage)
    assert retired["blockers"] == ["immutable_vasp_staging_service_required"]
    assert not retired["submission_performed"] and not dest.exists()
    tool = "vasp_materialize_input_bundle"
    fresh = call(CLUSTER, tool, **stage)
    assert fresh["readback_verified"] and not fresh["reused_existing_inputs"]
    assert fresh["transfer_summary"]["local_copied_files"] == 4 and fresh["materialization_performed"]
    hashes = {name: _digest(work / name) for name in ("INCAR", "POSCAR", "POTCAR", "KPOINTS")}
    assert {name: _digest(dest / name) for name in hashes} == hashes
    assert {row["name"]: row["sha256"] for row in fresh["files"]} == hashes
    original = (work / "INCAR").read_bytes()
    (work / "INCAR").write_bytes(original.replace(b"400", b"500"))
    refused = call(CLUSTER, tool, **stage)
    assert "vasp_materialization_existing_content_conflict" in refused["blockers"]
    assert _digest(dest / "INCAR") == hashes["INCAR"]
    (work / "INCAR").write_bytes(original)
    reuse = call(CLUSTER, tool, **stage)
    assert reuse["reused_existing_inputs"] and reuse["readback_verified"]
    assert reuse["transfer_summary"]["reused_files"] == 4 and not reuse["materialization_performed"]
    assert not (local.parent / "calls").read_text()


# Execute only the source-generated command, never the generated Slurm file.
# The child has a fresh environment and no login shell, remote client or scheduler.
_OFFLINE = r"""
import os, shlex, subprocess, sys
from pathlib import Path

home = Path(os.environ["CHEM_TEST_OFFLINE"])
root = home / "remote"
bin_dir = home / "bin"
assert sys.argv[-2] == "fixture.invalid"
shell, flag, program, *args = shlex.split(sys.argv[-1])
assert shell in {"bash", "/bin/bash"} and flag == "-lc"
if args:
    assert args == ["--", str(root), str(root / "task"), "whoami"]
else:
    assert str(bin_dir / "jobsub") in program
    assert (bin_dir / "sbatch").is_file() and (bin_dir / "squeue").is_file()
    if "submit_lock_name=" in program:
        assert str(root / "task") in program
        program = 'sbatch() { echo dispatch >> dispatched; "$HOME/bin/sbatch" "$@"; }\n' + program
    else:
        assert "--dry-run" in program or "--list" in program
with (home / "calls").open("a") as log:
    print("ssh", file=log)
env = {"HOME": str(home), "PATH": str(bin_dir) + ":/usr/bin:/bin:/usr/sbin:/sbin"}
result = subprocess.run(["/bin/bash", "--noprofile", "--norc", "-c", program, *args],
                        env=env, cwd=root, timeout=15, stdout=subprocess.PIPE)
if (home / "disconnect").exists() and result.stdout.strip() == b"17001;fixture":
    sys.exit(255)
sys.stdout.buffer.write(result.stdout)
sys.exit(result.returncode)
"""


def _install_client(remote):
    home = remote.parent
    client = home / "probe-client"
    client.write_text(f"#!{sys.executable}\n" + _OFFLINE)
    client.chmod(0o700)
    assert (home / "ssh").resolve() == home / "driver"
    client.replace(home / "ssh")
    task = remote / "task"
    task.mkdir()
    return task


def test_short_probe_binds_exact_workdir_before_identity_read(router):
    import pwd

    call, local, remote = router
    task = _install_client(remote)
    who = "remote_submit_short_smoke_job"
    identity = pwd.getpwuid(os.getuid()).pw_name
    native = call(CLUSTER, who, backend="local", command="whoami", workdir=str(local))
    assert native["status"] == "completed" and native["exit_code"] == 0 and native["stdout"].strip() == identity
    args = dict(backend="remote", command="whoami", workdir=str(task))
    missing = call(CLUSTER, who, **args)
    assert missing["status"] == "BLOCK" and str(task) in missing["command_candidate"]
    ticket = call("authorization", "authorization_create_ticket", target=TARGET, operator="fixture",
                  purpose="Local test under " + str(remote), walltime_budget="00:05:00",
                  resource_budget="nodes<=1; ntasks<=1", expected_artifacts=[],
                  allowed_commands=[missing["command_candidate"]], stop_condition=f"Stop outside {remote}")
    assert ticket["status"] == "ok"
    args["authorization_ticket_path"] = ticket["ticket_path"]
    rejected = call(CLUSTER, who, **dict(args, workdir=str(remote)))
    assert rejected["status"] == "BLOCK" and not (local.parent / "calls").read_text()
    result = call(CLUSTER, who, **args)
    assert result["status"] == "completed" and result["exit_code"] == 0, result.get("stderr")
    assert result["stdout"].strip() == identity
    assert (local.parent / "calls").read_text() == "ssh\n"
    assert not list(task.iterdir())


@pytest.mark.parametrize("disconnect", [False, True])
def test_jobsub_lease_script_and_dispatch_are_bound_to_same_directory(router, cluster, disconnect):
    call, local, remote = router
    task = _install_client(remote)
    command = cluster[-1]
    assert command == remote.parent / "bin" / "jobsub"
    lease = call("authorization", "authorization_create_project_lease",
                 project_root=str(local), target=TARGET, remote_root=str(remote),
                 engines=["vasp"], allowed_operations=["prepare", "submit"],
                 resource_budget="nodes<=1; ntasks<=2", walltime_budget="00:05:00", ttl_seconds=600)
    assert lease["status"] == "ok"
    write_minimal_vasp_input_set(task)
    hashes = {p.name: _digest(p) for p in task.iterdir()}
    tool = "remote_jobsub"
    catalog = call(CLUSTER, tool, action="list", command=str(command))
    profile = next(row for row in catalog["catalog"] if row["software"] == "vasp-cpu")
    resources = dict(nodes=1, ntasks=2, partition="short", walltime="00:02:00")
    args = dict(project_root=str(local), project_lease_path=lease["lease_path"], remote_root=str(remote),
                workdir=str(task), job_name="fixture-relax", resources=resources,
                jobsub=dict(command=str(command), software=profile["software"], version=profile["version"],
                            variant=profile["variants"][0]), input_hashes=hashes)
    plan = call(CLUSTER, tool, action="preview", **args)
    assert plan["status"] == "preview" and not plan["files_written"]
    args["expected_script_sha256"] = plan["script_sha256"]
    excess = call(CLUSTER, tool, action="generate", **dict(args, resources=dict(resources, ntasks=3)))
    assert excess["status"] == "blocked" and excess["authorization"]["status"] == "denied", excess
    changed = call(CLUSTER, tool, action="generate", **dict(args, expected_script_sha256="0" * 64))
    assert changed["blockers"] == ["jobsub_script_changed"]
    assert {p.name for p in task.iterdir()} == set(hashes)
    generated = call(CLUSTER, tool, action="generate", **args)
    assert generated["status"] == "generated" and not generated["submission_performed"], generated
    assert _digest(task / plan["script_filename"]) == _digest(task / "do.pbs") == plan["script_sha256"]
    invalid = call(CLUSTER, tool, action="submit", **dict(args, input_hashes={**hashes, "INCAR": "0" * 64}))
    assert invalid["blockers"] == ["submit_input_or_output_guard_failed"], invalid
    dispatch = task / "dispatched"
    assert not dispatch.exists()
    if disconnect:
        (remote.parent / "disconnect").touch()
    result = call(CLUSTER, tool, action="submit", **args)
    argv = json.loads((task / "sbatch-arguments.json").read_text())
    assert f"--chdir={task}" in argv and "--ntasks=2" in argv and argv[-1] == plan["script_filename"]
    assert len((task / "jobsub.log").read_text().splitlines()) == 1
    assert dispatch.read_text().splitlines() == ["dispatch"]
    assert (task / ".chem-compute-daily-submit.lock" / "job-id").read_text().strip() == "17001;fixture"
    record = result["execution_record"]["record"]
    assert record["target"] == TARGET and record["engine"] == "vasp"
    assert record["remote_paths"] == [str(task)] and record["lease_id"] == lease["lease_id"]
    assert {name: record["resources"][name] for name in resources} == resources
    if disconnect:
        assert result["status"] == "uncertain" and result["submission_uncertain"]
        assert result["next_action"] == "reconcile" and not result["retry_permitted"]
        assert not result["job_id"] and not record["job_id"]
    else:
        assert result["status"] == "submitted" and result["job_id"] == record["job_id"] == "17001", result
        assert result["submission_performed"] and not result["submission_uncertain"]
