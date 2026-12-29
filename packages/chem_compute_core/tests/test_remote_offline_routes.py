"""Verify the public remote routes against isolated local clients and files."""

import hashlib
import json
import os
import shlex
import sys
import tarfile
from itertools import count

import pytest
from _mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    skill_example,
    start_mcp_server,
    write_completed_vasp_task,
)
from jsonschema import validate
from test_project_mcp_remote import monitor_snapshot_frame

pytestmark = pytest.mark.skipif(os.name != "posix", reason="local POSIX client fixture")
TARGET = "fixture.invalid"
SKILL = "chem-real-compute-orchestration"
TRANSFER = "remote-transfer"
CLUSTER = "remote-cluster"
_CLIENT = r"""
import hashlib, os, shlex, subprocess, sys
from pathlib import Path

base = Path(os.environ["CHEM_TEST_OFFLINE"])
root = base / "remote"
tool = Path(sys.argv[0]).name
args = sys.argv[1:]
if tool in ("readlink", "sha256sum"):
    path = Path(args[-1]).resolve()
    assert path.is_relative_to(base)
    if tool == "readlink":
        assert args[:-1] in (["-m", "--"], ["-f", "--"])
        print(path)
    else:
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path)
    sys.exit()
with (base / "calls").open("a") as log:
    print(tool, file=log)

if tool == "ssh":
    assert args[-2] == "fixture.invalid"
    cmd = args[-1]
    if cmd == "bash -s":
        cmd = sys.stdin.read()
    operands = []
    if cmd.startswith("bash -lc "):
        cmd, *operands = shlex.split(cmd)[2:]
    if "acquire_submit_lock" in cmd:
        assert str(root / "test" / "water") in cmd
        # Isolated scheduling protocol. Don't call an installed scheduler.
        scheduler = '''
squeue() { :; }
sbatch() { echo slurm >> ../dispatches; echo 'Submitted batch job 78'; }
qsub() { echo pbs >> ../dispatches; echo 78.local; }
'''
        sys.exit(subprocess.run(["bash", "--noprofile", "--norc", "-c", scheduler + cmd], cwd=root).returncode)
    if "scontrol show job" in cmd and "sacct" in cmd:
        assert "123_0" in cmd and "123_1" in cmd
        sys.stdout.write((base / "controller.frames").read_text())
        sys.exit()
    if "squeue" in cmd:
        assert "scancel" not in cmd
        if "OWNER=" in cmd or "ACCOUNT_FIELDS=" in cmd:
            task = root / "adopted"
            assert str(task) in cmd
            if "OWNER=" in cmd:
                print(f"OWNER=fixture\nWORKDIR={task}\nSCHEDULER_WORKDIR={task}\nSOURCE=squeue")
                print(f"123|fixture|{task}|RUNNING")
            else:
                print(f"WORKDIR={task}\n123|{task}\nACCOUNTING_UNAVAILABLE")
            sys.exit()
        print("123|RUNNING")
        sys.exit()
    if "__CHEM_GAUSSIAN_PROBE__" in cmd:
        print("__CHEM_GAUSSIAN_PROBE__|module_loaded|/fixture")
        print("__CHEM_GAUSSIAN_PROBE__|utility_available|g16|/fixture/g16")
        print("__CHEM_GAUSSIAN_PROBE_DONE__")
        sys.exit()
    assert str(root) in cmd or any(
        Path(arg).is_absolute() and Path(arg).resolve().is_relative_to(root) for arg in operands
    ), cmd[:80]
    if "module load" in cmd:
        cmd = 'module() { [[ "$1" == "load" && "$2" == "fixture/1" ]]; }\n' + cmd
    assert not any(x in cmd for x in ("qsub", "sbatch", "scancel", "qdel", "rm -", "scontrol update"))
    assert any(token in cmd for token in ("readlink", "sha256sum", "-czf", "scratch=", "printf", "python3")), cmd[:80]
    sys.exit(subprocess.run(["bash", "--noprofile", "--norc", "-c", cmd, *operands], cwd=root).returncode)

if tool == "sftp":
    assert args[-1] == "fixture.invalid"
    verb, *rest = shlex.split(sys.stdin.read())
    assert verb == "put"
    source, dest = rest[-2:]
else:
    assert tool in {"scp", "rclone", "rsync"}
    source, dest = args[-2:]
    assert dest.startswith("fixture.invalid:")
    dest = dest.split(":", 1)[1]
source = Path(source).resolve(strict=True)
dest = Path(dest).resolve()
assert source.is_relative_to(base / "local") and dest.is_relative_to(root)
with dest.open("xb") as stream:
    stream.write(source.read_bytes())
"""


@pytest.fixture
def router(tmp_path):
    home = tmp_path.resolve()
    for directory in ("remote", "local", "evidence"):
        (home / directory).mkdir()
    (home / "calls").touch()
    client = home / "driver"
    client.write_text(f"#!{sys.executable}\n" + _CLIENT)
    client.chmod(0o700)
    for utility in ("readlink", "sha256sum"):
        (home / utility).symlink_to(client)
    env = {
        "CHEM_TEST_OFFLINE": str(home), "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
        "CHEM_COMPUTE_PROJECT_ROOT": str(home / "local"),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(home / "evidence"),
        "CHEM_COMPUTE_EXECUTION_MODE": "assist",
        # A valid locator must stop before any configured submission service can run.
        "CHEM_COMPUTE_VASP_SUBMISSION_SERVICE_FACTORY": "",
        "CHEM_REMOTE_PROJECT_ROOTS": json.dumps({TARGET: str(home / "remote")}),
        "PATH": str(home) + os.pathsep + os.environ["PATH"],
    }
    for name in ("ssh", "scp", "sftp", "rsync", "rclone", "scancel", "sbatch", "qsub", "qdel", "scontrol",
                 "squeue", "sacct", "sinfo", "qstat", "g16", "vasp_std"):
        (home / name).symlink_to(client)
        env["CHEM_COMPUTE_COMMAND_" + name.upper()] = str(home / name)
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        ids = count(2)
        domains = call_mcp_tool(server, "chem_compute_list_servers", {"compact": True}, next(ids))
        schemas = {}

        def call(domain, tool, *, expected_error=None, **args):
            if (domain, tool) not in schemas:
                assert domain == "chem-compute" or domain in domains["servers"]
                match = {"tool": tool} if domain == "chem-compute" else {}
                catalog = call_mcp_tool(server, "chem_compute_list_tools",
                                        dict(server=domain, detail="full", **match), next(ids))
                schemas.update({(domain, t["name"]): t["inputSchema"] for t in catalog["tools"]})
            schema = schemas[domain, tool]
            if domain in (CLUSTER, TRANSFER) and "target" in schema["properties"]:
                args.setdefault("target", TARGET)
            validate(args, schema)
            if domain == "chem-compute":
                return call_mcp_tool(server, tool, args, next(ids))
            response = call_mcp_tool(server, "chem_compute_call_tool",
                                     dict(server=domain, tool=tool, arguments=args), next(ids))
            if expected_error:
                assert response["error"]["code"] == expected_error, response
                return response["error"]
            result = response.get("result")
            assert isinstance(result, dict), (tool, response.get("error"))
            return result

        yield call, home / "local", home / "remote"
    assert set((home / "calls").read_text().splitlines()) <= {"ssh", "scp", "sftp", "rsync", "rclone"}


def _admitted(router, domain, tool, **args):
    call, _, remote = router
    preview = call(domain, tool, **args)
    assert preview["status"] == "BLOCK" and preview.get("command_candidate"), (tool, preview)
    ticket = call("authorization", "authorization_create_ticket", target=TARGET,
                  purpose="Local test under " + str(remote), operator="fixture",
                  resource_budget="nodes<=1; ntasks<=1", walltime_budget="00:30:00",
                  allowed_commands=[preview["command_candidate"]], expected_artifacts=args.get("expected_outputs", []),
                  stop_condition=f"Stop outside {remote} or on identity mismatch")
    assert ticket["status"] == "ok", ticket
    if tool in {"remote_rsync", "remote_rclone"}:
        # A different explicit cwd changes the authorized command, even with
        # an unchanged absolute source. No client may start on this mismatch.
        calls = remote.parent / "calls"
        before = calls.read_text()
        refused = call(domain, tool, authorization_ticket_path=ticket["ticket_path"],
                       **dict(args, workdir=str(remote.parent)))
        assert refused["status"] == "BLOCK" and calls.read_text() == before
    result = call(domain, tool, authorization_ticket_path=ticket["ticket_path"], **args)
    assert result["status"] == "completed", (tool, result.get("blockers"), result.get("stderr"),
                                              result.get("resolve_result", {}).get("stderr"))
    return result


def test_offline_transfer_clients_and_readback(router):
    call, local, remote = router
    content = b"isolated fixture\n"
    source = local / "input.dat"
    source.write_bytes(content)
    expected = hashlib.sha256(content).hexdigest()
    profile = call(TRANSFER, "remote_transfer_profile")
    assert profile["status"] == "ok" and profile["transfer_tools"]
    src = call(TRANSFER, "remote_checksum", location="local", path=str(source))
    assert src["hexdigest"] == expected
    for method in ("scp", "sftp", "rsync", "rclone"):
        destination = remote / (method + ".dat")
        if method == "scp":
            _admitted(router, TRANSFER, "remote_transfer_put", method=method, local_path=str(source),
                      remote_path=str(destination), remote_root=str(remote))
        elif method == "sftp":
            batch = skill_example(SKILL, "remote_sftp_batch")["arguments"]
            batch.update(remote_root=str(remote), batch_lines=[f'put "{source}" "{destination}"'])
            _admitted(router, TRANSFER, "remote_sftp_batch", **batch)
        else:
            args = dict(source=str(source), destination=f"{TARGET}:{destination}")
            if method == "rclone":
                args["subcommand"] = "copyto"
            relative = call(TRANSFER, "remote_" + method, **dict(args, source=source.name))
            assert relative["blockers"] == ["local_workdir_required"]
            equivalent = call(TRANSFER, "remote_" + method, **dict(args, source=source.name, workdir=str(local)))
            absolute = call(TRANSFER, "remote_" + method, **args)
            assert equivalent["command_candidate"] == absolute["command_candidate"]
            _admitted(router, TRANSFER, "remote_" + method, **args)
        assert destination.read_bytes() == content
        read = call(TRANSFER, "remote_checksum", location="remote", remote_root=str(remote), path=str(destination))
        assert read["status"] == "completed" and read["stdout"].split()[0] == expected, read
    archive = remote / "outputs.tar.gz"
    _admitted(router, TRANSFER, "remote_pack", workdir=str(remote), remote_root=str(remote),
              archive_path=str(archive), paths=["sftp.dat"], expected_outputs=[archive.name])
    with tarfile.open(archive) as stream:
        assert stream.extractfile("sftp.dat").read() == content


def test_offline_cluster_reads_and_shell_admission(router):
    call, _, remote = router
    args = {"workdir": str(remote), "remote_root": str(remote)}
    for tool, options in (
        ("remote_run_shell", dict(command="printf fixture")),
        ("remote_run_with_modules", dict(executable="printf", args=["fixture"], modules=["fixture/1"])),
    ):
        result = _admitted(router, CLUSTER, tool, **args, **options)
        assert result["stdout"].strip() == "fixture"
    queue = call(CLUSTER, "remote_scheduler", scheduler_command="squeue", args=["-h", "--jobs=123"])
    assert queue["status"] == "completed" and "123|RUNNING" in queue["stdout"], queue
    log = remote / "tail.log"
    log.write_text("old\nlatest\n")
    tail = call(CLUSTER, "remote_tail_file", remote_root=str(remote), path=str(log), lines=1)
    assert tail["status"] == "completed" and tail["stdout"].strip() == "latest", tail


def test_batched_detail_skill_keeps_unrelated_array_member(router):
    call, local, _ = router
    args = skill_example(SKILL, "remote_job_detail")["arguments"]
    args["include_sacct"] = True
    assert args["job_ids"] == ["123_0", "123_1"]
    primary = "".join(
        monitor_snapshot_frame(source="scontrol", key=job, payload=(
            f"JobId={700 + i} ArrayJobId=123 ArrayTaskId={i} JobState=RUNNING WorkDir=/run/{i}"
        ))
        for i, job in enumerate(args["job_ids"])
    )
    accounting = monitor_snapshot_frame(source="sacct", key="123_0,123_1", payload=(
        "JobID|State|WorkDir\n123_0|COMPLETED|/other/0\n123_1|RUNNING|/run/1\n"
    ))
    receipt = local.parent / "controller.frames"
    receipt.write_text(primary + accounting)
    result = call(CLUSTER, "remote_job_detail", **args)
    assert result["status"] == "partial_ok", result
    assert result["found_job_ids"] == args["job_ids"]
    assert result["jobs"][0]["JobState"] == "RUNNING" and not result["jobs"][0].get("accounting")
    assert result["failed_by_job"]["123_0"]["fallback"]["failure_class"] == "scheduler_allocation_identity_mismatch"
    assert result["jobs"][1]["accounting"]["WorkDir"] == "/run/1"
    receipt.write_text(primary + accounting.replace("/other/0", "/run/0"))
    incomplete = call(CLUSTER, "remote_job_detail", **args)
    assert incomplete["status"] == "partial_ok" and incomplete["found_job_ids"] == args["job_ids"]
    assert all("accounting" not in row for row in incomplete["jobs"])
    receipt.write_text(primary + monitor_snapshot_frame(source="sacct", key="123_0,123_1", payload=(
        "JobID|State|WorkDir\n123_0|RUNNING|/run/0\n123_1|RUNNING|/run/1\n"
    )))
    recovered = call(CLUSTER, "remote_job_detail", **args)
    assert recovered["status"] == "ok" and recovered["jobs"][0]["accounting"]["WorkDir"] == "/run/0"
    assert (local.parent / "calls").read_text().splitlines() == ["ssh"] * 3


def test_offline_gaussian_observation_and_controls(router):
    call, local, remote = router
    log = local / "water.log"
    log.write_text("older\nlatest\n")
    read = call(CLUSTER, "remote_gaussian_tail_log", backend="local", log_path=str(log), lines=1)
    assert read["lines"] == ["latest"] and read["gaussian_normal_termination"] is None
    check = call(TRANSFER, "remote_gaussian_hash_check", backend="local", path=str(log))
    assert check["hash"]["hexdigest"] == hashlib.sha256(log.read_bytes()).hexdigest()
    probe = call(CLUSTER, "remote_gaussian_module_probe", utilities=["g16"])
    assert probe["probe_status"] == "probe_ok" and not probe["can_promote_to_claim_evidence"], probe
    scratch = call(CLUSTER, "remote_gaussian_scratch_check", scratch_path=str(remote))
    assert scratch["status"] == "ok" and str(remote) in scratch["execution"]["stdout"], scratch
    calls = remote.parent / "calls"
    before = calls.read_text()
    cancel = skill_example(SKILL, "remote_scheduler")["arguments"]
    cancel.update(workdir=str(remote), remote_root=str(remote))
    blocked = call(CLUSTER, "remote_scheduler", **cancel)
    assert blocked["status"] == "BLOCK" and blocked["blockers"]
    for tool, arguments in (
        ("remote_gaussian_cleanup_scratch", dict(scratch_path=str(remote))),
        ("remote_cancel_own_gaussian_job", dict(job_id="123", remote_workdir=str(remote))),
    ):
        refusal = call(CLUSTER, tool, **arguments)
        assert refusal["status"] == "BLOCK" and refusal["blockers"], refusal
    for state, expected in (("PENDING", "planned"), ("RUNNING", "BLOCK")):
        plan = call(CLUSTER, "remote_rehome_own_pending_gaussian_job", job_id="123", dry_run=True,
                    target_node="new", target_partition="queue",
                    fixture_job_detail_stdout=f"JobId=123 JobState={state} WorkDir={remote} UserId=fixture(1)")
        assert plan["status"] == expected and plan["plan"]["dry_run"], plan
    assert calls.read_text() == before


def test_offline_gaussian_submission_preview(router):
    call, local, _ = router
    args = skill_example("chem-gaussian-real-compute-runbook", "remote_submit_gaussian_slurm",
                         case="unbound_node")["arguments"]
    ticket = call("authorization", "authorization_create_ticket", target=TARGET,
                  purpose=f"Local Gaussian preview in {local}", operator="fixture",
                  resource_budget="nodes<=1; ntasks<=1", walltime_budget="00:03:00",
                  allowed_commands=["submit_slurm", "submit_pbs"], expected_artifacts=[],
                  stop_condition=f"Stop outside {local}")
    args.update(workdir=str(local), authorization_ticket_path=ticket["ticket_path"], target=TARGET)
    (local / args["input_file"]).write_text("# HF/STO-3G\n\nwater\n\n0 1\nO 0 0 0\nH 0 0 1\nH 1 0 0\n\n")
    args.pop("background_monitor")
    for scheduler, command, script in (("slurm", "sbatch", "gaussian.sbatch"), ("pbs", "qsub", "gaussian.pbs")):
        result = call(CLUSTER, f"remote_submit_gaussian_{scheduler}", **args)
        assert result["status"] == "dry_run" and not result["scheduler_completed"], result
        assert shlex.split(result["submission"]["command_preview"])[0] == command
        assert not (local / script).exists() and not result["can_promote_to_success"]
    assert not (local.parent / "calls").read_text()


@pytest.mark.parametrize("scheduler", ["slurm", "pbs"])
def test_gaussian_submission_once_across_scheduler_entries(router, scheduler):
    call, _, remote = router
    task = remote / "test" / "water"
    task.mkdir(parents=True)
    ticket = call("authorization", "authorization_create_ticket", target=TARGET,
                  purpose=f"Isolated Gaussian validation in {task}", operator="fixture",
                  resource_budget="max_nodes=1 max_ntasks=1 max_walltime=00:10:00", walltime_budget="00:10:00",
                  allowed_commands=["submit_slurm", "submit_pbs"], expected_artifacts=[],
                  stop_condition=f"Stop outside {task}")
    args = dict(workdir=str(task), backend="remote", input_file="water.gjf",
                resources={"ntasks": 1, "walltime": "00:10:00"},
                authorization_ticket_path=ticket["ticket_path"])
    route = f"remote_submit_gaussian_{scheduler}"
    no_input = call(CLUSTER, route, **args)
    assert no_input["status"] == "BLOCK" and "gaussian_input_changed_or_missing" in no_input["blockers"], no_input
    assert not list(task.iterdir())
    (task / "water.gjf").write_text("# HF/STO-3G\n\nwater\n\n0 1\nO 0 0 0\nH 0 0 1\nH 1 0 0\n\n")
    first = call(CLUSTER, route, **args)
    assert first["status"] == "submitted" and first["job_id"] == ("78" if scheduler == "slurm" else "78.local"), first
    other = "pbs" if scheduler == "slurm" else "slurm"
    second = call(CLUSTER, f"remote_submit_gaussian_{other}", **args)
    assert second["status"] == "REVIEW" and second["submission_uncertain"] and not second["resubmission_permitted"]
    assert (task.parent / "dispatches").read_text().splitlines() == [scheduler]


def test_adoption_never_grants_authority_through_stdio(router):
    call, local, remote = router
    adopted = remote / "adopted"
    adopted.mkdir()
    task = dict(project_root=str(local), task_id="adopted", execute=True)
    scope = dict(target=TARGET, remote_root=str(remote), remote_workdir=str(adopted))
    domain = "chem-compute"
    result = call(domain, "chem_compute_project_adopt", **task, **scope, engine="vasp", job_id="123")
    assert result["status"] == "adopted" and not result["history_is_authorization"], result
    for _ in range(2):
        missing = call(domain, "chem_compute_project_cancel", **task)
        assert missing["status"] in {"missing", "blocked"} and missing["blockers"], missing
    check = call(domain, "chem_compute_project_reconcile", **task)
    assert check["matching_active_job_ids"] == ["123"] and not check["scheduler_terminal_confirmed"], check
    grant = call("authorization", "authorization_create_project_lease",
                 project_root=str(local), target=TARGET, remote_root=str(remote),
                 resource_budget="nodes<=1; ntasks<=1", walltime_budget="00:03:00",
                 engines=["vasp"], allowed_operations=["collect"], ttl_seconds=600)
    denied = call(domain, "chem_compute_project_cancel", **task, project_lease_path=grant["lease_path"])
    assert "project_lease_operation_not_allowed" in denied["blockers"]
    assert (local.parent / "calls").read_text().splitlines() == ["ssh", "ssh"]


def test_offline_project_lease_check_and_recovery(router):
    from pathlib import Path

    call, local, remote = router
    spec = dict(project_root=str(local), target=TARGET, remote_root=str(remote),
                resource_budget="nodes<=1; ntasks<=1", walltime_budget="00:03:00",
                allowed_operations=["collect"], engines=["vasp"], ttl_seconds=600)
    lease = call("authorization", "authorization_create_project_lease", **spec)
    assert lease["status"] == "ok"
    query = dict(project_root=str(local), lease_path=lease["lease_path"], engine="vasp",
                 target=TARGET, operation="collect")
    check = "authorization_check_project_lease"
    assert call("authorization", check, **query)["status"] == "authorized"
    for field in ("allowed_operations", "engines"):
        empty = call("authorization", "authorization_create_project_lease", **dict(spec, **{field: []}))
        narrowed = call("authorization", check, **dict(query, lease_path=empty["lease_path"]))
        assert narrowed["status"] == "denied" and narrowed[field] == []
    call("authorization", check, **query, lease_id="mismatched", expected_error="project_lease_identity_mismatch")
    call("authorization", "authorization_create_project_lease", **spec,
         expected_artifacts=["  "], expected_error="project_lease_invalid")
    Path(lease["lease_path"]).write_text("authorization_type: project_lease\nallowed_operations: [")
    call("authorization", check, **query, expected_error="project_lease_invalid")
    fresh = call("authorization", "authorization_create_project_lease", **spec)
    query.update(lease_path=fresh["lease_path"])
    assert call("authorization", check, **query)["status"] == "authorized"
    assert not (local.parent / "calls").read_text()


def test_offline_vasp_materialization_and_collection(router):
    call, local, remote = router
    source = local / "bundle"
    write_completed_vasp_task(source, task_family="static", logical_task_id="fixture")
    stage = remote / "staged"
    args = dict(backend="local", local_bundle_dir=str(source), remote_workdir=str(stage))
    denied = call(CLUSTER, "remote_stage_vasp_input_bundle", **args)
    assert denied["blockers"] == ["immutable_vasp_staging_service_required"] and not stage.exists()
    for reused in (False, True):
        reply = call(CLUSTER, "vasp_materialize_input_bundle", **args)
        assert reply["status"] == "ok" and reply["readback_verified"]
        assert reply["reused_existing_inputs"] is reused
        for name in ("INCAR", "KPOINTS", "POSCAR", "POTCAR"):
            assert (source / name).read_bytes() == (stage / name).read_bytes()
    for domain in (TRANSFER, CLUSTER):
        destination = local / domain
        result = call(domain, "remote_collect_vasp_artifacts", backend="local",
                      remote_workdir=str(source), local_dir=str(destination), artifact_names=["OUTCAR"])
        assert result["status"] == "ok" and not result["blockers"]
        assert (destination / "OUTCAR").read_bytes() == (source / "OUTCAR").read_bytes()
    assert not (local.parent / "calls").read_text()


def test_offline_vasp_assessments(router):
    call, local, _ = router
    source = local / "fixture_static"
    write_completed_vasp_task(source, task_family="static", logical_task_id="fixture")
    args = dict(backend="local", workdir=str(source), task_family="static")
    nodes = "test|idle|8|0/8/0/8|compute"
    incomplete = call(CLUSTER, "vasp_task_family_check", **args)
    assert "static_electronic_convergence_unverified" in incomplete["blockers"]
    energies = source / "OSZICAR"
    energies.write_text("DAV: 1 -1.0 -1e-7 2e-8\n" + energies.read_text())
    assert call(CLUSTER, "vasp_task_family_check", **args)["status"] == "ok"
    assert call(CLUSTER, "vasp_validate_input_set", **args)["status"] == "ok"
    # A parseable static result still lacks the parent and provenance for this workflow.
    audit = call(CLUSTER, "vasp_compute_task_audit", **args)
    assert audit["status"] == "BLOCK"
    assert "dag.static_relax_parent_missing" in {f["check_id"] for f in audit["findings"]}
    readiness = call(CLUSTER, "vasp_task_readiness_audit", **args)
    assert readiness["status"] == "REVIEW"
    assert "provenance.missing_input_source" in {f["check_id"] for f in readiness["findings"]}
    strategy = call(CLUSTER, "preflight_vasp_submission_strategy", **args,
                    fixture_sinfo_stdout=nodes, fixture_squeue_stdout="")
    assert strategy["status"] == "ok" and not strategy["can_submit"]
    assert "authorized_nodes_required" in strategy["blocking_reasons"]
    for tool in ("classify_vasp_campaign", "classify_vasp_campaign_dag", "monitor_vasp_campaign_readonly"):
        extra = {"fixture_sinfo_stdout": nodes} if tool.startswith("monitor") else {}
        result = call(CLUSTER, tool, backend="local", project_root=str(local), task_dirs=[str(source)],
                      include_scheduler_state=False, fixture_squeue_stdout="", **extra)
        assert result["status"] == "ok"
        classification = result.get("campaign_classification", result)
        assert classification["summary"]["finished"] == 1
        assert classification["tasks"][0]["workdir"] == str(source)
    # Restoring the lineage removes its specific blockers. This synthetic
    # calculation still has no scientific qualification or convergence gate.
    parent = local / "fixture_relax"
    write_completed_vasp_task(parent, task_family="relax", logical_task_id="fixture_relax")
    assert (parent / "CONTCAR").read_bytes() == (source / "POSCAR").read_bytes()
    metadata = source / "metadata.json"
    metadata.write_text(json.dumps({**json.loads(metadata.read_text()), "parent_workdir": str(parent)}))
    (source / "runbook.md").write_text(
        "stage_id=fixture_static\nlogical_item=fixture\nparent_stage=fixture_relax\n"
        "input_source=fixture_relax/CONTCAR\njob_id=fixture-123\nwalltime=00:05:00\n"
    )
    readiness = call(CLUSTER, "vasp_task_readiness_audit", **args)
    assert readiness["status"] in {"WARN", "PASS"}
    assert not any(f["check_id"].startswith("provenance.missing_") for f in readiness["findings"])
    audit = call(CLUSTER, "vasp_compute_task_audit", **args, parent_workdir=str(parent), parent_accepted=True)
    assert audit["dependency_dag"]["status"] == audit["provenance_summary"]["status"] == "PASS"
    assert "result_qualification_refs_missing" in audit["vasp"]["blockers"]
    assert audit["status"] == "BLOCK" and not audit["can_promote_to_success"]
    for tool in ("remote_submit_canonical_vasp_task", "submit_canonical_vasp_task"):
        result = call(CLUSTER, tool, request_id="absent", submission_locator=str(local / "missing"),
                      submission_ref=dict(ref_id="sha256:" + "a" * 64, ref_type="vasp_submission_request"))
        assert result["status"] == "BLOCK" and not result["submission_performed"]
        assert result["blockers"] == ["vasp_submission_service_bootstrap_failed"]
        assert result["side_effect_level"] == "P0_readonly"
    assert not (local.parent / "calls").read_text()
