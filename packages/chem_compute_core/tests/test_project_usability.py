from __future__ import annotations

import shlex
import subprocess
import sys
from pathlib import Path

import pytest
from _mcp_router_helpers import load_mcp_module

pytest_plugins = ["test_project_execution_flow", "test_vasp_submission"]


def tool(name, executor, facade=None):
    from project_host import project_task_tools

    return next(
        t.handler
        for t in project_task_tools(executor, facade=facade)
        if t.name == "chem_compute_project_" + name
    )


def calculation_bundle(arguments, name="Cu111_static_01"):
    path = Path(arguments["project_root"]) / "03_计算" / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def test_busy_nodes_queue_and_launcher_is_explicit(submission_case, monkeypatch):
    module, args, _, _ = submission_case
    monkeypatch.setattr(
        module.vasp,
        "collect_vasp_scheduler_snapshot",
        lambda *a: (
            [
                {"node": "n1", "cpus": 52, "state": "allocated", "eligible_partitions": ["short"]},
                {"node": "n2", "cpus": 52, "state": "mixed", "eligible_partitions": ["short"]},
            ],
            [],
            {"node_status": {"status": "completed"}, "queue": {"status": "completed"}},
        ),
    )
    result = module.submit_vasp_job({**args, "launcher": "mpirun", "authorized_nodes": ["n1"]})
    assert result["can_submit"], result
    assert "mpirun -np 2 vasp_std" in result["slurm_script"]
    assert "#SBATCH --exclude=n2" in result["slurm_script"]
    assert "#SBATCH --nodelist" not in result["slurm_script"]


@pytest.mark.parametrize(
    "changes,blocker",
    [
        ({"launcher": "srun; rm"}, "launcher_must_be_srun_or_mpirun"),
        ({"scheduler_dependency": "afterok:1\ncommand"}, "scheduler_dependency_invalid"),
        ({"array": "0-3%2"}, "array_requires_independent_task_workdirs_use_project_batch"),
    ],
)
def test_scheduler_options_cannot_be_silently_ignored(submission_case, changes, blocker):
    module, args, _, _ = submission_case
    assert blocker in module.submit_vasp_job({**args, **changes})["blockers"]


def queue_admission(tmp_path, rows, cap=2, requested=1):
    from chem_compute_core.slurm_queue import project_queue_guard

    guard = project_queue_guard(str(tmp_path), cap, requested)
    # Execute the exact cluster-compatible Python program embedded in the guard.
    command = shlex.split(next(line for line in guard if "python3 -c" in line).split(" | ", 1)[1].removesuffix(")"))
    result = subprocess.run(
        [sys.executable, *command[1:]], input=rows, text=True, capture_output=True
    )
    return result


def test_project_queue_limits_total_nodes_and_includes_legacy_jobs(tmp_path):
    rows = "\n".join(f"{i}|{tmp_path}/legacy-{i}|1" for i in range(1, 5)) + "\n"
    result = queue_admission(tmp_path, rows)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "4"
    assert queue_admission(tmp_path, rows, requested=2).stdout.strip() == "4"
    assert queue_admission(tmp_path, f"1|{tmp_path}-other/task|99\n").stdout.strip() == "0"


def test_project_queue_rejects_incomplete_own_queue_evidence(tmp_path):
    assert queue_admission(tmp_path, f"1_[1-3]|{tmp_path}/task|1\n").returncode != 0
    assert queue_admission(tmp_path, f"1|{tmp_path}/task|unknown\n").returncode != 0


def test_project_queue_counts_jobs_running_at_project_root(tmp_path):
    result = queue_admission(tmp_path, f"1|{tmp_path}|1\n", cap=1)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "1"


@pytest.mark.parametrize(("field", "value", "code"), [
    ("walltime", "01:60:00", "explicit_walltime_required"),
    ("walltime", "1-00:00:60", "explicit_walltime_required"),
    ("exclusive", "false", "exclusive_must_be_boolean"),
    ("mem", "00GB", "explicit_memory_required"),
])
def test_native_resources_reject_ambiguous_values(project, field, value, code):
    from chem_compute_core.project_engine import resource_blockers

    _, args, _ = project
    resources = {**args["resources"], "exclusive": True, "mem": "4GB", "walltime": "1-01:00:00"}
    assert not resource_blockers({"resources": resources})
    assert code in resource_blockers({"resources": {**resources, field: value}})


def test_walltime_consistent_across_partition_lease_and_local_execution():
    from chem_compute_ops.job_execution import _partition_time_seconds
    from chem_compute_ops.project_authorization_scope import evaluate_resource_scope
    from chem_compute_ops.project_local_run import _walltime

    ticket = {"walltime_budget": "48:00:00", "resource_budget": "max_walltime=1-00:00:00"}
    resources = {"walltime": "1-00:00:01"}
    scope = evaluate_resource_scope(ticket, resources)
    assert scope["request"]["walltime_seconds"] == _partition_time_seconds(resources["walltime"])
    assert _walltime({"resources": resources}) == 86401
    assert scope["limits"]["walltime_seconds"] == 86400
    assert scope["blockers"] == ["authorization_walltime_budget_exceeded"]
    assert not evaluate_resource_scope(ticket, {"walltime": "24:00:00"})["blockers"]
    for invalid in ("00:70:01", "1-00:00:60", "wrong"):
        assert "authorization_walltime_scope_invalid" in evaluate_resource_scope(
            ticket, {"walltime": invalid}
        )["blockers"]


def test_per_job_nodes_do_not_create_a_project_limit():
    from chem_compute_ops.project_authorization_scope import evaluate_resource_scope

    ticket = {"resource_budget": "nodes<=1; ntasks<=32"}
    assert evaluate_resource_scope(ticket, {"nodes": 1})["limits"]["max_concurrent_nodes"] is None
    assert "authorization_resource_budget_exceeded" in evaluate_resource_scope(ticket, {"nodes": 2})["blockers"]
    ticket["resource_budget"] += "; max_project_nodes=8"
    assert evaluate_resource_scope(ticket, {"nodes": 1})["limits"]["max_concurrent_nodes"] == 8


def test_independent_submit_never_injects_dependencies_and_can_retry_full_budget(tmp_path):
    from chem_compute_ops.job_execution import SUBMIT_LOCK, active_queue_guard, submit_job_script

    root = tmp_path.resolve()
    work = root / "run"
    work.mkdir()
    count = 8

    def execute(remote_command, **_):
        shell = shlex.split(remote_command)[-1]
        stubs = f"""
flock() {{ :; }}
squeue() {{ for ((i=1; i<={count}; ++i)); do echo "$i|{root}/job$i|1|old|$(id -un)"; done; }}
sbatch() {{ printf '%s' "${{SBATCH_DEPENDENCY-}}${{SBATCH_KILL_INV_DEP-}}" > submitted-env; printf '%s\\n' "$@" > args; cat > submitted; echo 123; }}
export SBATCH_DEPENDENCY=afterany:987 SBATCH_KILL_INV_DEP=yes
"""
        run = subprocess.run(["bash", "-c", stubs + shell], text=True, capture_output=True)
        return {"status": "completed" if run.returncode == 0 else "failed", "exit_code": run.returncode,
                "stdout": run.stdout, "stderr": run.stderr}

    def submit(cap=8, dependency="", **options):
        return submit_job_script(
            target="local-test", workdir=str(work), remote_root=str(root), script="#!/bin/bash\nset -euo pipefail\ntrue",
            input_hashes={}, protected_outputs=[], timeout_seconds=10, executor=execute,
            maximum_project_nodes=cap, pre_submit_guard=active_queue_guard(str(work)),
            scheduler_dependency=dependency, **options,
        )

    result = submit()
    assert result["blockers"] == ["project_concurrency_limit_reached"], result
    assert not result["submission_attempted"] and result["retry_permitted"]
    assert work.is_dir() and not (work / SUBMIT_LOCK).exists() and not (work / "args").exists()
    count = 7
    assert submit()["job_id"] == "123"
    assert "--dependency" not in (work / "args").read_text()
    assert "--dependency" not in (work / "submitted").read_text()
    assert (work / "submitted-env").read_text() == ""

    count = 9
    work = root / "independent"
    work.mkdir()
    assert submit(cap=None)["job_id"] == "123"
    assert "--dependency" not in (work / "args").read_text()
    work = root / "explicit"
    work.mkdir()
    assert submit(cap=None, dependency="afterok:42")["job_id"] == "123"
    assert "--dependency=afterok:42" in (work / "args").read_text().splitlines()

    work = root / "array-control"
    work.mkdir()
    assert submit(new_array_control=True)["retry_permitted"]
    assert not work.exists()
    count = 7
    work.mkdir()
    assert submit(new_array_control=True)["job_id"] == "123"
    assert work.is_dir()


def test_one_locked_queue_source_keeps_cross_owner_workdir_conflicts(tmp_path):
    from chem_compute_core.slurm_queue import project_queue_guard
    from chem_compute_ops.job_execution import active_queue_guard

    workdir = str(tmp_path / "run")
    count = tmp_path / "queue-calls"
    fixture = f"123|{workdir}|1|foreign-job|another-user"
    script = "\n".join([
        "set -e", f"root={shlex.quote(str(tmp_path))}", f"path={shlex.quote(workdir)}",
        "flock() { :; }", f"squeue() {{ echo query >> {shlex.quote(str(count))}; printf '%s\\n' {shlex.quote(fixture)}; }}",
        *project_queue_guard(str(tmp_path), 2, 1), *active_queue_guard(workdir),
    ])
    result = subprocess.run(["bash", "-c", script], text=True, capture_output=True)
    assert result.returncode != 0
    assert count.read_text().splitlines() == ["query"]


@pytest.mark.parametrize(
    "owner,path,accepted",
    [
        ("me", "/scratch/project/calculations/Cu111_static_01", True),
        ("other", "/scratch/project/calculations/Cu111_static_01", False),
        ("me", "/scratch/project/other", False),
    ],
)
def test_existing_ssh_job_adoption_checks_owner_and_exact_path(project, owner, path, accepted):
    _, args, _ = project

    def executor(**kwargs):
        return {
            "status": "completed",
            "stdout": (
                f"OWNER=me\nWORKDIR={args['remote_workdir']}\n"
                f"SCHEDULER_WORKDIR={args['remote_workdir']}\nSOURCE=squeue\n"
                f"123|{owner}|{path}|RUNNING\n"
            ),
        }

    result = tool("adopt", executor)({**args, "job_id": "123", "execute": True})
    assert (result["status"] == "adopted") is accepted
    if accepted:
        from project_tasks import latest_task

        assert latest_task(args)["job_ids"] == ["123"]
        assert not result["history_is_authorization"]


def test_existing_ssh_job_adoption_preserves_independent_scheduler_workdir(project):
    _, args, _ = project
    scheduler_workdir = args["remote_root"] + "/control"

    def executor(**kwargs):
        assert scheduler_workdir in kwargs["remote_command"]
        return {
            "status": "completed",
            "stdout": (
                f"OWNER=me\nWORKDIR={args['remote_workdir']}\n"
                f"SCHEDULER_WORKDIR={scheduler_workdir}\nSOURCE=squeue\n"
                f"123|me|{scheduler_workdir}|RUNNING\n"
            ),
        }

    values = {**args, "job_id": "123", "scheduler_workdir": scheduler_workdir, "execute": True}
    result = tool("adopt", executor)(values)

    assert result["status"] == "adopted", result
    assert result["job_identity"]["remote_workdir"] == args["remote_workdir"]
    assert result["job_identity"]["scheduler_workdir"] == scheduler_workdir
    from project_tasks import latest_task

    assert latest_task(values)["context"]["scheduler_workdir"] == scheduler_workdir


@pytest.mark.parametrize("mismatched", [None, "POTCAR", "POSCAR"])
def test_existing_job_adoption_binds_complete_remote_input_identity(project, mismatched):
    _, args, _ = project
    from project_tasks import latest_task

    hashes = {name: f"{index:064x}" for index, name in enumerate(("INCAR", "POSCAR", "KPOINTS", "POTCAR"), 1)}

    def executor(**kwargs):
        assert 'file="$path"/\'POTCAR\'' in shlex.split(kwargs["remote_command"])[2]
        observed = {**hashes, **({mismatched: "f" * 64} if mismatched else {})}
        return {"status": "completed", "stdout": (
            f"OWNER=me\nWORKDIR={args['remote_workdir']}\nSCHEDULER_WORKDIR={args['remote_workdir']}\n"
            f"SOURCE=sacct\n123|me|{args['remote_workdir']}|COMPLETED|0:0\n"
            + "".join(f"INPUT|{name}|{digest}\n" for name, digest in observed.items())
        )}

    result = tool("adopt", executor)({**args, "job_id": "123", "execute": True, "input_hashes": hashes})
    if mismatched:
        assert result["status"] == "blocked"
        assert result["input_identity_mismatches"] == [{"field": mismatched, "expected_sha256": hashes[mismatched], "observed_sha256": "f" * 64}]
        assert latest_task(args) is None
    else:
        assert result["status"] == "adopted", result
        identity = latest_task(args)["input_identity"]
        assert {name: details["sha256"] for name, details in identity.items()} == hashes
        assert identity["POTCAR"]["content_redacted"] is True
        assert result["scheduler_terminal_confirmed"] is True


def test_adoption_hashes_never_skip_owner_or_workdir_check(project):
    _, args, _ = project
    hashes = {name: "a" * 64 for name in ("INCAR", "POSCAR", "KPOINTS", "POTCAR")}

    def executor(**kwargs):
        return {"status": "completed", "stdout": (
            f"OWNER=me\nWORKDIR={args['remote_workdir']}\nSCHEDULER_WORKDIR={args['remote_workdir']}\n"
            f"SOURCE=sacct\n123|other|{args['remote_workdir']}|COMPLETED|0:0\n"
            + "".join(f"INPUT|{name}|{digest}\n" for name, digest in hashes.items())
        )}

    result = tool("adopt", executor)({**args, "job_id": "123", "execute": True, "input_hashes": hashes})
    assert result["blockers"] == ["job_owner_or_workdir_not_verified"]


def test_existing_adopted_task_can_bind_previously_missing_input_identity(project):
    _, args, _ = project
    from project_tasks import latest_task

    hashes = {name: "a" * 64 for name in ("INCAR", "POSCAR", "KPOINTS", "POTCAR")}

    def executor(**kwargs):
        return {"status": "completed", "stdout": (
            f"OWNER=me\nWORKDIR={args['remote_workdir']}\nSCHEDULER_WORKDIR={args['remote_workdir']}\n"
            f"SOURCE=sacct\n123|me|{args['remote_workdir']}|COMPLETED|0:0\n"
            + "".join(f"INPUT|{name}|{digest}\n" for name, digest in hashes.items())
        )}

    request = {**args, "job_id": "123", "execute": True}
    assert tool("adopt", executor)(request)["status"] == "adopted"
    previous = latest_task(args)
    assert previous["input_identity"] == {}
    result = tool("adopt", executor)({**request, "input_hashes": hashes})
    assert result["input_identity_bound"] is True
    current = latest_task(args)
    assert current["job_ids"] == previous["job_ids"]
    assert {key: value["sha256"] for key, value in current["input_identity"].items()} == hashes
    assert current["scientific_qualification_passed"] is False


def test_historical_job_continues_through_adopt_reconcile_and_cancel(project, monkeypatch):
    server, args, _ = project
    from project_tasks import latest_task
    from servers.authorization import authorization_create_project_lease

    workdir = args["remote_workdir"]
    identity = {"project_root": args["project_root"], "task_id": args["task_id"]}
    requested = {
        **identity,
        **{key: args[key] for key in ("engine", "target", "remote_root", "remote_workdir")},
        "job_id": "123",
        "execute": True,
    }
    wrong_owner_accounting = f"ACCOUNT|123|COMPLETED|0:0|other|{workdir}|"
    terminal_accounting = f"ACCOUNT|123|CANCELLED|0:15|me|{workdir}|"
    accounting_rows = iter([wrong_owner_accounting, terminal_accounting])
    cancellations = []

    def executor(**call):
        command = call["remote_command"]
        if call["tool_id"] == "scancel":
            cancellations.append(command)
            assert '%i|%u|%Z' in command
            assert "HISTORICAL_JOB_OWNER_MISMATCH" in command
            return {"status": "completed", "stdout": ""}
        assert call["side_effect_level"] == "P3_remote_probe"
        if "OWNER=" in command:
            return {
                "status": "completed",
                "stdout": f"OWNER=me\nWORKDIR={workdir}\nSCHEDULER_WORKDIR={workdir}\nSOURCE=squeue\n123|me|{workdir}|RUNNING\n",
            }
        assert "HISTORICAL_JOB_OWNER_MISMATCH" in command
        return {
            "status": "completed",
            "stdout": f"WORKDIR={workdir}\n999|{workdir}\n{next(accounting_rows)}\n",
        }

    monkeypatch.setattr(load_mcp_module("mcp_router_catalog"), "run_remote_process", executor)
    tools = server.build_tools("compute")

    def invoke(action, values):
        reply = server.invoke_mcp_tool(
            "compute", f"chem_compute_project_{action}", tools, values, execution_mode="assist"
        )
        assert reply["call_status"] == "ok", (action, reply.get("error"))
        return reply["payload"]

    missing = invoke("cancel", requested)
    assert missing["blockers"] == ["task_record_missing"]
    next_action = missing["next_action"]
    assert next_action["tool"] == "chem_compute_project_adopt"
    assert missing["resume_tool"] == "chem_compute_project_cancel"
    adopted = invoke("adopt", next_action["arguments"])
    assert adopted["status"] == "adopted"
    assert adopted["job_identity"]["owner"] == "me"
    assert adopted["job_identity"]["scheduler_workdir"] == workdir
    assert adopted["job_identity"]["source"] == "squeue"
    assert adopted["history_is_authorization"] is False
    assert invoke("cancel", {**identity, "execute": True})["status"] in {"blocked", "missing"}
    assert not cancellations

    reconciled = invoke("reconcile", {**identity, "execute": True})
    assert reconciled["job_ids"] == ["123"]
    assert reconciled["matching_active_job_ids"] == []
    assert not reconciled["scheduler_terminal_confirmed"]
    assert latest_task(identity)["job_ids"] == ["123"]

    lease = authorization_create_project_lease(
        {
            **args,
            "engines": ["vasp"],
            "allowed_operations": ["cancel"],
            "resource_budget": "nodes<=1; ntasks<=2",
            "walltime_budget": "00:02:00",
            "ttl_seconds": 600,
        }
    )
    assert lease["status"] == "ok"
    cancelled = invoke("cancel", {**identity, "execute": True, "project_lease_path": lease["lease_path"]})
    assert cancelled["status"] == "cancel_requested"
    assert len(cancellations) == 1
    assert cancelled["scheduler_terminal_confirmed"] is False
    terminal = invoke("reconcile", {**identity, "execute": True})
    assert terminal["scheduler_terminal_confirmed"] is True
    assert terminal["accounting"]["123"] == {"state": "CANCELLED", "exit_code": "0:15"}
    assert latest_task(identity)["historical_job"]["history_is_authorization"] is False


def test_remote_only_potcar_staging_is_scoped_and_hash_verified(project, monkeypatch, tmp_path):
    _, args, _ = project
    import project_vasp

    root = tmp_path / "remote"
    root.mkdir()
    potential = root / "calculations" / "potential_01" / "POTCAR"
    potential.parent.mkdir(parents=True)
    potential.write_text("test fixture; no licensed potential\n")
    local = calculation_bundle(args)
    for name in ("POSCAR", "INCAR", "KPOINTS"):
        (local / name).write_text(name + "\n")
    values = {
        **args,
        "remote_root": str(root),
        "remote_workdir": str(root / "calculations" / "fresh_01"),
        "local_bundle_dir": str(local),
        "remote_input_sources": {"POTCAR": str(potential)},
        "execute": True,
    }

    def mutation(arguments, executor, command, **kwargs):
        p = subprocess.run(["bash", "-c", command], text=True, capture_output=True)
        return {
            "status": "completed" if p.returncode == 0 else "failed",
            "stdout": p.stdout,
            "stderr": p.stderr,
        }

    # macOS lacks GNU readlink -m; stage itself is validated against GNU backend in live smoke.
    preview = project_vasp.stage_remote_inputs({**values, "execute": False}, None)
    assert (
        "POTCAR" in preview["remote_command"]
        and "sha256sum --status -c" in preview["remote_command"]
    )
    monkeypatch.setattr(project_vasp, "mutation", mutation)
    with pytest.raises(ValueError, match="outside_project"):
        project_vasp.stage_remote_inputs(
            {**values, "remote_input_sources": {"POTCAR": "/other/POTCAR"}}, None
        )


def test_remote_potcar_generation_stages_only_nonlicensed_inputs(project, monkeypatch, tmp_path):
    import hashlib

    import project_vasp

    _, args, _ = project
    local = calculation_bundle(args)
    payloads = {
        name: (name + " fixture\n").encode()
        for name in ("INCAR", "POSCAR", "KPOINTS", "candidate-source.json")
    }
    for name, data in payloads.items():
        (local / name).write_bytes(data)

    remote_workdir = "/scratch/project/calculations/potcar-deferred_01"
    observed = {}

    def mutation(arguments, executor, command, **kwargs):
        observed.update(arguments=arguments, command=command, **kwargs)
        return {
            "status": "completed",
            "stdout": "".join(
                f"{hashlib.sha256(data).hexdigest()}  {name}\n"
                f"__CHEM_INPUT_SIZE__ {len(data)} {name}\n" for name, data in payloads.items()
            ),
        }

    monkeypatch.setattr(project_vasp, "mutation", mutation)
    result = project_vasp.stage_remote_inputs(
        {
            **args,
            "remote_root": "/scratch/project",
            "remote_workdir": remote_workdir,
            "local_bundle_dir": str(local),
            "candidate_source_path": str(local / "candidate-source.json"),
            "generate_remote_potcar": True,
            "execute": True,
        },
        None,
    )

    assert result["status"] == "prepared"
    assert result["readback_verified"] is True
    assert set(result["input_identity"]) == {
        "INCAR",
        "POSCAR",
        "KPOINTS",
    }
    assert "POTCAR" not in observed["command"]
    assert observed["paths"] == ["/scratch/project", remote_workdir]
    assert not (local / "POTCAR").exists()


def test_public_batch_requires_independent_task_directories(project):
    _, args, _ = project
    result = tool("batch", None, facade={})({**args, "tasks": [args, args]})
    assert result["status"] == "blocked"


@pytest.mark.parametrize("response", [
    {}, {"status": None}, {"status": "denied"}, {"status": "uncertain"},
    {"status": "ok", "blockers": ["missing_input"]}, {"status": "prepared", "can_submit": False},
    {"status": "planned"}, {"status": "prepared", "persistence_status": "failed"},
])
@pytest.mark.parametrize("mode", ["independent", "array"])
def test_batch_does_not_submit_incomplete_preparations(project, monkeypatch, response, mode):
    _, args, _ = project
    from servers import vasp_submission

    def submit(*args, **kwargs):
        pytest.fail("preparation did not authorize submission")

    monkeypatch.setattr(vasp_submission, "submit_vasp_job", submit)
    result = tool("batch", None, facade={"prepare": lambda _: response, "submit": submit})({
        **args, "tasks": [args], "execute": True, "submission_mode": mode,
        "array_concurrency": 1, "array_workdir": args["remote_root"] + "/calculations/control_01",
    })
    assert result["status"] == ("blocked" if mode == "array" else "partial"), result
    row = result if mode == "array" else result["tasks"][0]
    assert row["preparation"] == response


@pytest.mark.parametrize(("suffix", "reason"), [
    ("", "array_control_directory_must_be_distinct"),
    ("/", "array_control_directory_must_be_distinct"),
    ("/.", "remote_path_outside_project"),
])
def test_native_array_rejects_control_path_alias_before_preparing(project, suffix, reason):
    _, args, _ = project
    result = tool("batch", None, facade={"prepare": lambda _: pytest.fail("control alias")})({
        **args, "tasks": [args], "execute": False, "submission_mode": "array",
        "array_concurrency": 1, "array_workdir": args["remote_workdir"] + suffix,
    })
    assert reason in result["blockers"]


@pytest.mark.parametrize("status", [
    "denied", "invalid", "cancelled", "timeout", "partial", None, "rejected", "interrupted",
    "incomplete", "partial_failed", "invalid_argument", "submission_failed",
])
def test_failed_submission_receipts_are_incomplete(project, status):
    _, args, _ = project
    result = tool("batch", None, facade={
        "prepare": lambda _: {"status": "prepared"}, "submit": lambda _: {"status": status},
    })({**args, "tasks": [args], "execute": True})
    assert result["status"] == "partial"
    assert result["progress"]["incomplete_task_ids"] == [args["task_id"]]


def test_array_rejects_conflicting_nested_resources_before_preparation(project):
    _, args, _ = project
    result = tool("batch", None, facade={"prepare": lambda _: pytest.fail("conflicting resources")})({
        **args, "tasks": [args, {
            "task_id": "another", "remote_workdir": args["remote_root"] + "/calculations/another_01",
            "submit_arguments": {"resources": {**args["resources"], "ntasks": 7}},
        }], "execute": False, "submission_mode": "array", "array_concurrency": 1,
        "array_workdir": args["remote_root"] + "/calculations/control_01",
    })
    assert result["blockers"] == ["array_requires_identical_scheduler_context"]


def test_batch_accepts_planned_scheduler_check_only_for_verified_preparation(project):
    from project_vasp import batch_preparation_ready

    stages = {"readback_verified": True, "submission_preflight": {"can_submit": True}}
    response = {"status": "planned", "input_identity": {"POSCAR": {"sha256": "a" * 64}},
                "prepare_stages": stages}
    assert batch_preparation_ready(response, execute=True)
    for key, override in [("readback_verified", False), ("submission_preflight", {"can_submit": False})]:
        assert not batch_preparation_ready({**response, "prepare_stages": {**stages, key: override}}, execute=True)
    assert not batch_preparation_ready({**response, "input_identity": {}}, execute=True)


def test_batch_corrects_failed_remote_binding_and_merges_shared_settings(project):
    server, args, _ = project
    from project_layout import bind_project_paths
    from project_tasks import save_task_event

    original = bind_project_paths(args, action="prepare")
    save_task_event(original, action="prepare", result={"status": "blocked", "blockers": ["bad_name"]})
    revised = args["remote_root"] + "/calculations/corrected_01"
    row = {"task_id": args["task_id"], "remote_workdir": revised,
           "input_bundle_arguments": {"incar_overrides": {"encut": 500}}}
    seen = []

    def prepare(values):
        seen.append(values)
        return {"status": "prepared"}

    batch = tool("batch", None, facade={"prepare": prepare, "submit": lambda _: pytest.fail("submitted")})
    request = {**args, "prepare_only": True, "execute": True, "tasks": [row],
               "shared_input_bundle_arguments": {"incar_overrides": {"ENCUT": 450, "EDIFF": 1e-6}}}
    assert batch(request)["status"] == "partial" and not seen
    misplaced = {**request, "tasks": [{**row, "prepare_only": True}], "prepare_only": False}
    assert "batch_options_must_be_top_level" in batch(misplaced)["blockers"] and not seen
    blocked = server.chem_compute_project_prepare({**args, "remote_workdir": revised})
    assert "input_revision_reason" in blocked["recovery_hint"]
    row["input_revision_reason"] = "纠正未提交任务的远端目录名"
    assert batch(request)["status"] == "completed"
    assert seen[0]["input_bundle_arguments"]["incar_overrides"] == {"ENCUT": 500, "EDIFF": 1e-6}
    assert seen[0]["remote_workdir"] == revised
    save_task_event(original, action="submit", result={"status": "submitted", "job_ids": ["123"]})
    assert batch(request)["status"] == "partial" and len(seen) == 1


def test_batch_isolates_one_failed_prepare_and_continues_other_tasks(project):
    _, args, _ = project
    submitted = []

    def prepare(values):
        return {"status": "blocked" if values["task_id"] == "one" else "prepared"}

    def submit(values):
        submitted.append(values["task_id"])
        return {"status": "submitted", "job_id": "123"}

    result = tool("batch", None, facade={"prepare": prepare, "submit": submit})({
        **args, "tasks": [
            {"task_id": "one", "remote_workdir": args["remote_root"] + "/one"},
            {"task_id": "two", "remote_workdir": args["remote_root"] + "/two"},
        ],
    })
    assert result["status"] == "partial", result
    assert submitted == ["two"]
    assert [row["task_id"] for row in result["tasks"]] == ["one", "two"]


def test_batch_retry_uses_existing_submit_identity_check_before_reusing_job(project, monkeypatch):
    import project_vasp

    _, args, _ = project
    monkeypatch.setattr(project_vasp, "hydrate_task", lambda values: (values, {"job_ids": ["123"]}))
    seen = []

    def submit(values):
        seen.append(values)
        return {"status": "blocked", "blockers": ["input_identity_changed:INCAR"]}

    result = tool("batch", None, facade={
        "prepare": lambda _: pytest.fail("confirmed job must not be prepared again"),
        "submit": submit,
    })({
        **args, "tasks": [{
            "task_id": "existing", "remote_workdir": args["remote_root"] + "/existing",
            "expected_input_identity": {"INCAR": {"sha256": "b" * 64}},
        }],
    })
    assert result["status"] == "partial"
    assert result["tasks"][0]["submission"]["blockers"] == ["input_identity_changed:INCAR"]
    assert seen[0]["expected_input_identity"]["INCAR"]["sha256"] == "b" * 64


def test_batch_lost_submit_response_only_reconciles_the_dispatched_task(project):
    _, args, _ = project
    calls = []

    def prepare(task):
        if task["task_id"] == "before":
            raise TimeoutError("prepare failed")
        return {"status": "prepared"}

    def submit(task):
        calls.append(task["task_id"])
        if task["task_id"] == "during":
            raise TimeoutError("lost response")
        return {"status": "submitted", "job_id": "123"}

    response = tool("batch", None, facade={"prepare": prepare, "submit": submit})({
        **args, "execute": True, "tasks": [
            {"task_id": name, "remote_workdir": args["remote_root"] + "/" + name}
            for name in ("before", "during", "other")
        ],
    })
    assert calls == ["during", "other"]
    assert response["status"] == "partial"
    assert response["progress"]["reconcile_task_ids"] == ["during"]
    assert response["tasks"][1]["submission_uncertain"]
    assert response["tasks"][1]["next_action"] == "reconcile"
    assert not response["retry_permitted"]


@pytest.mark.parametrize("invalid", [{"task_id": ["B"]}, {"task_id": " "}, {"remote_workdir": ["path"]}])
def test_batch_rejects_invalid_identity_before_dispatch(project, invalid):
    _, args, _ = project
    row = dict(task_id="B", remote_workdir=args["remote_root"] + "/B")
    run = tool("batch", None, facade={"prepare": lambda _: pytest.fail("dispatched invalid manifest")})
    result = run({**args, "tasks": [args, {**row, **invalid}], "execute": True})
    assert result["status"] == "blocked"


@pytest.mark.parametrize("policy", ["stop", "isolate"])
def test_batch_preserves_receipts_across_adapter_failures(project, policy):
    import subprocess

    _, args, _ = project
    def prepare(task):
        if task["task_id"] == "dependency":
            raise ImportError("engine module missing")
        return {"status": "prepared"}

    def submit(task):
        if task["task_id"] == "empty":
            return None
        if task["task_id"] == "timeout":
            raise subprocess.TimeoutExpired("scheduler", 30)
        if task["task_id"] == "missing":
            return {"status": "submitted"}
        return {"status": "submitted", "job_id": task["task_id"] + "123"}

    result = tool("batch", None, facade={"prepare": prepare, "submit": submit})({
        **args, "execute": True, "failure_policy": policy, "tasks": [
            {"task_id": name, "remote_workdir": args["remote_root"] + "/" + name}
            for name in ("1", "dependency", "empty", "timeout", "missing", "2")
        ],
    })
    assert result["tasks"][0]["submission"]["job_id"] == "1123"
    if policy == "stop":
        assert result["progress"]["next_offset"] == 1 and len(result["tasks"]) == 2
    else:
        assert result["progress"]["reconcile_task_ids"] == ["empty", "timeout", "missing"]
        assert result["tasks"][-1]["submission"]["job_id"] == "2123"
        assert result["status"] == "partial"


@pytest.mark.parametrize("receipt", [
    {"status": "submission_result_unknown", "scheduler_submit_attempted": True},
    {"status": "submitted", "job_id": "225", "scheduler_submit_outcome_known": False},
    {"status": "submitted", "job_id": "225", "blockers": ["scheduler_receipt_unconfirmed"]},
])
@pytest.mark.parametrize("policy", ["stop", "isolate"])
def test_batch_preserves_unknown_submission_until_reconciled(project, receipt, policy):
    _, args, _ = project
    seen = []

    def submit(values):
        seen.append(values["task_id"])
        if len(seen) == 1:
            return receipt
        return {"status": "submitted", "job_id": "226"}

    result = tool("batch", None, facade={
        "prepare": lambda _: {"status": "prepared"}, "submit": submit,
    })({**args, "execute": True, "failure_policy": policy, "tasks": [
        {"task_id": key, "remote_workdir": args["remote_root"] + "/" + key} for key in ["first", "next"]
    ]})
    assert seen == (["first"] if policy == "stop" else ["first", "next"])
    assert result["status"] == ("blocked" if policy == "stop" else "partial")
    assert result["tasks"][0]["submission"] == receipt
    assert result["tasks"][0]["next_action"] == "reconcile"
    assert result["progress"]["reconcile_task_ids"] == ["first"]
    assert result["progress"]["incomplete_task_ids"] == ["first"]
    assert not result["retry_permitted"]


def test_batch_uncertain_submission_never_reports_completion(project):
    _, args, _ = project
    result = tool("batch", None, facade={
        "prepare": lambda _: {"status": "prepared"},
        "submit": lambda _: {"status": "uncertain", "submission_attempted": True},
    })({
        **args, "tasks": [{"task_id": "uncertain", "remote_workdir": args["remote_root"] + "/uncertain"}],
    })
    assert result["status"] == "partial"
    assert result["tasks"][0]["submission"]["status"] == "uncertain"


@pytest.mark.parametrize("potential_metadata", [{}, {"potential_family": "PBE", "potential_mapping": {"Sn": "Sn_d"}}])
def test_public_prepare_accepts_cluster_only_potcar_and_runs_preflight(project, monkeypatch, potential_metadata):
    import project_vasp
    from servers import vasp_submission

    server, args, _ = project
    seen = []
    preflight_seen = []
    identity = {"POTCAR": {"sha256": "a" * 64, "bytes": 230210}}
    monkeypatch.setattr(
        project_vasp,
        "stage_remote_inputs",
        lambda values, executor: (
            seen.append(values) or {"status": "prepared", "readback_verified": True, "input_identity": identity}
        ),
    )
    monkeypatch.setattr(
        vasp_submission,
        "submit_vasp_job",
        lambda values, *, plan_only=False, expected_plan=None: {"status": "planned"} if plan_only else (
            preflight_seen.append(values) or {"status": "planned", "can_submit": True, "blockers": []}
        ),
    )
    result = server.invoke_mcp_tool(
        "compute",
        "chem_compute_project_prepare",
        server.build_tools("compute"),
        {
            **args,
            "remote_input_sources": {"POTCAR": "/scratch/project/reference/POTCAR"},
            "preflight_arguments": potential_metadata,
            "launcher": "mpirun",
            "execute": True,
        },
        execution_mode="assist",
    )
    assert result["call_status"] == "ok", result
    assert seen[0]["launcher"] == "mpirun"
    assert not result["payload"].get("blockers"), result
    assert result["payload"]["input_identity"] == identity
    for key, value in potential_metadata.items():
        assert preflight_seen[0][key] == value


@pytest.mark.parametrize("frozen_inputs", [False, True])
def test_public_prepare_generates_missing_potcar_remotely_and_records_identity(
    project, monkeypatch, frozen_inputs
):
    import hashlib
    import json

    import project_vasp
    from servers import vasp_submission

    server, args, evidence = project
    from servers import authorization

    lease = authorization.authorization_create_project_lease(
        {
            "project_root": args["project_root"],
            "evidence_root": str(evidence),
            "target": args["target"],
            "remote_root": args["remote_root"],
            "engines": ["vasp"],
            "allowed_operations": ["prepare"],
            "resource_budget": "nodes<=1; ntasks<=2",
            "walltime_budget": "00:02:00",
            "expected_artifacts": ["POTCAR"],
            "ttl_seconds": 600,
        }
    )
    assert lease["status"] == "ok", lease
    args["project_lease_path"] = lease["lease_path"]
    local_bundle = calculation_bundle(args)
    frozen_bytes = {
        "INCAR": b"# Frozen teacher input\r\nENCUT = 450\r\n",
        "POSCAR": b"Cu\n1\n3 0 0\n0 3 0\n0 0 12\nCu\n1\nDirect\n0 0 0\n",
        "KPOINTS": b"# Frozen mesh\n0\nGamma\n3 3 1\n0 0 0\n",
    } if frozen_inputs else {}
    for name, data in frozen_bytes.items():
        (local_bundle / name).write_bytes(data)
    calls = []
    staged_hashes = {
        name: f"{index:064x}" for index, name in enumerate(("INCAR", "POSCAR", "KPOINTS"), 1)
    }
    potcar_hash = "a" * 64

    monkeypatch.setattr(
        server,
        "issue_project_operation_ticket",
        lambda *_args, **_kwargs: pytest.fail(
            "project preparation must reuse its lease without deriving a POTCAR ticket"
        ),
    )

    def stage(values, executor):
        calls.append(("stage", values))
        assert values["generate_remote_potcar"] is True
        assert "POTCAR" not in values.get("remote_input_sources", {})
        return {
            "status": "prepared",
            "readback_verified": True,
            "execution": {"status": "completed"},
            "input_identity": {name: {"sha256": digest} for name, digest in staged_hashes.items()},
        }

    def delegate(*, server: str, tool: str, arguments: dict[str, object]):
        calls.append(("delegate", tool, arguments))
        if tool == "vasp_input_bundle_compile":
            assert arguments["defer_potcar"] is True
            assert arguments["write"] is True
            assert "project_root" not in arguments
            return {"call_status": "ok", "result": {"status": "partial"}}
        if tool == "generate_potcar_default":
            assert arguments["write"] is True
            assert "authorization_ticket_path" not in arguments
            assert arguments["project_lease_path"] == lease["lease_path"]
            assert "lease_id" not in arguments
            assert arguments["project_operation"] == "prepare"
            return {
                "call_status": "ok",
                "result": {
                    "status": "written",
                    "execution_performed": True,
                    "files_written": True,
                    "output": {
                        "sha256": "sha256:" + potcar_hash,
                        "byte_size": 1234,
                        "content_redacted": True,
                    },
                    "verification": {
                        "status": "ok",
                        "potcar_sha256": "sha256:" + potcar_hash,
                    },
                },
            }
        raise AssertionError(f"unexpected delegated VASP tool: {tool}")

    def preflight(values, *, plan_only=False, expected_plan=None):
        if plan_only:
            return {"status": "planned"}
        calls.append(("preflight", values))
        assert values["workdir"] == args["remote_workdir"]
        return {"status": "planned", "can_submit": True, "blockers": []}

    monkeypatch.setattr(project_vasp, "stage_remote_inputs", stage)
    monkeypatch.setattr("mcp_project_preparation.lifecycle_delegate_tool", delegate)
    monkeypatch.setattr(vasp_submission, "submit_vasp_job", preflight)

    result = server.invoke_mcp_tool(
        "compute",
        "chem_compute_project_prepare",
        server.build_tools("compute"),
        {
            **args,
            "local_bundle_dir": str(local_bundle),
            **({"input_bundle_arguments": {"task_family": "static"}} if not frozen_inputs else {}),
            "project_lease_path": lease["lease_path"],
            "execute": True,
        },
        execution_mode="assist",
    )

    assert result["call_status"] == "ok", result
    payload = result["payload"]
    assert payload["status"] == "planned"
    assert payload["prepare_stages"]["readback_verified"] is True
    assert payload["prepare_stages"]["submission_preflight"]["can_submit"] is True
    assert set(payload["input_identity"]) == {"INCAR", "POSCAR", "KPOINTS", "POTCAR"}
    assert payload["input_identity"]["POTCAR"] == {
        "sha256": potcar_hash,
        "bytes": 1234,
        "source": "remote_vaspkit_default",
        "content_redacted": True,
    }
    assert payload["source_mode"] == "real.remote"
    assert payload["execution_performed"] is True
    assert payload["files_written"] is True
    assert all((local_bundle / name).read_bytes() == data for name, data in frozen_bytes.items())
    if frozen_inputs:
        assert not any(call[:2] == ("delegate", "vasp_input_bundle_compile") for call in calls)
    assert payload["side_effects_executed"] is True
    assert payload["mutating_side_effects_executed"] is True
    stage_envelope = server.mcp_success_call_result(payload).structuredContent["stage_response"]
    expected_input_hash = hashlib.sha256(
        json.dumps(
            {
                name: details["sha256"].lower()
                for name, details in sorted(payload["input_identity"].items())
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    assert payload["input_hash"] == expected_input_hash
    assert stage_envelope["source_mode"] == "real.remote"
    assert stage_envelope["execution_requested"] is True
    assert stage_envelope["execution_performed"] is True
    assert stage_envelope["files_written"] is True
    assert stage_envelope["input_hash"] == expected_input_hash
    assert stage_envelope["scientific_qualification_passed"] is False
    assert stage_envelope["claim_release_allowed"] is False
    assert [entry[0] for entry in calls if entry[0] in {"stage", "preflight"}] == [
        "stage",
        "preflight",
    ]
    assert [entry[1] for entry in calls if entry[0] == "delegate"] == [
        *([] if frozen_inputs else ["vasp_input_bundle_compile"]),
        "generate_potcar_default",
    ]
    assert not any(entry[0] == "ticket" for entry in calls)
    assert not (local_bundle / "POTCAR").exists()


def test_public_prepare_stops_after_remote_potcar_generation_failure(project, monkeypatch):
    import project_vasp
    from servers import vasp_submission

    server, args, evidence = project
    from servers import authorization

    lease = authorization.authorization_create_project_lease(
        {
            "project_root": args["project_root"],
            "evidence_root": str(evidence),
            "target": args["target"],
            "remote_root": args["remote_root"],
            "engines": ["vasp"],
            "allowed_operations": ["prepare"],
            "resource_budget": "nodes<=1; ntasks<=2",
            "walltime_budget": "00:02:00",
            "expected_artifacts": ["POTCAR"],
            "ttl_seconds": 600,
        }
    )
    assert lease["status"] == "ok", lease
    calls = []
    monkeypatch.setattr(
        server,
        "issue_project_operation_ticket",
        lambda *_args, **_kwargs: pytest.fail(
            "project preparation must reuse its lease without deriving a POTCAR ticket"
        ),
    )
    monkeypatch.setattr(
        project_vasp,
        "stage_remote_inputs",
        lambda *_args, **_kwargs: {
            "status": "prepared",
            "readback_verified": True,
            "input_identity": {
                name: {"sha256": f"{index:064x}"}
                for index, name in enumerate(("INCAR", "POSCAR", "KPOINTS"), 1)
            },
        },
    )

    def delegate(*, server: str, tool: str, arguments: dict[str, object]):
        calls.append(tool)
        if tool == "vasp_input_bundle_compile":
            return {"call_status": "ok", "result": {"status": "partial"}}
        if tool == "generate_potcar_default":
            assert arguments["project_lease_path"] == lease["lease_path"]
            assert arguments["project_operation"] == "prepare"
            return {
                "call_status": "ok",
                "result": {
                    "status": "blocked",
                    "blockers": ["remote_vaspkit_command_failed"],
                    "output": {"content_redacted": True},
                },
            }
        raise AssertionError(f"unexpected delegated VASP tool: {tool}")

    monkeypatch.setattr("mcp_project_preparation.lifecycle_delegate_tool", delegate)
    monkeypatch.setattr(
        vasp_submission, "submit_vasp_job",
        lambda values, *, plan_only=False, expected_plan=None: (
            {"status": "planned"} if plan_only else calls.append("preflight")
        ),
    )
    result = server.invoke_mcp_tool(
        "compute",
        "chem_compute_project_prepare",
        server.build_tools("compute"),
        {
            **args,
            "local_bundle_dir": str(calculation_bundle(args)),
            "input_bundle_arguments": {"task_family": "static"},
            "project_lease_path": lease["lease_path"],
            "execute": True,
        },
        execution_mode="assist",
    )

    assert result["call_status"] == "ok", result
    assert result["payload"]["status"] == "blocked"
    assert result["payload"]["blockers"] == ["remote_vaspkit_command_failed"]
    assert calls == ["vasp_input_bundle_compile", "generate_potcar_default"]
    assert "POTCAR" not in str(result["payload"]["prepare_stages"].get("input_identity", {}))


def test_public_prepare_checks_potcar_scope_before_remote_staging(project, monkeypatch):
    import project_vasp
    from servers import authorization, vasp_submission

    server, args, evidence = project
    lease = authorization.authorization_create_project_lease(
        {
            "project_root": args["project_root"],
            "evidence_root": str(evidence),
            "target": args["target"],
            "remote_root": args["remote_root"],
            "engines": ["vasp"],
            "allowed_operations": ["prepare"],
            "resource_budget": "nodes<=1; ntasks<=2",
            "walltime_budget": "00:02:00",
            "ttl_seconds": 600,
        }
    )
    assert lease["status"] == "ok", lease

    def delegate(*, server, tool, arguments):
        assert tool == "vasp_input_bundle_compile"
        return {"call_status": "ok", "result": {"status": "partial"}}

    monkeypatch.setattr("mcp_project_preparation.lifecycle_delegate_tool", delegate)
    monkeypatch.setattr(vasp_submission, "submit_vasp_job", lambda *a, **kw: {"status": "planned"})
    monkeypatch.setattr(
        project_vasp, "stage_remote_inputs",
        lambda *_a, **_kw: pytest.fail("remote staging started before the POTCAR scope check"),
    )
    result = server.invoke_mcp_tool(
        "compute", "chem_compute_project_prepare", server.build_tools("compute"),
        {
            **args,
            "local_bundle_dir": str(calculation_bundle(args)),
            "input_bundle_arguments": {"task_family": "static"},
            "project_lease_path": lease["lease_path"],
            "execute": True,
        },
        execution_mode="assist",
    )

    assert result["call_status"] == "ok", result
    payload = result["payload"]
    assert payload["status"] == "blocked"
    assert payload["blockers"] == ["authorization_artifact_scope_missing"]
    assert payload["prepare_stages"]["remote_potcar_generation"]["authorization"]["artifact_scope"]["request"] == ["POTCAR"]
    assert "remote_staging" not in payload["prepare_stages"]


def test_public_prepare_preview_cannot_write_local_inputs_or_remote_potcar(project, monkeypatch):
    import project_vasp
    from servers import vasp_submission

    server, args, _ = project
    monkeypatch.setattr(
        vasp_submission.vasp, "collect_vasp_scheduler_snapshot",
        lambda *a: (
            [{"node": "node-a", "cpus": 32, "eligible_partitions": [args["resources"]["partition"]]}],
            [],
            {},
        ),
    )
    local_bundle = calculation_bundle(args)
    calls = []
    monkeypatch.setattr("mcp_vasp_staging._project_facade_remote_lease_block", lambda *a, **k: None)
    monkeypatch.setattr(
        server,
        "issue_project_operation_ticket",
        lambda *_args, **_kwargs: pytest.fail("preview must not issue a remote mutation ticket"),
    )

    def delegate(*, server: str, tool: str, arguments: dict[str, object]):
        calls.append((tool, arguments))
        if tool == "vasp_input_bundle_compile":
            return {"call_status": "ok", "result": {"status": "preview"}}
        if tool == "generate_potcar_default":
            assert arguments["write"] is False
            return {"call_status": "ok", "result": {"status": "preview"}}
        raise AssertionError(f"unexpected delegated VASP tool: {tool}")

    monkeypatch.setattr("mcp_project_preparation.lifecycle_delegate_tool", delegate)
    monkeypatch.setattr(
        project_vasp,
        "stage_remote_inputs",
        lambda *_args, **_kwargs: pytest.fail("preview must not stage remote inputs"),
    )
    result = server.invoke_mcp_tool(
        "compute",
        "chem_compute_project_prepare",
        server.build_tools("compute"),
        {
            **args,
            "local_bundle_dir": str(local_bundle),
            "input_bundle_arguments": {"task_family": "static", "write": True},
            "execute": False,
        },
        execution_mode="assist",
    )

    assert result["call_status"] == "ok", result
    assert result["payload"]["status"] == "planned"
    assert calls[0][1]["write"] is False
    assert [name for name, _ in calls] == [
        "vasp_input_bundle_compile",
        "generate_potcar_default",
    ]
    assert not any(local_bundle.iterdir())


def test_public_prepare_rejects_conflicting_local_and_remote_poscar_sources(project, monkeypatch):
    server, args, _ = project
    local_bundle = calculation_bundle(args)
    (local_bundle / "POSCAR").write_text("local structure fixture\n", encoding="utf-8")
    monkeypatch.setattr(
        server,
        "lifecycle_delegate_tool",
        lambda **_kwargs: pytest.fail("conflicting POSCAR sources must block before delegation"),
    )
    result = server.chem_compute_project_prepare(
        {
            **args,
            "local_bundle_dir": str(local_bundle),
            "remote_input_sources": {"POSCAR": args["remote_workdir"] + "/POSCAR"},
            "execute": True,
        }
    )

    assert result["status"] == "blocked"
    assert result["blockers"] == ["vasp_poscar_source_conflict"]


def test_free_energy_rejects_changed_species_and_unbalanced_hydrogen(project):
    from project_vasp import _ProjectVaspActions

    state = {"state_id":"s","unit":"eV","method_profile":"test","temperature_k":298,
             "delta_static_ev":0.5,"delta_frequency_ev":0.1,"delta_reference_ev":0.1,
             "evidence":["verified"],"net_formula":"NH2OH",
             "trajectory":{"identity":"changed","retain_original_label":False}}
    args = {"states":[state],"reference_stoichiometry":{"s":{"H2":-1,"N2":-.5,"O2":-.5}},
            "method_profile":"test","temperature_k":298}
    action = _ProjectVaspActions(None)
    with pytest.raises(ValueError,match="target_species"):
        action.free_energy(args)
    state["trajectory"]={"identity":"graph_preserved","retain_original_label":True,
                         "initial":{"bonds":[[0,1]]},"final":{"bonds":[[0,1]]}}
    with pytest.raises(ValueError,match="balance"):
        action.free_energy(args)
    args["reference_stoichiometry"]["s"]["H2"]=-1.5
    assert action.free_energy(args)["state_checks"]["s"]["element_balance"]=="balanced"


def test_public_tools_are_discoverable_in_assist_mode(project):
    server, _, _ = project
    names = set(server.build_tools("compute"))
    assert {
        "chem_compute_project_adopt",
        "chem_compute_project_advance",
        "chem_compute_project_free_energy",
        "chem_compute_project_batch",
    } <= names
    result = server.invoke_mcp_tool(
        "compute",
        "chem_compute_project_route",
        server.build_tools("compute"),
        {},
        execution_mode="assist",
    )
    assert result["call_status"] == "ok", result
    assert result["payload"]["steps"] == ["chem_compute_project_submit(execute=true)"]
    assert "no mandatory status" in result["payload"]["after_submit"]


STATIC_PARAMETER_REASONS = {
    "IBRION": "在已优化结构上只计算静态电子能量。",
    "NSW": "保留已通过受力检查的坐标以避免再移动原子。",
    "ISTART": "本阶段没有校验过的波函数文件。波函数从头初始化。",
    "ICHARG": "本阶段没有传入电荷密度文件。电荷密度从原子电荷叠加起算。",
}


def scientific_source(args, *, workdir=None):
    from project_tasks import save_task_event

    path = Path(workdir) if workdir is not None else Path(args["project_root"]) / args["task_id"]
    path.mkdir(parents=True)
    geometry = "H\n1\n10 0 0\n0 10 0\n0 0 10\nH\n1\nSelective dynamics\nCartesian\n0 0 0 T T T\n"
    for name in ("POSCAR", "CONTCAR"):
        (path / name).write_text(geometry)
    (path / "OUTCAR").write_text(
        "Iteration 1( 1)\nEDIFF is reached\nTOTAL-FORCE\n---\n0 0 0 .04 0 0\n\n"
        "FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)\n"
        "free energy TOTEN = -11.0 eV\nenergy(sigma->0) = -10.5\n"
        "reached required accuracy\nGeneral timing and accounting informations\n"
    )
    (path / "INCAR").write_text("NSW=800\nIBRION=2\nISTART=0\nICHARG=2\n")
    for name in ("KPOINTS", "POTCAR"):
        (path / name).write_text("fixture\n")
    args = {
        **args,
        "workdir": str(path),
        "scientific_spec": {
            "method_profile": "test",
            "method_version": "1",
            "force_threshold_ev_per_ang": 0.05,
        },
    }
    save_task_event(args, action="submit_intent", result={"status": "submitted", "job_id": "123"})
    return args, path


def test_advance_prepares_and_submits_only_after_independent_science_gate(project):
    _, args, _ = project
    args, path = scientific_source(args)
    calls = []
    facade = {
        "prepare": lambda values: calls.append(("prepare", values)) or {"status": "prepared"},
        "submit": lambda values: (
            calls.append(("submit", values)) or {"status": "submitted", "submit_executed": True, "job_id": "124"}
        ),
    }
    values = {
        **args,
        "new_task_id": "static-next",
        "new_remote_workdir": "/scratch/project/calculations/static_next_01",
        "execute": True,
        "submit_next": True,
        "stage_incar_overrides": {"IBRION": -1, "NSW": 0, "ISTART": 0, "ICHARG": 2},
        "parameter_reasons": STATIC_PARAMETER_REASONS,
    }
    result = tool("advance", None, facade)(values)
    assert result["submission_performed"], result
    assert [action for action, _ in calls] == ["prepare", "submit"]
    assert "scheduler_dependency" not in calls[-1][1]
    assert calls[-1][1]["scientific_spec"] == args["scientific_spec"]
    assert Path(result["next_task"]["workdir"]).relative_to(args["project_root"]).parts[0] == "03_计算"
    assert (Path(result["next_task"]["workdir"]) / "POSCAR").read_text() == (
        path / "CONTCAR"
    ).read_text()


@pytest.mark.parametrize("preparation", [
    {"status": "planned"},
    {"status": "prepared", "persistence_status": "failed"},
    {"status": "prepared", "blockers": ["input_identity_changed"]},
    {"status": "uncertain", "submission_uncertain": True},
])
def test_advance_does_not_submit_an_unverified_child(project, preparation):
    _, args, _ = project
    args, _ = scientific_source(args)
    result = tool("advance", None, {
        "prepare": lambda values: preparation,
        "submit": lambda values: pytest.fail("child preparation was not verified"),
    })({
        **args, "new_task_id": "static-next", "execute": True, "submit_next": True,
        "new_remote_workdir": "/scratch/project/calculations/static_next_01",
        "stage_incar_overrides": {"IBRION": -1, "NSW": 0, "ISTART": 0, "ICHARG": 2},
        "parameter_reasons": STATIC_PARAMETER_REASONS,
    })
    assert result["status"] == "blocked" and result["preparation"] == preparation
    assert result["next_task"]["task_id"] == "static-next"
    assert not result["submission_performed"]


@pytest.mark.parametrize("reply", [
    None, {}, TimeoutError("lost after dispatch"),
    {"status": "submitted", "submit_executed": True},
    {"status": "submitted", "job_id": "124", "submit_executed": True, "persistence_status": "failed"},
    {"status": "submitted", "job_id": "124", "submit_executed": True, "scheduler_accepted": False},
    {"status": "submitted", "job_id": "124", "submit_executed": False},
    {"status": "submitted", "job_id": "124", "submit_executed": True, "job_ids": ["125"]},
    {"status": "submission_result_unknown", "submit_executed": True},
])
def test_advance_lost_child_receipt_requires_reconciliation(project, reply):
    _, args, _ = project
    args, _ = scientific_source(args)
    calls = []

    def submit(values):
        calls.append(values["task_id"])
        if isinstance(reply, Exception):
            raise reply
        return reply

    advance = tool("advance", None, {"prepare": lambda _: {"status": "prepared"}, "submit": submit})
    values = {
        **args, "new_task_id": "static-next", "execute": True, "submit_next": True,
        "new_remote_workdir": "/scratch/project/calculations/static_next_01",
        "stage_incar_overrides": {"IBRION": -1, "NSW": 0, "ISTART": 0, "ICHARG": 2},
        "parameter_reasons": STATIC_PARAMETER_REASONS,
    }
    result = advance(values)
    assert result["status"] == "uncertain" and result["next_action"] == "reconcile"
    assert result["submission_uncertain"] and not result["retry_permitted"]
    assert result["next_task"]["task_id"] == "static-next"
    assert advance(values)["status"] == "blocked"
    assert calls == ["static-next"]


def test_advance_preserves_confirmed_scheduler_refusal(project):
    _, args, _ = project
    args, _ = scientific_source(args)
    refusal = {"status": "blocked", "submit_executed": False, "blockers": ["project_capacity_exceeded"],
               "next_action": "retry_when_project_capacity_available", "retry_permitted": True}
    advance = tool("advance", None, {"prepare": lambda _: {"status": "prepared"},
                                      "submit": lambda _: refusal})
    result = advance({
        **args, "new_task_id": "static-next", "execute": True, "submit_next": True,
        "new_remote_workdir": "/scratch/project/calculations/static_next_01",
        "stage_incar_overrides": {"IBRION": -1, "NSW": 0, "ISTART": 0, "ICHARG": 2},
        "parameter_reasons": STATIC_PARAMETER_REASONS,
    })
    assert not result["submission_performed"]
    assert {key: result[key] for key in ("status", "blockers", "next_action", "retry_permitted")} == {
        key: value for key, value in refusal.items() if key != "submit_executed"
    }


@pytest.mark.parametrize("tilted, submit", [(True, True), (True, False), (False, False)])
def test_advance_detects_incompatible_frequency_axes_before_auto_submit(project, tilted, submit, monkeypatch):
    from _mcp_test_helpers import skill_example
    from project_tasks import latest_task, save_task_event

    from chem_compute_vasp import force_metrics

    _, args, _ = project
    args, path = scientific_source(args)
    poscar = (path / "POSCAR").read_text().replace("T T T", "T F F")
    if tilted:
        poscar = poscar.replace("10 0 0\n0 10 0", "6 6 0\n-6 6 0")
    (path / "POSCAR").write_text(poscar)
    (path / "CONTCAR").write_text(poscar)
    (path / "INCAR").write_text("IBRION=-1\nNSW=0\nISTART=0\nICHARG=2\n")
    save_task_event(args, action="submit_intent", result={"status": "submitted", "job_id": "123"})
    request = {
        **args, **skill_example("chem-real-compute-orchestration", "chem_compute_project_advance",
                                case="frequency_axis_preview"),
        "task_id": args["task_id"], "new_task_id": "fd-check", "submit_next": submit,
        "new_remote_workdir": "/scratch/project/calculations/axis_phonon_01",
    }
    advance = tool("advance", None, {"prepare": lambda _: pytest.fail("unexpected remote preparation")})
    warning = "cartesian_hessian_differs_from_relaxation_subspace"
    preview = advance({**request, "execute": False})
    assert preview["assessment"]["status"] == "accepted", preview.get("blockers")
    assert (warning in preview.get("warnings", [])) is tilted
    result = advance({**request, "execute": True})
    assert not result["submission_performed"]
    if submit:
        assert result["status"] == "blocked" and warning in result["blockers"]
        assert not latest_task({**args, "task_id": "fd-check"})

        def invalid_basis(*args):
            raise ValueError("invalid_displacement_basis")

        # A hard validation error must not be demoted to a manual-preview warning.
        monkeypatch.setattr(force_metrics, "check_hessian_subspace", invalid_basis)
        invalid = advance({**request, "execute": True, "submit_next": False})
        assert invalid["status"] == "blocked" and "invalid_displacement_basis" in invalid["blockers"]
        assert not latest_task({**args, "task_id": "fd-check"})
    else:
        assert result["status"] == "stage_inputs_prepared"
        assert (warning in result.get("warnings", [])) is tilted
        assert (Path(result["next_task"]["workdir"]) / "POSCAR").read_text() == poscar


def test_advance_failed_science_creates_no_next_task(project):
    _, args, _ = project
    args, path = scientific_source(args)
    (path / "OUTCAR").write_text("incomplete calculation\n")
    result = tool("advance", None)(
        {
            **args,
            "new_task_id": "blocked-next",
            "new_remote_workdir": "/scratch/project/calculations/blocked_next_01",
            "execute": True,
        }
    )
    assert result["status"] == "blocked"
    assert not (Path(args["project_root"]) / "03_计算" / "project_1_静态计算_01").exists()


def test_force_converged_dissociated_species_cannot_advance(project):
    _, args, _ = project
    args, path = scientific_source(args)
    initial = "NO\n1\n12 0 0\n0 12 0\n0 0 20\nN O\n1 1\nCartesian\n0 0 5\n0 0 6.5\n"
    (path / "POSCAR").write_text(initial)
    (path / "CONTCAR").write_text(initial.replace("6.5", "8.594"))
    (path / "OUTCAR").write_text(
        "Iteration 1( 1)\nEDIFF is reached\nTOTAL-FORCE\n---\n"
        "0 0 5 .01 0 0\n0 0 8.594 0 .01 0\n\n"
        "FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)\n"
        "free energy TOTEN = -11.0 eV\nenergy(sigma->0) = -10.5\n"
        "reached required accuracy\nGeneral timing and accounting informations\n"
    )
    spec = {**args["scientific_spec"], "bonds": [
        {"i_1based": 1, "j_1based": 2, "min_ang": 1.0, "max_ang": 1.8},
    ]}
    result = tool("advance", None)({
        **args, "scientific_spec": spec, "new_task_id": "blocked-dissociated",
        "new_remote_workdir": "/scratch/project/calculations/blocked_dissociated_01", "execute": True,
    })
    assert result["status"] == "blocked", result
    assert "chemical_bond_changed:1:2" in str(result)
    assert not (Path(args["project_root"]) / "03_计算").exists()


def test_reusing_accepted_terminal_source_does_not_depend_on_retired_slurm_id(project):
    from project_tasks import save_task_event

    _, args, _ = project
    args, _ = scientific_source(args)
    save_task_event(
        args,
        action="reconcile",
        result={"status": "observed", "scheduler_terminal_confirmed": True},
    )
    result = tool("advance", None)(
        {
            **args,
            "new_task_id": "historical-static",
            "new_remote_workdir": "/scratch/project/calculations/historical_static_01",
            "stage_incar_overrides": {"IBRION": -1, "NSW": 0, "ISTART": 0, "ICHARG": 2},
        }
    )
    assert result["status"] == "planned", result
    assert "scheduler_dependency" not in result["next_task"]


def test_geometry_recovery_uses_contcar_and_preserves_source(project, monkeypatch):
    import json

    import project_vasp
    from project_tasks import save_task_event

    _, args, _ = project
    args, path = scientific_source(args)
    save_task_event(args, action="reconcile", result={
        "status": "observed", "scheduler_terminal_confirmed": True,
    })
    observed_scripts = []

    def executor(**kwargs):
        command = kwargs["remote_command"]
        observed_scripts.append(command)
        assert args["remote_workdir"] + "/CONTCAR" not in command
        assert "base64" not in command
        assert "recover_on_cluster" in command
        assert (path / "CONTCAR").read_text() not in command
        return {"status": "completed", "stdout": json.dumps({
            "status": "prepared", "readback_verified": True,
            "potcar": {"action": "reused_parent"},
        })}

    monkeypatch.setattr(
        project_vasp, "mutation",
        lambda arguments, call, script, **kwargs: call(remote_command=script),
    )
    request = {
        **args, "recovery_mode": "final_geometry", "new_task_id": "restart",
        "new_remote_workdir": "/scratch/project/calculations/restart_01",
    }
    preview = tool("recover", executor)(request)
    assert preview["status"] == "planned", preview
    assert preview["source_contcar"] == args["remote_workdir"] + "/CONTCAR"
    assert not observed_scripts
    result = tool("recover", executor)({**request, "execute": True})
    assert result["status"] == "prepared", result
    assert result["potcar"]["action"] == "reused_parent"
    assert not list((Path(args["project_root"]) / "03_计算").glob("*restart*"))
    assert len(observed_scripts) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="Remote command requires Bash")
@pytest.mark.parametrize("shape", ["valid", "missing", "invalid"])
def test_project_remote_vaspkit_dos_verifies_derived_tables(project, tmp_path, monkeypatch, shape):
    import hashlib
    import os

    server, args, _ = project
    remote_root = tmp_path / "cluster"
    source = remote_root / "job"
    source.mkdir(parents=True)
    (source / "INCAR").write_text("ISPIN = 1\n")
    raw = source / "DOSCAR"
    with raw.open("wb") as file:
        # Keep a valid total DOS ahead of the large, untransferred projection payload.
        file.write(b"1 1 1 0\n10 1 1 1 0.5\n1e-4\nCAR\nCu\n1 0 2 1 1\n0 0 0\n1 1 1\n")
        file.truncate(40 * 1024 * 1024)
    binary = tmp_path / "vaspkit"
    standard_table = "# Energy DOS\n-1 0\n0 1\n"
    tdos = "not a table\n" if shape == "invalid" else standard_table
    binary.write_text(
        "#!/bin/sh\n"
        "test \"$*\" = '-task 111' && test -s DOSCAR || exit 9\n"
        "printf '%s\\n' 'VASPKIT Version 1.3.0'\n"
        + f"printf %s {shlex.quote(tdos)} > TDOS.dat\n"
        + ("" if shape == "missing" else f"printf %s {shlex.quote(standard_table)} > ITDOS.dat\n")
    )
    binary.chmod(0o700)
    remote_calls = []
    transferred_outputs = []

    def fake_ssh(**kwargs):
        remote_calls.append(kwargs)
        assert kwargs["expected_outputs"] == []
        command = shlex.split(kwargs["remote_command"])
        if command[:2] == ["bash", "-lc"]:
            code = command[2]
            shell_arguments = command[3:]
        else:
            code = command[-1]
            shell_arguments = []
        result = subprocess.run(
            ["bash", "-c", code, *shell_arguments],
            env={**os.environ, "PATH": os.pathsep.join([str(tmp_path), os.environ["PATH"]])},
            capture_output=True, text=True, check=True,
        )
        return {
            "status": "completed", "stdout": result.stdout, "exit_code": result.returncode,
            "execution_location": "remote_target",
        }

    def resolve_source(_target, path, **_kwargs):
        return {"status": "completed", "path": path}

    def transfer_output(values):
        transferred_outputs.append(values["remote_path"])
        source_path = Path(values["remote_path"])
        local_path = Path(values["local_path"])
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(source_path.read_bytes())
        return {
            "status": "completed",
            "artifacts": [{"size": local_path.stat().st_size}],
        }

    def checksum_output(values):
        digest = hashlib.sha256(Path(values["path"]).read_bytes()).hexdigest()
        return {"status": "completed", "stdout": f"{digest}  {values['path']}\n"}

    monkeypatch.setattr("mcp_vaspkit_tools.run_remote_process", fake_ssh)
    monkeypatch.setattr("mcp_project_results.resolve_remote_transfer_source", resolve_source)
    monkeypatch.setattr("mcp_project_results.remote_transfer_get", transfer_output)
    monkeypatch.setattr("mcp_project_results.remote_checksum", checksum_output)
    monkeypatch.setattr("mcp_vaspkit_analysis._project_facade_remote_lease_block", lambda *a, **k: None)
    result = server.invoke_mcp_tool(
        "compute", "chem_compute_project_analyze", server.build_tools("compute"),
        {
            "project_root": args["project_root"], "task_id": args["task_id"],
            "engine": "vasp", "backend": "remote", "target": args["target"],
            "remote_root": str(remote_root), "remote_workdir": str(source),
            "parser": "vaspkit", "analysis_kind": "dos", "execute": True,
        },
        execution_mode="assist",
    )["payload"]
    assert sum(call["tool_id"] == "vaspkit" for call in remote_calls) == 1
    assert len(transferred_outputs) == (2 if shape == "valid" else 0), result.get("blockers")
    assert raw.stat().st_size == 40 * 1024 * 1024
    assert not (Path(args["project_root"]) / args["task_id"]).exists()
    if shape == "valid":
        assert result["status"] == "ok", result["blockers"]
        analysis = result["analysis_result"]
        assert analysis["execution_location"] == "remote_target"
        tdos = analysis["artifacts"]["TDOS.dat"]
        assert tdos["sha256"] == hashlib.sha256(standard_table.encode()).hexdigest()
        assert tdos["summary"]["rows"] == 2
        assert sorted(p.name for p in Path(tdos["path"]).parent.iterdir()) == ["ITDOS.dat", "TDOS.dat"]
    else:
        assert result["status"] == "blocked", result
        assert result["blockers"] == [
            "remote_vaspkit_output_missing:ITDOS.dat" if shape == "missing"
            else "vaspkit_table_unparseable:TDOS.dat"
        ]
        assert not list(source.glob("vaspkit-*"))


def test_electronic_recovery_requires_reasons_for_inherited_incar_tags(project, monkeypatch):
    import base64
    import json

    import project_vasp
    from servers import vasp

    _, args, _ = project
    args, source = scientific_source(args)
    monkeypatch.setattr(
        vasp,
        "vasp_validate_input_set",
        lambda _: {
            "status": "ok",
            "snapshot_workdir": str(source),
            "remote": {"files": [{"name": "POTCAR", "sha256": "a" * 64}]},
        },
    )
    staged = []
    monkeypatch.setattr(
        project_vasp,
        "stage_remote_inputs",
        lambda values, executor: staged.append(values) or {"status": "staged"},
    )

    def executor(**kwargs):
        if kwargs["tool_id"] == "read_contcar":
            stdout = base64.b64encode((source / "CONTCAR").read_bytes()).decode()
        else:
            assert kwargs["tool_id"] == "checkpoint_integrity"
            stdout = json.dumps(
                {
                    "CHGCAR": {
                        "sha256": "b" * 64,
                        "cell": [10, 0, 0, 0, 10, 0, 0, 0, 10],
                        "atom_counts": [1],
                        "symbols": ["H"],
                        "density_grids": 1,
                    }
                }
            )
        return {"status": "completed", "stdout": stdout}

    record = {"task_id": args["task_id"], "scheduler_terminal_confirmed": True}
    request = {
        **args,
        "recovery_mode": "electronic",
        "electronic_restart_mode": "charge",
        "new_task_id": "restart-checked-charge",
        "new_remote_workdir": "/scratch/project/calculations/restart_checked_charge_01",
        "execute": True,
    }
    from project_layout import recovery_paths

    destination = Path(recovery_paths(args, request)["workdir"])
    missing = project_vasp.recover_remote_geometry(request, args, record, executor)
    assert missing["blockers"] == ["missing_incar_parameter_reasons"]
    assert missing["missing_incar_parameter_reasons"] == ["IBRION", "NSW"]
    assert not destination.exists()
    assert staged == []

    result = project_vasp.recover_remote_geometry(
        request
        | {
            "parameter_reasons": {
                "IBRION": "保留父任务的结构优化算法以继续该氢原子弛豫。",
                "NSW": "延用父任务的上限以允许继续优化已核验的结构。",
            }
        },
        args,
        record,
        executor,
    )
    assert result["status"] == "staged", result
    incar = (destination / "INCAR").read_text(encoding="utf-8")
    assert "ICHARG = 1  # 从已校验的 CHGCAR 读取初始电荷密度。" in incar
    assert "NSW = 800  # 延用父任务的上限" in incar


def test_final_geometry_recovery_executes_remote_script_and_records_receipt(project, monkeypatch):
    import json

    import project_tasks
    import project_vasp

    _, source, _ = project
    new_task_id = "submission_case-1-geometry-v1"
    new_remote_workdir = f"{source['remote_root']}/calculations/{new_task_id}_01"
    request = {
        **source,
        "local_bundle_dir": str(Path(source["project_root"]) / "parent"),
        "input_paths": [str(Path(source["project_root"]) / "parent/POSCAR")],
        "job_name": "parent",
        "recovery_mode": "final_geometry",
        "new_task_id": new_task_id,
        "new_remote_workdir": new_remote_workdir,
        "execute": True,
    }
    record = {"task_id": source["task_id"], "scheduler_terminal_confirmed": True}
    receipt = {
        "status": "prepared",
        "task_id": new_task_id,
        "remote_workdir": new_remote_workdir,
        "execution_location": "remote_target",
        "readback_verified": True,
        "source_contcar_sha256": "a" * 64,
        "potcar": {"action": "reused_parent", "sha256": "b" * 64, "content_redacted": True},
    }
    execution_calls = []

    def fake_executor(**kwargs):
        execution_calls.append(kwargs)
        return {
            "status": "completed",
            "stdout": json.dumps(receipt),
            "exit_code": 0,
            "execution_location": "remote_target",
        }

    def fake_mutation(arguments, executor, script, *, paths, action):
        assert paths == [source["remote_workdir"], new_remote_workdir]
        assert action == "prepare_vasp_inputs"
        return executor(
            target=arguments["target"],
            remote_command="bash -lc " + project_vasp.quote_linux(script),
            timeout_seconds=120,
            tool_id=action,
            side_effect_level="P4_remote_write",
            expected_outputs=[],
        )

    def save(arguments, **kwargs):
        assert not {"local_bundle_dir", "input_paths", "job_name"} & arguments.keys()
        return "chem-task://test/recovered"

    monkeypatch.setattr(project_vasp, "mutation", fake_mutation)
    monkeypatch.setattr(project_tasks, "save_task_event", save)

    result = project_vasp.recover_remote_geometry(request, source, record, fake_executor)

    assert result["status"] == "prepared", result
    assert result["execution_location"] == "remote_target"
    assert result["readback_verified"] is True
    assert result["potcar"]["action"] == "reused_parent"
    assert result["task_record_ref"] == "chem-task://test/recovered"
    assert len(execution_calls) == 1
    assert execution_calls[0]["tool_id"] == "prepare_vasp_inputs"
    remote_script = shlex.split(execution_calls[0]["remote_command"])[-1]
    assert "def recover_on_cluster(config)" in remote_script
    assert "CONTCAR" in remote_script
    assert not list((Path(source["project_root"]) / "03_计算").glob("*geometry*"))


def test_remote_recovery_restores_child_inputs_without_rebinding_parent(monkeypatch):
    from chem_compute_ops import project_task_store as tasks

    remote = "/isolated/calculations/child_01"
    hashes = {name: str(i) * 64 for i, name in enumerate(("INCAR", "KPOINTS", "POSCAR", "POTCAR"))}
    context = dict(engine="vasp", backend="remote", workdir="/local/child_01",
                   remote_workdir=remote, local_bundle_dir="/local/parent_01",
                   input_paths=["/local/parent_01/POSCAR"], job_name="parent")
    receipt = dict(status="prepared", task_id="child", execution_location="remote_target",
                   readback_verified=True, remote_workdir=remote)
    record = dict(context=context, task_id="child", operation_results={"recover_inputs": receipt},
                  lineage=dict(recovery_mode="final_geometry", recovery_report={"child_sha256": hashes}),
                  input_identity={name: {"sha256": digest} for name, digest in hashes.items()})
    monkeypatch.setattr(tasks, "latest_task", lambda args: record)
    args, _ = tasks.hydrate_task({"task_id": "child", "job_name": "chosen"})
    assert args["job_name"] == "chosen"
    assert "input_paths" not in args and "local_bundle_dir" not in args
    assert args["expected_remote_hashes"] == hashes
    assert args["remote_input_sources"] == {name: remote + "/" + name for name in hashes}
    assert context["job_name"] == "parent"
    with pytest.raises(ValueError, match="task_context_conflict"):
        tasks.hydrate_task({"task_id": "child", "expected_remote_hashes": {}})
    for change in ({"job_ids": ["12"]}, {"submission_uncertain": True},
                   {"preparation_plan": {"script_sha256": "f"*64}}, {"lineage": {}}):
        assert tasks._restored_context({**record, **change}) == context
    record["input_identity"]["POSCAR"]["sha256"] = "a" * 64
    with pytest.raises(ValueError, match="recovery_input_identity_mismatch"):
        tasks.hydrate_task({"task_id": "child"})


@pytest.mark.parametrize(("extra", "budget", "expected"), [
    ({"max_concurrent_nodes": 1}, "", 1),
    ({}, "; max_project_nodes=8", 8),
    ({}, "", None),
])
def test_project_concurrency_limit_comes_from_lease_not_call(project, extra, budget, expected):
    from servers.authorization import (
        authorization_create_project_lease,
        issue_project_operation_ticket,
        validate_authorization_ticket_scope,
        validate_project_lease_scope,
    )

    _, args, _ = project
    lease = authorization_create_project_lease(
        {
            **args,
            "resource_budget": "nodes<=2; ntasks<=104" + budget,
            "walltime_budget": "01:00:00",
            **extra,
            "ttl_seconds": 600,
        }
    )
    derived = issue_project_operation_ticket(
        {**args, "project_lease_path": lease["lease_path"], "max_concurrent_nodes": 99},
        action="submit_canonical_vasp_task",
        engine="vasp",
        operation="submit",
        target=args["target"],
        remote_paths=[args["remote_workdir"]],
    )
    from servers.authorization import project_authorization_scope

    with project_authorization_scope(args["project_root"]):
        direct = validate_project_lease_scope(
            {**args, "project_lease_path": lease["lease_path"], "max_concurrent_nodes": 99},
            target=args["target"], engine="vasp", operation="submit",
            remote_paths=[args["remote_workdir"]], resources=args["resources"],
        )
        assert direct["status"] == "authorized", direct
        assert direct["resource_limits"]["max_concurrent_nodes"] == expected
        checked = validate_authorization_ticket_scope(
            ticket_path=derived["ticket_path"],
            command_candidates=["submit_canonical_vasp_task"],
            target=args["target"],
            remote_paths=[args["remote_workdir"]],
            resources=args["resources"],
        )
    assert checked["status"] == "authorized", checked
    assert checked["resource_limits"]["max_concurrent_nodes"] == expected
