"""Slurm RealMemory is a hard per-host limit even when queueing is allowed."""
import json
import os
import sys

import pytest
import test_gaussian_manifest_review
import test_vasp_submission
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    skill_example,
    start_mcp_server,
    vasp_submit_preflight_refs,
    write_completed_vasp_task,
    write_minimal_vasp_input_set,
)
from jsonschema import validate
from test_vasp_cpu_availability import node, strategy

manifest = test_gaussian_manifest_review.manifest
preview = test_gaussian_manifest_review.preview
submission_case = test_vasp_submission.submission_case


def host(name="test", memory=1):
    return dict(node(name, 64, 64, "idle"), cpu_state="0/64/0/64", slurm_real_memory_mib=memory)


def choose(engine, rows, **resources):
    if engine == "vasp":
        return strategy(rows, **resources)
    return load_mcp_module("mcp_gaussian_resources").select_gaussian_submit_node(
        dict(authorized_nodes=[row["node"] for row in rows],
             resources={"cpus_per_task": 8, **resources}, queue_allowed=True),
        backend="remote", family="sp", target="test", scheduler_snapshot=(rows, [], {}),
    )


def test_gaussian_partition_evidence_and_snapshot_completeness():
    legacy = host("a", 10000)
    for key in ("eligible_partitions", "partitions", "partition_evidence"):
        legacy.pop(key, None)
    empty = dict(legacy, partitions=["compute"], eligible_partitions=[])
    known = dict(legacy, node="z", eligible_partitions=["compute"])
    assert choose("gaussian", [empty], partition="compute")["status"] == "blocked"
    assert choose("gaussian", [legacy, empty])["status"] == "blocked"
    assert choose("gaussian", [legacy], partition="compute")["node"] == "a"
    result = choose("gaussian", [legacy, known], partition="compute")
    assert result["node"] == "z"
    assert [r["partition_evidence"] for r in result["candidates"]] == ["observed", "unknown"]
    result = load_mcp_module("mcp_gaussian_resources").select_gaussian_submit_node(
        dict(authorized_nodes=["z"], resources={"cpus_per_task": 8}, queue_allowed=True),
        backend="remote", family="sp", target="test",
        scheduler_snapshot=([known], [], {"node_complete": False}),
    )
    assert result["blockers"] == ["scheduler_observation_failed"]


@pytest.mark.parametrize("engine", ["vasp", "gaussian"])
@pytest.mark.parametrize("resources", [{"mem": "1024M"}, {"mem_per_cpu": "128M"}])
def test_rejects_oversize_with_spare_cpus(engine, resources):
    for limit in (1, 1023):
        result = choose(engine, [host(memory=limit)], **resources)
        assert result["status"] == "blocked"
        assert "node_memory_request_exceeds_real_memory" in result["blockers"]
    assert choose(engine, [host(memory=1024)], **resources)["node"] == "test"


@pytest.mark.parametrize("engine", ["vasp", "gaussian"])
def test_capacity_is_not_free_memory_or_unknown(engine):
    small = dict(host("a"), FreeMem=100000)
    unknown = host("b", None)
    sufficient = dict(host("c", 1024), FreeMem=0)
    result = choose(engine, [small, unknown, sufficient], mem="1G")
    assert result["node"] == "c"
    assert result["memory_capacity"] == "within_capacity"
    assert result["requested_memory_mib_per_node"] == 1024
    assert result["memory_rejections"]["a"]["slurm_real_memory_mib"] == 1
    assert choose(engine, [unknown], mem="1G")["memory_capacity"] == "unknown"
    assert choose(engine, [small])["memory_capacity"] == "not_requested"
    assert choose(engine, [small], mem="1025K")["status"] == "blocked"
    assert choose(engine, [small], mem="1K", memory="2K")["status"] == "blocked"
    assert choose(engine, [small], mem="1M", mem_per_cpu="1M")["status"] == "blocked"


def test_gaussian_per_allocated_cpu_and_pinned_queue():
    rows = [host("a", 512), dict(host("b", 1024), state="alloc", schedulable_idle_cpus=0)]
    result = choose("gaussian", rows, nprocshared=2, mem_per_cpu="128M")
    assert result["node"] == "b" and result["pending_submission"]
    assert result["requested_memory_mib_per_node"] == 1024
    assert choose("gaussian", rows, nodelist="a", mem="1G")["status"] == "blocked"
    assert choose("gaussian", rows, nodelist="unlisted", mem="1G")["status"] == "blocked"
    assert choose("gaussian", rows, nodes=2)["status"] == "blocked"
    assert choose("gaussian", rows, ntasks=2)["status"] == "blocked"


def test_vasp_node_count_and_template_memory_are_hard_constraints(submission_case, monkeypatch):
    rows = [host("a", 1), host("b", 1024)]
    assert strategy(rows, ntasks=7, nodes=2, cpus_per_task=2, mem_per_cpu="128M")["status"] == "blocked"
    module, args, _, _ = submission_case
    monkeypatch.setattr(module.vasp, "collect_vasp_scheduler_snapshot", lambda *a: (rows, [], {}))
    args["resources"].update(mem_per_cpu="256M", cpus_per_task=2)
    prepared = module.submit_vasp_job(args, plan_only=True)
    assert prepared["eligible_nodes"] == prepared["selected_nodes"] == ["b"]
    assert "#SBATCH --mem=1024M" in prepared["slurm_script"]
    assert "#SBATCH --cpus-per-task=2" in prepared["slurm_script"]
    assert prepared["selected_node_memory"]["b"]["memory_capacity"] == "within_capacity"
    rows.reverse()
    rows[0]["slurm_real_memory_mib"] = 1
    rows[1]["slurm_real_memory_mib"] = 1024
    blocked = module.submit_vasp_job(args, plan_only=True, expected_plan=prepared)
    assert "prepared_nodes_no_longer_eligible" in blocked["blockers"]


def test_manifest_cpu_and_memory_are_checked_without_idle_filter(preview, tmp_path):
    path = tmp_path / "manifest.json"
    task, = json.loads(path.read_text())["tasks"]
    tasks = [
        dict(task, remote_dir="/isolated/a", mem_per_cpu="256M", cpus_per_task=2),
        dict(task, remote_dir="/isolated/b", mem="512M", memory="1G"),
        dict(task, remote_dir="/isolated/c", cpus_per_task=4),
        dict(task, remote_dir="/isolated/d", mem_per_cpu="128M"),
    ]
    path.write_text(json.dumps({"tasks": tasks}))
    rows = [dict(host("gpu-02", 512), state="allocated", schedulable_idle_cpus=0)]
    options = dict(fixture_node_stdout="fixture", nodes=dict(status="ok", parse_status="valid", nodes=rows))
    good, conflict, cpus, small = preview(**options)["submissions"]
    assert good["status"] == "planned"
    assert good["resource_contract"]["memory_capacity"] == "within_capacity"
    assert good["resource_contract"]["cpu_availability"] == "queue_required"
    assert "#SBATCH --mem=512M" in good["slurm_script"]
    assert "conflicting_memory_aliases" in conflict["blockers"]
    assert "link0_cpu_mismatch" in cpus["blockers"]
    assert "link0_memory_mismatch" in small["blockers"]
    rows[0]["slurm_real_memory_mib"] = 1
    blocked = preview(**options)["submissions"][0]
    assert "node_memory_request_exceeds_real_memory" in blocked["blockers"]
    assert not blocked["slurm_script"]


def test_pinned_manifest_reuses_one_snapshot_before_staging(manifest, tmp_path, monkeypatch):
    module = load_mcp_module("servers.gaussian_batch_tools")
    remote = load_mcp_module("servers.remote_cluster")
    monkeypatch.setenv("CHEM_REMOTE_PROJECT_ROOT", "/isolated")
    calls, stages = [], []
    path = tmp_path / "manifest.json"
    task, = json.loads(path.read_text())["tasks"]
    path.write_text(json.dumps({"tasks": [
        dict(task, node="small"), dict(task, node="large", remote_dir="/isolated/other"),
    ]}))

    def read(args):
        calls.append(args["full_node_only"])
        return dict(status="ok", parse_status="valid", nodes=[host("small"), host("large", 512)])

    def stage(**kwargs):
        stages.append(kwargs["task"]["remote_dir"])
        return dict(status="submitted", job_id="100")

    monkeypatch.setattr(remote, "remote_node_status", read)
    monkeypatch.setattr(module, "stage_and_submit_gaussian_manifest_task", stage)
    result = module.remote_submit_gaussian_batch_from_manifest(dict(manifest, dry_run=False))
    assert calls == [False] and stages == ["/isolated/other"]
    assert result["submissions"][1]["job_id"] == "100"
    assert "node_memory_request_exceeds_real_memory" in result["submissions"][0]["blockers"]


@pytest.mark.parametrize("engine", ["vasp", "gaussian"])
def test_submission_capacity_skill_previews_through_stdio(tmp_path, engine):
    vasp = engine == "vasp"
    request = skill_example(
        f"chem-{engine}-real-compute-runbook",
        "preflight_vasp_submission_strategy" if vasp else "remote_submit_canonical_gaussian_task",
        case="cpu_availability" if vasp else "cpu_preview",
    )
    args = request["arguments"]
    assert args["backend"] == "local"
    if vasp:
        parent, work = tmp_path / "relax_parent", tmp_path / "static_child"
        write_completed_vasp_task(parent, task_family="relax", logical_task_id="relax_parent")
        write_minimal_vasp_input_set(work)
        (work / "INCAR").write_text("ENCUT=400\nEDIFF=1E-5\nNSW=0\n")
        args.update(
            task_family="static", logical_task_id=work.name, campaign_root=str(tmp_path),
            parent_workdir=str(parent), parent_accepted=True,
            **vasp_submit_preflight_refs("static-child", workdir=work, task_family="static"),
        )
    else:
        assert args["dry_run"]
        work = tmp_path / "water_opt_freq"
        work.mkdir()
        (work / "water.gjf").write_text(
            test_gaussian_manifest_review.INPUT.replace("%nprocshared=2", "%nprocshared=1")
        )
        ticket = tmp_path / "ticket.yaml"
        ticket.write_text("purpose: local preview\n")
        args["authorization_ticket_path"] = str(ticket)
    args["workdir"] = str(work)
    args["authorized_nodes"] = ["node-a"]
    args["resources"]["mem"] = "1024M"
    with start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        "CHEM_COMPUTE_AUTHORIZATION_TICKET_ROOT": str(tmp_path),
    }) as process:
        initialize_mcp(process)
        query = dict(server=request["server"], tool=request["tool"], detail="full")
        schema = call_mcp_tool(process, "chem_compute_list_tools", query, 2)["tools"][0]["inputSchema"]

        def run(index):
            validate(args, schema)
            return call_mcp_tool(process, "chem_compute_call_tool", request, index)["result"]

        for i, limit in enumerate((1, 1024), 3):
            args["fixture_sinfo_stdout"] = (
                "node-a|idle|64|0/64/0/64|short|none\n__CHEM_NODE_CPU__\n"
                f"NodeName=node-a CPUAlloc=0 CPUTot=64 CPUEfctv=64 RealMemory={limit} FreeMem=50000"
            )
            result = run(i)
            selected = result["node_strategy"]
            if limit == 1:
                assert "node_memory_request_exceeds_real_memory" in selected["blockers"]
                assert not selected.get("node")
                assert not result["can_submit"] if vasp else result["status"] == "BLOCK"
            else:
                assert selected["node"] == "node-a"
                assert selected["memory_capacity"] == "within_capacity"
                assert result["can_submit"] if vasp else result["status"] == "dry_run"
        if not vasp:
            args["resources"].pop("mem")
            args["resources"].update(cpus_per_task=2, mem_per_cpu="255M")
            result = run(5)
            assert "link0_mem_exceeds_slurm_mem" in result["link0_check"]["blockers"]
            args["resources"]["mem_per_cpu"] = "256M"
            result = run(6)
            assert result["status"] == "dry_run"
            assert "--mem-per-cpu=256M" in result["submission"]["command_preview"]
            assert result["node_strategy"]["requested_memory_mib_per_node"] == 512
        for seq, path in enumerate((f"{work.parent}/./{work.name}//.", f"{work}1"), 7):
            args["fixture_squeue_stdout"] = f"42|short|other|owner|RUNNING|1:00|1|node-b|{path}|none"
            result = run(seq)
            conflict = result["active_job_conflict" if vasp else "active_conflict"]
            if seq == 7:
                assert conflict["status"] == "BLOCK"
                assert not result["can_submit"] if vasp else result["status"] == "BLOCK"
            else:
                assert conflict["status"] == "PASS"
                assert result["can_submit"] if vasp else result["status"] == "dry_run"
    assert not list(work.glob("*.sbatch"))


def test_effective_memory_reaches_authorization_before_dispatch(submission_case, monkeypatch):
    module, args, _, _ = submission_case
    args["dry_run"] = False
    monkeypatch.setattr(module, "submit_job_script", lambda **kw: pytest.fail("unexpected dispatch"))
    args["resources"].update(cpus_per_task=2, mem_per_cpu="256M")
    observed = []

    def deny(arguments, **kwargs):
        observed.append(arguments["resources"])
        return {"status": "denied", "blockers": ["test-stop"]}

    monkeypatch.setattr(module.vasp, "validate_vasp_mutation_authorization", deny)
    assert module.submit_vasp_job(args)["blockers"] == ["test-stop"]
    assert observed[0]["ntasks"] == 4 and observed[0]["mem"] == "1024M"
    gaussian = load_mcp_module("mcp_gaussian_submission")
    monkeypatch.setattr(gaussian, "validate_gaussian_authorization", deny)
    resources = dict(ntasks=1, slurm_allocated_cpus=4, gaussian_nprocshared=2, mem_per_cpu="256M")
    result = gaussian.remote_submit_canonical_gaussian_task(
        dict(workdir="/isolated", project_lease_path="fixture", project_operation="submit", resources=resources)
    )
    assert result["status"] == "BLOCK" and result["authorization"]["blockers"] == ["test-stop"]
    assert observed[1]["ntasks"] == 4 and float(observed[1]["mem"].removesuffix("M")) == 1024
    assert resources["ntasks"] == 1 and "mem" not in resources


@pytest.mark.parametrize("state", ["SUSPENDED", "PREEMPTED", "REQUEUED", "PD", "UNKNOWN", "COMPLETED"])
def test_same_workdir_cannot_retry_while_allocation_may_resume(state):
    jobs = [dict(job_id="33", workdir="/isolated", state=state)]
    snapshot = ([], jobs, {"status": "fixture"})
    gaussian = load_mcp_module("mcp_gaussian_resources")
    vasp = load_mcp_module("servers.vasp_submission_nodes")
    options = dict(backend="remote", target="test", scheduler_snapshot=snapshot)
    for response in (
        gaussian.gaussian_active_workdir_conflict({}, resolved_workdir="/isolated", **options),
        vasp.vasp_active_submit_conflict({}, workdir="/isolated", logical_task_id="water", **options),
    ):
        assert (response["status"] == "PASS") == (state == "COMPLETED")


@pytest.mark.parametrize("failure", ["timed_out", "stderr_truncated", "disconnect", "missing"])
def test_uncertain_gaussian_dispatch_is_not_replayed(failure, monkeypatch):
    module = load_mcp_module("mcp_gaussian_submission")
    calls = []

    def send(**kwargs):
        calls.append(kwargs["tool_id"])
        if failure == "disconnect":
            raise ConnectionResetError()
        if failure == "missing":
            return None
        return {"status": "completed", "exit_code": 0, "stdout": "Submitted batch job 123", failure: True}

    monkeypatch.setattr(module, "run_remote_process", send)
    monkeypatch.setattr(module, "validate_gaussian_authorization", lambda *a, **kw: {"status": "authorized"})
    monkeypatch.setattr(module, "resolve_remote_shell_path",
                        lambda *a, **kw: {"status": "completed", "path": "/isolated"})
    result = module.remote_submit_gaussian_slurm(dict(workdir="/isolated", input_file="water.gjf"))
    assert len(calls) == 1
    assert result["status"] == "REVIEW" and not result.get("job_id")
    assert result["submission_uncertain"] and not result["resubmission_permitted"]


@pytest.mark.parametrize("fault", ["stdout_truncated", "stderr_truncated", "timed_out", "failure_class"])
def test_incomplete_gaussian_staging_cannot_reach_dispatch(tmp_path, monkeypatch, fault):
    source = tmp_path / "water.gjf"
    source.write_text(test_gaussian_manifest_review.INPUT)
    batch = load_mcp_module("servers.gaussian_batch_tools")
    monkeypatch.setenv("CHEM_REMOTE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(batch, "run_remote_process",
                        lambda **kwargs: {"status": "completed", "exit_code": 0, fault: True})
    monkeypatch.setattr(batch, "submit_job_script", lambda **kwargs: pytest.fail("unexpected dispatch"))
    result = batch.stage_and_submit_gaussian_manifest_task(
        target="fixture", task={"remote_dir": str(tmp_path / "remote")}, local_dir=tmp_path,
        input_file=source, script_text="#!/bin/bash", timeout_seconds=1,
    )
    assert result["blockers"] == ["gaussian_staging_failed_check_existing_workdir"]


def test_adapted_resources_match_scheduler_and_link0_without_changing_paths():
    gaussian = load_mcp_module("mcp_gaussian_resources")
    resources = gaussian.gaussian_node_resource_catalog({"52": {"mem": "100GB"}})["52"]
    original = {
        "resources": dict(ntasks=1, nodes=1, slurm_allocated_cpus=104, gaussian_nprocshared=64,
                          mem_per_cpu="2G", partition="104cores"),
        "gjf_text": "%chk=104cores.chk\n%mem=240GB\n%nprocshared=64\n#p HF/STO-3G SP\n",
        "script": "#SBATCH --mem-per-cpu=2G\n#SBATCH --cpus-per-task=104\n#SBATCH --partition=104cores\n",
        "workdir": "/project/104cores/water",
    }
    adapted = gaussian.adapt_gaussian_resource_payload(original, resources)
    assert adapted["workdir"] == original["workdir"]
    assert adapted["gjf_text"].startswith("%chk=104cores.chk\n%mem=100GB\n%nprocshared=52\n")
    assert adapted["script"] == "#SBATCH --mem=100GB\n#SBATCH --cpus-per-task=52\n#SBATCH --partition=52cores\n"
    assert gaussian.validate_gaussian_resource_contract(adapted["resources"])["status"] == "PASS"
    assert adapted["resources"]["ntasks"] == 1
    assert adapted["resources"]["slurm_allocated_cpus"] == 52
    assert original["resources"]["mem_per_cpu"] == "2G"


def test_jobsub_uses_effective_template_memory(submission_case, monkeypatch):
    module, args, _, _ = submission_case
    rows = [host("small", 1), host("large", 1024)]
    monkeypatch.setattr(module.vasp, "collect_vasp_scheduler_snapshot", lambda *a: (rows, [], {}))
    monkeypatch.setattr(module, "resolve_jobsub_profile", lambda *a: {"variant": "std"})
    monkeypatch.setattr(module, "plan_jobsub_submission", lambda *a, **kw: {
        "resources": {**kw["resources"], "cpus_per_task": 2, "mem": "1G"},
        "template_resources": {"cpus_per_task": 2, "mem": "1G"},
        "slurm_script": "#!/bin/bash\n#SBATCH --mem=1G\nvasp_std\n",
        "profile": a[0], "sbatch_options": [], "generation_argv": [],
    })
    plan = module.submit_vasp_job(args, plan_only=True)
    assert plan["eligible_nodes"] == ["large"]
    rows.pop()
    blocked = module.submit_vasp_job(args, plan_only=True)
    assert "node_memory_request_exceeds_real_memory" in blocked["blockers"]


def test_manifest_nested_allocations_do_not_override_explicit_scope(preview, tmp_path):
    path = tmp_path / "manifest.json"
    task, = json.loads(path.read_text())["tasks"]
    resources = dict(slurm_allocated_cpus=4, gaussian_nprocshared=2, mem_per_cpu="128M",
                     exclusive=False, nodelist="gpu-02", partition="short")
    path.write_text(json.dumps({"tasks": [
        dict(task, remote_dir="/isolated/a", resources=resources),
        dict(task, remote_dir="/isolated/b", resources=dict(resources, nodelist="gpu-03")),
        dict(task, remote_dir="/isolated/c", resources=resources, mem="512M"),
        dict(task, remote_dir="/isolated/d", resources=resources, partition="other"),
    ]}))
    accepted, node_mismatch, memory_mismatch, partition_mismatch = preview()["submissions"]
    assert accepted["status"] == "planned"
    assert accepted["resource_contract"]["cpus_per_task"] == 4
    assert accepted["resource_contract"]["nprocshared"] == 2
    assert "#SBATCH --mem=512M" in accepted["slurm_script"]
    assert "#SBATCH --cpus-per-task=4" in accepted["slurm_script"]
    assert "#SBATCH --exclusive" not in accepted["slurm_script"]
    assert "conflicting_node_aliases" in node_mismatch["blockers"]
    assert "conflicting_memory_modes" in memory_mismatch["blockers"]
    assert "conflicting_manifest_resources" in partition_mismatch["blockers"]
    assert not any(row["slurm_script"] for row in (node_mismatch, memory_mismatch, partition_mismatch))


def test_memory_eligible_nodes_must_share_a_partition(submission_case, monkeypatch):
    rows = [host("a", 512), dict(host("b", 512), eligible_partitions=["long"]), host("c", 1)]
    options = dict(partition="short,long", nodes=2, ntasks=4, mem="512M")
    module, args, _, _ = submission_case
    args["resources"].update(options)
    monkeypatch.setattr(module.vasp, "collect_vasp_scheduler_snapshot", lambda *a: (rows, [], {}))
    assert strategy(rows, **options)["status"] == "blocked"
    assert module.submit_vasp_job(args, plan_only=True)["status"] == "BLOCK"
    rows[-1]["slurm_real_memory_mib"] = 512
    assert strategy(rows, **options)["partition"] == "short"
    planned = module.submit_vasp_job(args, plan_only=True)
    assert planned["selected_nodes"] == ["a", "c"]
    assert planned["status"] == "planned"
    rows[0]["eligible_partitions"] = ["long"]
    blocked = module.submit_vasp_job(args, plan_only=True, expected_plan=planned)
    assert "prepared_nodes_no_longer_eligible" in blocked["blockers"]


@pytest.mark.parametrize("fault", [dict(timed_out=True), dict(exit_code=1), dict(stdout_truncated=True)])
def test_incomplete_capacity_snapshot_does_not_justify_new_work(fault, submission_case, monkeypatch):
    snapshot = ([host(memory=1024)], [], {"node_status": {"status": "completed", **fault}})
    args = dict(resources={"mem": "1024M"}, authorized_nodes=["test"])
    for module, select in (
        ("servers.vasp_submission_nodes", "select_vasp_submit_node"),
        ("mcp_gaussian_resources", "select_gaussian_submit_node"),
    ):
        result = getattr(load_mcp_module(module), select)(
            args, backend="remote", target="test", family="sp", scheduler_snapshot=snapshot,
        )
        assert result["blockers"] == ["scheduler_observation_failed"]
    module, args, _, _ = submission_case
    monkeypatch.setattr(module.vasp, "collect_vasp_scheduler_snapshot", lambda *a: snapshot)
    assert "scheduler_observation_failed" in module.submit_vasp_job(args, plan_only=True)["blockers"]


def test_explicit_queue_cannot_hide_unreadable_scheduler_rows():
    gaussian = load_mcp_module("mcp_gaussian_resources")
    vasp = load_mcp_module("servers.vasp_submission_nodes")
    args = dict(authorized_nodes=["test"], queue_allowed=True, fixture_sinfo_stdout="MALFORMED",
                resources={"cpus_per_task": 2, "mem": "1G"})
    for select in (gaussian.select_gaussian_submit_node, vasp.select_vasp_submit_node):
        result = select(args, backend="local", target="fixture", family="sp")
        assert result["status"] == "blocked"
        assert "scheduler_observation_failed" in result["blockers"]
    args.update(fixture_sinfo_stdout="test|idle|8|0/8/0/8|short|none", fixture_squeue_stdout="MALFORMED")
    checks = [
        gaussian.gaussian_active_workdir_conflict(args, backend="local", target="fixture", resolved_workdir="/w"),
        vasp.vasp_active_submit_conflict(args, backend="local", target="fixture", workdir="/w", logical_task_id="x"),
    ]
    assert all("queue_snapshot_unavailable" in check["blockers"] for check in checks)


@pytest.mark.parametrize("fault", [None, "stdout_truncated", "timed_out", "nonzero", "disconnect", "missing"])
def test_native_per_cpu_template_is_bound_to_final_allocation(fault):
    jobsub = load_mcp_module("cluster_jobsub")
    script = "#!/bin/bash\n#SBATCH -N 1 -n 4 -c 2 --mem-per-cpu=128M\ntrue\n"

    def preview(**kwargs):
        if fault == "disconnect":
            raise ConnectionResetError
        if fault == "missing":
            return None
        return {"status": "completed", "exit_code": 1 if fault == "nonzero" else 0,
                "stdout": script, str(fault): True}

    def plan(**overrides):
        return jobsub.plan_jobsub_submission(
            dict(software="vasp", version="fixture", variant="std"), target="fixture", family="relax", job_name="simple",
            resources=overrides, excluded_nodes=[], timeout_seconds=10, executor=preview,
        )

    result = plan(cpus_per_task=3)
    if fault:
        assert result["blockers"] == ["jobsub_preview_failed"]
        return
    assert result["resources"]["mem"] == "1536M"
    assert result["template_resources"]["mem_per_cpu"] == "128M"
    assert result["slurm_script"] == script
    assert "--cpus-per-task=3" in result["sbatch_options"]
    assert all(not opt.startswith("--mem") for opt in result["sbatch_options"])
    assert plan(mem="1G")["blockers"] == ["conflicting_memory_modes"]


def test_effective_template_allocation_rechecks_legacy_ticket(submission_case, monkeypatch):
    module, args, _, _ = submission_case
    args.update(dry_run=False)
    received = []

    def check(arguments, **kwargs):
        received.append(dict(arguments["resources"]))
        if len(received) == 1:
            return {"status": "authorized"}
        return {"status": "denied", "blockers": ["authorization_resource_budget_exceeded"]}

    monkeypatch.setattr(module.vasp, "validate_vasp_mutation_authorization", check)
    monkeypatch.setattr(module, "resolve_jobsub_profile", lambda *a: dict(variant="std"))
    monkeypatch.setattr(module, "plan_jobsub_submission", lambda *a, **kw: {
        "resources": {**kw["resources"], "cpus_per_task": 3, "mem": "768M"},
        "template_resources": {"cpus_per_task": 3, "mem_per_cpu": "128M"},
        "slurm_script": "#!/bin/bash\n#SBATCH --mem-per-cpu=128M\nvasp_std\n",
        "profile": a[0], "sbatch_options": [], "generation_argv": [],
    })
    result = module.submit_vasp_job(args, plan_only=True)
    assert result["blockers"] == ["authorization_resource_budget_exceeded"]
    assert len(received) == 2 and received[-1]["ntasks"] == 6 and received[-1]["mem"] == "768M"


@pytest.mark.skipif(os.name == "nt", reason="POSIX fixture client")
def test_jobsub_and_batch_resource_projection_through_stdio(manifest, tmp_path):
    client = tmp_path / "ssh"
    client.write_text(f"#!{sys.executable}\n" + """
from pathlib import Path
import sys
cmd = sys.argv[-1]
if "jobsub" in cmd and "--dry-run" in cmd:
    print("#!/bin/bash\\n#SBATCH -N 1 -n 4 -c 2 --mem-per-cpu=128M\\ntrue")
elif "sinfo" in cmd:
    print("gpu-02|idle|64|0/64/0/64|short|none\\n__CHEM_NODE_CPU__")
    print("NodeName=gpu-02 CPUAlloc=0 CPUTot=64 CPUEfctv=64 RealMemory=" + Path(__file__).with_name("capacity").read_text())
else:
    sys.exit(4)
""")
    client.chmod(0o700)
    path = tmp_path / "manifest.json"
    task, = json.loads(path.read_text())["tasks"]
    task["resources"] = dict(slurm_allocated_cpus=4, gaussian_nprocshared=2, mem_per_cpu="128M")
    path.write_text(json.dumps({"tasks": [task]}))
    with start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
        "CHEM_COMPUTE_COMMAND_SSH": str(client), "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        "CHEM_REMOTE_PROJECT_ROOT": "/isolated",
    }) as proc:
        initialize_mcp(proc)

        def call(request, seq):
            query = dict(server=request["server"], tool=request["tool"], detail="full")
            schema = call_mcp_tool(proc, "chem_compute_list_tools", query, seq)["tools"][0]["inputSchema"]
            validate(request["arguments"], schema)
            return call_mcp_tool(proc, "chem_compute_call_tool", request, seq + 1)["result"]

        request = dict(server="remote-cluster", tool="remote_jobsub", arguments=dict(
            target="fixture.invalid", action="preview", job_name="fixture", resources=dict(cpus_per_task=3),
            jobsub=dict(software="vasp", version="fixture", variant="std"),
        ))
        preview = call(request, 2)
        assert preview["resources"]["mem"] == "1536M"
        assert preview["status"] == "preview" and not preview["submission_performed"]
        request["arguments"]["resources"]["mem"] = "1G"
        assert "conflicting_memory_modes" in call(request, 4)["blockers"]
        example = skill_example("chem-gaussian-real-compute-runbook", "remote_submit_gaussian_batch_from_manifest",
                                case="manifest_preview")
        example["arguments"].update(manifest, only_idle_nodes=True)
        assert example["arguments"]["dry_run"]
        for i, limit in enumerate((1, 512), 3):
            (tmp_path / "capacity").write_text(str(limit))
            row, = call(example, i * 2)["submissions"]
            assert row["resource_contract"]["requested_memory_mib_per_node"] == 512
            if limit == 1:
                assert "node_memory_request_exceeds_real_memory" in row["blockers"]
                assert row["status"] == "BLOCK" and not row["slurm_script"]
            else:
                assert row["status"] == "planned"
                assert "#SBATCH --mem=512M" in row["slurm_script"]
                assert "#SBATCH --cpus-per-task=4" in row["slurm_script"]
    assert not list(tmp_path.glob("*.sbatch"))


@pytest.mark.parametrize("issue", [
    "locale", "failure", "mixed", "truncated", "partial", "down", "conflict", "timeout", "nonzero",
])
def test_batch_snapshot_warnings_never_reclassify_failed_or_unusable_nodes(preview, issue):
    row = dict(host("gpu-02", 1024), state=issue if issue in {"down", "conflict"} else "idle")
    warning = "\n".join(
        f"{shell}: warning: setlocale: LC_ALL: cannot change locale (en_US.UTF-8)"
        for shell in ("bash", "/bin/sh")
    )
    if issue == "mixed":
        warning += "\nsinfo: failure"
    snapshot = dict(
        status="warning", parse_status="partial" if issue == "partial" else "valid",
        nodes=[row], warnings=["sinfo: failed" if issue == "failure" else warning],
        execution=dict(status="completed", exit_code=0, stdout_truncated=issue == "truncated"),
    )
    if issue in {"timeout", "nonzero"}:
        snapshot.update(status="ok", warnings=[])
        snapshot["execution"].update(timed_out=issue == "timeout", exit_code=int(issue == "nonzero"))
    result = preview(nodes=snapshot, fixture_node_stdout="fixture")
    task, = result["submissions"]
    if issue == "locale":
        assert task["status"] == "planned"
        assert task["resource_contract"]["snapshot_warning"] == "locale"
    else:
        assert task["status"] == "BLOCK" and not task["slurm_script"]
