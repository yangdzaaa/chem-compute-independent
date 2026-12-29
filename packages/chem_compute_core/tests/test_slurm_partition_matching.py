"""A partition named by sinfo is not necessarily eligible for this request."""

import hashlib
import json
import os
import sys

import pytest
import test_gaussian_manifest_review
import test_gaussian_submission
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
from test_project_local_native import SUBMIT, _discover

manifest = test_gaussian_manifest_review.manifest
preview = test_gaussian_manifest_review.preview
submission_case = test_vasp_submission.submission_case
gaussian_case = test_gaussian_submission.submission_case


def host(name="n", **data):
    return dict(dict(node=name, cpus=32, state="idle", schedulable_idle_cpus=32,
                     slurm_real_memory_mib=32000), **data)


def select(rows, partition="compute", candidates=None, **resources):
    selector = load_mcp_module("servers.vasp_submission_nodes")
    if partition is not None:
        resources["partition"] = partition
    return selector.select_vasp_submit_node(
        dict(resources=dict({"ntasks": 2}, **resources), authorized_nodes=[r["node"] for r in rows],
             partition_candidates=candidates),
        backend="remote", target="test", family="static", scheduler_snapshot=(rows, [], {}),
    )


@pytest.mark.parametrize("partition", ["compute", "shared", "32cores", None])
def test_no_eligible_partition_forbids_cpu_fallback(partition):
    row = host(eligible_partitions=[], partitions=["compute"])
    assert select([row], partition)["status"] == "blocked"
    assert select([row], None, ["compute"])["status"] == "blocked"
    assert select([host(partitions=["compute"])])["partition"] == "compute"
    assert select([host(partitions=["compute"])], "shared")["status"] == "blocked"


def test_legacy_unknown_does_not_override_verified_partition_or_form_an_mpi_group():
    legacy = host("a")
    assert select([legacy])["partition"] == "compute"
    assert select([legacy], "shared")["status"] == "blocked"
    known = host("z", eligible_partitions=["shared"])
    assert select([legacy, known], "shared")["node"] == "z"
    assert select([legacy, known], "compute,shared", nodes=2)["status"] == "blocked"
    assert select([legacy, host("b")], nodes=2)["status"] == "blocked"


@pytest.mark.parametrize("conflict", [
    {"effective_cpus": 1}, {"slurm_real_memory_mib": 1}, {"schedulable_idle_cpus": 0},
    {"state": "down"}, {"eligible_partitions": []},
])
def test_duplicate_conflicts_never_bypass_caps_or_revive_partitions(conflict):
    row = host(eligible_partitions=["compute"], effective_cpus=32)
    rows = [row, dict(row, **conflict)]
    for order in (rows, rows[::-1]):
        assert select(order, mem="2G")["status"] == "blocked"


def test_repeated_rows_preserve_eligible_subset_and_physical_host_count():
    remote = load_mcp_module("servers.remote_cluster")
    source = host(partitions=["compute", "shared"], eligible_partitions=["shared"])
    merged, = remote.dedupe_sinfo_nodes([source, source])
    assert merged["eligible_partitions"] == ["shared"]
    assert select([merged])["status"] == "blocked"
    rows = [host(partitions=["compute"]), host(partitions=["shared"])]
    assert select(rows, "shared,compute")["partition"] == "shared,compute"
    assert select(rows, "shared,compute", nodes=2)["status"] == "blocked"
    assert len(select(rows, "shared,compute")["candidates"]) == 1


def test_plan_and_retry_obey_empty_eligibility(submission_case, monkeypatch):
    module, args, _, _ = submission_case
    rows = [host("a", partitions=["short"]), host("b", partitions=["short"])]
    monkeypatch.setattr(module.vasp, "collect_vasp_scheduler_snapshot", lambda *a: (rows, [], {}))
    args["resources"]["nodes"] = 2
    prepared = module.submit_vasp_job(args, plan_only=True)
    assert prepared["status"] == "planned"
    assert "#SBATCH --partition=short" in prepared["slurm_script"]
    rows[1]["eligible_partitions"] = []
    changed = module.submit_vasp_job(args, plan_only=True, expected_plan=prepared)
    assert "prepared_nodes_no_longer_eligible" in changed["blockers"]
    assert module.submit_vasp_job(args, plan_only=True)["status"] == "BLOCK"
    rows[1]["eligible_partitions"] = ["short"]
    assert module.submit_vasp_job(args, plan_only=True, expected_plan=prepared)["status"] == "planned"


@pytest.mark.parametrize("pinned", [True, False])
def test_manifest_partition_denial_never_renders_script(preview, tmp_path, pinned):
    path = tmp_path / "manifest.json"
    request = json.loads(path.read_text())
    if pinned:
        request["tasks"][0]["partition"] = "compute"
    path.write_text(json.dumps(request))
    row = host("gpu-02", eligible_partitions=[], partitions=["compute"])
    nodes = dict(status="ok", parse_status="valid", nodes=[row])
    rejected, = preview(nodes=nodes, only_idle_nodes=True)["submissions"]
    assert "node_partition_mismatch" in rejected["blockers"]
    assert not rejected["slurm_script"]
    row["eligible_partitions"] = ["compute"]
    accepted, = preview(nodes=nodes, only_idle_nodes=True)["submissions"]
    assert accepted["status"] == "planned"
    if pinned:
        assert "#SBATCH --partition=compute" in accepted["slurm_script"]


@pytest.mark.parametrize("peer", [
    {"schedulable_idle_cpus": 0, "state": "mix"},
    {"slurm_real_memory_mib": None},
    {"schedulable_idle_cpus": None},
])
def test_mpi_rank_uses_whole_group_not_first_host(peer, submission_case, monkeypatch):
    module, args, _, _ = submission_case
    rows = [
        host("a", partitions=["short"]), host("b", partitions=["short"], **peer),
        host("c", partitions=["long"]), host("d", partitions=["long"]),
    ]
    options = dict(partition="short,long", nodes=2, mem="2G")
    args["resources"].update(options)
    monkeypatch.setattr(module.vasp, "collect_vasp_scheduler_snapshot", lambda *a: (rows, [], {}))
    for order in (rows, rows[::-1]):
        result = select(order, **options)
        assert result["partition"] == "long"
        assert result["node"] == "c"
        assert result["recommended_nodes"] == ["c", "d"]
    plan = module.submit_vasp_job(args, plan_only=True)
    assert plan["selected_nodes"] == ["c", "d"]
    assert plan["selected_nodes_role"] == "recommendation_only"
    assert "#SBATCH --partition=short,long" in plan["slurm_script"]
    assert "#SBATCH --nodelist" not in plan["slurm_script"]


@pytest.mark.parametrize("options,blocker", [
    (dict(ntasks=1, nodes=2), "ntasks_must_cover_requested_nodes"),
    (dict(nodes=2, mem_per_cpu="1M"), "explicit_node_memory_required"),
    (dict(ntasks=0), "explicit_ntasks_required"),
    (dict(cpus_per_task=False), "cpus_per_task_invalid"),
    (dict(partition="short,"), "partition_invalid"),
    (dict(mem="1025K"), "memory_must_be_positive_whole_megabytes"),
])
def test_preflight_rejects_unrenderable_resource_shape(options, blocker, submission_case, monkeypatch):
    module, args, _, _ = submission_case
    rows = [host(name, partitions=["short"]) for name in ("a", "b")]
    args["resources"].update(options)
    monkeypatch.setattr(module.vasp, "collect_vasp_scheduler_snapshot", lambda *a: (rows, [], {}))
    assert blocker in module.submit_vasp_job(args, plan_only=True)["blockers"]
    result = select(rows, **dict({"partition": "short"}, **options))
    assert blocker in result["blockers"]


def test_whole_node_ceiling_is_not_a_requested_minimum(submission_case, monkeypatch):
    module, args, _, _ = submission_case
    rows = [host("n", partitions=["short"])]
    args["resources"].pop("ntasks")
    args["resources"].update(max_ntasks=16, whole_node=True)
    args["authorized_nodes"] = ["n"]
    monkeypatch.setattr(module.vasp, "collect_vasp_scheduler_snapshot", lambda *a: (rows, [], {}))
    selector = load_mcp_module("servers.vasp_submission_nodes")

    def strategy():
        return selector.select_vasp_submit_node(args, backend="remote", target="test", family="relax",
                                                scheduler_snapshot=(rows, [], {}))

    assert module.submit_vasp_job(args, plan_only=True)["status"] == "BLOCK"
    assert strategy()["status"] == "blocked"
    rows[0].update(cpus=12, effective_cpus=8, schedulable_idle_cpus=8)
    assert module.submit_vasp_job(args, plan_only=True)["status"] == "planned"
    assert strategy()["cpu_availability"] == "fits_idle_cpus"


def test_legacy_resource_hash_cannot_splice_disjoint_mpi_partitions(submission_case, monkeypatch):
    module, args, _, _ = submission_case
    rows = [host(n, partitions=[p]) for n, p in zip("abcd", ["q1", "q1", "q2", "q2"], strict=True)]
    args["resources"].update(nodes=2, partition="q1,q2")
    monkeypatch.setattr(module.vasp, "collect_vasp_scheduler_snapshot", lambda *a: (rows, [], {}))
    old = module.submit_vasp_job(args, plan_only=True)
    assert old.pop("selected_nodes") == ["a", "b"]
    assert module.submit_vasp_job(args, plan_only=True, expected_plan=old)["status"] == "planned"
    rows[1]["partitions"], rows[2]["partitions"] = ["q2"], ["q1"]
    result = module.submit_vasp_job(args, plan_only=True, expected_plan=old)
    assert "prepared_nodes_no_longer_eligible" in result["blockers"]


@pytest.mark.parametrize("state", ["SUSPENDED", "REQUEUED", "PREEMPTED", "STAGE_OUT", "unknown"])
def test_gaussian_same_workdir_must_be_unambiguously_released(gaussian_case, monkeypatch, state):
    module, args, workdir = gaussian_case
    job = dict(workdir=str(workdir) + "/", state=state)
    receipt = dict(status="ok", completeness="complete", jobs=[job], execution=dict(status="completed", exit_code=0))
    monkeypatch.setattr(module.remote_cluster, "remote_slurm_queue", lambda _: receipt)
    result = module.submit_gaussian_job(args)
    assert "existing_active_job_same_workdir" in result["blockers"]
    job["state"] = "COMPLETED"
    assert module.submit_gaussian_job(args)["status"] == "planned"


@pytest.mark.parametrize("changes", [
    {"status": "parse_warning"}, {"completeness": "partial"},
    {"execution": dict(status="completed", timed_out=True)},
    {"execution": dict(status="completed", stdout_truncated=True)},
    {"execution": dict(status="completed", exit_code=1)},
])
def test_incomplete_gaussian_snapshot_never_admits_a_second_job(gaussian_case, monkeypatch, changes):
    module, args, _ = gaussian_case
    clean = dict(status="no_jobs", completeness="complete", jobs=[], execution=dict(status="completed", exit_code=0))
    damaged = {**clean, **changes}
    monkeypatch.setattr(module.remote_cluster, "remote_slurm_queue", lambda _: damaged)
    monkeypatch.setattr(module, "submit_job_script", lambda **kw: pytest.fail("unverified dispatch"))
    result = module.submit_gaussian_job({**args, "dry_run": False})
    assert "scheduler_observation_failed" in result["blockers"]
    assert not result["submission_attempted"]
    damaged.update(clean)
    assert module.submit_gaussian_job(args)["status"] == "planned"


@pytest.mark.parametrize("overrides", [
    dict(cpus_per_task=3), dict(slurm_allocated_cpus=3), dict(mem_per_cpu="64M"),
    dict(memory="2G"), dict(nodelist="host-01"), dict(exclude_nodes=["host-01"]),
])
def test_project_gaussian_cannot_silently_drop_resource_constraints(gaussian_case, overrides):
    module, args, _ = gaussian_case
    args["resources"].update(overrides)
    result = module.submit_gaussian_job(args)
    assert result["status"] == "BLOCK" and not result.get("slurm_script")


@pytest.fixture
def scheduler_client(tmp_path):
    if os.name != "posix":
        pytest.skip("POSIX fixture client")
    client = tmp_path / "ssh"
    client.write_text(f"#!{sys.executable}\n" + """
import base64, hashlib, sys
from pathlib import Path
root = Path(__file__).parent
cmd = sys.argv[-1]
phase = (root / 'probe').read_text()
if 'sinfo' in cmd:
    print(phase)
elif '__CHEM_FILE_META__' in cmd:
    data = (root / 'water.gjf').read_bytes()
    print('__CHEM_TRANSPORT_PATH_V1__|observed|' + b'/isolated/water'.hex()+'|', file=sys.stderr)
    print('__CHEM_FILE_META__|water.gjf|%d|present|%s' % (len(data), hashlib.sha256(data).hexdigest()))
    print('__CHEM_FILE__|water.gjf|%d' % len(data))
    print(base64.b64encode(data).decode())
    print('__CHEM_ENDFILE__')
elif 'squeue' in cmd:
    print(phase)
else:
    (root / 'unexpected').touch()
    sys.exit(43)
""")
    client.chmod(0o700)
    with start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_COMMAND_SSH": str(client), "CHEM_COMPUTE_COMMAND_SCP": "/usr/bin/false",
        "CHEM_REMOTE_PROJECT_ROOT": "/isolated", "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"), "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
    }) as proc:
        initialize_mcp(proc)
        yield proc
    assert not (tmp_path / "unexpected").exists()


def domain_call(proc, request, seq):
    schema = call_mcp_tool(proc, "chem_compute_list_tools", dict(
        server=request["server"], tool=request["tool"], detail="full",
    ), seq)["tools"][0]["inputSchema"]
    validate(request["arguments"], schema)
    return call_mcp_tool(proc, "chem_compute_call_tool", request, seq + 1)["result"]


def test_partition_receipt_and_recovery_through_stdio(scheduler_client, tmp_path, manifest):
    vasp = skill_example("chem-vasp-real-compute-runbook", "preflight_vasp_submission_strategy",
                         case="cpu_availability")
    parent, work = tmp_path / "relax_parent", tmp_path / "static_child"
    write_completed_vasp_task(parent, task_family="relax", logical_task_id=parent.name)
    write_minimal_vasp_input_set(work)
    (work / "INCAR").write_text("ENCUT=400\nEDIFF=1E-5\nNSW=0\n")
    args = vasp["arguments"]
    args.update(
        workdir=str(work), task_family="static", logical_task_id=work.name, campaign_root=str(tmp_path),
        parent_workdir=str(parent), parent_accepted=True, authorized_nodes=["gpu-02"],
        **vasp_submit_preflight_refs("static-child", workdir=work, task_family="static"),
    )
    args["resources"].update(mem="1G", partition="compute")
    batch = skill_example("chem-gaussian-real-compute-runbook", "remote_submit_gaussian_batch_from_manifest",
                          case="manifest_preview")
    batch["arguments"].update(manifest, only_idle_nodes=True)
    path = tmp_path / "manifest.json"
    tasks = json.loads(path.read_text())
    tasks["tasks"][0].update(partition="compute")
    path.write_text(json.dumps(tasks))
    assert batch["arguments"]["dry_run"] and args["backend"] == "local"
    nodes = skill_example("chem-real-compute-orchestration", "remote_node_status")
    prefix = "gpu-02|idle|32|0/32/0/32|"
    for i, (suffix, expected, eligible) in enumerate([
        ("", True, []), ("(null)|none", False, []), ("shared|none", False, ["shared"]),
        ("shared|none\n" + prefix + "compute|none", True, ["shared", "compute"]),
    ]):
        payload = (prefix + suffix + "\n__CHEM_NODE_CPU__\n"
                   "NodeName=gpu-02 CPUAlloc=0 CPUTot=32 CPUEfctv=32 RealMemory=1024")
        nodes["arguments"].update(fixture_stdout=payload)
        row, = domain_call(scheduler_client, nodes, 2 + i * 6)["nodes"]
        assert row["eligible_partitions"] == eligible
        assert row["schedulable_idle_cpus"] == 32 and row["slurm_real_memory_mib"] == 1024
        args["fixture_sinfo_stdout"] = payload
        plan = domain_call(scheduler_client, vasp, 4 + i * 6)
        assert plan["can_submit"] is expected, plan["blocking_reasons"]
        if not suffix:
            assert "node_partition_unverified" in plan["warnings"]
        if expected:
            assert plan["selected_partition"] == "compute"
        else:
            assert "no_partition_satisfies_explicit_resources" in plan["blocking_reasons"]
        (tmp_path / "probe").write_text(payload)
        task, = domain_call(scheduler_client, batch, 6 + i * 6)["submissions"]
        if not suffix:
            # Native six-column sinfo cannot be replaced by a legacy fixture.
            assert task["status"] == "BLOCK"
        elif expected:
            assert task["status"] == "planned" and "#SBATCH --partition=compute" in task["slurm_script"]
        else:
            assert "node_partition_mismatch" in task["blockers"] and not task["slurm_script"]
    assert not list(tmp_path.rglob("*.sbatch"))


def test_gaussian_project_queue_through_stdio(scheduler_client, tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (tmp_path / "water.gjf").write_text(test_gaussian_submission._INPUT)
    args = skill_example("chem-gaussian-real-compute-runbook", SUBMIT, case="gaussian_exclusive_preview")
    args.update(
        project_root=str(project), target="fixture.invalid", backend="remote", remote_root="/isolated",
        remote_workdir="/isolated/water", input_file="water.gjf", receipt_detail="full",
        resources=dict(partition="short", nodes=1, ntasks=2, mem="1G", walltime="00:05:00", exclusive=True),
    )
    assert not args["execute"]
    schema = _discover(scheduler_client, [SUBMIT])[SUBMIT]
    for i, (queue, scope, blocker) in enumerate([
        ("9|short|water|fixture|SUSPENDED|00:00|1|n1|/isolated/water", {}, "existing_active_job_same_workdir"),
        ("unreadable", {}, "scheduler_observation_failed"),
        ("", {"authorized_nodes": ["n1"]}, "gaussian_project_node_directives_unsupported"),
        ("", {}, None),
    ]):
        request = {**args, **scope}
        validate(request, schema)
        (tmp_path / "probe").write_text(queue)
        result = call_mcp_tool(scheduler_client, SUBMIT, request, i + 10)
        assert not result["execution_performed"] and not result.get("scheduler_accepted")
        if blocker:
            assert blocker in result["blockers"]
        else:
            assert result["status"] == "planned"
            script = result["details"]["submission"]["slurm_script"]
            for option in ("partition=short", "ntasks=1", "cpus-per-task=2", "exclusive", "mem=1024M"):
                assert f"#SBATCH --{option}\n" in script


@pytest.mark.parametrize("constraint", [
    {"nodelist": "pinned-host"}, {"req_node_list": "pinned-host"}, {"node": "pinned-host"},
    {"exclude_nodes": "host-x"},
])
def test_explicit_vasp_node_constraints_must_not_be_silently_dropped(submission_case, constraint):
    module, args, _, _ = submission_case
    args["resources"].update(constraint)
    result = module.submit_vasp_job(args, plan_only=True)
    assert result["status"] == "BLOCK"
    assert select([host(partitions=["compute"])], **constraint)["status"] == "blocked"


@pytest.mark.parametrize("fault", ["partial", "warning", "timeout", "truncated", "valid"])
def test_vasp_rejects_ambiguous_live_partition_evidence(submission_case, monkeypatch, fault):
    module, args, _, _ = submission_case
    selector = load_mcp_module("servers.vasp_submission_nodes")
    remote = load_mcp_module("servers.remote_cluster")
    execution = dict(status="completed", exit_code=0)
    data = dict(
        status="ok", parse_status="valid", nodes=[host(partitions=["short"])], execution=dict(execution)
    )
    if fault == "partial":
        data.update(status="parse_warning", parse_status="partial")
    elif fault == "warning":
        data.update(status="warning", warnings=["sinfo: information unavailable"])
    elif fault == "valid":
        data.update(status="warning", warnings=["/bin/sh: warning: setlocale: LC_ALL: cannot change locale (C.UTF-8)"])
    else:
        execution.update(timed_out=fault == "timeout", stderr_truncated=fault == "truncated")
    monkeypatch.setattr(remote, "remote_node_status", lambda _: data)
    monkeypatch.setattr(remote, "remote_slurm_queue", lambda _: dict(
        status="no_jobs", completeness="complete", jobs=[], execution=execution,
    ))
    monkeypatch.setattr(module.vasp, "collect_vasp_scheduler_snapshot", selector.collect_vasp_scheduler_snapshot)
    args["authorized_nodes"] = ["n"]
    preview = module.submit_vasp_job(args)
    if fault == "valid":
        assert preview["status"] == "planned", preview["blockers"]
    else:
        assert preview["status"] == "BLOCK" and "scheduler_observation_failed" in preview["blockers"]


@pytest.mark.parametrize("template", [False, True])
def test_denied_host_cannot_return_via_unpinned_script(submission_case, monkeypatch, template):
    module, args, _, _ = submission_case
    denied = host("a", partitions=["short"], eligible_partitions=[])
    rows = [denied, host("b", partitions=["short"])]
    monkeypatch.setattr(module.vasp, "collect_vasp_scheduler_snapshot", lambda *a: (rows, [], {}))
    if template:
        monkeypatch.setattr(module, "resolve_jobsub_profile", lambda *a: {"variant": "std"})
        monkeypatch.setattr(module, "plan_jobsub_submission", lambda *a, **kw: {
            "resources": kw["resources"], "template_resources": {}, "profile": a[0], "generation_argv": [],
            "slurm_script": "#!/bin/bash\nvasp_std\n",
            "sbatch_options": ["--exclude=" + ",".join(kw["excluded_nodes"])] if kw["excluded_nodes"] else [],
        })
    result = module.submit_vasp_job(args, plan_only=True)
    assert result["status"] == "planned" and result["selected_nodes"] == ["b"]
    if template:
        assert "--exclude=a" in result["jobsub"]["sbatch_options"]
    else:
        assert "#SBATCH --exclude=a\n" in result["slurm_script"]


def test_reviewed_exclusion_cannot_contradict_host_binding(submission_case):
    module, args, _, _ = submission_case
    script = ("#!/bin/bash\n#SBATCH --job-name=submission_case-relax\n#SBATCH --partition=short\n"
              "#SBATCH --nodes=1\n#SBATCH --ntasks=2\n#SBATCH --nodelist=node-a\n"
              "#SBATCH --exclude=node-a\n#SBATCH --time=00:05:00\nvasp_std\n")
    args.update(reviewed_slurm_script=script, reviewed_slurm_script_sha256=hashlib.sha256(script.encode()).hexdigest(),
                authorized_nodes=["node-a"])
    result = module.submit_vasp_job(args, plan_only=True)
    assert "reviewed_slurm_script_exclude_conflict" in result["blockers"]


def test_whole_node_review_requires_effective_exclusions(submission_case, monkeypatch):
    module, args, _, _ = submission_case
    args["resources"].pop("ntasks")
    args["resources"].update(whole_node=True, max_ntasks=32)
    rows = [host("a", partitions=["short"]), host("b", partitions=["short"], eligible_partitions=[])]
    monkeypatch.setattr(module.vasp, "collect_vasp_scheduler_snapshot", lambda *a: (rows, [], {}))
    script = ("#!/bin/bash\n#SBATCH --job-name=submission_case-relax\n#SBATCH --partition=short\n"
              "#SBATCH --nodes=1\n#SBATCH --exclusive\n#SBATCH --time=00:05:00\n")
    for line in ("", "#SBATCH -x b\n"):
        reviewed = script + line + "vasp_std\n"
        args.update(reviewed_slurm_script=reviewed,
                    reviewed_slurm_script_sha256=hashlib.sha256(reviewed.encode()).hexdigest())
        result = module.submit_vasp_job(args, plan_only=True)
        if not line:
            assert "reviewed_slurm_script_resource_mismatch:exclude" in result["blockers"]
        else:
            assert result["status"] == "planned" and result["slurm_script"] == reviewed


def test_requested_partition_union_cannot_reopen_raw_denial(submission_case, monkeypatch):
    module, args, _, _ = submission_case
    row = host(partitions=["short", "long"], eligible_partitions=["long"])
    monkeypatch.setattr(module.vasp, "collect_vasp_scheduler_snapshot", lambda *a: ([row], [], {}))
    args["resources"]["partition"] = "short,long"
    assert module.submit_vasp_job(args, plan_only=True)["status"] == "BLOCK"
    assert select([row], "short,long")["status"] == "blocked"
    assert select([row], None, ["short", "long"])["partition"] == "long"
    args["resources"]["partition"] = "long"
    assert module.submit_vasp_job(args, plan_only=True)["status"] == "planned"


def test_mpi_group_coverage_exposes_uncertain_or_busy_peer():
    rows = [host("n", partitions=["short"]),
            host("b", partitions=["short"], state="mix", schedulable_idle_cpus=1, slurm_real_memory_mib=None)]
    plan = select(rows, "short", nodes=2, ntasks=4, mem="1G")
    assert plan["node"] == "n" and plan["cpu_availability"] == "fits_idle_cpus"
    assert plan["allocation_cpu_availability"] == "queue_required"
    assert plan["allocation_memory_capacity"] == "unknown"
    rows[1].update(schedulable_idle_cpus=3, slurm_real_memory_mib=1024)
    plan = select(rows, "short", nodes=2, ntasks=4, mem="1G")
    assert plan["allocation_cpu_availability"] == "fits_idle_cpus"
    assert plan["allocation_memory_capacity"] == "within_capacity"


def test_legacy_fallback_only_recognizes_complete_partition_names():
    legacy = host(cpus=52)
    assert select([legacy], "52cores2")["status"] == "ok"
    for name in ("not32cores", "32cores-private", "0cores"):
        assert select([legacy], name)["status"] == "blocked"
        assert select([dict(legacy, partitions=[name])], name)["status"] == "ok"


def test_topology_only_narrows_known_eligibility_and_recovers_missing_evidence():
    remote = load_mcp_module("servers.remote_cluster")
    a = host("a", partitions=["short"], eligible_partitions=[])
    b = host("b", partitions=["short", "long"], eligible_partitions=["long"])
    c = host("c")
    dedup = remote.dedupe_sinfo_nodes([a, b, c])
    assert remote.node_partitions(dedup[-1]) is None
    topology = remote.parse_partition_topology("PartitionName=short Nodes=a,b,c State=UP")
    remote.apply_partition_topology(dedup, topology)
    assert [remote.node_partitions(node) for node in dedup] == [[], [], ["short"]]
    assert select(dedup, "short")["recommended_nodes"] == ["c"]
    assert a["eligible_partitions"] == [] and b["eligible_partitions"] == ["long"]
    assert "eligible_partitions" not in c


@pytest.mark.parametrize("conflict", ["state", "cpu", "memory"])
def test_duplicate_disagreements_survive_an_additional_consistent_row(conflict):
    remote = load_mcp_module("servers.remote_cluster")
    row = host(partitions=["short"], effective_cpus=32)
    changed = {"state": dict(state="down"), "cpu": dict(effective_cpus=8),
               "memory": dict(slurm_real_memory_mib=1)}[conflict]
    rows = [row, dict(row, **changed), row]
    merged, = remote.dedupe_sinfo_nodes(rows)
    assert merged["state"] == "conflict" and not merged["eligible_for_full_node_submit"]
    assert select(rows, "short")["status"] == "blocked"
    if conflict == "memory":
        assert merged["slurm_real_memory_mib"] is None


def test_partition_rejections_distinguish_unknown_absent_empty_and_disjoint():
    rows = [
        host("a", partitions=["long"], eligible_partitions=[]),
        host("b", partitions=["long"]),
        host("c"),
        host("d", partitions=["short"]),
    ]
    result = select(rows, "short", nodes=2)
    assert result["partition_rejections"] == {
        "a": "no_eligible_partitions", "b": "partition_mismatch", "c": "partition_unknown",
        "d": "no_common_partition",
    }


def test_missing_authorized_host_is_not_an_unknown_partition(submission_case):
    module, args, _, _ = submission_case
    args["authorized_nodes"] = ["node-a", "missing"]
    assert "authorized_nodes_missing_from_scheduler_snapshot" in module.submit_vasp_job(
        args, plan_only=True
    )["blockers"]
    selector = load_mcp_module("servers.vasp_submission_nodes")
    result = selector.select_vasp_submit_node(
        args, backend="remote", target="test", family="relax",
        scheduler_snapshot=([host("node-a", partitions=["short"])], [], {}),
    )
    assert result["status"] == "blocked"
    assert "authorized_nodes_missing_from_scheduler_snapshot" in result["blockers"]
    assert result["missing_authorized_nodes"] == ["missing"]
