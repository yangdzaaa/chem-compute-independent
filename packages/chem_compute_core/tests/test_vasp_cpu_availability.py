"""VASP CPU recommendations and hash-bound automatic node selection."""

import pytest
import test_vasp_submission
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    skill_example,
    start_mcp_server,
    write_minimal_vasp_input_set,
)
from jsonschema import validate

submission_case = test_vasp_submission.submission_case


def test_sinfo_only_does_not_claim_immediate_fit_through_stdio(tmp_path):
    request = skill_example("chem-vasp-real-compute-runbook", "preflight_vasp_submission_strategy",
                            case="cpu_availability")
    workdir = tmp_path / "relax"
    write_minimal_vasp_input_set(workdir)
    request["arguments"]["workdir"] = str(workdir)
    with start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}) as proc:
        initialize_mcp(proc)
        query = dict(server="vasp", tool=request["tool"], detail="input")
        schema = call_mcp_tool(proc, "chem_compute_list_tools", query, 2)["tools"][0]["inputSchema"]
        validate(request["arguments"], schema)
        result = call_mcp_tool(proc, "chem_compute_call_tool", request, 3)["result"]
        assert result["node_strategy"]["cpu_availability"] == "unknown"
        assert result["node_strategy"]["schedulable_idle_cpus"] is None
        assert result["selected_node"] == "node-a"


def node(name, effective, idle, state="mix"):
    # Reserved cores can count as idle in %C. Match the allocated CPUs to
    # effective capacity whenever this fixture provides both measured counts.
    allocated = effective - idle if effective is not None and idle is not None else 2
    return {
        "node": name, "state": state, "cpus": 64, "cpu_state": f"{allocated}/{64 - allocated}/0/64",
        "effective_cpus": effective, "schedulable_idle_cpus": idle,
        "eligible_partitions": ["short"],
    }


def strategy(rows, **resources):
    selector = load_mcp_module("servers.vasp_submission_nodes")
    return selector.select_vasp_submit_node(
        {
            "authorized_nodes": [row["node"] for row in rows],
            "resources": {"ntasks": 8, "partition": "short", **resources},
        },
        backend="remote", target="test", family="relax", scheduler_snapshot=(rows, [], {}),
    )


def test_reserved_cores_survive_engine_planning_and_compact_project_receipts(
    submission_case, monkeypatch,
):
    remote = load_mcp_module("servers.remote_cluster")
    gaussian = load_mcp_module("mcp_gaussian_resources")
    results = load_mcp_module("mcp_results")
    observation = remote.remote_node_status({"fixture_stdout": (
        "node-a|mix|24|20/4/0/24|short|none\n__CHEM_NODE_CPU__\n"
        "NodeName=node-a CPUAlloc=20 CPUTot=24 CoreSpecCount=4 CPUSpecList=0-3 ThreadsPerCore=1"
    )})
    rows = observation["nodes"]
    assert rows[0]["effective_cpus"] == 20 and rows[0]["schedulable_idle_cpus"] == 0
    snapshot = (rows, [], {"node_status": {"status": "completed"}, "queue": {"status": "completed"}})
    module, args, _, _ = submission_case
    monkeypatch.setattr(module.vasp, "collect_vasp_scheduler_snapshot", lambda *a: snapshot)
    plan = module.submit_vasp_job(dict(args, dry_run=True), plan_only=True)
    for action, container, key in (("prepare", "prepare_stages", "submission_preflight"),
                                   ("submit", "details", "submission")):
        compact = results.mcp_success_call_result({
            "contract_version": results.PROJECT_FACADE_CONTRACT_VERSION,
            "action": action, "status": "planned", "engine": "vasp", "execution_mode": "assist",
            "execute_requested": False, "execution_allowed": False, "can_promote_to_success": False,
            "task_id": "fixture", "run_id": "plan", container: {key: plan},
        }).structuredContent[container][key]
        assert compact["selected_nodes_role"] == "recommendation_only"
        assert compact["selected_node_cpu_availability"] == {"node-a": "queue_required"}
        assert "slurm_script" not in compact
    for cpus, expected in [(2, "queue_only"), (21, None)]:
        result = gaussian.select_gaussian_submit_node(
            dict(authorized_nodes=["node-a"], queue_allowed=True, resources={"cpus_per_task": cpus}),
            backend="local", family="sp", target="fixture", scheduler_snapshot=snapshot,
        )
        assert result.get("cpu_availability") == expected
        assert (result["status"] == "blocked") == (expected is None)


def test_old_scheduler_idle_is_only_an_upper_bound(tmp_path):
    full = dict(node("full", None, None, state="alloc"), cpu_state="64/0/0/64")
    nearly = dict(node("nearly", None, None), cpu_state="60/4/0/64")
    unknown = node("unknown", None, None)
    assert strategy([nearly])["cpu_availability"] == "queue_required"
    conflicting = dict(node("conflicting", 8, 8), cpu_state="2/62/0/64")
    assert strategy([conflicting])["cpu_availability"] == "queue_required"
    assert strategy([conflicting], ntasks=4)["cpu_availability"] == "unknown"
    assert strategy([unknown])["cpu_availability"] == "unknown"
    with start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}) as proc:
        initialize_mcp(proc)
        name = "chem_compute_campaign_evaluate_resource_policy"
        args = dict(nodes=[full, dict(full, state="mix", node="zero"), nearly, unknown],
                    policy={"require_full_node_eligible": False})
        result = call_mcp_tool(proc, name, args, 2)
        assert [r["node"] for r in result["eligible_nodes"]] == ["nearly", "unknown"]
        assert all(r["schedulable_idle_cpus"] is None for r in result["eligible_nodes"])
        assert [r["idle_cpu_upper_bound"] for r in result["eligible_nodes"]] == [4, 62]
        assert all("no_verified_idle_cpus" in r["reasons"] for r in result["rejected_nodes"])


def test_schedulable_idle_before_queue_or_unknown():
    rows = [node("a", 64, 0), node("b", None, None), node("c", 62, 8)]
    report = strategy(rows)
    assert report["node"] == "c"
    assert report["cpu_availability"] == "fits_idle_cpus"
    assert report["schedulable_idle_cpus"] == 8
    assert report["effective_cpus"] == 62
    assert strategy(rows[:1])["cpu_availability"] == "queue_required"
    assert strategy(rows[1:2])["cpu_availability"] == "unknown"
    assert strategy(rows[2:], exclusive=True)["cpu_availability"] == "queue_required"
    assert strategy(rows[2:], exclude_nodes=["c"])["status"] == "blocked"


@pytest.mark.parametrize("effective", [0, 7])
def test_effective_cpu_limit_is_hard_even_when_raw_count_is_larger(effective):
    assert strategy([node("a", effective, 0)])["status"] == "blocked"


def test_cpus_per_task_must_fit_on_each_selected_node():
    rows = [node("a", 6, 6), node("b", 8, 5), node("c", 8, 8)]
    result = strategy(rows, ntasks=7, nodes=2, cpus_per_task=2)
    assert result["resource_policy"]["hard_min_cpus_per_node"] == 8
    assert result["node"] == "c"
    assert {row["node"] for row in result["candidates"]} == {"b", "c"}


def test_jobsub_template_cpus_are_resolved_before_comparing_availability(submission_case, monkeypatch):
    module, arguments, _, _ = submission_case
    rows = [node("a", 3, 3), node("b", 4, 2), node("c", 4, 4)]
    monkeypatch.setattr(module.vasp, "collect_vasp_scheduler_snapshot", lambda *a: (rows, [], {}))
    monkeypatch.setattr(module, "resolve_jobsub_profile", lambda *a: {"variant": "std"})
    monkeypatch.setattr(module, "plan_jobsub_submission", lambda *a, **kw: {
        "resources": {**kw["resources"], "cpus_per_task": 2},
        "template_resources": {"cpus_per_task": 2},
        "slurm_script": "#!/bin/bash\n#SBATCH --cpus-per-task=2\nvasp_std\n",
        "profile": a[0], "sbatch_options": [], "generation_argv": [],
    })
    planned = module.submit_vasp_job(arguments, plan_only=True)
    assert planned["eligible_nodes"] == ["b", "c"]
    assert planned["selected_nodes"] == ["c"]
    assert planned["selected_node_cpu_availability"] == {"c": "fits_idle_cpus"}


def test_prepared_node_is_preserved_when_load_changes_but_rechecked_before_use(
    submission_case, monkeypatch,
):
    module, arguments, _, _ = submission_case
    rows = [node("a", 64, 1), node("b", 62, 3)]
    scheduler = {"node_status": {"status": "completed"}, "queue": {"status": "completed"}}
    monkeypatch.setattr(module.vasp, "collect_vasp_scheduler_snapshot", lambda *a: (rows, [], scheduler))
    args = dict(arguments, dry_run=True, authorized_nodes=["a", "b"])
    prepared = module.submit_vasp_job(args, plan_only=True)
    assert prepared["selected_nodes"] == ["b"]
    assert prepared["selected_nodes_role"] == "recommendation_only"
    rows[:] = [node("a", 64, 32), node("b", 62, 0)]
    assert module.submit_vasp_job(args, plan_only=True)["selected_nodes"] == ["a"]
    reused = module.submit_vasp_job(args, plan_only=True, expected_plan=prepared)
    assert reused["selected_nodes"] == ["b"]
    bound = module.submit_vasp_job(args, expected_plan=prepared)
    assert bound["status"] == "planned"
    assert bound["selected_nodes"] == ["b"]
    assert bound["script_sha256"] == prepared["script_sha256"]
    assert bound["resource_plan_sha256"] == prepared["resource_plan_sha256"]
    assert bound["submission_performed"] is False
    wrong = module.submit_vasp_job(args, expected_plan={**prepared, "selected_nodes": ["a"]})
    assert "#SBATCH --nodelist=" not in bound["slurm_script"]
    assert "prepared_resource_plan_sha256_changed" in wrong["blockers"]
    assert not wrong["submission_attempted"]
    altered = module.submit_vasp_job(args, expected_plan={**prepared, "script_sha256": "f" * 64})
    assert "prepared_script_sha256_changed" in altered["blockers"]
    assert not altered["submission_attempted"]
    rows[1] = node("b", 1, 0)
    rejected = module.submit_vasp_job(args, expected_plan=prepared)
    assert "prepared_nodes_no_longer_eligible" in rejected["blockers"]
    assert not rejected["can_submit"]
    assert not rejected["submission_attempted"]
