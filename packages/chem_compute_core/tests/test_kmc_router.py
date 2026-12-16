from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server


def _task():
    return {
        "task_id": "adsorption",
        "task_family": "microkinetics",
        "gate_status": "PASS",
        "handoff": {
            "model": "lattice_kmc",
            "document": {
                "lattice": {
                    "mode": "periodic", "source": "synthetic chain",
                    "shape": [4], "periodic": [True], "bonds": [],
                    "basis": [{"id": "a", "site_type": "A", "initial": "*"}],
                },
                "site_types": {"A": ["*", "C"]},
                "rules": [{
                    "id": "adsorb",
                    "roles": [{"site_type": "A", "before": "*", "after": "C"}],
                    "rate": {
                        "mode": "supplied", "forward_s_inv": 2.0, "reverse_s_inv": 1.0,
                        "unit": "s^-1", "source": "test", "evidence_kind": "synthetic",
                        "reservoir_change": {"C(g)": -1},
                    },
                }],
                "seeds": [1, 3], "equilibration_s": 0.0, "end_time_s": 5.0,
            },
            "options": {"event_budget": 1},
        },
    }


def test_spatial_kmc_stdio_resume():
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)

        def call(task, index):
            return call_mcp_tool(process, "chem_compute_campaign_plan_followups", {"task": task}, index)

        schema = call({"task_family": "microkinetics", "schema": "lattice_kmc"}, 1)
        assert "event_budget" in schema["schema"]["options"]["required"]
        task = _task()
        partial = call(task, 2)
        assert partial["status"] == "partial"
        checkpoint = partial["required_followups"][0]["checkpoint"]
        task["handoff"]["options"].update(event_budget=1000, include_checkpoint=True)
        direct = call(task, 3)
        task["handoff"]["checkpoint"] = checkpoint
        resumed = call(task, 4)
        assert resumed["status"] == "ok"
        assert not resumed["can_promote_to_success"]
        result = resumed["required_followups"][0]
        assert result["status"] == "complete"
        assert result["scientific_qualification"] == "not_evaluated"
        expected = direct["required_followups"][0]
        assert result["windows"] == expected["windows"]
        assert result["checkpoint"] == expected["checkpoint"]
        for previous, continued in zip(checkpoint["replicas"], result["replicas"], strict=True):
            assert continued["events_total"] == previous["event_count"] + continued["events_this_call"]
        task["handoff"]["document"]["seeds"] = [4, 5]
        assert call(task, 5)["status"] == "BLOCK"
    finally:
        process.kill()
        process.wait()


def test_kmc_blocks_incomplete_dependency_and_invalid_requests():
    plan = load_mcp_module("mcp_campaign_tools").chem_compute_campaign_plan_followups
    task = _task()
    child = dict(task, task_id="next", depends_on=[task["task_id"]])
    batch = plan({"task": {"task_family": "bridge_batch", "items": [task, child]}})
    assert [row["status"] for row in batch["rows"]] == ["partial", "BLOCK"]
    assert "dependency_failed" in batch["rows"][1]["reason"]
    assert plan({"task": dict(task, gate_status="PENDING")})["status"] == "BLOCK"
    task["handoff"]["checkpont"] = {}
    assert plan({"task": task})["status"] == "BLOCK"
