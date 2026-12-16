import json

from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
from test_kmc_router import _task


def test_lattice_kmc_blocks_restart_between_stdio_processes():
    task = _task()
    handoff = task["handoff"]
    document = handoff["document"]
    document["production_blocks"] = 4
    document["equilibration_s"] = 1.0
    document["lattice"]["bonds"] = [{"basis": ["a", "a"], "offset": [1], "directed": True}]
    handoff["options"].update(event_budget=1000, stop_time_s=2.13, detail="compact", row_limit=1)
    tool = "chem_compute_campaign_plan_followups"
    first = start_mcp_server("compute")
    try:
        initialize_mcp(first)
        schema_request = {"task": {"task_family": "microkinetics", "schema": "lattice_kmc"}}
        schemas = call_mcp_tool(first, tool, schema_request, 1)
        assert "production_blocks" in schemas["schema"]["document"]["properties"]
        partial = call_mcp_tool(first, tool, {"task": task}, 2)
        assert partial["status"] == "partial"
        prev = partial["required_followups"][0]
        assert prev["windows"]["production"]["sampling_status"] == "incomplete"
        checkpoint = json.loads(json.dumps(prev["checkpoint"]))
    finally:
        first.kill()
        first.wait()

    second = start_mcp_server("compute")
    try:
        initialize_mcp(second)
        handoff["options"].pop("stop_time_s")
        handoff["options"].update(detail="replicas", include_checkpoint=True)
        handoff["checkpoint"] = checkpoint
        continued = call_mcp_tool(second, tool, {"task": task}, 1)
        assert continued["status"] == "ok"
        resumed = continued["required_followups"][0]
        handoff.pop("checkpoint")
        whole = call_mcp_tool(second, tool, {"task": task}, 2)["required_followups"][0]
        assert resumed["checkpoint"] == whole["checkpoint"]
        assert resumed["windows"] == whole["windows"]
        assert (
            resumed["replicas"][0]["production_blocks"] == whole["replicas"][0]["production_blocks"]
        )

        handoff["options"].update(detail="compact", include_checkpoint=False)
        compact = call_mcp_tool(second, tool, {"task": task}, 3)["required_followups"][0]
        assert "checkpoint" not in compact
        assert compact["windows"]["production"]["row_counts"]["pairs"] == 4
        assert (
            compact["windows"]["production"]["pairs"] == whole["windows"]["production"]["pairs"][:1]
        )
        handoff["document"]["rules"][0]["rate"]["forward_s_inv"] = 1.2
        handoff["checkpoint"] = checkpoint
        invalid = call_mcp_tool(second, tool, {"task": task}, 4)
        assert invalid["status"] == "BLOCK"
        assert any("checkpoint_model_mismatch" in reason for reason in invalid["caveats"])
    finally:
        second.kill()
        second.wait()
