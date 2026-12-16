import pytest
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server


def _task():
    args = skill_example(
        "chem-reaction-kinetics", "chem_compute_campaign_plan_followups", case="spatial_adsorption"
    )
    assert set(args) == {"task"} and args["task"]["task_family"] == "microkinetics"
    assert args["task"]["handoff"]["model"] == "lattice_kmc"
    return args["task"]


def test_spatial_kmc_stdio_resume():
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        servers = call_mcp_tool(process, "chem_compute_list_servers", {"compact": True}, 30)
        assert servers["status"] == "ok"
        discovery = call_mcp_tool(
            process,
            "chem_compute_list_tools",
            {"server": "compute", "tool": "chem_compute_campaign_plan_followups", "detail": "full"},
            31,
        )
        assert discovery["tools"][0]["canonical_name"] == "chem_compute_campaign_plan_followups"
        assert "task" in discovery["tools"][0]["inputSchema"]["required"]

        def call(task, index):
            return call_mcp_tool(
                process, "chem_compute_campaign_plan_followups", {"task": task}, index
            )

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
        exposure = result["windows"]["production"]["event_exposure"][0]
        assert exposure["window_event_probability"]["hit_replicas"] == 2
        assert exposure["window_event_probability"]["ci95"] == pytest.approx([0.025**0.5, 1])
        assert exposure["first_passage"]["median_wait_s"] > 0
        assert exposure["first_passage"]["checkpoints"][-1]["hit_replicas"] == 2
        assert checkpoint["contract_version"].endswith(".v4")
        expected = direct["required_followups"][0]
        assert result["windows"] == expected["windows"]
        assert result["checkpoint"] == expected["checkpoint"]
        for previous, continued in zip(checkpoint["replicas"], result["replicas"], strict=True):
            assert (
                continued["events_total"] == previous["event_count"] + continued["events_this_call"]
            )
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


def test_spatial_competition_skill_case_and_checkpoint_recovery():
    tool = "chem_compute_campaign_plan_followups"
    args = skill_example("chem-reaction-kinetics", tool, case="spatial_competition")
    handoff = args["task"]["handoff"]
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        schema = call_mcp_tool(
            process, tool, {"task": {"task_family": "microkinetics", "schema": "lattice_kmc"}}, 1
        )["schema"]
        assert {"diagnostics", "rate_study", "row_offset"} <= schema["options"]["properties"].keys()
        assert "pathway" in schema["document"]["$defs"]["Rule"]["properties"]
        first = call_mcp_tool(process, tool, args, 2)
        assert first["status"] == "partial"
        partial = first["required_followups"][0]
        assert partial["windows"]["production"]["competition"]["status"] == "incomplete"
        handoff["options"].pop("stop_time_s")
        handoff["checkpoint"] = dict(partial["checkpoint"], replicas=[])
        failed = call_mcp_tool(process, tool, args, 3)
        assert failed["status"] == "BLOCK"
        assert "checkpoint_integrity_mismatch" in failed["caveats"][0]
        handoff["checkpoint"] = partial["checkpoint"]
        resumed = call_mcp_tool(process, tool, args, 4)
        assert resumed["status"] == "ok"
        result = resumed["required_followups"][0]
        report = result["windows"]["production"]["competition"]
        assert report["outcomes"] == {"hit": 2}
        assert [[path["direction"] for path in row["paths"]] for row in report["channels"]] == [
            ["forward", "forward"],
            ["reverse"],
        ]
        assert sum(row["observed_events"] for row in report["channels"]) == 2
        assert (
            sum(row["cumulative_incidence"][-1]["probability"] for row in report["channels"]) == 1
        )
        assert result["scientific_qualification"] == "not_evaluated"
        handoff["options"].update(detail="compact", row_offset=1, row_limit=1)
        paged = call_mcp_tool(process, tool, args, 5)["required_followups"][0]
        assert paged["rates"][0]["pathway"] == "alternative"
        assert paged["windows"]["production"]["row_counts"]["event_fluxes"] == 3
    finally:
        process.kill()
        process.wait()


def test_competing_forward_and_reverse_incidence_for_two_site_counts():
    from copy import deepcopy
    from math import expm1

    import pytest

    tool = "chem_compute_campaign_plan_followups"
    args = skill_example("chem-reaction-kinetics", tool, case="spatial_competition")
    handoff = args["task"]["handoff"]
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        definitions = call_mcp_tool(
            process,
            "chem_compute_list_tools",
            dict(
                detail="full",
                server="chem-compute",
                tool=tool,
            ),
            2,
        )
        assert definitions["tools"][0]["inputSchema"]
        schema = call_mcp_tool(
            process, tool, {"task": {"task_family": "microkinetics", "schema": "lattice_kmc"}}, 3
        )["schema"]
        assert "diagnostics" in schema["options"]["properties"]
        handoff["options"].pop("stop_time_s")
        handoff["options"].update(event_budget=100, detail="compact")
        initial = deepcopy(args)
        results = []
        for count in (1, 2):
            payload = deepcopy(initial)
            settings = payload["task"]["handoff"]["document"]
            settings.update(seeds=list(range(count * 128, count * 128 + 128)), end_time_s=1)
            settings["lattice"]["sites"] = [
                dict(id=f"s{i}", site_type="A", initial="*") for i in range(count)
            ]
            reply = call_mcp_tool(process, tool, payload, 3 + count)
            assert reply["status"] == "ok", reply
            production = reply["required_followups"][0]["windows"]["production"]
            report = production["competition"]
            for j, channel in enumerate(report["channels"]):
                share = (2 if j == 0 else 1) / 3
                assert channel["cumulative_incidence"][0]["probability"] == pytest.approx(
                    share * -expm1(-0.25 * 3 * count), abs=0.13
                )
            total = sum(
                channel["cumulative_incidence"][0]["probability"] for channel in report["channels"]
            )
            results.append(total)
            assert sum(report["outcomes"].values()) == 128
            assert report["channels"][1]["paths"][0]["direction"] == "reverse"
        assert results[1] > results[0]
    finally:
        process.terminate()
        process.wait(timeout=10)
