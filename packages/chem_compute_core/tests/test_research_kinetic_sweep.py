"""Use one supplied open network through research planning and the campaign tool."""
from copy import deepcopy

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from chem_compute_campaign.autonomous_planning import (
    AutonomousResearchRequest,
    build_autonomous_research_plan,
    replan_autonomous_research,
)
from test_kinetic_conditions import redox

QUESTION = "计算不同电位和 pH 下的覆盖度与选择性\uff0c不要提交"
TOOL = "chem_compute_campaign_plan_followups"


def network():
    task = skill_example("chem-reaction-kinetics", TOOL, case="electrochemical-control-sweep")["task"]
    net = redox(voltage=0.0)
    net["che"]["potential_range_v"] = [-0.2, 0.2]
    net.update(task["handoff"])
    task["handoff"] = net
    for label, barrier in (("B", 0.69), ("C", 0.72)):
        net["species"][label] = dict(net["species"]["H+"], formula="H2", charge=0, activity=0.0)
        net["steps"].append(dict(
            net["steps"][0], ts=label, reactants={"H*": 2}, products={label: 1, "*": 2},
            forward_barrier_ev=barrier, connectivity_evidence=f"synthetic {label} channel",
        ))
    return task


def test_sweep_replan_preserves_the_exact_network_and_gate():
    request = AutonomousResearchRequest(
        research_question=QUESTION, available_resources={"project_root": "/project"}
    )
    plan = build_autonomous_research_plan(request)
    assert plan.needs_information == ["kinetic_task_required"]
    task = network()
    revised = replan_autonomous_research(
        plan, [{"request_id": plan.clarification_requests[0].request_id, "value": task}]
    )
    assert [step.tool_name for step in revised.steps] == [TOOL]
    assert revised.steps[0].arguments == {"task": task}
    assert not revised.needs_information


@pytest.mark.parametrize("issue", ["gate", "products", "axis", "mismatch", "periodic", "step"])
def test_no_invented_gate_or_submission(issue):
    task = network()
    scope = {"project_root": "/project", "kinetic_task": task}
    steps = []
    if issue == "gate":
        task.pop("gate_status")
    elif issue == "products":
        task["handoff"]["steady_review"]["products"] = ["B"]
    elif issue == "axis":
        task["handoff"]["condition_sweep"].pop("ph_values")
    elif issue == "mismatch":
        scope["task_id"] = "another-source"
    elif issue == "periodic":
        task["handoff"]["periodic_state"] = {}
    else:
        steps = [{"step_id": "different", "tool_name": "chem_compute_project_submit",
                  "arguments": {"task_id": "another-source"}}]
    plan = build_autonomous_research_plan(AutonomousResearchRequest.model_validate({
        "research_question": QUESTION.split("\uff0c")[0], "available_resources": scope, "steps": steps,
    }))
    assert not plan.steps
    assert plan.needs_information == (["requested_operation_conflict"] if steps else ["kinetic_task_required"])


def test_grid_selection_does_not_capture_coverage_only():
    request = AutonomousResearchRequest(
        research_question="比较不同覆盖度吸附能\uff0c不需要计算选择性",
        available_resources={"project_root": "/project", "kinetic_task": network()},
    )
    plan = build_autonomous_research_plan(request)
    assert "kinetic_task_required" not in plan.needs_information
    assert not any(step.tool_name == TOOL for step in plan.steps)


def test_stdio_partial_page_and_repaired_grid(tmp_path):
    args = skill_example("chem-real-compute-orchestration", "chem_compute_research_orchestrate",
                         case="coverage-selectivity", reference="methods.md")
    args.update(project_root=str(tmp_path))
    args["available_resources"]["project_root"] = str(tmp_path)
    task = network()
    with start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}) as proc:
        initialize_mcp(proc)
        preview = call_mcp_tool(proc, "chem_compute_research_orchestrate", args, 2)
        assert preview["plan"]["needs_information"] == ["kinetic_task_required"]
        args.update(execute=True, available_resources={"kinetic_task": task})
        first = call_mcp_tool(proc, "chem_compute_research_orchestrate", args, 3)
        assert first["status"] == "partial_failed"
        assert not first["side_effects_executed"]
        row = first["completed_steps"][0]["result"]["required_followups"][0]
        assert row["failed_conditions"] == 1 and row["next_cursor"]
        assert row["conditions"][0]["prediction"]["coverage"]["H*"] > 0
        net = task["handoff"]
        net["condition_sweep"] = {"potentials_v": [-0.06, 0.05], "ph_values": [0.0, 1.0]}
        net["page"] = {"limit": 4}
        expected = call_mcp_tool(proc, TOOL, {"task": deepcopy(task)}, 4)["required_followups"][0]
        done = call_mcp_tool(proc, "chem_compute_research_orchestrate", args, 5)
        assert done["status"] == "completed"
        assert not done["side_effects_executed"]
        assert done["completed_steps"][0]["result"]["required_followups"] == [expected]
        assert len(expected["conditions"]) == 4
        for condition in expected["conditions"]:
            prediction = condition["prediction"]
            assert sum(prediction["coverage"].values()) == pytest.approx(1)
            assert sum(prediction["steady_review"]["selectivity"].values()) == pytest.approx(1)
