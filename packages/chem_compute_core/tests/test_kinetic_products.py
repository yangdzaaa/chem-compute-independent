"""Observed product splits are not gross turnover or measured Faradaic efficiencies."""

from itertools import count

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
from test_kinetic_conditions import redox

TOOL = "chem_compute_campaign_plan_followups"


@pytest.fixture(scope="module")
def service(tmp_path_factory):
    root = tmp_path_factory.mktemp("product-splits")
    project = root / "project"
    project.mkdir()
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(project), CHEM_COMPUTE_EVIDENCE_ROOT=str(root / "evidence"))
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        numbers = count(4)

        def call(task, tool=TOOL):
            args = dict(task=task) if tool == TOOL else task
            return call_mcp_tool(server, tool, args, next(numbers))

        yield call


def test_reversible_release_is_not_net_production(service):
    data = redox(voltage=0)
    data.update(condition_sweep=dict(potentials_v=[0]))
    task = dict(task_family="microkinetics", task_id="equilibrium", gate_status="PASS", handoff=data)
    data["page"] = dict(limit=1, detail="full")
    full = service(task)["required_followups"][0]["conditions"][0]["prediction"]
    rate, = full["rates"]
    data["page"] = dict(limit=1)
    brief = service(task)["required_followups"][0]["conditions"][0]["prediction"]
    assert abs(brief["reservoir_production_per_site_s"]["H+"]) < 1e-10
    assert rate["reverse_flux_per_site_s"] > 1
    assert brief["flux_resolution_per_site_s"] == full["flux_resolution_per_site_s"]
    assert brief["reservoir_formation_per_site_s"] == full["reservoir_formation_per_site_s"]
    assert brief["reservoir_formation_per_site_s"]["H+"] == pytest.approx(rate["reverse_flux_per_site_s"])
    data["page"]["plot"] = dict(axis="potential_v", metric="reservoir_formation_per_site_s", species="H+")
    plot = service(task)["required_followups"][0]["plot"]["document"]
    assert "Gross" in plot["y_axis"]["label"]
    assert plot["datasets"][0]["points"][0]["y"] == pytest.approx(rate["reverse_flux_per_site_s"])
