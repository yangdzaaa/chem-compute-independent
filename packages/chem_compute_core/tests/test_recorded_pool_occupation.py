"""A molecule count per reference site is not generally a fraction of a particular site pool."""

import csv
from itertools import count

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
from test_kinetic_sweep_report import TOOL, page


def multi_pool(name, offset, limit):
    item = page(name, offset, limit)
    net = item["handoff"]
    net.update(pools={"M": 4., "X": 1.}, initial={"*": 4., "X*": 1., "H*": 0.})
    net["species"]["X*"] = dict(net["species"]["*"], sites={"X": 1})
    net["species"]["H*"]["sites"] = {"M": 2, "X": 1}
    net["steps"][0]["reactants"].update({"*": 2, "X*": 1})
    return item


def test_saved_surface_species_amount_and_pool_occupation(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    scope = dict(task_family="bridge_batch", project_id="test", batch_ref="multi",
                 source_ref="synthetic", changes_only=True)
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(project), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path / "data"))
    with start_mcp_server("compute", env_overrides=env) as process:
        initialize_mcp(process)
        request = count(2)

        def invoke(**kwargs):
            return call_mcp_tool(process, TOOL, dict(task=scope | kwargs), next(request))

        reply = invoke(items=[multi_pool("a", 0, 2), multi_pool("b", 2, 4)])
        assert reply["status"] == "ok", reply.get("caveats")
        scope["since_token"] = reply["snapshot_token"]
        options = dict(axis="potential_v", metric="coverage", species="H*", page_ids=["b"], include_table=True)

        def inspect(**kwargs):
            record = invoke(snapshot_page=dict(inspect=dict(task_id="a", kinetic_sweep=options | kwargs)))
            assert record.get("solver_invocations") == 0, record.get("blockers")
            return record["kinetic_sweep"]

        raw = inspect()
        amount = raw["table"][0]["value"]
        assert 0 < amount < 1 and raw["value_unit"] == "1/reference site"
        choices = invoke(snapshot_page=dict(inspect=dict(task_id="a")))["kinetic_sweep_options"]
        assert choices["metrics"]["site_fraction"]["site_pools"] == ["M", "X"], amount
        options.update(metric="site_fraction", site_pool="M")
        metal = inspect(include_plot=True)
        other = inspect(site_pool="X")
        free = inspect(species="*")
        assert metal["failed_indices"] == [4, 5]
        assert metal["value_unit"] == "fraction"
        assert metal["plot"]["document"]["datasets"][0]["points"][0]["y"] == pytest.approx(amount / 2)
        for i in range(4):
            value = raw["table"][i]["value"]
            row = metal["table"][i]
            assert row["value"] == pytest.approx(value / 2)
            assert other["table"][i]["value"] == pytest.approx(value)
            assert row["value"] + free["table"][i]["value"] == pytest.approx(1.)
            assert row["pool_amount"] == pytest.approx(4)
            assert row["pool_residual"] == pytest.approx(0., abs=1e-9)
        assert metal["table"][-1]["value"] is None
        args = dict(project_root=str(project), path="metal.csv", format="csv", operation="from_kinetic_sweep",
                    task=dict(scope, snapshot_page=dict(inspect=dict(task_id="a", kinetic_sweep=options))))
        result = call_mcp_tool(process, "chem_compute_call_tool", dict(
            server="visualization", tool="visualization_scientific_plot", arguments=args,
        ), next(request))["result"]
        assert result["kinetic_sweep"]["solver_invocations"] == 0
        with (project / "metal.csv").open(newline="") as f:
            table = list(csv.DictReader(f))
        assert table[0]["site_pool"] == "M" and float(table[0]["value"]) == pytest.approx(amount / 2)
        assert float(table[0]["surface_amount"]) == pytest.approx(amount)
        assert float(table[0]["pool_capacity"]) == 4
        assert table[4]["value"] == ""


def test_legacy_pool_basis_and_sparse_inventory():
    from chem_compute_campaign.kinetic_sweep import condition_sweep
    from chem_compute_campaign.kinetic_sweep_report import RecordedSweep, recorded_sweep

    item = multi_pool("a", 0, 1)
    net = item["handoff"]
    plot = dict(metric="site_fraction", site_pool="M", axis="potential_v", species="H*")
    net["page"]["plot"] = plot
    amounts = {"H*": .7, "*": 2.6, "X*": .3}

    def saved(_doc):
        return dict(coverage=amounts, reservoir_production_per_site_s={}, residual_s_inv=0.,
                    residual_resolution_s_inv=1e-14, residual_within_tolerance=True, steady_window="not_evaluated")

    result = condition_sweep(net, saved)
    assert result["plot"]["document"]["datasets"][0]["points"][0]["y"] == pytest.approx(.35)
    result.pop("site_pools")
    record = dict(item=item, parents={}, result=dict(status="ok", required_followups=[result]))

    def read(**patch):
        options = RecordedSweep.model_validate(dict(plot, include_table=True, **patch))
        return recorded_sweep(options, "a", {"a"}, {"a": record})

    assert read()["table"][0]["value"] == pytest.approx(.35)
    with pytest.raises(ValueError, match="select_recorded_site_pool"):
        read(species="X*")
    with pytest.raises(ValueError, match="site_pool_required"):
        read(site_pool=None)
    amounts.pop("*")
    missing = read()["table"][0]
    assert missing["value"] is None and missing["reason"] == "incomplete_site_pool_amounts"
    assert read(site_pool="X")["table"][0]["value"] == pytest.approx(.7)
    amounts["*"] = 2.7
    inconsistent = read()["table"][0]
    assert inconsistent["reason"] == "site_pool_balance_failure"
    assert inconsistent["value"] is None and inconsistent["pool_residual"] == pytest.approx(.1)
    del net["pools"]
    with pytest.raises(ValueError, match="select_recorded_site_pool"):
        read()
