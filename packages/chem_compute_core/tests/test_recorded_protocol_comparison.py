"""Time-integrated exchange, not an arithmetic mean of pulse endpoint rates."""

from itertools import count

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from test_kinetic_conditions import CAMPAIGN, _adsorption_exact, redox
from test_open_kinetics import competition


def test_pulse_windows_from_saved_mcp_receipts(tmp_path):
    def item(key, net):
        net.pop("time_s")
        return dict(task_id=key, task_family="microkinetics", gate_status="PASS", handoff=net)

    pulse = redox()
    durations = [.002, .005, .001, .004]
    potentials = [.08, -.06] * 2
    pulse["potential_protocol"] = dict(
        detail="summary", evidence="synthetic pulses",
        stages=[dict(potential_v=u, duration_s=t) for u, t in zip(potentials, durations, strict=True)],
    )
    layer = competition.__wrapped__()
    layer.update(skill_example("chem-reaction-kinetics", CAMPAIGN, case="reservoir-step")["task"]["handoff"])
    layer["film_boundary"] = dict(CO=dict(initial_activity=.2, exchange_s_inv=.7,
                                         amount_per_site_per_activity=2., evidence="synthetic film"))
    project = tmp_path / "project"
    project.mkdir()
    scope = dict(task_family="bridge_batch", project_id="test", source_ref="synthetic",
                 batch_ref="segments", changes_only=True)
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(project), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path / "data"))
    with start_mcp_server("compute", env_overrides=env) as process:
        initialize_mcp(process)
        ids = count(2)

        def invoke(**args):
            return call_mcp_tool(process, CAMPAIGN, dict(task=scope | args), next(ids))

        stored = invoke(items=[item("pulse", pulse), item("feed", layer)])
        assert stored["status"] == "ok", stored.get("rows")
        scope["since_token"] = stored["snapshot_token"]

        def read(task_id, **kwargs):
            return invoke(snapshot_page=dict(inspect=dict(task_id=task_id, kinetic_protocol=kwargs)))

        options = invoke(snapshot_page=dict(inspect=dict(task_id="pulse")))["kinetic_protocol_options"]
        assert options["stage_count"] == 4 and "H+" in options["species"] and "H*" in options["surface_species"]
        example = skill_example("chem-reaction-kinetics", CAMPAIGN, case="recorded-protocol-comparison")
        example["task"]["since_token"] = scope["since_token"]
        assert {k: example["task"][k] for k in scope} == scope
        response = invoke(snapshot_page=example["task"]["snapshot_page"])
        assert response.get("solver_invocations") == 0, response.get("caveats")
        assert response["snapshot_io"]["written_bytes"] == 0
        result = response["kinetic_protocol"]
        a, b = result["windows"]
        amounts = [0.]
        for u, t in zip(potentials, durations, strict=True):
            amounts.append(_adsorption_exact(amounts[-1], u, 0., 300., t))
        for i, row in enumerate(result["stages"]):
            assert row["potential_scale"] == "SHE" and row["potential_v"] == potentials[i]
            assert row["net_yield_per_site"] == pytest.approx(amounts[i] - amounts[i+1])
        assert a["mean_rate_per_site_s"] == pytest.approx(-amounts[2]/.007)
        assert b["initial_surface_amount"] == pytest.approx(amounts[2])
        assert b["final_surface_amount"] == pytest.approx(amounts[4])
        assert b["mean_rate_per_site_s"] == pytest.approx((amounts[2]-amounts[4])/.005)
        assert result["second_minus_first"]["mean_rate_per_site_s"] == pytest.approx(
            b["mean_rate_per_site_s"] - a["mean_rate_per_site_s"])
        document = result["plot"]["document"]
        dataset, = document["datasets"]
        assert sum(p["y"] is None for p in dataset["points"]) == 3
        assert dataset["points"][0]["y"] == pytest.approx(-amounts[1]/.002)
        assert dataset["points"][0]["y"] != pytest.approx(result["stages"][0]["endpoint_rate_per_site_s"])
        assert dataset["source"]["source_ref"]["snapshot_token"] == scope["since_token"]
        valid = call_mcp_tool(process, "chem_compute_call_tool", dict(
            server="visualization", tool="visualization_scientific_plot",
            arguments=dict(operation="validate", document=document),
        ), next(ids))["result"]
        assert valid["figure_identity"] == result["plot"]["figure_identity"]

        feed = read("feed", species="CO", surface_species="CO*")["kinetic_protocol"]
        window, = feed["windows"]
        assert window["net_yield_per_site"] == pytest.approx(-window["final_surface_amount"], abs=1e-9)
        assert window["film"]["initial_inventory_per_site"] == pytest.approx(.4)
        assert window["film"]["closure_error_per_site"] == pytest.approx(0., abs=1e-9)
        assert window["film"]["integrated_bulk_influx_per_site"] != pytest.approx(window["net_yield_per_site"])
        assert "kinetic_protocol" not in read("feed", species="CO*")
        assert "kinetic_protocol" not in read("pulse", species="H+", windows=[dict(first_stage=4, last_stage=5)])


def test_pulse_step_exchange_from_summary(tmp_path, monkeypatch):
    from _mcp_router_helpers import load_mcp_module

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    run = load_mcp_module("mcp_campaign_tools").chem_compute_campaign_plan_followups
    scope = dict(task_family="bridge_batch", project_id="test", source_ref="synthetic",
                 batch_ref="segments", changes_only=True)
    network = competition.__wrapped__()
    network.pop("time_s")
    network["species"]["N2"]["activity"] = 0.
    # Two equal parallel channels written in opposite directions, 2 CO each.
    adsorption = network["steps"][0]
    adsorption.update(reactants={"CO": 2, "*": 2}, products={"CO*": 2})
    network["steps"].append(dict(adsorption, ts="des", connectivity_evidence="des.irc",
                                 reactants=adsorption["products"], products=adsorption["reactants"]))
    stages = [
        dict(duration_s=t, reservoir=dict(activities={"CO": a}, evidence="synthetic feed"))
        for t, a in [(0.1, 1.), (0.2, 1.), (0.4, 0.)]
    ]

    def item(key, track):
        protocol = dict(evidence="synthetic", stages=stages, detail="summary", track_extents=track)
        return dict(task_id=key, task_family="microkinetics", gate_status="PASS",
                    handoff=dict(network, potential_protocol=protocol))

    response = run(dict(task=dict(scope, items=[item("tracked", True), item("plain", False)])))
    assert response["status"] == "ok", response.get("rows")

    def inspect(key, **options):
        page = dict(inspect=dict(task_id=key, **options))
        return run(dict(task=dict(scope, since_token=response["snapshot_token"], snapshot_page=page)))

    query = dict(species="CO", surface_species="CO*", include_step_exchange=True,
                 windows=[dict(first_stage=1, last_stage=2), dict(first_stage=3, last_stage=3)])
    saved = inspect("tracked", kinetic_protocol=query)
    assert "kinetic_protocol" in saved, saved.get("caveats")
    assert saved["solver_invocations"] == saved["snapshot_io"]["written_bytes"] == 0
    assert inspect("tracked")["kinetic_protocol_options"]["step_exchange_available"]
    assert not inspect("plain")["kinetic_protocol_options"]["step_exchange_available"]
    first, second = saved["kinetic_protocol"]["windows"]
    assert first["net_yield_per_site"] < 0 < second["net_yield_per_site"]
    for row in first, second:
        # No film or other CO sink. Each channel accounts for half the surface change.
        exchange = -row["surface_amount_change"]
        assert row["net_yield_per_site"] == pytest.approx(exchange)
        assert set(row["step_exchange"]) == {"tsC", "des"}
        for ts, nu in [("tsC", -2), ("des", 2)]:
            step = row["step_exchange"][ts]
            assert step["stoichiometric_coefficient"] == nu
            assert step["extent_per_site"] == pytest.approx(exchange / (2 * nu))
            assert step["net_yield_per_site"] == pytest.approx(exchange / 2)
            assert step["mean_rate_per_site_s"] == pytest.approx(exchange / (2 * row["duration_s"]))
    plain = inspect("plain", kinetic_protocol=query)["kinetic_protocol"]
    assert plain["step_exchange_unavailable"] == "reaction_extents_not_recorded"
    assert "step_exchange" not in plain["windows"][0]
    assert plain["windows"][0]["net_yield_per_site"] == pytest.approx(first["net_yield_per_site"])


def test_pulse_selectivity_uses_integrated_signed_moles(tmp_path, monkeypatch):
    import math

    from _mcp_router_helpers import load_mcp_module
    from scipy.constants import Boltzmann, Planck, elementary_charge

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    run = load_mcp_module("mcp_campaign_tools").chem_compute_campaign_plan_followups
    scope = dict(task_family="bridge_batch", project_id="test", source_ref="synthetic",
                 batch_ref="purge", changes_only=True)
    net = competition.__wrapped__()
    net.pop("time_s")
    net["initial"].update({"*": 0., "CO*": .5, "N2*": .5})
    net["steps"][1]["forward_barrier_ev"] = .73
    net["potential_protocol"] = dict(
        evidence="synthetic desorption and readsorption", detail="summary", selectivity_products=["CO", "N2"],
        stages=[
            dict(duration_s=t, reservoir=dict(activities={"CO": a, "N2": 0.}, evidence="synthetic"))
            for t, a in [(.03, 0.), (1., 0.), (.1, 8.)]
        ],
    )
    item = dict(task_id="gas", task_family="microkinetics", gate_status="PASS", handoff=net)
    stored = run(dict(task=dict(scope, items=[item])))
    assert stored["status"] == "ok", stored.get("rows")
    query = dict(species="CO", windows=[dict(first_stage=1, last_stage=2), dict(first_stage=3, last_stage=3)])
    page = dict(inspect=dict(task_id="gas", kinetic_protocol=query))
    saved = run(dict(task=dict(scope, since_token=stored["snapshot_token"], snapshot_page=page)))
    assert saved["solver_invocations"] == saved["snapshot_io"]["written_bytes"] == 0
    a, b = saved["kinetic_protocol"]["windows"]
    # Zero-feed desorption from two independent surface populations.
    kt = Boltzmann * 300
    expected = {}
    for product, barrier in [("CO", .76), ("N2", .73)]:
        rate = kt / Planck * math.exp(-barrier * elementary_charge / kt)
        expected[product] = .5 * (1 - math.exp(-rate * 1.03))
    assert a["product_net_yield_per_site"] == pytest.approx(expected)
    assert a["selectivity"]["values"]["CO"] == pytest.approx(expected["CO"] / sum(expected.values()))
    assert a["selectivity"]["denominator_per_site_s"] == pytest.approx(sum(expected.values()) / 1.03)
    assert a["selectivity"]["denominator_resolution_per_site_s"] == pytest.approx(2e-8)
    assert b["product_net_yield_per_site"]["CO"] < 0
    assert b["selectivity"]["status"] == "negative_net_product"
    assert b["selectivity"]["values"] is None
