import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from tracemalloc import get_traced_memory
from tracemalloc import start as start_tracing
from tracemalloc import stop as stop_tracing

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from scipy.constants import Boltzmann, Planck, elementary_charge
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from test_campaign_handoffs import plan
from test_open_kinetics import competition


def redox(voltage=0.1, temp=300.0):
    data = competition.__wrapped__()
    context = dict(temperature_k=temp, unit="eV", method_profile="test", reference_state="CHE")

    def state(formula, sites, charge=0):
        return dict(
            **context,
            formula=formula,
            sites=sites,
            charge=charge,
            g_ev=0.0,
            evidence="fixture",
            **({} if sites else dict(activity=1.0)),
        )

    data["species"] = {
        "*": state("", {"M": 1}),
        "H*": state("H", {"M": 1}),
        "H+": state("H", {}, 1),
        "e": state("", {}, -1),
    }
    data["initial"] = {"*": 1.0, "H*": 0.0}
    data["steps"] = [
        dict(
            data["steps"][0],
            **context,
            reactants={"*": 1, "H+": 1, "e": 1},
            products={"H*": 1},
            forward_barrier_ev=0.65,
        )
    ]
    data["che"] = dict(
        temperature_k=temp,
        potential_v=voltage,
        potential_reference_v=0.0,
        ph=0.0,
        ph_reference=0.0,
        convention=dict(potential_scale="SHE", potential_reference_scale="SHE"),
        electron="e",
        proton="H+",
        transfer_coefficients={"tsC": 0.5},
        model="linear_free_energy",
        reference_ref="fixture",
    )
    return data


@pytest.mark.parametrize("temp,voltage", [(300.0, 0.1), (350.0, -0.1)])
def test_balance(temp, voltage):
    out = plan(redox(voltage, temp), "microkinetics")
    assert out["status"] == "ok", out
    r = out["required_followups"][0]
    step = r["rates"][0]
    assert step["forward_barrier_ev"] == pytest.approx(0.65 + voltage / 2)
    assert step["reverse_barrier_ev"] == pytest.approx(0.65 - voltage / 2)
    ratio = math.exp(-voltage / (8.617333262e-5 * temp))
    assert step["forward_s_inv"] / step["reverse_s_inv"] == pytest.approx(ratio)
    assert r["coverage"]["H*"] == pytest.approx(ratio / (1 + ratio))
    assert not r["che"]["constant_potential_verified"]


def test_mismatch():
    data = redox()
    data["che"]["temperature_k"] = 325.0
    assert plan(data, "microkinetics")["status"] == "BLOCK"


def check(data):
    result = plan(data, "microkinetics")
    assert result["status"] == "ok", result
    return result["required_followups"][0]


def test_multistart():
    data = redox()
    data["steady_review"] = dict(initials=[{"*": 0.0, "H*": 1.0}], coverage_tolerance=1e-6)
    out = check(data)
    assert out["steady_review"]["status"] == "consistent_sampled_endpoints"
    data["time_s"] = 1e-10
    assert check(data)["steady_review"]["status"] == "unresolved"


CAMPAIGN = "chem_compute_campaign_plan_followups"


def _discover_mkm(process, schema):
    initialize_mcp(process)
    assert call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["status"] == "ok"
    listing = call_mcp_tool(
        process,
        "chem_compute_list_tools",
        dict(server="chem-compute", tool=CAMPAIGN, detail="full"),
        3,
    )
    assert listing["tools"][0]["inputSchema"]["required"] == ["task"]
    return call_mcp_tool(
        process,
        CAMPAIGN,
        {"task": {"task_family": "microkinetics", "schema": schema}},
        4,
    )["schema"]


def _adsorption_exact(initial, voltage, ph, temperature, duration):
    kt = Boltzmann * temperature / elementary_charge
    delta = voltage + kt * math.log(10) * ph
    prefactor = Boltzmann * temperature / Planck
    forward = prefactor * math.exp(-(0.65 + 0.5 * delta) / kt)
    reverse = prefactor * math.exp(-(0.65 - 0.5 * delta) / kt)
    equilibrium = forward / (forward + reverse)
    return equilibrium + (initial - equilibrium) * math.exp(-(forward + reverse) * duration)


def test_stdio_potential_step_continuity_and_recovery():
    args = skill_example("chem-reaction-kinetics", CAMPAIGN, case="electrochemical-step")
    data = redox()
    del data["time_s"]
    data["che"]["potential_range_v"] = [-0.2, 0.2]
    data.update(args["task"]["handoff"])
    args["task"]["handoff"] = data
    process = start_mcp_server("compute")
    try:
        schema = _discover_mkm(process, "potential_protocol")
        assert "potential_protocol" in schema["required"]
        reply = call_mcp_tool(process, CAMPAIGN, args, 5)
        out = reply["required_followups"][0]
        first, second = out["segments"]
        a = first["prediction"]["coverage"]["H*"]
        assert a == pytest.approx(_adsorption_exact(0.0, 0.08, 0.0, 300.0, 0.002))
        assert second["start_s"] == first["end_s"] == 0.002
        assert second["prediction"]["history"][0]["coverage"]["H*"] == pytest.approx(a)
        b = second["prediction"]["coverage"]["H*"]
        assert b == pytest.approx(_adsorption_exact(a, -0.06, 0.0, 300.0, 0.005))
        assert out["yield_per_site"] == pytest.approx({"H+": -b, "e": -b})
        data["potential_protocol"]["stages"][1]["potential_v"] = 1.0
        failed = call_mcp_tool(process, CAMPAIGN, args, 6)
        assert failed["status"] == "BLOCK"
        assert "potential_range_requires" in repr(failed["caveats"])
        data["potential_protocol"]["stages"][1]["potential_v"] = -0.06
        assert call_mcp_tool(process, CAMPAIGN, args, 7)["required_followups"][0] == out
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_stdio_reservoir_step_transports_layer_and_surface_state():
    args = skill_example("chem-reaction-kinetics", CAMPAIGN, case="reservoir-step")
    data = competition.__wrapped__()
    data.pop("time_s")
    data.update(args["task"]["handoff"])
    args["task"]["handoff"] = data
    data["film_boundary"] = {
        "CO": dict(initial_activity=0.2, exchange_s_inv=0.7,
                   amount_per_site_per_activity=2.0, evidence="finite layer fixture")
    }
    process = start_mcp_server("compute")
    try:
        schema = _discover_mkm(process, "potential_protocol")
        assert "reservoir" in schema["$defs"]["PotentialStage"]["properties"]
        out = call_mcp_tool(process, CAMPAIGN, args, 5)["required_followups"][0]
        first, last = out["segments"]
        a, b = first["prediction"], last["prediction"]
        assert a["reservoir_activities"] == {"CO": 0.5, "N2": 1.0}
        assert b["reservoir_activities"] == {"CO": 3.0, "N2": 1.0}
        assert b["history"][0]["film_activities"]["CO"] == a["film_boundary"]["CO"]["activity"]
        assert b["history"][0]["coverage"] == a["coverage"]
        assert last["reservoir"]["evidence"] == "relative to fixture standard"
        assert out["yield_per_site"]["CO"] == pytest.approx(-b["coverage"]["CO*"], abs=1e-10)
        control = data["potential_protocol"]["stages"][1]["reservoir"]["activities"]
        control["CO*"] = control.pop("CO")
        rejected = call_mcp_tool(process, CAMPAIGN, args, 6)
        assert rejected["status"] == "BLOCK"
        assert "activity_override_requires_non_CHE_reservoir:CO*" in repr(rejected["caveats"])
        control["CO"] = control.pop("CO*")
        assert call_mcp_tool(process, CAMPAIGN, args, 7)["required_followups"][0] == out
    finally:
        process.terminate()
        process.wait(timeout=10)

    rate = Boltzmann * 300 / Planck * math.exp(-0.76 * elementary_charge / (Boltzmann * 300))
    state = [0.0, 0.0, 0.4]
    for duration, bulk, segment in zip((0.2, 0.3), (0.5, 3.0), out["segments"], strict=True):
        def rhs(_time, values, bulk=bulk):
            co, nitrogen, layer = values
            vacant = 1 - co - nitrogen
            co_rate = rate * (vacant * layer / 2 - co)
            return co_rate, rate * (vacant - nitrogen), 0.7 * (2 * bulk - layer) - co_rate

        reference = solve_ivp(rhs, (0, duration), state, method="Radau", rtol=1e-12, atol=1e-14)
        assert reference.success
        state = reference.y[:, -1]
        prediction = segment["prediction"]
        assert prediction["coverage"]["CO*"] == pytest.approx(state[0], abs=5e-10)
        assert prediction["coverage"]["N2*"] == pytest.approx(state[1], abs=5e-10)
        assert prediction["film_boundary"]["CO"]["activity"] == pytest.approx(state[2] / 2, abs=5e-10)


def test_potential_protocol_reports_cumulative_competing_product_selectivity(tmp_path):
    args = skill_example("chem-reaction-kinetics", CAMPAIGN, case="product-feed-step")
    data = competition.__wrapped__()
    data.pop("time_s")
    data.update(args["task"]["handoff"])
    protocol = data["potential_protocol"]
    for name, barrier in (("B", 0.70), ("C", 0.82)):
        data["species"][name] = dict(data["species"]["CO"], pressure_bar=0.0)
        data["steps"].append(
            dict(
                data["steps"][0],
                reactants={"CO*": 1},
                products={name: 1, "*": 1},
                ts=f"release-{name}",
                forward_barrier_ev=barrier,
            )
        )
    args["task"]["handoff"] = data
    process = start_mcp_server(
        "compute",
        env_overrides={
            "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
        },
    )
    try:
        schema = _discover_mkm(process, "potential_protocol")
        assert "detail" in schema["$defs"]["PotentialProtocol"]["properties"]
        summary = call_mcp_tool(process, CAMPAIGN, args, 5)["required_followups"][0]
        protocol["detail"] = "full"
        result = call_mcp_tool(process, CAMPAIGN, args, 6)["required_followups"][0]
        assert summary["yield_per_site"] == result["yield_per_site"]
        assert summary["selectivity"] == result["selectivity"]
        assert summary["condition_context"] == result["condition_context"] == dict(
            temperature_k=300.0, reference_state="fixture-1bar", method_profile="test", unit="eV"
        )
        assert summary["selectivity"]["denominator_resolution_per_site_s"] == pytest.approx(2e-8)
        assert len(json.dumps(summary)) < len(json.dumps(result)) / 2
        for compact, full in zip(summary["segments"], result["segments"], strict=True):
            assert compact["selectivity"] == full["selectivity"]
            assert "history" not in compact["prediction"]
            assert compact["prediction"]["coverage"] == full["prediction"]["coverage"]
        protocol["selectivity_products"] = ["B", "CO*"]
        rejected = call_mcp_tool(process, CAMPAIGN, args, 7)
        assert "products_require_reservoir_species" in repr(rejected["caveats"])
        protocol["selectivity_products"] = ["B", "C"]
        assert call_mcp_tool(process, CAMPAIGN, args, 8)["required_followups"][0] == result
    finally:
        process.terminate()
        process.wait(timeout=10)
    selectivity = result["selectivity"]
    assert selectivity["status"] == "resolved"
    assert sum(selectivity["values"].values()) == pytest.approx(1.0)
    thermal_ev = Boltzmann * 300 / elementary_charge
    fraction = 1 / (1 + math.exp(-(0.82 - 0.70) / thermal_ev))
    assert selectivity["values"]["B"] == pytest.approx(fraction, abs=1e-10)
    for row in result["segments"]:
        assert row["selectivity"]["values"]["B"] == pytest.approx(fraction, abs=1e-10)
    assert result["selectivity_basis"] == "cumulative_net_reservoir_production_over_protocol"


def test_stdio_potential_and_film_inventory_against_independent_radau(tmp_path):
    args = skill_example("chem-reaction-kinetics", CAMPAIGN, case="electrochemical-step")
    net = redox()
    competing = competition.__wrapped__()
    context = {key: net["species"]["*"][key] for key in ("reference_state", "method_profile")}
    for name in ("CO", "CO*"):
        net["species"][name] = dict(competing["species"][name], **context)
    net["steps"].append(dict(competing["steps"][0], **context, ts="neutral-adsorption"))
    net["initial"]["CO*"] = 0.0
    net["film_boundary"] = {"CO": dict(initial_activity=0.2, exchange_s_inv=0.7,
        amount_per_site_per_activity=2.0, evidence="synthetic film")}
    net["lateral_interactions"] = dict(
        model="quadratic_mean_field", interactions_ev_per_amount={
            "H*": {"H*": 0.04, "CO*": 0.02},
            "CO*": {"H*": 0.02, "CO*": 0.03},
        }, evidence="synthetic interaction matrix",
    )
    net.pop("time_s")
    net.update(args["task"]["handoff"])
    args["task"]["handoff"] = net
    stages = net["potential_protocol"]["stages"]
    for stage, bulk in zip(stages, (0.3, 2.8), strict=True):
        stage["reservoir"] = dict(activities={"CO": bulk}, evidence="synthetic inlet")
    stages[1]["ph"] = 1.0
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path)
    })
    try:
        assert "potential_protocol" in _discover_mkm(process, "potential_protocol")["required"]
        response = call_mcp_tool(process, CAMPAIGN, args, 5)
        assert response["status"] == "ok", response
        prediction = response["required_followups"][0]
        stages[1]["reservoir"]["activities"]["H+"] = 0.2
        failed = call_mcp_tool(process, CAMPAIGN, args, 6)
        assert "activity_override_requires_non_CHE_reservoir:H+" in repr(failed["caveats"])
        del stages[1]["reservoir"]["activities"]["H+"]
        assert call_mcp_tool(process, CAMPAIGN, args, 7)["required_followups"][0] == prediction
        net["film_boundary"]["CO"]["exchange_s_inv"] = 0.0
        closed = call_mcp_tool(process, CAMPAIGN, args, 8)["required_followups"][0]
        seal = closed["film_inventory"]["CO"]
        assert seal["integrated_bulk_influx_per_site"] == 0.0
        adsorbed = closed["segments"][-1]["prediction"]["coverage"]["CO*"]
        assert seal["final_inventory_per_site"] + adsorbed == pytest.approx(0.4, abs=1e-11)
        assert seal["closure_error_per_site"] == pytest.approx(0.0, abs=1e-11)
    finally:
        process.terminate()
        process.wait(timeout=10)
    kt = Boltzmann * 300 / elementary_charge
    prefactor = Boltzmann * 300 / Planck
    co_rate = prefactor * math.exp(-0.76 / kt)
    state = [0.0, 0.0, 0.4, 0.0]
    for stage, row in zip(stages, prediction["segments"], strict=True):
        bulk = stage["reservoir"]["activities"]["CO"]
        shift = 0.5 * (stage["potential_v"] + kt * math.log(10) * stage.get("ph", 0.0))
        h_forward = prefactor * math.exp(-(0.65 + shift) / kt)
        h_reverse = prefactor * math.exp(-(0.65 - shift) / kt)

        def derivative(_time, values, bulk, h_forward, h_reverse):
            h, co, film, _ = values
            vacant = 1 - co - h
            co_mu = 0.02 * h + 0.03 * co
            h_mu = 0.04 * h + 0.02 * co
            adsorption = co_rate * (vacant * film / 2 - co * math.exp(co_mu / kt))
            exchange = 0.7 * (2 * bulk - film)
            h_net = h_forward * vacant - h_reverse * h * math.exp(h_mu / kt)
            return h_net, adsorption, exchange - adsorption, exchange

        independent = solve_ivp(derivative, (0, stage["duration_s"]), state, method="Radau",
                                rtol=1e-12, atol=1e-14, args=(bulk, h_forward, h_reverse))
        assert independent.success
        state = independent.y[:, -1]
        assert row["prediction"]["coverage"]["H*"] == pytest.approx(state[0], abs=5e-9)
        assert row["prediction"]["coverage"]["CO*"] == pytest.approx(state[1], abs=5e-9)
        for reaction in row["prediction"]["rates"]:
            assert reaction["instantaneous_forward_s_inv"] / reaction[
                "instantaneous_reverse_s_inv"
            ] == pytest.approx(math.exp(-reaction["instantaneous_reaction_ev"] / kt))
    inventory = prediction["film_inventory"]["CO"]
    assert inventory["final_inventory_per_site"] == pytest.approx(state[2], abs=5e-9)
    assert inventory["integrated_bulk_influx_per_site"] == pytest.approx(state[3], abs=5e-9)
    assert inventory["closure_error_per_site"] == pytest.approx(0, abs=1e-10)


def test_stdio_reservoir_sweep_pages_keep_named_activity_controls():
    args = skill_example("chem-reaction-kinetics", CAMPAIGN, case="reservoir-grid")
    data = competition.__wrapped__()
    data.update(args["task"]["handoff"])
    args["task"]["handoff"] = data
    process = start_mcp_server("compute")
    try:
        schema = _discover_mkm(process, "condition_sweep")
        assert "reservoir_cases" in schema["$defs"]["SweepGrid"]["properties"]
        first = call_mcp_tool(process, CAMPAIGN, args, 5)["required_followups"][0]
        assert first["total_conditions"] == 2
        row = first["conditions"][0]
        assert row["reservoir"]["id"] == "lean"
        assert row["prediction"]["coverage"]["CO*"] == pytest.approx(0.5 / 2.5)
        data["page"] = dict(cursor=first["next_cursor"], limit=1, detail="full")
        last = call_mcp_tool(process, CAMPAIGN, args, 6)["required_followups"][0]
        row = last["conditions"][0]
        assert row["reservoir"]["id"] == "rich" and row["index"] == 1
        assert row["prediction"]["reservoir_activities"] == {"CO": 3.0, "N2": 1.0}
        assert row["prediction"]["coverage"]["CO*"] == pytest.approx(3 / 5)
        controls = data["condition_sweep"]["reservoir_cases"][1]["activities"]
        controls["CO"] = 2.0
        failed = call_mcp_tool(process, CAMPAIGN, args, 7)
        assert "cursor_does_not_match_input_grid" in repr(failed["caveats"])
        controls["CO"] = 3.0
        assert call_mcp_tool(process, CAMPAIGN, args, 8)["required_followups"][0] == last
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_stdio_electrochemical_sweep_temperature_failure_and_restart():
    args = skill_example("chem-reaction-kinetics", CAMPAIGN, case="electrochemical-grid")
    data = redox()
    data.update(args["task"]["handoff"])
    args["task"]["handoff"] = data
    data["time_s"] = 0.01
    data["che"]["potential_range_v"] = [-0.065, 0.05]
    data["che"]["potential_v"] = 0.0
    data["condition_sweep"]["temperatures"] = [
        dict(
            temperature_k=t,
            species_g_ev={name: 0.0 for name in data["species"]},
            forward_barriers_ev={"tsC": 0.65},
            evidence=f"analytic {t:g} K",
        )
        for t in (290.0, 320.0)
    ]
    process = start_mcp_server("compute")
    try:
        assert "condition_sweep" in _discover_mkm(process, "condition_sweep")["required"]
        first = call_mcp_tool(process, CAMPAIGN, args, 5)["required_followups"][0]
        assert first["total_conditions"] == 12 and first["attempted_conditions"] == 2
        assert first["evaluated_conditions"] == 2 and first["failed_conditions"] == 0
        assert [row["index"] for row in first["conditions"]] == [0, 1]
        for row in first["conditions"]:
            expected = _adsorption_exact(0.0, row["potential_v"], row["ph"], 290.0, 0.01)
            assert row["prediction"]["coverage"]["H*"] == pytest.approx(expected)
    finally:
        process.terminate()
        process.wait(timeout=10)

    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        data["page"] = dict(limit=6, cursor=first["next_cursor"])
        continued = call_mcp_tool(process, CAMPAIGN, args, 5)["required_followups"][0]
        assert [row["index"] for row in continued["conditions"]] == list(range(2, 8))
        assert continued["evaluated_conditions"] == 4 and continued["failed_conditions"] == 2
        assert [row["index"] for row in continued["conditions"] if row["status"] == "failed"] == [
            4,
            5,
        ]
        assert continued["conditions"][-1]["temperature_k"] == 320.0
        data["che"]["potential_range_v"][1] = 0.09
        stale = call_mcp_tool(process, CAMPAIGN, args, 6)
        assert stale["status"] == "BLOCK"
        assert "cursor_does_not_match_input_grid" in repr(stale["caveats"])
        data["page"] = dict(offset=4, limit=1, detail="full")
        recovered = call_mcp_tool(process, CAMPAIGN, args, 7)["required_followups"][0]
        row = recovered["conditions"][0]
        assert row["status"] == "evaluated"
        assert row["prediction"]["che"]["potential_v"] == 0.08

        data["condition_sweep"] = dict(
            potentials_v=[0.0005 * i for i in range(101)],
            ph_values=[0.01 * i for i in range(100)],
        )
        data["page"] = dict(offset=10_097, limit=2)
        late = call_mcp_tool(process, CAMPAIGN, args, 8)["required_followups"][0]
        assert late["total_conditions"] == 10_100
        assert [row["status"] for row in late["conditions"]] == ["evaluated", "evaluated"]
        for sample in late["conditions"]:
            value = _adsorption_exact(0.0, sample["potential_v"], sample["ph"], 300.0, 0.01)
            assert sample["prediction"]["coverage"]["H*"] == pytest.approx(value)
        data["page"] = dict(limit=2, cursor=dict(late["next_cursor"], offset=10_098))
        damaged = call_mcp_tool(process, CAMPAIGN, args, 9)
        assert "cursor_position_corrupted" in repr(damaged["caveats"])
        data["page"]["cursor"] = late["next_cursor"]
        last = call_mcp_tool(process, CAMPAIGN, args, 10)["required_followups"][0]
        assert last["attempted_conditions"] == 1 and last["next_cursor"] is None
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_four_axis_sweep_matches_coupled_competition_and_guards_che_activity():
    data = redox(voltage=0)
    base = competition.__wrapped__()
    context = {key: data["species"]["*"][key] for key in ("reference_state", "method_profile")}
    for name in ("CO", "CO*"):
        data["species"][name] = dict(base["species"][name], **context)
    data["steps"].append(dict(base["steps"][0], **context, ts="neutral-adsorption"))
    data["initial"]["CO*"] = 0.0
    data["time_s"] = 0.02
    grid = dict(
        temperatures=[
            dict(
                temperature_k=t,
                species_g_ev=dict.fromkeys(data["species"], 0.0),
                forward_barriers_ev={"tsC": 0.65, "neutral-adsorption": 0.76},
                evidence=f"synthetic energies at {t} K",
            )
            for t in (290.0, 320.0)
        ],
        potentials_v=[-0.06, 0.06],
        ph_values=[0.0, 2.0],
        reservoir_cases=[
            dict(id="lean", activities={"CO": 0.4}, evidence="synthetic"),
            dict(id="rich", activities={"CO": 3.2}, evidence="synthetic"),
        ],
    )
    data.update(condition_sweep=grid, page=dict(offset=6, limit=4))
    result = check(data)
    rows = result["conditions"]
    assert result["total_conditions"] == 16 and result["failed_conditions"] == 0
    assert [row["index"] for row in rows] == [6, 7, 8, 9]
    assert [row["temperature_k"] for row in rows] == [290.0, 290.0, 320.0, 320.0]
    for row in rows:
        t = row["temperature_k"]
        kt = Boltzmann * t / elementary_charge
        delta = row["potential_v"] + kt * math.log(10) * row["ph"]
        prefactor = Boltzmann * t / Planck
        hf = prefactor * math.exp(-(0.65 + 0.5 * delta) / kt)
        hr = prefactor * math.exp(-(0.65 - 0.5 * delta) / kt)
        co_rate = prefactor * math.exp(-0.76 / kt)
        cf = co_rate * row["reservoir"]["activities"]["CO"]
        # The augmented last coordinate supplies the constant feed terms.
        matrix = [[-(hf + hr), -hf, hf], [-cf, -(cf + co_rate), cf], [0, 0, 0]]
        h, co, _ = expm([[0.02 * term for term in line] for line in matrix])[:, 2]
        assert row["prediction"]["coverage"] == pytest.approx(
            {"H*": h, "CO*": co, "*": 1 - h - co}, abs=3e-10
        )
    grid["reservoir_cases"][0]["activities"]["H+"] = 0.1
    assert "activity_override_requires_non_CHE_reservoir:H+" in repr(
        plan(data, "microkinetics")["caveats"]
    )


def test_sweep_materializes_only_requested_slice_with_over_ten_thousand_conditions():
    from chem_compute_campaign.kinetic_sweep import condition_sweep

    data = redox()
    data["condition_sweep"] = dict(
        potentials_v=[0.001 * x for x in range(101)],
        ph_values=[0.1 * x for x in range(100)],
    )
    data["page"] = dict(offset=10_097, limit=2, detail="summary")
    calls = []

    def count(document):
        calls.append((document["che"]["potential_v"], document["che"]["ph"]))
        return dict(
            coverage={},
            reservoir_production_per_site_s={},
            residual_s_inv=0.0,
            residual_resolution_s_inv=1e-14,
            residual_within_tolerance=True,
            steady_window="not_evaluated",
        )

    result = condition_sweep(data, count)
    assert result["total_conditions"] == 10_100
    assert result["attempted_conditions"] == 2
    assert calls == [(0.1, 0.1 * 97), (0.1, 0.1 * 98)]
    assert result["next_cursor"]["offset"] == 10_099
    data["page"] = dict(cursor=result["next_cursor"], limit=8)
    result = condition_sweep(data, count)
    assert result["attempted_conditions"] == 1 and result["next_cursor"] is None
    assert len(calls) == 3


def test_stdio_large_sweep_two_readers_and_summary_detail_equivalence(tmp_path):
    arguments = skill_example("chem-reaction-kinetics", CAMPAIGN, case="electrochemical-grid")
    data = redox(voltage=0.0)
    data.update(arguments["task"]["handoff"])
    arguments["task"]["handoff"] = data
    data["time_s"] = 0.004
    data["condition_sweep"] = dict(
        potentials_v=[i * 0.0005 for i in range(101)],
        ph_values=[i * 0.01 for i in range(100)],
    )
    data["page"] = dict(offset=10_000, limit=2)
    original = deepcopy(arguments)

    def reader(index):
        root = tmp_path / str(index)
        root.mkdir()
        project, evidence = root / "project", root / "evidence"
        project.mkdir()
        evidence.mkdir()
        process = start_mcp_server(
            "compute",
            env_overrides={
                "CHEM_COMPUTE_PROJECT_ROOT": str(project),
                "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
            },
        )
        own = deepcopy(arguments)
        durations = {}
        try:
            _discover_mkm(process, "condition_sweep")
            for number, label in enumerate(("cold", "repeat"), 5):
                started = time.perf_counter()
                result = call_mcp_tool(process, CAMPAIGN, own, number)["required_followups"][0]
                durations[label] = time.perf_counter() - started
                if label == "cold":
                    cold = result
                else:
                    assert result == cold
            assert result["total_conditions"] == 10_100
            own["task"]["handoff"]["page"] = dict(offset=10_000, limit=1, detail="full")
            full = call_mcp_tool(process, CAMPAIGN, own, 7)["required_followups"][0]
            for name, value in cold["conditions"][0]["prediction"].items():
                assert full["conditions"][0]["prediction"][name] == value
            assert len(json.dumps(full)) > len(json.dumps(cold))
            own["task"]["handoff"]["page"] = dict(cursor=cold["next_cursor"], limit=2)
            resumed = call_mcp_tool(process, CAMPAIGN, own, 8)["required_followups"][0]
            assert [row["index"] for row in resumed["conditions"]] == [10_002, 10_003]
            own["task"]["handoff"]["che"]["potential_reference_v"] = 0.01
            rejected = call_mcp_tool(process, CAMPAIGN, own, 9)
            assert rejected["status"] == "BLOCK"
            assert "cursor_does_not_match_input_grid" in repr(rejected["caveats"])
            return cold, {
                "reader": index,
                "seconds": durations,
                "argument_bytes": len(json.dumps(arguments).encode()),
                "summary_bytes": len(json.dumps(cold).encode()),
                "full_one_condition_bytes": len(json.dumps(full).encode()),
            }
        finally:
            process.terminate()
            process.wait(timeout=10)

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(reader, range(2)))
    assert arguments == original
    assert results[0][0] == results[1][0]
    print(json.dumps({"synthetic_grid_conditions": 10_100, "readers": [row[1] for row in results]}))


def test_sweep_memory_is_independent_of_cartesian_product_size():
    from chem_compute_campaign.kinetic_sweep import condition_sweep

    data = redox(voltage=0.0)
    data["condition_sweep"] = dict(
        potentials_v=[i * 0.0005 for i in range(101)], ph_values=[i * 0.01 for i in range(100)]
    )
    data["page"] = dict(offset=10_000, limit=1)
    seen = []

    def evaluate(document):
        seen.append(document["che"]["potential_v"])
        return dict(
            coverage={},
            reservoir_production_per_site_s={},
            residual_s_inv=0.0,
            residual_resolution_s_inv=1e-14,
            residual_within_tolerance=True,
            steady_window="not_evaluated",
        )

    condition_sweep(data, evaluate)
    seen.clear()
    start_tracing()
    try:
        started = time.perf_counter()
        result = condition_sweep(data, evaluate)
        elapsed = time.perf_counter() - started
        _, peak = get_traced_memory()
    finally:
        stop_tracing()
    assert result["total_conditions"] == 10_100 and seen == [0.05]
    assert peak < 2_000_000
    print(
        json.dumps(
            {
                "grid_conditions": 10_100,
                "page_limit": 1,
                "peak_python_bytes": peak,
                "page_preparation_seconds": elapsed,
            }
        )
    )


def test_potential_protocol_rejects_late_invalid_times_before_integration():
    from chem_compute_campaign.kinetic_conditions import potential_protocol

    args = skill_example("chem-reaction-kinetics", CAMPAIGN, case="electrochemical-step")
    data = redox()
    del data["time_s"]
    data.update(args["task"]["handoff"])
    data["potential_protocol"]["stages"][-1]["sample_times_s"] = [0.0, 0.1]
    calls = []
    with pytest.raises(ValueError, match="ordered_sample_times_within_duration"):
        potential_protocol(data, lambda request: calls.append(request))
    assert calls == []


def test_control(competition):
    data = competition
    data["species"]["out"] = dict(data["species"]["CO"], pressure_bar=0.0)
    data["steps"].append(
        dict(data["steps"][0], reactants={"CO*": 1}, products={"out": 1, "*": 1}, ts="release")
    )
    data["steady_review"] = dict(
        initials=[{"*": 0.0, "CO*": 1.0, "N2*": 0.0}],
        coverage_tolerance=1e-6,
        product="out",
        step_ev=0.0001,
    )
    data["time_s"] = 150.0
    out = check(data)["steady_review"]
    assert sum(out["degree_of_rate_control"].values()) == pytest.approx(1, abs=1e-4)
    data["steady_review"]["step_ev"] = 1.0
    base = check(data)
    partial = base["steady_review"]
    assert partial["status"] == "consistent_sampled_endpoints"
    assert partial["control_unavailable"] == "invalid_barrier_perturbation"
    assert partial["perturbation_failure"]["shift_ev"] == -1.0
    assert "degree_of_rate_control" not in partial
    data["steady_review"]["step_ev"] = 0.0001
    assert check(data)["steady_review"] == out


def test_double_count():
    data = redox()
    data["species"]["H+"]["activity"] = 0.1
    assert plan(data, "microkinetics")["status"] == "BLOCK"


def test_competing_products_selectivity_control_and_covariance(competition):
    data = competition
    data["steps"] = data["steps"][:1]
    for name, barrier in (("B", 0.76), ("C", 0.79)):
        data["species"][name] = dict(data["species"]["CO"], pressure_bar=0.0)
        data["steps"].append(
            dict(
                data["steps"][0],
                reactants={"CO*": 1},
                products={name: 1, "*": 1},
                ts=name,
                forward_barrier_ev=barrier,
            )
        )
    data["steady_review"] = dict(
        initials=[{"*": 0.0, "CO*": 1.0, "N2*": 0.0}],
        coverage_tolerance=1e-7,
        product="B",
        products=["B", "C"],
        step_ev=1e-5,
        barrier_covariance_ev2=[[1e-6, 0, 0], [0, 2e-6, 1e-6], [0, 1e-6, 2e-6]],
    )
    data["time_s"] = 150.0
    result = check(data)["steady_review"]
    kt = Boltzmann * 300 / elementary_charge
    b_fraction = 1 / (1 + math.exp(-0.03 / kt))
    assert result["selectivity"]["B"] == pytest.approx(b_fraction)
    control = result["degree_of_selectivity_control"]
    rate_control = result["degree_of_product_rate_control"]
    assert rate_control["B"] == result["degree_of_rate_control"]
    assert sum(rate_control["B"].values()) == pytest.approx(1, abs=1e-8)
    assert sum(rate_control["C"].values()) == pytest.approx(1, abs=1e-8)
    assert control["B"] == pytest.approx(
        {"tsC": 0, "B": 1 - b_fraction, "C": b_fraction - 1}, abs=1e-8
    )
    assert control["C"]["B"] == pytest.approx(-b_fraction, abs=1e-8)
    joint = result["production_selectivity_covariance"]
    assert [row["product"] for row in joint["order"]] == ["B", "C", "B", "C"]
    assert joint["matrix"][2][3] == pytest.approx(-(result["selectivity_sigma"]["B"] ** 2))


def test_stdio_steady_control_sweep_binds_che_and_keeps_point_failures(tmp_path):
    args = skill_example("chem-reaction-kinetics", CAMPAIGN, case="electrochemical-control-sweep")
    net = redox(voltage=0.0)
    net["che"]["potential_range_v"] = [-0.2, 0.2]
    net.update(args["task"]["handoff"])
    args["task"]["handoff"] = net
    for product, barrier in (("B", 0.69), ("C", 0.72)):
        species = dict(net["species"]["H+"], formula="H2", charge=0, activity=0.0)
        net["species"][product] = species
        net["steps"].append(dict(
            net["steps"][0], ts=product, reactants={"H*": 2}, products={product: 1, "*": 2},
            forward_barrier_ev=barrier, connectivity_evidence=f"synthetic {product} channel",
        ))
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path)
    })
    try:
        schema = _discover_mkm(process, "condition_sweep")
        assert "$ref" in schema["properties"]["steady_review"]["anyOf"][0]
        first = call_mcp_tool(process, CAMPAIGN, args, 5)["required_followups"][0]
        assert (first["evaluated_conditions"], first["failed_conditions"]) == (1, 1)
        row, rejected = first["conditions"]
        assert (row["potential_v"], row["ph"]) == (-0.06, 1.0)
        assert "potential_range_requires" in rejected["reason"]
        review = row["prediction"]["steady_review"]
        assert review["status"] == "consistent_sampled_endpoints"
        assert sum(review["degree_of_product_rate_control"]["B"].values()) == pytest.approx(
            1.0, abs=1e-7
        )
        assert sum(review["degree_of_selectivity_control"]["B"].values()) == pytest.approx(
            0.0, abs=1e-7
        )
        net["page"] = dict(cursor=first["next_cursor"])
        remaining = call_mcp_tool(process, CAMPAIGN, args, 6)["required_followups"][0]
        assert remaining["conditions"][0]["potential_v"] == 0.05
        net["condition_sweep"]["potentials_v"][1] = 0.03
        stale = call_mcp_tool(process, CAMPAIGN, args, 7)
        assert "cursor_does_not_match_input_grid" in repr(stale["caveats"])
        net["page"] = {"limit": 2}
        recovered = call_mcp_tool(process, CAMPAIGN, args, 8)["required_followups"][0]
        assert recovered["failed_conditions"] == 0
        assert recovered["conditions"][0] == row
        other = recovered["conditions"][1]
        assert other["prediction"]["coverage"]["H*"] < row["prediction"]["coverage"]["H*"]
        net["page"] = dict(detail="full", offset=1, limit=1)
        detail = call_mcp_tool(process, CAMPAIGN, args, 9)["required_followups"][0]["conditions"][0]
        check_review = detail["prediction"]["steady_review"]
        assert check_review["degree_of_product_rate_control"] == (
            other["prediction"]["steady_review"]["degree_of_product_rate_control"]
        )
        assert check_review["starts"]
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_distinct(competition):
    competition["steps"] = competition["steps"][:1]
    competition["steady_review"] = dict(
        initials=[{"*": 0.5, "CO*": 0.0, "N2*": 0.5}], coverage_tolerance=1e-5
    )
    r = check(competition)["steady_review"]
    assert r["status"] == "distinct_stationary_candidates" and not r["uniqueness_proven"]
    assert r["same_conservation_class"] is False


def thermal(data):
    from test_campaign_molecular_kinetics import model

    report = model()["molecular"]
    for r in report["conformers"]:
        r["electronic_hartree"] -= 0.001
        r["thermal_correction_hartree"] = 0.001
    for row in [*data["species"].values(), *data["steps"]]:
        row["reference_state"] = "gas-1atm"
    data["species"]["A"] = data["species"].pop("CO")
    del data["species"]["A"]["g_ev"]
    data["steps"][0]["reactants"] = {"*": 1, "A": 1}
    data["molecular_thermal"] = dict(
        report=report,
        species="A",
        sha256="0" * 64,
        method_profile="test",
        formula="CO",
        alignment_ref="aligned-fixture",
        aligned_electronic_ev=0.0,
    )
    return data


def test_thermal(competition):
    data = thermal(competition)
    assert check(data)["species"]["A"]["g_ev"] == pytest.approx(0.027211386)
    data["molecular_thermal"]["report"]["conditions"]["temperature_k"] = 310.0
    assert plan(data, "microkinetics")["status"] == "BLOCK"


def test_sweep_plot_keeps_ph_scale_reference_and_failed_points_through_export(tmp_path):
    from hashlib import sha256

    args = skill_example("chem-reaction-kinetics", CAMPAIGN, case="electrochemical-grid")
    net = redox(voltage=0.0)
    net.update(args["task"]["handoff"])
    args["task"]["handoff"] = net
    net["che"]["potential_range_v"] = [-0.065, 0.05]
    net["che"]["convention"]["potential_scale"] = "RHE"
    net["page"] = dict(limit=6)
    project = tmp_path / "project"
    project.mkdir()
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(project), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path / "evidence"))
    with start_mcp_server("compute", env_overrides=env) as server:
        schema = _discover_mkm(server, "condition_sweep")

        def sweep(number):
            reply = call_mcp_tool(server, CAMPAIGN, args, number)
            assert reply["status"] == "ok", reply["caveats"]
            return reply["required_followups"][0]

        baseline = sweep(5)
        assert baseline["failed_conditions"] == 2 and "plot" not in baseline
        assert {row["potential_scale"] for row in baseline["conditions"]} == {"RHE"}
        assert baseline["condition_context"]["potential_reference_scale"] == "SHE"
        assert "plot" in schema["$defs"]["SweepPage"]["properties"]
        net["page"]["plot"] = dict(axis="potential_v", metric="coverage", species="H*")
        rendered = sweep(6)
        assert rendered["conditions"] == baseline["conditions"]
        assert rendered["grid_sha256"] == baseline["grid_sha256"]
        plot = rendered["plot"]
        assert plot["status"] == "partial" and plot["omitted_indices"] == [4, 5]
        doc = plot["document"]
        assert doc["kind"] == "scatter" and doc["x_axis"]["unit"] == "V"
        assert "RHE" in doc["x_axis"]["label"] and "reference site" in doc["y_axis"]["unit"]
        assert len(doc["datasets"]) == 2
        assert len({dataset["style"]["marker"] for dataset in doc["datasets"]}) == 2
        for index, dataset in enumerate(doc["datasets"]):
            assert [p["x"] for p in dataset["points"]] == [-0.06, 0]
            for p, row in zip(dataset["points"], baseline["conditions"][index:4:2], strict=True):
                assert p["y"] == row["prediction"]["coverage"]["H*"]
                source = dataset["source"]["point_sources"][p["point_id"]]
                assert source["ph"] == row["ph"] and source["index"] == row["index"]
                assert source["steady_window"] == row["prediction"]["steady_window"]

        def visualize(number, operation, **kwargs):
            arguments = dict(project_root=str(project), operation=operation, **kwargs)
            spec = dict(server="visualization", tool="visualization_scientific_plot", arguments=arguments)
            return call_mcp_tool(server, "chem_compute_call_tool", spec, number)["result"]

        path = "coverage.plot.json"
        assert visualize(7, "validate", document=doc)["figure_identity"] == plot["figure_identity"]
        saved = visualize(8, "save", path=path, document=doc)
        assert saved["status"] == "saved", saved
        exported = visualize(9, "export", path=path, output_stem="coverage", formats=["svg"])
        assert exported["status"] == "exported", exported
        assert exported["figure_identity"] == plot["figure_identity"]
        artifact, = exported["artifacts"]
        raw = (project / artifact["path"]).read_bytes()
        assert b"<svg" in raw and sha256(raw).hexdigest() == artifact["sha256"]
        net["page"].update(offset=4, limit=2)
        rejected = sweep(10)
        assert rejected["plot"]["status"] == "unavailable" and "document" not in rejected["plot"]
        net["page"].update(offset=0)
        first = sweep(11)
        net["page"] = dict(limit=2, cursor=first["next_cursor"], plot=dict(
            axis="ph", metric="reservoir_production_per_site_s", species="H+",
        ))
        continued = sweep(12)
        assert continued["grid_sha256"] == baseline["grid_sha256"]
        flux = continued["plot"]["document"]
        assert flux["x_axis"]["label"] == "pH" and flux["y_axis"]["unit"] == "1/(reference site s)"
        assert [p["y"] for p in flux["datasets"][0]["points"]] == [
            row["prediction"]["reservoir_production_per_site_s"]["H+"] for row in baseline["conditions"][2:4]
        ]


def test_neutral_sweep_never_invents_a_potential_scale():
    net = competition.__wrapped__()
    net.update(condition_sweep={}, page=dict(plot=dict(axis="potential_v", metric="coverage", species="CO*")))
    result = check(net)
    assert result["conditions"][0]["potential_scale"] is None
    assert result["plot"]["status"] == "unavailable"
    assert "document" not in result["plot"] and result["evaluated_conditions"] == 1
    net["page"]["plot"]["axis"] = "temperature_k"
    result = check(net)
    assert result["plot"]["document"]["x_axis"]["unit"] == "K"
