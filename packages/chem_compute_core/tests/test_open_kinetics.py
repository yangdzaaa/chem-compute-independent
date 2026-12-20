import math

import numpy as np
import pytest
from scipy.constants import Boltzmann, Planck, elementary_charge
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.optimize import brentq
from test_campaign_handoffs import plan


@pytest.fixture
def competition():
    context = dict(
        temperature_k=300.0, unit="eV", reference_state="fixture-1bar", method_profile="test"
    )

    def species(formula, sites, **kw):
        return dict(
            **context, formula=formula, sites=sites, charge=0, g_ev=0.0, evidence="fixture", **kw
        )

    def step(left, right, name):
        return dict(
            **context,
            reactants=left,
            products=right,
            ts=name,
            forward_barrier_ev=0.76,
            connectivity_evidence=name + ".irc",
            imaginary_modes=1,
        )

    return dict(
        model="open",
        pools={"M": 1.0},
        initial={"*": 1.0, "CO*": 0.0, "N2*": 0.0},
        time_s=20.0,
        residual_tolerance_s_inv=1e-8,
        species={
            "*": species("", {"M": 1}),
            "CO*": species("CO", {"M": 1}),
            "N2*": species("N2", {"M": 1}),
            "CO": species("CO", {}, pressure_bar=2.0, standard_pressure_bar=1.0),
            "N2": species("N2", {}, activity=1.0),
        },
        steps=[
            step({"CO": 1, "*": 1}, {"CO*": 1}, "tsC"),
            step({"N2": 1, "*": 1}, {"N2*": 1}, "tsN"),
        ],
    )


def run(data):
    out = plan(data, "microkinetics")
    assert out["status"] == "ok", out
    return out["required_followups"][0]


def test_activity_products_match_dense_law_without_mutating_state():
    from chem_compute_campaign.open_kinetics import _activity_product

    rng = np.random.default_rng(19)
    for orders in ([1], [2], [1, 2, 1, 2], [1, 3], [2, 4]):
        powers = np.zeros((len(orders), 9), dtype=int)
        for row, order in zip(powers, orders, strict=True):
            row[rng.choice(row.size, size=order, replace=False)] = 1
        for matrix in (powers, 2 * powers):
            product = _activity_product(matrix)
            for _ in range(10):
                activities = rng.uniform(0, 3, size=9)
                activities[:2] = [0, -1e-16]
                activities.flags.writeable = False
                expected = np.prod(activities**matrix, axis=1)
                np.testing.assert_array_equal(product(activities), expected)


def test_competition(competition):
    result = run(competition)
    assert result["coverage"] == pytest.approx({"*": 0.25, "CO*": 0.5, "N2*": 0.25})
    assert result["residual_within_tolerance"]
    assert all(abs(step["net_flux_per_site_s"]) < 1e-8 for step in result["rates"])
    gas = competition["species"]["CO"]
    del gas["pressure_bar"], gas["standard_pressure_bar"]
    gas["activity"] = 2.0
    assert run(competition)["coverage"] == pytest.approx(result["coverage"])


def test_first_order_limit(competition):
    competition["species"]["N2"]["activity"] = 0.0
    competition["species"]["CO*"]["g_ev"] = 0.02
    competition["time_s"] = 0.01
    result = run(competition)
    step = result["rates"][0]
    k, r = step["forward_s_inv"], step["reverse_s_inv"]
    assert k / r == pytest.approx(math.exp(-0.02 / (8.617333262e-5 * 300)))
    assert result["coverage"]["CO*"] == pytest.approx(
        2 * k / (2 * k + r) * (1 - math.exp(-(2 * k + r) * 0.01))
    )
    assert not result["residual_within_tolerance"]


def test_stdio_cantera_two_site_pools_with_spillover(competition, tmp_path):
    pytest.importorskip("cantera")
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    tool = "chem_compute_campaign_plan_followups"
    request = skill_example("chem-reaction-kinetics", tool, case="cantera-mapped-open")
    mapped = request["task"]["handoff"]["cantera_mapped"]
    mapped.pop("sensitivity")
    mapped["network"] = network = competition
    mapped["selectivity_products"] = ["B", "C"]
    network.update(
        pools={"M": 0.5, "N": 1.5},
        initial={"*": 0.5, "CO*": 0.0, "vN": 1.5, "CON": 0.0},
        time_s=40.0, sample_times_s=[0.0, 0.3, 4.0, 30.0],
    )
    species = network["species"]
    del species["N2*"], species["N2"]
    species.update(
        vN=dict(species["*"], sites={"N": 1}),
        CON=dict(species["CO*"], sites={"N": 1}),
        B=dict(species["CO"], pressure_bar=0.0),
        C=dict(species["CO"], pressure_bar=0.2, standard_pressure_bar=2.0),
    )
    network["steps"].pop()
    for ts, left, right, barrier in [
        ("spillover", {"CO*": 1, "vN": 1}, {"*": 1, "CON": 1}, 0.66),
        ("release-M", {"CO*": 1}, {"*": 1, "B": 1}, 0.77),
        ("release-N", {"CON": 1}, {"vN": 1, "C": 1}, 0.78),
    ]:
        network["steps"].append(dict(
            network["steps"][0], ts=ts, reactants=left, products=right,
            forward_barrier_ev=barrier, connectivity_evidence=ts,
        ))
    process = start_mcp_server(
        "compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
                                   "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path)},
    )
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        listing = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "chem-compute", "tool": tool, "detail": "full"
        }, 2)
        assert listing["tools"][0]["inputSchema"]["required"] == ["task"]
        schema = {"task": dict(request["task"], handoff={"cantera_schema": "mapped"})}
        assert "site_density_mol_cm2" in call_mcp_tool(
            process, tool, schema, 3
        )["required_followups"][0]["properties"]
        reply = call_mcp_tool(process, tool, request, 4)
        assert reply["status"] == "ok", reply
        prediction = reply["required_followups"][0]
        species["CON"]["sites"] = {"N": 2}
        rejected = call_mcp_tool(process, tool, request, 5)
        assert "neutral_monodentate_species" in repr(rejected["caveats"])
        species["CON"]["sites"] = {"N": 1}
        assert call_mcp_tool(process, tool, request, 6)["required_followups"][0] == prediction
    finally:
        process.terminate()
        process.wait(timeout=10)
    kt = Boltzmann * 300 / elementary_charge
    prefactor = Boltzmann * 300 / Planck
    ads, spill, b, c = [prefactor * math.exp(-barrier / kt) for barrier in (0.76, 0.66, 0.77, 0.78)]
    # Equal directional spillover constants cancel the bilinear occupied-site term.
    generator = np.array([
        [-3 * ads - b - 1.5 * spill, 0.5 * spill, ads],
        [1.5 * spill, -0.5 * spill - 1.1 * c, 0.15 * c],
        [0.0, 0.0, 0.0],
    ])
    assert prediction["total_surface_site_density_mol_cm2"] == pytest.approx(4e-9)
    assert prediction["comparison"]["history_max_abs_coverage_difference"] < 2e-9
    assert prediction["comparison"]["max_abs_log_equilibrium_ratio_difference"] < 1e-12
    assert prediction["steady"]["status"] == "within_endpoint_tolerance"
    for row in prediction["history"]:
        onsite, offsite, _ = expm(row["time_s"] * generator)[:, -1]
        assert row["coverage"]["CO*"] == pytest.approx(onsite, abs=1e-9)
        assert row["coverage"]["CON"] == pytest.approx(offsite, abs=1e-9)
        assert row["pool_balance_error_per_reference_site"] == pytest.approx(
            {"M": 0.0, "N": 0.0}, abs=1e-10
        )
        assert row["reservoir_production_per_site_s"] == pytest.approx({
            "CO": -ads * (2 * (0.5 - onsite) - onsite),
            "B": b * onsite, "C": c * (offsite - 0.1 * (1.5 - offsite)),
        }, abs=2e-9)
    assert sum(prediction["endpoint"]["selectivity"].values()) == pytest.approx(1)


def test_ideal_solution_uses_declared_standard_state_and_replays(competition):
    from chem_compute_campaign.open_kinetics import open_transient, resolved_open_network

    reference = run(competition)
    feed = competition["species"]["CO"]
    del feed["pressure_bar"], feed["standard_pressure_bar"]
    feed["ideal_solution"] = dict(
        concentration_mol_L=0.4,
        standard_concentration_mol_L=0.2,
        evidence="synthetic matching activity",
    )
    solved = run(competition)
    assert solved["reservoir_activities"]["CO"] == 2.0
    assert solved["species"]["CO"]["ideal_solution"] == feed["ideal_solution"]
    assert solved["coverage"] == reference["coverage"]
    resolved = resolved_open_network(solved)
    assert resolved["species"]["CO"]["ideal_solution"] == feed["ideal_solution"]
    assert open_transient(resolved)["coverage"] == solved["coverage"]
    feed["activity"] = 2.0
    assert "exclusive_concentration" in repr(plan(competition, "microkinetics")["caveats"])


def test_coverage_barrier_preserves_detailed_balance(competition):
    competition["species"]["CO*"]["g_ev"] = 0.02
    competition["time_s"] = 100.0
    baseline = run(competition)
    model = dict(
        reference_amount_per_site={"CO*": 0.1},
        slope_ev_per_amount={"CO*": 0.2},
        evidence="barrier-vs-coverage scan",
    )
    competition["steps"][0]["coverage_barrier"] = model
    result = run(competition)
    assert result["coverage"] == pytest.approx(baseline["coverage"])
    assert result["pool_totals"]["M"] == pytest.approx(1.0)
    step = result["rates"][0]
    shift = 0.2 * (result["coverage"]["CO*"] - 0.1)
    assert step["instantaneous_forward_barrier_ev"] == pytest.approx(0.76 + shift)
    assert step["instantaneous_reverse_barrier_ev"] == pytest.approx(0.74 + shift)
    assert step["instantaneous_forward_s_inv"] / step[
        "instantaneous_reverse_s_inv"
    ] == pytest.approx(math.exp(-0.02 / (8.617333262e-5 * 300)))
    model["reference_amount_per_site"]["CO*"] = 1.1
    assert plan(competition, "microkinetics")["status"] == "BLOCK"


def test_symmetric_lateral_interaction_changes_equilibrium_but_preserves_reversibility(competition):
    competition["species"]["CO*"]["g_ev"] = 0.02
    competition["species"]["N2*"]["g_ev"] = 0.01
    competition["time_s"] = 150.0
    base = run(competition)
    competition["lateral_interactions"] = {
        "model": "quadratic_mean_field",
        "interactions_ev_per_amount": {
            "CO*": {"CO*": 0.04, "N2*": 0.02},
            "N2*": {"CO*": 0.02, "N2*": 0.03},
        },
        "evidence": "synthetic symmetric pair interaction",
    }
    interacting = run(competition)
    assert interacting["coverage"] != pytest.approx(base["coverage"])
    assert interacting["pool_totals"]["M"] == pytest.approx(1.0)
    for row in interacting["rates"]:
        assert row["instantaneous_forward_s_inv"] / row[
            "instantaneous_reverse_s_inv"
        ] == pytest.approx(math.exp(-(row["instantaneous_reaction_ev"]) / (8.617333262e-5 * 300)))


def test_film_boundary_tracks_near_surface_activity_and_inventory(competition):
    competition["species"]["CO"]["activity"] = 3.0
    competition["species"]["CO"].pop("pressure_bar")
    competition["species"]["CO"].pop("standard_pressure_bar")
    competition["film_boundary"] = {
        "CO": {
            "initial_activity": 0.2,
            "exchange_s_inv": 0.5,
            "amount_per_site_per_activity": 2.0,
            "evidence": "synthetic finite film",
        }
    }
    result = run(competition)
    assert "film_boundary" in result
    film = result["film_boundary"]["CO"]
    assert 0.2 < film["activity"] < 3.0
    assert abs(film["inventory_balance_error_per_site"]) < 1e-8
    assert result["pool_totals"]["M"] == pytest.approx(1.0)


def test_stdio_interacting_film_against_independent_radau(competition):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    tool = "chem_compute_campaign_plan_followups"
    arguments = skill_example("chem-reaction-kinetics", tool, case="film-lateral")
    competition.update(arguments["task"]["handoff"])
    competition["steps"] = competition["steps"][:1]
    competition["time_s"] = 1.25
    competition["sample_times_s"] = [0.0, 0.4, 1.25]
    arguments["task"]["handoff"] = competition
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["status"] == "ok"
        listing = call_mcp_tool(
            process,
            "chem_compute_list_tools",
            dict(server="chem-compute", tool=tool, detail="full"),
            3,
        )
        assert listing["tools"][0]["inputSchema"]
        result = call_mcp_tool(process, tool, arguments, 4)["required_followups"][0]
        matrix = competition["lateral_interactions"]["interactions_ev_per_amount"]
        matrix["CO*"]["N2*"] = 0.01
        assert "symmetric_free_energy_matrix" in repr(
            call_mcp_tool(process, tool, arguments, 5)["caveats"]
        )
        del matrix["CO*"]["N2*"]
        assert call_mcp_tool(process, tool, arguments, 6)["required_followups"][0] == result
        competition.update(condition_sweep={}, page=dict(limit=1))
        summary = call_mcp_tool(process, tool, arguments, 7)["required_followups"][0]
        assert summary["evaluated_conditions"] == 1 and summary["failed_conditions"] == 0
        assert summary["scientific_qualification"] == "not_evaluated"
        compact = summary["conditions"][0]["prediction"]
        assert compact["film_activities"] == {"CO": result["film_boundary"]["CO"]["activity"]}
        competition["page"]["detail"] = "full"
        detail = call_mcp_tool(process, tool, arguments, 8)["required_followups"][0]
        assert detail["conditions"][0]["prediction"] == result
        del competition["condition_sweep"], competition["page"]
    finally:
        process.terminate()
        process.wait(timeout=10)

    kt = Boltzmann * 300 / elementary_charge
    rate = Boltzmann * 300 / Planck * math.exp(-0.76 / kt)

    def equation(_time, state):
        adsorbed, layer, _bulk_in = state
        exchange = rate * (layer / 2 * (1 - adsorbed) - math.exp(0.04 * adsorbed / kt) * adsorbed)
        replenish = 0.5 * (4 - layer)
        return exchange, replenish - exchange, replenish

    reference = solve_ivp(
        equation,
        (0, 1.25),
        [0, 0.4, 0],
        t_eval=[0.0, 0.4, 1.25],
        method="Radau",
        rtol=1e-12,
        atol=1e-14,
    )
    assert reference.success
    for row, (coverage, inventory, influx) in zip(result["history"], reference.y.T, strict=True):
        assert row["coverage"]["CO*"] == pytest.approx(coverage, abs=5e-10)
        assert row["film_activities"]["CO"] == pytest.approx(inventory / 2, abs=5e-10)
        assert row["yield_per_site"]["CO"] == pytest.approx(-coverage, abs=5e-10)
        assert inventory + coverage == pytest.approx(0.4 + influx, abs=5e-10)
    film = result["film_boundary"]["CO"]
    assert film["integrated_bulk_influx_per_site"] == pytest.approx(reference.y[2, -1], abs=5e-10)


def test_attractive_interaction_finds_two_stationary_branches_in_same_class(competition):
    gas = competition["species"]["CO"]
    gas["pressure_bar"] = 1.0
    competition["steps"] = competition["steps"][:1]
    competition["species"]["CO*"]["g_ev"] = 0.09
    competition["lateral_interactions"] = {
        "model": "quadratic_mean_field",
        "interactions_ev_per_amount": {"CO*": {"CO*": -0.18}},
        "evidence": "synthetic bistable case",
    }
    competition["time_s"] = 1200.0
    competition["steady_review"] = dict(
        initials=[{"*": 0.0, "CO*": 1.0, "N2*": 0.0}], coverage_tolerance=1e-6
    )
    review = run(competition)["steady_review"]
    assert review["status"] == "distinct_stationary_candidates"
    assert review["same_conservation_class"]
    assert not review["uniqueness_proven"]
    kt = Boltzmann * 300 / elementary_charge

    def affinity(coverage):
        return math.log(coverage / (1 - coverage)) + (0.09 - 0.18 * coverage) / kt

    low = brentq(affinity, 1e-6, 0.3)
    expected = [low, 1 - low]
    for row, root in zip(review["starts"], expected, strict=True):
        assert row["coverage"]["CO*"] == pytest.approx(root, abs=1e-8)
        assert row["stability"]["status"] == "locally_attracting"


def test_bridge_adsorbate_closes_two_site_pools_with_finite_liquid(competition):
    data = competition
    data["pools"] = {"M": 0.8, "Q": 0.35}
    data["initial"] = {"*": 0.8, "Q*": 0.35, "CO*": 0.0}
    del data["species"]["N2*"], data["species"]["N2"]
    data["species"]["Q*"] = dict(data["species"]["*"], sites={"Q": 1})
    data["species"]["CO*"]["sites"]["Q"] = 1
    data["steps"] = data["steps"][:1]
    data["steps"][0]["reactants"]["Q*"] = 1
    data["time_s"] = 1.0
    data["film_boundary"] = {
        "CO": dict(
            initial_activity=0.1,
            exchange_s_inv=0.4,
            amount_per_site_per_activity=0.6,
            evidence="synthetic layer",
        ),
    }
    data["lateral_interactions"] = {
        "model": "quadratic_mean_field",
        "interactions_ev_per_amount": {"CO*": {"CO*": 0.06}},
        "evidence": "synthetic cross-pool adsorbate",
    }
    out = run(data)
    kt = Boltzmann * 300 / elementary_charge
    rate = Boltzmann * 300 / Planck * math.exp(-0.76 / kt)

    def rhs(_time, state):
        x, liquid = state
        flux = rate * (liquid / 0.6 * (0.8 - x) * (0.35 - x) - math.exp(0.06 * x / kt) * x)
        return flux, 0.4 * (1.2 - liquid) - flux

    reference = solve_ivp(rhs, (0.0, 1.0), [0.0, 0.06], method="Radau", rtol=1e-12, atol=1e-14)
    assert reference.success
    assert out["pool_totals"] == pytest.approx(data["pools"])
    assert out["coverage"]["CO*"] == pytest.approx(reference.y[0, -1], abs=3e-10)
    assert out["film_boundary"]["CO"]["inventory_per_site"] == pytest.approx(
        reference.y[1, -1], abs=3e-10
    )
    assert out["integrated_balance_error"]["elements_per_site"] == pytest.approx(
        {"C": 0.0, "O": 0.0}, abs=1e-11
    )


def test_dynamic_network_is_not_silently_replayed_to_spatial_bridge(competition):
    competition["lateral_interactions"] = {
        "model": "quadratic_mean_field",
        "interactions_ev_per_amount": {"CO*": {"CO*": 0.01}, "N2*": {"N2*": 0.01}},
        "evidence": "synthetic",
    }
    result = run(competition)
    with pytest.raises(ValueError, match="dynamic_interactions_or_film"):
        from chem_compute_campaign.open_kinetics import resolved_open_network

        resolved_open_network(result)


def test_exactly_cancelled_fast_flux_withholds_unresolved_steady_claim(competition):
    data = competition
    data["initial"] = {"*": 0.25, "CO*": 0.5, "N2*": 0.25}
    for step in data["steps"]:
        step["forward_barrier_ev"] = 0.10
    data.update(time_s=1e-4, sample_times_s=[2e-5, 8e-5])
    result = run(data)
    assert result["coverage"] == pytest.approx(data["initial"])
    assert result["residual_s_inv"] == 0.0
    assert result["residual_resolution_s_inv"] > result["residual_tolerance_s_inv"]
    assert not result["residual_within_tolerance"] and result["steady_window"] == "unresolved"
    data["residual_tolerance_s_inv"] = 1e-3
    assert run(data)["steady_window"] == "within_tolerance"


def test_potential_interpolation(competition):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    campaign = "chem_compute_campaign_plan_followups"
    args = skill_example("chem-reaction-kinetics", campaign, case="potential-interpolation-review")
    config = args["task"]["handoff"]["potential_response"]
    first, second = config["points"]
    args["task"]["handoff"] = dict(competition, potential_response=config)
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["status"] == "ok"
        listing = call_mcp_tool(
            process,
            "chem_compute_list_tools",
            dict(server="chem-compute", tool=campaign, detail="full"),
            3,
        )
        assert listing["tools"][0]["inputSchema"]

        def evaluate(index):
            return call_mcp_tool(process, campaign, args, index)

        original = evaluate(4)
        out = original["required_followups"][0]
        ratio = 2 * math.exp(-0.04 / (8.617333262e-5 * 300))
        assert out["coverage"]["CO*"] == pytest.approx(ratio / (2 + ratio))
        assert out["rates"][0]["forward_barrier_ev"] == pytest.approx(0.81)
        assert out["rates"][0]["reverse_barrier_ev"] == pytest.approx(0.77)
        assert out["potential_response"]["constant_potential_verified"] is False
        assert out["potential_response"]["interpolation_bracket_v"] == [0.0, 1.0]
        config["require_verified_constant_potential"] = True
        assert evaluate(5)["caveats"] == [
            "caller_potential_grid_has_no_verified_constant_potential_evidence"
        ]
        del config["require_verified_constant_potential"]
        config["potential_v"] = 1.1
        assert evaluate(6)["status"] == "BLOCK"
        config["potential_v"] = 0.5
        second["transition_ev"]["tsC"] = 0.05
        assert evaluate(7)["caveats"] == ["negative_directional_barrier_in_potential_interval:tsC"]
        config["potential_v"] = 0.0
        endpoint = evaluate(8)["required_followups"][0]
        assert endpoint["potential_response"]["interpolation_bracket_v"] == [0.0, 0.0]
        second["transition_ev"]["tsC"] = 0.86
        config["potential_v"] = 0.5
        assert evaluate(9) == original
        first["transition_ev"]["tsC"] += 0.01
        assert evaluate(10)["caveats"] == ["potential_reference_energy_mismatch"]
    finally:
        process.terminate()
        process.communicate(timeout=10)


def test_two_pools(competition):
    competition["pools"]["X"] = 0.2
    competition["initial"]["X"] = 0.2
    sp = competition["species"]
    sp["X"] = dict(sp["*"], sites={"X": 1})
    sp["CO*"]["sites"]["X"] = 1
    competition["steps"][0]["reactants"]["X"] = 1
    result = run(competition)
    assert min(result["coverage"].values()) >= 0
    assert result["pool_totals"] == pytest.approx({"X": 0.2, "M": 1})
    assert result["coverage"]["CO*"] < 0.2
    assert result["residual_within_tolerance"]


def test_stiff_bistable_review_matches_reduced_polynomial(competition):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from scipy.constants import Boltzmann, Planck, elementary_charge

    campaign = "chem_compute_campaign_plan_followups"
    args = skill_example("chem-reaction-kinetics", campaign, case="stiff-steady-review")
    data = args["task"]["handoff"]
    cfg = data["steady_review"]
    root1, root2, root3 = 0.04, 0.22, 0.60
    coefficient = root1 + root2 + root3
    input_b = root1 * root2 * root3
    desorb = root1 * root2 + root2 * root3 + root1 * root3 - input_b
    thermal = Boltzmann * 300 / elementary_charge
    attempt = Boltzmann * 300 / Planck

    def bf(rate):
        return thermal * math.log(attempt / rate)

    original = competition["species"]
    species = {
        "*": original["*"],
        "X*": original["CO*"],
        "A": dict(
            original["CO"],
            pressure_bar=None,
            standard_pressure_bar=None,
            activity=coefficient / (1 - coefficient),
        ),
        "B": dict(
            original["CO"], pressure_bar=None, standard_pressure_bar=None, activity=input_b / desorb
        ),
        "F": dict(original["*"], sites={"fast": 1}),
        "FX": dict(original["CO*"], sites={"fast": 1}),
    }
    template = competition["steps"][0]
    steps = [
        dict(
            template,
            ts="autocatalysis",
            reactants={"A": 1, "*": 1, "X*": 2},
            products={"X*": 3},
            forward_barrier_ev=bf(1 - coefficient),
        ),
        dict(
            template,
            ts="background",
            reactants={"B": 1, "*": 1},
            products={"X*": 1},
            forward_barrier_ev=bf(desorb),
        ),
        dict(
            template,
            ts="fast",
            reactants={"B": 1, "F": 1},
            products={"FX": 1},
            forward_barrier_ev=bf(2e7),
        ),
    ]
    data.update(species=species, steps=steps)
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["status"] == "ok"
        listing = call_mcp_tool(
            process,
            "chem_compute_list_tools",
            dict(server="chem-compute", tool=campaign, detail="full"),
            3,
        )
        assert listing["tools"][0]["inputSchema"]
        response = call_mcp_tool(process, campaign, args, 4)
        assert response["status"] == "ok", response
        out = response["required_followups"][0]
        review = out["steady_review"]
        assert review["same_conservation_class"]
        assert review["status"] == "distinct_stationary_candidates"
        assert not review["uniqueness_proven"]
        for i, (row, root) in enumerate(zip(review["starts"], (root1, root2, root3), strict=True)):
            assert row["coverage"]["X*"] == pytest.approx(root, abs=1e-7)
            assert row["coverage"]["FX"] == pytest.approx(input_b / (desorb + input_b), abs=1e-10)
            assert row["stability"]["status"] == (
                "locally_unstable" if i == 1 else "locally_attracting"
            )
            expected = -math.prod(root - other for other in (root1, root2, root3) if other != root)
            assert row["stability"]["dominant_real_eigenvalue_s_inv"] == pytest.approx(
                expected, abs=1e-7
            )
        assert out["pool_totals"] == pytest.approx({"M": 1, "fast": 1})
        assert all(r["forward_s_inv"] == r["reverse_s_inv"] for r in out["rates"])
        cfg["initials"][0]["X*"] = 0.25
        blocked = call_mcp_tool(process, campaign, args, 5)
        assert blocked["caveats"] == ["initial_site_balance_failure"]
        cfg["initials"][0]["X*"] = root2
        assert call_mcp_tool(process, campaign, args, 6) == response
    finally:
        process.terminate()
        process.communicate(timeout=10)


@pytest.mark.parametrize(
    "change",
    [
        dict(formula="CN"),
        dict(sites={"M": 2}),
        dict(unit="Ha"),
        dict(charge=1),
        dict(temperature_k=310),
        dict(reference_state="other"),
        dict(evidence=""),
        dict(g_ev=1.0),
        dict(activity=1.0),
        dict(g_ev=float("nan")),
    ],
)
def test_bad_surface(competition, change):
    competition["species"]["CO*"].update(change)
    assert plan(competition, "microkinetics")["status"] == "BLOCK"


def test_driven_source_router(competition):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    competition["species"]["out"] = dict(competition["species"]["N2"], formula="CO", activity=0.1)
    competition["steps"].append(
        dict(
            competition["steps"][0],
            reactants={"CO*": 1},
            products={"out": 1, "*": 1},
            ts="tsOut",
            connectivity_evidence="out.irc",
        )
    )
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        payload = call_mcp_tool(
            process,
            "chem_compute_campaign_plan_followups",
            {
                "task": {
                    "task_id": "driven",
                    "task_family": "microkinetics",
                    "gate_status": "PASS",
                    "handoff": competition,
                }
            },
            1,
        )
        result = payload["required_followups"][0]
        assert result["residual_within_tolerance"]
        production = result["reservoir_production_per_site_s"]
        assert production["out"] > 0
        assert production["out"] == pytest.approx(-production["CO"])
    finally:
        process.kill()
        process.wait()


def test_integration_failure(competition, monkeypatch):
    from types import SimpleNamespace

    from chem_compute_campaign import open_kinetics

    monkeypatch.setattr(
        open_kinetics,
        "solve_ivp",
        lambda *a, **kw: SimpleNamespace(success=False, message="stalled"),
    )
    result = plan(competition, "microkinetics")
    assert result["status"] == "BLOCK" and "integration_failed" in result["caveats"][0]


def test_steady_window(competition):
    out = run(dict(competition, sample_times_s=[0.0, 10.0, 19.0]))
    assert out["steady_window"] == "within_tolerance"
    assert out["history"][0]["coverage"] == competition["initial"]
    assert out["history"][-1]["coverage"] == pytest.approx(out["coverage"])
    assert run(dict(competition, sample_times_s=[0.0]))["steady_window"] == "unresolved"


@pytest.mark.parametrize(
    "change", [dict(activity=1.0), dict(pressure_bar=-1), dict(standard_pressure_bar=0)]
)
def test_bad_gas(competition, change):
    competition["species"]["CO"].update(change)
    assert plan(competition, "microkinetics")["status"] == "BLOCK"
