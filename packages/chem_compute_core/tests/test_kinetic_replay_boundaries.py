"""MCP recovery, provenance and conservation checks using synthetic kinetic models."""

import math
from copy import deepcopy
from itertools import count

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from chem_compute_campaign.lattice_kmc_model import digest
from test_periodic_neb_handoff import network, receipt

TOOL = "chem_compute_campaign_plan_followups"
COST = "chem_compute_campaign_evidence_matrix"
FREE = "chem_compute_project_free_energy"


def example(name, skill="chem-reaction-kinetics"):
    return skill_example(skill, TOOL, case=name)["task"]["handoff"]


@pytest.fixture(scope="module")
def invoke(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("kinetics"))
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": root, "CHEM_COMPUTE_EVIDENCE_ROOT": root,
    })
    try:
        initialize_mcp(process)
        ids = count(10)

        def call(tool, args):
            return call_mcp_tool(process, tool, args, next(ids))

        assert call("chem_compute_list_servers", {"compact": True})["status"] == "ok"
        for name in (TOOL, COST, FREE):
            schema = call("chem_compute_list_tools", {
                "server": "compute", "tool": name, "detail": "full",
            })["tools"][0]["inputSchema"]
            assert schema["properties"] and set(schema["required"]) <= schema["properties"].keys()
            if name == COST:
                assert "tasks" in schema["properties"] and "efficiency" in schema["properties"]
        for mode in ("lattice_kmc", "potential_protocol"):
            assert call(TOOL, {"task": {"task_family": "microkinetics", "schema": mode}})["schema"]
        yield call
    finally:
        process.terminate()
        process.wait(timeout=10)


@pytest.fixture(scope="module")
def run(invoke):
    def check(handoff, failure=None, *, status="ok"):
        response = invoke(TOOL, {"task": {
            "task_id": "audit", "task_family": "microkinetics",
            "gate_status": "PASS", "handoff": handoff,
        }})
        assert response["can_promote_to_success"] is False
        if failure:
            assert response["status"] == "BLOCK", failure
            assert failure in str(response["caveats"])
            assert not response["required_followups"]
            return
        assert response["status"] == status, response["caveats"]
        return response["required_followups"][0]

    return check


def test_cross_task_collection_and_cost_recovery(invoke):
    args = skill_example("chem-real-compute-orchestration", COST, case="allocation-observations")
    task = args["tasks"][0]
    result = {"task_id": "elsewhere", "transfer_summary": {"transfer_seconds": 50}}
    task["collection_receipt"] = dict(status="ok", task_id=task["task_id"], result=result)
    blocked = invoke(COST, args)
    assert blocked.get("reason") == "collection_receipt_cost_identity_mismatch"
    result["task_id"] = task["task_id"]
    costs = invoke(COST, args)["efficiency"]["costs"]
    assert costs["transfer_s"]["sum"] == 50
    assert costs["dft_core_hours"]["sum"] == 2


def test_cost_segments_and_nested_analysis_must_match_the_allocation(invoke):
    args = skill_example("chem-real-compute-orchestration", COST, case="allocation-observations")
    task = args["tasks"][0]
    task["target"] = "local-fixture"
    latest = task["scheduler_receipt"]["accounting_observations"][-1]
    segment = {
        "segment_id": "s", "start_s": 0, "end_s": 1800, "AllocCPUS": 6,
        "JobId": task["job_id"], "WorkDir": task["remote_workdir"], "task_id": task["task_id"],
    }
    latest.update(allocation_segments=[segment], allocation_segments_complete=True)
    for conflict in (
        {"JobId": "other"}, {"job_id": "other"}, {"WorkDir": "/elsewhere"},
        {"remote_workdir": "/elsewhere"}, {"SLUID": "wrong-allocation"},
        {"target": "another"}, {"task_id": "another"}, {"record_scope": "step"},
    ):
        latest["allocation_segments"] = [segment | conflict]
        blocked = invoke(COST, args)
        assert blocked.get("reason") == "scheduler_allocation_segment_identity_mismatch", conflict
    latest["allocation_segments"] = [segment]
    task["analysis_receipt"] = {
        "task_id": task["task_id"], "status": "ok", "engine": "vasp", "output_parsed": True,
        "output_identity": {"OUTCAR": {"sha256": "a" * 64}},
        "analysis_result": {"task_id": "another"}, "parse_seconds": 7,
    }
    assert invoke(COST, args).get("reason") == "analysis_receipt_mismatch"
    task["analysis_receipt"]["analysis_result"]["task_id"] = task["task_id"]
    costs = invoke(COST, args)["efficiency"]["costs"]
    assert costs["dft_core_hours"]["sum"] == 3
    assert costs["parse_s"]["sum"] == 7


@pytest.mark.parametrize("case,low,high", [
    ("cantera-diamond-flux", 200, 3500), ("cantera-surface-native", 300, 3000),
])
def test_cantera_phase_data_limits_are_joint_not_gas_only(run, case, low, high):
    pytest.importorskip("cantera")
    data = example(case)
    state = data["cantera_surface"]
    for temperature in (low - 1, high + 1, 5800):
        run({"cantera_surface": dict(state, temperature_k=temperature, steady_state=False,
                                     time_s=1e-8, sample_times_s=[])},
            "cantera_temperature_outside_phase_thermo_range")
    prediction = run(data)
    bounds = prediction["thermo_temperature_range_k"]
    assert bounds["minimum"] == low and bounds["maximum"] == high
    assert bounds["minimum"] <= state["temperature_k"] <= bounds["maximum"]
    assert prediction["provenance"]["scientific_qualification"] == "not_assessed"


def test_che_labels_are_resolved_before_counting_or_reversing_charge_transfer(run):
    h = example("split_che", "chem-electrocatalysis")
    original = run(h)
    reduction = original["rates"][-1]
    step = h["steps"][-1]
    step["reactants"][" e "] = step["reactants"].pop("e")
    factors = h["che"]["transfer_coefficients"]
    alpha = factors.pop("e-transfer")
    run(h, "explicit_non_NEB_charge_transfer_model_required")
    factors[" e-transfer "] = alpha
    step["ts"] = " e-transfer "
    h["species"][" e "] = h["species"].pop("e")
    replay = run(h)
    restored = replay["rates"][-1]
    # Reordering species changes the BDF state layout. The two gross fluxes
    # nearly cancel here, so compare their difference on the same scale.
    fluxes = {f"{key}_flux_per_site_s" for key in ("forward", "reverse", "net")}
    assert restored.keys() == reduction.keys()
    for key in reduction.keys() - fluxes:
        assert restored[key] == reduction[key]
    scale = max(abs(reduction[k]) for k in fluxes)
    for key in fluxes:
        assert restored[key] == pytest.approx(reduction[key], rel=0, abs=1e-12 * scale)
    assert restored["forward_barrier_ev"] == pytest.approx(0.6814317151987966, abs=1e-12)
    assert replay["che"]["shifts"] == original["che"]["shifts"]
    step["reactants"], step["products"] = step["products"], step["reactants"]
    step["forward_barrier_ev"] = 0.64
    factors[" e-transfer "] = 1 - alpha
    reversed_step = run(h)
    oxidation = reversed_step["rates"][-1]
    assert oxidation["forward_s_inv"] == pytest.approx(reduction["reverse_s_inv"], rel=1e-12)
    assert oxidation["reverse_s_inv"] == pytest.approx(reduction["forward_s_inv"], rel=1e-12)
    assert reversed_step["che"]["shifts"]["e-transfer"]["electrons_consumed"] == -1
    for result in (original, replay, reversed_step):
        coverage = result["coverage"]
        assert math.fsum(coverage.values()) == pytest.approx(1, abs=1e-12)
        assert coverage == pytest.approx(original["coverage"], abs=1e-12)
        assert result["yield_per_site"] == pytest.approx(
            {"e": -coverage["H*"], "H+": -coverage["H*"] - coverage["Hp*"]}, abs=1e-12
        )
        balance = result["integrated_balance_error"]
        assert abs(balance["charge_e_per_site"]) < 1e-12
        assert abs(balance["elements_per_site"]["H"]) < 1e-12
    step["products"]["e"] = 1
    run(h, "duplicate_normalized_kinetic_key")


def test_grand_energy_grid_to_spatial_rates_matches_independent_adsorption_solution(run):
    spatial = example("spatial_fixed_potential")
    network = spatial["document"]["network"]
    response = network["potential_response"]
    model = dict(network["document"], potential_response=response)
    for outside in (math.nextafter(0, -math.inf), math.nextafter(0.2, math.inf)):
        response["potential_v"] = outside
        for handoff in (model, spatial):
            run(handoff, "potential_outside_sampled_grid_or_reference_missing")
    response["potential_v"] = 0.1
    model["steps"][0]["ts"] = " ads "
    model["steps"][0]["reactants"] = {" * ": 1, "C(g)": 1}
    surface = response["points"][1]["surface_ev"]
    surface[" C "] = -0.5
    run(model, "duplicate_normalized_kinetic_key")
    del surface[" C "]
    # Exact SI constants. One independent site with adsorption activity 0.35
    # has d(theta)/dt = k_ads*(1-theta) - k_des*theta.
    thermal = 1.380649e-23 * 300
    prefactor = thermal / 6.62607015e-34
    beta = 1.602176634e-19 / thermal
    for u in (0.0, 0.1, 0.2):
        response["potential_v"] = u
        solution = run(model)
        rate = solution["rates"][0]
        mapped = run(spatial)["rates"][0]
        forward = 0.76 - 0.2 * u
        reverse = 0.76 + 0.1 * u
        adsorption = 0.35 * prefactor * math.exp(-forward * beta)
        desorption = prefactor * math.exp(-reverse * beta)
        assert rate["forward_barrier_ev"] == pytest.approx(forward, abs=1e-14)
        assert rate["reverse_barrier_ev"] == pytest.approx(reverse, abs=1e-14)
        assert rate["reaction_ev"] == pytest.approx(-0.3 * u, abs=1e-14)
        assert rate["forward_s_inv"] * 0.35 == pytest.approx(adsorption, rel=1e-12)
        assert mapped["forward_s_inv"] == pytest.approx(adsorption, rel=1e-12)
        assert mapped["reverse_s_inv"] == pytest.approx(desorption, rel=1e-12)
        total = adsorption + desorption
        expected = -math.expm1(-total * 12) * adsorption / total
        assert solution["coverage"]["C"] == pytest.approx(expected, abs=1e-9)
        assert solution["yield_per_site"]["C(g)"] == pytest.approx(-expected, abs=1e-9)
        assert abs(solution["integrated_balance_error"]["elements_per_site"]["C"]) < 1e-12
        assert solution["potential_response"]["constant_potential_verified"] is False


def test_catmap_export_recovery_preserves_the_reference_and_order(run):
    h = example("catmap-data-export")
    params = h["catmap_export"]
    original = run(h)
    for mutation, reason in (
        ({"descriptor_names": ["binding_ev", " binding_ev "]}, "descriptor_names_must_be_distinct"),
        ({"descriptor_values": [[-0.2], [0.1, 0]]}, "must_be_finite_and_rectangular"),
        ({"descriptor_values": [[-0.2], [-0.2]]}, "descriptor_points_must_be_distinct"),
        ({"barrier_reference_descriptor": [0]}, "requires_exported_descriptor_point"),
        ({"steps": params["steps"] * 2}, "step_ids_must_be_distinct"),
        ({"species_names": ["*", "A*", " A* "]}, "species_must_be_distinct"),
        ({"coverage_species": ["missing"]}, "coverage_species_must_be_distinct_and_declared"),
        ({"gas_partial_pressures_bar": {"g": 1, " g ": 0}}, "duplicate_normalized_kinetic_key"),
        ({"selectivity_products": ["*"]}, "must_be_declared_gas_species"),
        ({"gas_partial_pressures_bar": {"A*": 1}}, "matching_total"),
        ({"species_names": ["A*"]}, "step_species_must_be_declared"),
    ):
        run({"catmap_export": params | mutation}, reason)
    params["steps"][0]["reactants"] = {" * ": 1}
    restored = run(h)
    assert restored["payload_sha256"] == original["payload_sha256"]
    assert restored["payload"]["descriptors"]["barrier_reference"] == [-0.2]
    assert restored["readback"]["scientific_qualification"] == "not_assessed"


def test_gas_and_solution_underflow_cannot_silently_switch_off_supply(run):
    proposal = example("cantera-pathway")["cantera_mapped"]
    net = proposal["network"]
    species = net["species"]["A"]
    species.update(pressure_bar=1e-250, standard_pressure_bar=1e250)
    run(net, "pressure_activity_out_of_range")
    for key in ("pressure_bar", "standard_pressure_bar"):
        del species[key]
    solution = dict(concentration_mol_L=1e-250, standard_concentration_mol_L=1e250, evidence="low")
    species["ideal_solution"] = solution
    run(net, "ideal_solution_activity_out_of_range")
    solution["concentration_mol_L"] = 0
    assert run(net)["coverage"] == {"*": 1, "X": 0}


def test_cantera_extreme_standard_pressure_and_batch_recovery(run):
    pytest.importorskip("cantera")
    config = example("cantera-pathway")["cantera_mapped"]
    bad = deepcopy(config)
    bad["network"]["species"]["A"].update(pressure_bar=1e-250, standard_pressure_bar=1e250)
    result = run({"cantera_compare": {"conditions": [
        {"id": "unresolved", "input": bad}, {"id": "ok", "input": config},
    ]}})
    assert (result["failed"], result["evaluated"]) == (1, 1)
    assert "pressure_activity_out_of_range" in result["conditions"][0]["reason"]
    assert result["conditions"][1]["status"] == "evaluated"


def test_open_and_closed_normalization_cannot_discard_a_population(run, invoke):
    net = example("cantera-pathway")["cantera_mapped"]["network"]
    net["initial"][" X "] = 0
    run(net, "duplicate_normalized_kinetic_key")
    del net["initial"][" X "]
    net["pools"]["missing"] = 1e-14
    run(net, "initial_site_balance_failure")
    lattice = example("spatial_adsorption")
    lattice["document"]["site_types"][" A "] = ["*", "C"]
    run(lattice, "duplicate_normalized_kinetic_key")
    calc = skill_example("chem-reaction-kinetics", FREE, case="fast-isomerization-free-energies")
    data = dict(example("fast-isomerization"), free_energy=invoke(FREE, calc))
    data["initial"][" A "] = 1
    run(data, "duplicate_normalized_kinetic_key")
    del data["initial"][" A "]
    original = run(data)
    assert math.fsum(original["coverage"].values()) == pytest.approx(1)
    replay = example("external-kinetics-replay")
    replay["observations"][1]["coverage_map"].append([[3.0], [0.4, 0.6]])
    run(data | replay, "inconsistent_catmap_descriptor_grid")
    replay["observations"][1]["coverage_map"][-1] = [[3.0, 4.0], [0.4, 0.6]]
    assert run(data | replay)["coverage"] == original["coverage"]


@pytest.mark.parametrize("mutation", [
    {"gate": {"status": "pass", "blockers": ["incomplete force report"]}},
    {"transition_image_id": None}, {"transition_image_id": False},
    {"transition_image_id": ""}, {"image_ids": ["00", "01", "01"]},
    {"absolute_energies_ev": [-4, -3.2]}, {"absolute_energies_ev": [-4, -3, -3.8]},
    {"relative_energies_ev": [0, 0.8, 0.1]}, {"relative_energies_ev": [0, True, 0.2]},
    {"content_sha256": "c" * 64},
])
def test_neb_gate_and_discrete_image_path_must_support_the_supplied_barriers(run, mutation):
    r = receipt()
    r.update(image_ids=["00", "01", "02"], absolute_energies_ev=[-4, -3.2, -3.8],
             relative_energies_ev=[0, 0.8, 0.2])
    data = network(r)
    r.update(mutation)
    r["harmonic_barriers"]["transition_image_id"] = r["transition_image_id"]
    run(data, "neb_")


def test_neb_declared_image_order_requires_two_endpoints_and_an_interior_saddle(run):
    r = receipt()
    data = network(r)
    assert not run(data)["rates"][-1]["neb_evidence"]["electronic_path_checked"]
    for ids in (["00", "01"], ["01", "02", "03"], ["00", "02", "01"]):
        r["image_ids"] = ids
        run(data, "neb_image_path_identity_mismatch")
    r["image_ids"] = ["00", "01", "02"]
    assert not run(data)["rates"][-1]["neb_evidence"]["electronic_path_checked"]
    r["absolute_energies_ev"] = [-10, -9.2, -9.8]
    assert run(data)["rates"][-1]["neb_evidence"]["electronic_path_checked"]


def test_neb_reverse_electronic_peak_and_thermal_profile_remain_distinct(run):
    r = receipt()
    r.update(image_ids=["00", "01", "02"], absolute_energies_ev=[-4, -3.2, -3.8],
             relative_energies_ev=[0, 0.8, 0.2])
    profile = r["endpoint_comparison"]
    profile["relative_energies_ev"] = [0, 0.83, 0.2]
    data = network(r)
    step = data["steps"][-1]
    step["neb"]["direction"] = "reverse"
    step["reactants"], step["products"] = step["products"], step["reactants"]
    rate = run(data)["rates"][-1]
    assert rate["forward_barrier_ev"] == pytest.approx(0.63)
    assert rate["reverse_barrier_ev"] == pytest.approx(0.83)
    assert rate["neb_evidence"]["transition_image_id"] == "01"
    assert rate["neb_evidence"]["electronic_path_checked"]
    profile["relative_energies_ev"][1] = 0.8
    run(data, "inconsistent_neb_harmonic_profile")
    profile["relative_energies_ev"][1] = 0.83
    r["harmonic_barriers"]["states"]["transition"]["modes"] = [
        dict(index=1, imaginary=True, energy_ev=-0.10, cm1=806.55)
    ]
    run(data, "invalid_neb_frequency_evidence")


def rehash(checkpoint):
    checkpoint["payload_sha256"] = digest({
        key: value for key, value in checkpoint.items() if key != "payload_sha256"
    })
    return checkpoint


def test_finite_inventory_event_trace_is_bound_to_checkpoint_counts(run):
    data = example("spatial_inventory")
    partial = run(data, status="partial")
    data["options"]["event_budget"] = 1000
    for change in (
        dict(index=False), dict(time_s=True), dict(rule_id="unknown"), dict(direction="reverse"),
        dict(net_exchange={"C(g)": 1}), dict(cumulative_exchange={"C(g)": 1}),
        dict(after={"C(g)": 2}), dict(before={}), dict(sites=["wrong"]),
        dict(rate_per_assignment_s_inv=-1), dict(available_events=[]),
    ):
        edited = deepcopy(partial["checkpoint"])
        edited["replicas"][0]["inventory_events"][0].update(change)
        run(dict(data, checkpoint=rehash(edited)), "invalid_lattice_checkpoint_inventory_event")
    edited = deepcopy(partial["checkpoint"])
    edited["replicas"][0].update(inventory_event_count=0, inventory_events=[])
    run(dict(data, checkpoint=rehash(edited)), "invalid_lattice_checkpoint_inventory_event")
    resumed = run(dict(data, checkpoint=partial["checkpoint"]))
    direct = run(data)
    assert resumed["checkpoint"] == direct["checkpoint"]
    assert resumed["windows"] == direct["windows"]


def test_block_counts_cannot_overdraw_surface_even_if_final_state_is_correct(run):
    data = example("spatial_adsorption")
    data["options"].update(event_budget=1000, include_checkpoint=True)
    original = run(data)
    cp = deepcopy(original["checkpoint"])
    record = cp["replicas"][0]
    # Keep the same block totals, global forward/reverse counts, first hits
    # and final population. A reverse event cannot consume an empty surface.
    first, second = record["counts"][2:4]
    first[0], second[0] = 0, first[0] + second[0]
    run(dict(data, checkpoint=rehash(cp)), "lattice_checkpoint_state_inventory_mismatch")
    assert run(dict(data, checkpoint=original["checkpoint"]))["windows"] == original["windows"]


def test_inventory_event_must_fit_the_recorded_sampling_window_and_competition(run):
    data = example("spatial_inventory")
    data["document"].update(equilibration_s=0.2, production_blocks=4)
    data["options"]["event_budget"] = 1000
    direct = run(data)
    checkpoint = direct["checkpoint"]
    edited = deepcopy(checkpoint)
    replica = edited["replicas"][0]
    events = replica["inventory_events"]
    assert replica["counts"][0][0] == 1
    assert events[1]["time_s"] < 0.2 < events[2]["time_s"]
    # Preserve event order and overall exchanges, but move a second
    # adsorption into an equilibration window with only one recorded.
    events[2]["time_s"] = (events[1]["time_s"] + 0.2) / 2
    run(dict(data, checkpoint=rehash(edited)), "invalid_lattice_checkpoint_inventory_event")
    edited = deepcopy(checkpoint)
    edited["replicas"][0]["inventory_events"][0]["available_events"] *= 2
    run(dict(data, checkpoint=rehash(edited)), "invalid_lattice_checkpoint_inventory_event")
    assert run(dict(data, checkpoint=checkpoint))["windows"] == direct["windows"]


def test_invalid_native_phase_or_product_names_recover_without_reusing_state(run):
    pytest.importorskip("cantera")
    state = example("cantera-surface-native")["cantera_surface"]
    for change, failure in (
        ({"gas_mole_fractions": {"missing": 1}}, "cantera_unknown_gas_species"),
        ({"surface_coverages": {"missing": 1}}, "cantera_unknown_surface_species"),
        ({"selectivity_products": ["CO2", " CO2 "]}, "products_must_be_distinct"),
        ({"selectivity_products": ["PT(S)"]}, "product_must_be_gas_species"),
        ({"gas_mole_fractions": {"CH4": 0, " CH4 ": 1}}, "duplicate_normalized_kinetic_key"),
    ):
        run({"cantera_surface": state | change}, failure)
    restored = run({"cantera_surface": state})
    assert restored["temperature_k"] == state["temperature_k"]
    mapped = example("cantera-pathway")["cantera_mapped"]
    bad = mapped | {"sensitivity": mapped["sensitivity"] | {"transition_state": "missing"}}
    run({"cantera_mapped": bad}, "cantera_sensitivity_requires_declared_transition_state")
    reference = run({"cantera_mapped": mapped})
    assert reference["comparison"]["max_abs_coverage_difference"] < 1e-9
    assert reference["comparison"]["max_abs_reservoir_flux_difference_per_site_s"] < 1e-9


def test_closed_population_and_descriptor_errors_cannot_change_network_identity(run, invoke):
    calc = skill_example("chem-reaction-kinetics", FREE, case="fast-isomerization-free-energies")
    model = dict(example("fast-isomerization"), free_energy=invoke(FREE, calc))
    for change, reason in (
        ({"steps": model["steps"] * 2}, "ambiguous_transition_state"),
        ({"initial": {"A": 1, "B": 0.1}}, "invalid_initial_site_balance"),
        ({"steps": [model["steps"][0] | {"ts": "another"}]}, "inconsistent_network_states"),
    ):
        run(model | change, reason)
    replay = example("external-kinetics-replay")
    _, catmap = replay["observations"]
    for change, reason in (
        ({"temperature_k": 301}, "incompatible_coverage_context"),
        ({"species_names": ["A", "A"]}, "incompatible_coverage_context"),
        ({"descriptor": [3, 4]}, "unique_descriptor_required"),
        ({"coverage_map": catmap["coverage_map"] + [[[3, 4], [0.7, 0.5]]]},
         "invalid_observed_site_balance"),
    ):
        run(model | {"observations": [catmap | change]}, reason)
    assert run(model | replay)["coverage"] == run(model)["coverage"]


def test_film_couplings_cannot_overwrite_a_column_by_whitespace(run):
    film = example("film-pathway", "chem-electrocatalysis")
    baseline = run(film)
    row = film["lateral_interactions"]["interactions_ev_per_amount"]["X"]
    row[" X "] = -0.04
    run(film, "duplicate_normalized_kinetic_key")
    del row[" X "]
    assert run(film)["extent_per_site"] == baseline["extent_per_site"]
    film["lateral_interactions"]["interactions_ev_per_amount"] = [["X", 0.04]]
    run(film, "interactions_ev_per_amount")


def test_vanishing_thermal_energy_is_rejected_before_rate_evaluation(run):
    net = example("cantera-pathway")["cantera_mapped"]["network"]
    for record in [*net["species"].values(), *net["steps"]]:
        record["temperature_k"] = 1e-320
    run(net, "thermal_energy_out_of_range")


def test_steady_review_needs_independent_normalized_initial_conditions(run):
    net = example("cantera-pathway")["cantera_mapped"]["network"]
    start = net["initial"]
    start[" X "] = start.pop("X")
    review = {"initials": [{"*": 1, "X": 0}], "coverage_tolerance": 1e-6}
    net["steady_review"] = review
    run(net, "distinct_initials_required")
    review["initials"] = [{"*": 0, "X": 0, " X ": 1}]
    run(net, "duplicate_normalized_kinetic_key")
    review["initials"] = [{"*": 0, "X": 1}]
    assert run(net)["steady_review"]["status"] == "consistent_sampled_endpoints"


def test_lattice_overrides_must_resolve_to_one_initial_state_per_site(run):
    h = example("spatial_fixed_potential")
    lattice = h["document"]["lattice"]
    lattice["initial_overrides"] = {"0:a": "C", " 0:a ": "*"}
    run(h, "duplicate_normalized_kinetic_key")
    lattice["initial_overrides"] = {" 0:a ": "*"}
    with_override = run(h)
    lattice["initial_overrides"] = {"0:a": "*"}
    assert run(h)["windows"] == with_override["windows"]


def test_lattice_state_energy_and_chemical_identity_must_be_unique(run):
    h = example("spatial_native")
    h["options"] = {"event_budget": 200}
    model = h["document"]
    model.update(seeds=[17], equilibration_s=0, end_time_s=1)
    energies = model["thermodynamics"]["equilibrium_state_grand_energies_ev"]
    chemistry = model["chemistry"]
    for table, key in (
        (energies, "top"), (energies["top"], "C"),
        (chemistry["surface"], "C"), (chemistry["reservoirs"], "C(g)"),
    ):
        table[f" {key} "] = table[key]
        run(h, "duplicate_normalized_kinetic_key")
        del table[f" {key} "]
    result = run(h)
    assert result["local_detailed_balance"]["equilibrium_state_function"] == "checked"


def test_closed_rate_cycle_without_shared_energies(run):
    h = example("closed-rate-cycle")
    d = h["document"]
    result = run(h)["local_detailed_balance"]
    assert result["status"] == "unchecked" and result["equilibrium_state_function"] == "undeclared"
    cycle = result["cycle_balance"]
    assert cycle["status"] == "inconsistent" and cycle["independent_cycles"] == 1
    assert cycle["signed_log_residual"] == pytest.approx(math.log(1.5))
    assert [r["direction"] for r in cycle["worst_cycle"]] == ["forward", "forward", "reverse"]

    # A tree alone is not a cycle test. Restore the third edge consistently.
    ac = d["rules"].pop()
    assert run(h)["local_detailed_balance"]["cycle_balance"]["status"] == "no_cycles"
    ac["rate"]["forward_s_inv"] = 6
    ac["pathway"] = "direct"
    d["rules"].append(ac)
    assert run(h)["local_detailed_balance"]["cycle_balance"]["status"] == "consistent"

    # Each pathway agrees with its own declared delta, but not with the others.
    from scipy.constants import Boltzmann, elementary_charge

    rival = deepcopy(ac)
    rival.update(id="other", pathway="other")
    rival["rate"]["forward_s_inv"] = 3
    d["rules"].append(rival)
    for row in d["rules"]:
        delta = -Boltzmann * 300 / elementary_charge * math.log(row["rate"]["forward_s_inv"])
        row["local_balance"] = dict(delta_omega_ev=delta, source="synthetic")
    report = run(h)["local_detailed_balance"]
    assert report["status"] == "checked"
    cycle = report["cycle_balance"]
    assert cycle["status"] == "inconsistent" and cycle["independent_cycles"] == 2
    assert cycle["max_abs_log_residual"] == pytest.approx(math.log(2))
    assert {r["rule_id"] for r in cycle["worst_cycle"]} == {"ac", "other"}

    open_case = example("spatial_adsorption")
    open_case["document"]["thermodynamics"] = d["thermodynamics"]
    open_case["options"]["event_budget"] = 1000
    assert run(open_case)["local_detailed_balance"]["cycle_balance"]["status"] == "not_assessed"
