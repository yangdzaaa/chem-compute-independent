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
