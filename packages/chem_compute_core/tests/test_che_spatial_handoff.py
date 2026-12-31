"""Check one unshifted CHE model across mean-field and spatial solvers."""

import math
from copy import deepcopy

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from scipy.constants import Boltzmann, Planck, elementary_charge

TOOL = "chem_compute_campaign_plan_followups"


def example():
    return skill_example("chem-reaction-kinetics", TOOL, case="spatial_che_protocol")


@pytest.fixture
def invoke(tmp_path):
    process = start_mcp_server(
        "compute", env_overrides={
            "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
        }
    )
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["status"] == "ok"
        definition = call_mcp_tool(
            process, "chem_compute_list_tools",
            {"server": "compute", "tool": TOOL, "detail": "full"}, 3,
        )
        assert definition["tools"][0]["inputSchema"]["required"] == ["task"]

        def call(arguments, number):
            return call_mcp_tool(process, TOOL, arguments, number)

        yield call
    finally:
        process.terminate()
        process.wait(timeout=10)


def mean_field(binding):
    handoff = dict(binding["document"], che=binding["che"])
    return {"task": {"task_family": "microkinetics", "gate_status": "PASS",
                     "task_id": "mean-field", "handoff": handoff}}


def test_unchanged_reference_barriers_before_conditioning(invoke):
    binding = example()["task"]["handoff"]["document"]["network"]
    args = mean_field(binding)
    doc = binding["document"]
    for number, (barrier, energy, voltage) in enumerate(
        [(-0.01, -0.1, 0.04), (0.76, 0.77, -0.04)], 5
    ):
        doc["steps"][0]["forward_barrier_ev"] = barrier
        doc["species"]["H*"]["g_ev"] = energy
        binding["che"]["potential_v"] = voltage
        blocked = invoke(args, number)
        assert blocked["status"] == "BLOCK"
        assert "negative_directional_barrier_at_reference:ads" in repr(blocked["caveats"])
    doc["species"]["H*"]["g_ev"] = 0
    assert invoke(args, 8)["status"] == "ok"


def test_reference_energies_are_numeric_before_overwriting(invoke):
    for index, (case, field, species) in enumerate((
        ("spatial_che_protocol", "che", "e"),
        ("spatial_fixed_potential", "potential_response", "C"),
    )):
        network = skill_example("chem-reaction-kinetics", TOOL, case=case)["task"]["handoff"][
            "document"
        ]["network"]
        doc = dict(network["document"], **{field: network[field]})
        args = {"task": {"task_id": case, "task_family": "microkinetics",
                         "gate_status": "PASS", "handoff": doc}}
        for i, value in enumerate((False, math.nan, math.inf, -math.inf, "0"), 4 + 6 * index):
            doc["species"][species]["g_ev"] = value
            failed = invoke(args, i)
            assert failed["status"] == "BLOCK" and not failed["required_followups"]
            assert f"invalid_reference_free_energy:{species}" in repr(failed["caveats"])
        doc["species"][species]["g_ev"] = 0
        assert invoke(args, i + 1)["status"] == "ok"


def test_spatial_che_skill_replay(invoke):
    response = invoke({"task": {"task_family": "microkinetics", "schema": "lattice_kmc"}}, 4)
    definitions = response["schema"]["document"]["$defs"]
    assert "che" in definitions["NetworkBinding"]["properties"]
    assert "ph" in definitions["LatticePotentialStage"]["properties"]
    args = example()
    handoff = args["task"]["handoff"]
    binding = handoff["document"]["network"]
    partial = invoke(args, 5)
    assert partial["status"] == "partial", partial
    checkpoint = partial["required_followups"][0]["checkpoint"]
    handoff["options"]["event_budget"] = 1000
    direct = invoke(args, 6)["required_followups"][0]
    assert direct["scientific_qualification"] == "not_evaluated"
    assert direct["rates"][0]["provenance"]["che"]["input_sha256"] == (
        direct["input_receipt"]["che_sha256"]
    )
    for number, (stage, potential, ph) in enumerate(zip(
        direct["potential_protocol"]["stages"], [0.04, -0.04], [7, 12], strict=True
    ), 7):
        rate = stage["rates"][0]
        assert stage["ph"] == ph
        assert rate["che"]["constant_potential_verified"] is False
        assert rate["che"]["reaction_shift_ev"] == pytest.approx(potential)
        if number == 8:
            assert rate["che"]["local_balance_at_stage"]["delta_omega_ev"] == pytest.approx(
                potential
            )
        temperature = 300
        kt = Boltzmann * temperature / elementary_charge
        mean = mean_field(deepcopy(binding))
        mean["task"]["handoff"]["che"].update(potential_v=potential, ph=ph)
        prediction = invoke(mean, number)["required_followups"][0]
        assert prediction["rates"][0]["reaction_ev"] == pytest.approx(potential)
        for direction, sign in (("forward", 1), ("reverse", -1)):
            barrier = 0.76 + sign * potential / 2
            expected = Boltzmann * temperature / Planck * math.exp(-barrier / kt)
            key = f"{direction}_s_inv"
            assert rate[key] == pytest.approx(expected, rel=1e-12)
            assert rate[key] == prediction["rates"][0][key]

    handoff["checkpoint"] = checkpoint
    handoff["options"]["stop_time_s"] = 3.0
    boundary = invoke(args, 9)["required_followups"][0]["checkpoint"]
    assert all(row["time_s"] == 3.0 for row in boundary["replicas"])
    handoff["checkpoint"] = boundary
    del handoff["options"]["stop_time_s"]
    binding["potential_protocol"]["stages"][1]["ph"] = 11
    assert "lattice_checkpoint_model_mismatch" in invoke(args, 10)["caveats"]
    binding["potential_protocol"]["stages"][1]["ph"] = 12
    resumed = invoke(args, 11)["required_followups"][0]
    for key in ("windows", "checkpoint", "potential_protocol"):
        assert resumed[key] == direct[key]
    del handoff["checkpoint"]
    del binding["potential_protocol"]
    fixed = invoke(args, 12)["required_followups"][0]
    assert fixed["rates"] == direct["rates"]


def test_split_transfer_mixed_scales_and_conservation(invoke):
    args = skill_example("chem-electrocatalysis", TOOL, case="split_che")
    doc = args["task"]["handoff"]
    kt = Boltzmann * 300 / elementary_charge
    nernst = kt * math.log(10)
    for i, (target, reference) in enumerate(
        [("SHE", "RHE"), ("SHE", "SHE"), ("RHE", "SHE"), ("RHE", "RHE")], 5
    ):
        doc["che"]["convention"].update(potential_scale=target, potential_reference_scale=reference)
        u = 0.05 - (nernst if target == "RHE" else 0)
        u_ref = 0.1 - (2 * nernst if reference == "RHE" else 0)
        shifts = [-nernst, u - u_ref]
        reply = invoke(args, i)
        result = reply["required_followups"][0]
        for row, shift, alpha in zip(result["rates"], shifts, [0.3, 0.6], strict=True):
            assert row["forward_barrier_ev"] == pytest.approx(0.64 + alpha * shift)
            assert row["reverse_barrier_ev"] == pytest.approx(0.64 - (1 - alpha) * shift)
            assert math.log(row["forward_s_inv"] / row["reverse_s_inv"]) == pytest.approx(
                -shift / kt, abs=1e-11
            )
        theta = result["coverage"]
        assert result["integrated_balance_error"]["elements_per_site"]["H"] == pytest.approx(
            0, abs=1e-11
        )
        assert abs(result["integrated_balance_error"]["charge_e_per_site"]) < 1e-11
        assert math.fsum(theta.values()) == pytest.approx(1)
        assert result["yield_per_site"] == pytest.approx(
            {"H+": -theta["Hp*"] - theta["H*"], "e": -theta["H*"]}, abs=1e-11
        )
    for key, bad, expected in (
        ("charge", 0, "atom_or_charge_balance_failure"),
        ("formula", "H2", "atom_or_charge_balance_failure"),
        ("sites", {"A": 2}, "site_balance_failure"),
        ("reference_state", "different", "inconsistent_standard_state"),
    ):
        state = doc["species"]["Hp*"]
        saved, state[key] = state[key], bad
        invalid = invoke(args, 10)
        assert invalid["status"] == "BLOCK" and expected in repr(invalid["caveats"])
        state[key] = saved
    assert invoke(args, 11)["status"] == "ok"
    del doc["time_s"]
    doc["potential_protocol"] = {
        "detail": "summary", "evidence": "synthetic switch",
        "stages": [{"duration_s": 0.05, "ph": ph} for ph in (1, 0, 2)],
    }
    protocol = invoke(args, 12)["required_followups"][0]
    for row in [protocol, *(s["prediction"] for s in protocol["segments"])]:
        error = row["integrated_balance_error"]
        assert abs(error["elements_per_site"]["H"]) < 1e-11
        assert abs(error["charge_e_per_site"]) < 1e-11


def test_oxidation_maps_to_reversed_reduction_with_nonzero_reference(invoke):
    args = example()
    handoff = args["task"]["handoff"]
    handoff["options"]["event_budget"] = 1000
    document = handoff["document"]
    binding = document["network"]
    step = binding["document"]["steps"][0]
    binding["che"]["transfer_coefficients"]["ads"] = 0.3
    binding["document"]["species"]["H*"]["g_ev"] = -0.03
    rule = document["rules"][0]
    rule["local_balance"]["delta_omega_ev"] = 0.01
    reduction = invoke(args, 4)["required_followups"][0]
    step["reactants"], step["products"] = step["products"], step["reactants"]
    step["forward_barrier_ev"] = 0.79
    binding["che"]["transfer_coefficients"]["ads"] = 0.7
    rule["roles"][0].update(before="H*", after="*")
    rule["local_balance"]["delta_omega_ev"] = -0.01
    oxidation = invoke(args, 5)["required_followups"][0]
    for i, (red, ox) in enumerate(zip(
        reduction["potential_protocol"]["stages"], oxidation["potential_protocol"]["stages"],
        strict=True,
    )):
        forward, backward = red["rates"][0], ox["rates"][0]
        assert backward["che"]["electrons_consumed"] == backward["che"]["protons_consumed"] == -1
        assert backward["che"]["reaction_shift_ev"] == -red["potential_v"]
        assert backward["forward_s_inv"] == pytest.approx(forward["reverse_s_inv"], rel=1e-12)
        assert backward["reverse_s_inv"] == pytest.approx(forward["forward_s_inv"], rel=1e-12)
        mean = mean_field(deepcopy(binding))
        mean["task"]["handoff"]["che"].update(potential_v=ox["potential_v"], ph=ox["ph"])
        rate = invoke(mean, i + 6)["required_followups"][0]["rates"][0]
        assert rate["reaction_ev"] == pytest.approx(0.03 - ox["potential_v"])
        assert rate["forward_barrier_ev"] == pytest.approx(0.79 - 0.7 * ox["potential_v"])
        assert rate["reverse_barrier_ev"] == pytest.approx(0.76 + 0.3 * ox["potential_v"])


def test_spatial_che_avoids_double_count_and_recovers(invoke):
    args = example()
    doc = args["task"]["handoff"]["document"]
    binding = doc["network"]
    stages = binding["potential_protocol"]["stages"]
    grid = skill_example("chem-reaction-kinetics", TOOL, case="spatial_fixed_potential")
    other = grid["task"]["handoff"]["document"]["network"]
    for i, (row, key, value, reason) in enumerate([
        (binding, "potential_response", other["potential_response"], "cannot_reapply_CHE"),
        (stages[0], "ph", 8, "first_stage_must_match_CHE_ph"),
        (stages[1], "ph", -1, "pH_range_requires"),
        (stages[1], "reservoir_activities", {"H+": 1.0}, "CHE_reservoir_activity_override"),
        (doc, "inventory", {"e": {"initial_amount": 3, "source": "test"}}, "finite_inventory"),
        (binding["document"]["species"]["e"], "activity", 0.1, "matched_unit_activity"),
    ], 4):
        saved = row.get(key)
        row[key] = value
        failed = invoke(args, i)
        assert failed["status"] == "BLOCK" and reason in repr(failed["caveats"]), failed
        if saved is None:
            del row[key]
        else:
            row[key] = saved
    assert invoke(args, 15)["status"] == "partial"


def test_che_rate_study_subset_checkpoint(invoke):
    args = example()
    handoff = args["task"]["handoff"]
    binding = handoff["document"]["network"]
    document = binding["document"]
    other = deepcopy(document)
    other["steps"][0]["forward_barrier_ev"] += 0.03
    options = handoff["options"]
    study = {
        "samples": {
            "base": {"source": "reference", "network": document},
            "higher": {"source": "synthetic saddle", "network": other},
        },
        "seed_design": "common", "site_type": "A", "state": "H*",
    }
    options.update(rate_study=study, event_budget=1000)
    whole = invoke(args, 5)["required_followups"][0]
    study["advance_samples"] = ["base"]
    first = invoke(args, 6)["required_followups"][0]
    base, higher = first["rate_study"]["samples"]
    assert base["status"] == "complete" and higher["status"] == "pending"
    assert base["che_sha256"] == higher["che_sha256"]
    assert base["network_sha256"] != higher["network_sha256"]
    handoff["checkpoint"] = first["checkpoint"]
    study["advance_samples"] = ["higher"]
    binding["che"]["reference_ref"] = "revised reference"
    assert "checkpoint_identity_mismatch" in repr(invoke(args, 7)["caveats"])
    binding["che"]["reference_ref"] = "synthetic CHE"
    resumed = invoke(args, 8)["required_followups"][0]
    assert resumed["checkpoint"] == whole["checkpoint"]
    assert resumed["rate_study"]["variation"] == whole["rate_study"]["variation"]
    assert resumed["rate_study"]["samples"][0]["events_this_call"] == 0


@pytest.mark.parametrize("backend", ["kmos", "kmcos"])
def test_native_che_switch_and_resume(invoke, backend):
    schema = invoke({"task": {"task_family": "microkinetics", "schema": "lattice_kmc"}}, 4)
    capabilities = schema["schema"]["backend_capabilities"]["backends"]
    runtime = next(row for row in capabilities if row["id"] == backend)
    if not runtime["local_launcher_and_interpreter_visible"]:
        pytest.skip(f"{backend} launcher and interpreter unavailable")
    args = example()
    handoff = args["task"]["handoff"]
    handoff["options"].update(backend=backend, event_budget=1000, stop_time_s=3)
    reply = invoke(args, 5)
    assert reply["status"] == "partial", reply["caveats"]
    paused = reply["required_followups"][0]
    assert paused["source_mode"] == "native_execution"
    assert all(row["stage_switches"][0]["time_s"] == 3 for row in paused["replicas"])
    handoff["checkpoint"] = paused["checkpoint"]
    del handoff["options"]["stop_time_s"]
    resumed = invoke(args, 6)["required_followups"][0]
    del handoff["checkpoint"]
    direct = invoke(args, 7)["required_followups"][0]
    assert direct["status"] == "complete"
    assert resumed["windows"] == direct["windows"]
    assert resumed["checkpoint"] == direct["checkpoint"]
    stages = resumed["potential_protocol"]["stages"]
    assert stages[1]["rates"][0]["che"]["reaction_shift_ev"] == pytest.approx(-0.04)
    assert resumed["native_receipt"]["readback_sha256"] == direct["native_receipt"]["readback_sha256"]


def test_isothermal_sweep_preserves_declared_temperature_and_cursor(invoke):
    definition = invoke({"task": {"task_family": "microkinetics", "schema": "condition_sweep"}}, 4)
    assert "condition_sweep" in definition["schema"]["properties"]
    for i, (case, field) in enumerate([
        ("spatial_che_protocol", "che"), ("spatial_fixed_potential", "potential_response"),
    ]):
        binding = skill_example("chem-reaction-kinetics", TOOL, case=case)["task"]["handoff"][
            "document"
        ]["network"]
        doc = dict(binding["document"], **{field: binding[field]})
        doc.update(condition_sweep={"potentials_v": [0, 0.1]}, page={"limit": 1, "detail": "full"})
        args = {"task": {"task_id": "sweep", "task_family": "microkinetics",
                         "gate_status": "PASS", "handoff": doc}}
        doc[field]["temperature_k"] = 350
        failed = invoke(args, 5 + 3 * i)
        assert failed["status"] == "BLOCK"
        assert "sweep_electrochemical_temperature_mismatch" in repr(failed["caveats"])
        doc[field]["temperature_k"] = 300
        first = invoke(args, 6 + 3 * i)["required_followups"][0]
        doc["page"]["cursor"] = first["next_cursor"]
        last = invoke(args, 7 + 3 * i)["required_followups"][0]
        row = last["conditions"][0]
        assert row["temperature_k"] == row["prediction"][field]["temperature_k"] == 300
        assert row["prediction"][field]["potential_v"] == 0.1
        assert last["next_cursor"] is None


def test_spatial_balance_needs_species_inventory(invoke):
    args = skill_example("chem-reaction-kinetics", TOOL, case="spatial_adsorption")
    doc = args["task"]["handoff"]["document"]
    for i, formula in enumerate(("C0", "", "C"), 4):
        item = {"formula": formula, "charge": 0}
        doc["chemistry"] = {
            "source": "synthetic carbon balance",
            "surface": {"*": {"formula": "", "charge": 0}, "C": item},
            "reservoirs": {"C(g)": item},
        }
        result = invoke(args, i)
        if formula != "C":
            assert result["status"] == "BLOCK" and "invalid_formula" in repr(result["caveats"])
    assert result["required_followups"][0]["chemical_balance"]["status"] == "checked"
    del doc["chemistry"]
    assert invoke(args, 7)["required_followups"][0]["chemical_balance"]["status"] == "unchecked"


def test_disjoint_proton_and_electron_stages_follow_three_state_master_equation(invoke):
    import numpy as np
    from scipy.linalg import expm
    from scipy.special import roots_legendre

    args = example()
    handoff = args["task"]["handoff"]
    doc = handoff["document"]
    binding = doc["network"]
    split = skill_example("chem-electrocatalysis", TOOL, case="split_che")["task"]["handoff"]
    binding["che"] = split.pop("che")
    binding["document"] = split
    doc["site_types"]["A"].append("Hp*")
    doc.update(equilibration_s=0, end_time_s=0.08, seeds=list(range(128)))
    stages = [
        {"end_time_s": 0.02 * i, "potential_v": 0.05, **({} if ph is None else {"ph": ph})}
        for i, ph in enumerate((1, 0, None, 0), 1)
    ]
    binding["potential_protocol"]["stages"] = stages
    kt = Boltzmann * 300 / elementary_charge
    nernst = math.log(10) * kt
    delta_e = 0.05 - (0.1 - 2 * nernst)
    prototype = doc["rules"][0]
    doc["rules"] = [
        dict(
            prototype, id=ts, roles=[dict(site_type="A", before=a, after=b)],
            rate=dict(prototype["rate"], ts=ts),
            local_balance=dict(delta_omega_ev=delta, source=ts),
        )
        for ts, a, b, delta in [("p", "*", "Hp*", -nernst), ("e-transfer", "Hp*", "H*", delta_e)]
    ]
    handoff["options"].update(event_budget=5000, include_checkpoint=False, detail="compact")
    response = invoke(args, 4)
    assert response["status"] == "ok", response["caveats"]
    result = response["required_followups"][0]
    assert result["chemical_balance"]["status"] == "checked"
    predicted = np.array([1.0, 0, 0, 0, 0, 0])
    for j, stage in enumerate(result["potential_protocol"]["stages"]):
        ph = 1 - j % 2
        assert stage["ph"] == ph
        generator = np.zeros((6, 6))
        generator[3:, :3] = np.eye(3)
        for i, (delta, alpha, row) in enumerate(zip(
            ((ph - 2) * nernst, delta_e), (0.3, 0.6), stage["rates"], strict=True
        )):
            if j:
                check = row["che"]["local_balance_at_stage"]
                assert check["delta_omega_ev"] == pytest.approx(delta)
                assert abs(check["base_log_residual"]) < 1e-10
            for a, b, barrier in (
                (i, i + 1, 0.64 + alpha * delta),
                (i + 1, i, 0.64 + (alpha - 1) * delta),
            ):
                rate = Boltzmann * 300 / Planck * math.exp(-barrier / kt)
                generator[b, a] += rate
                generator[a, a] -= rate
        predicted = expm(generator * 0.02) @ predicted
    mean = {row["state"]: row["mean"] for row in result["windows"]["production"]["coverage"]}
    # Compare residence-time averages, not end-of-pulse populations. Integrate
    # the independently solved mean-field history over each constant segment.
    nodes, weights = roots_legendre(24)
    grid = (0.01 * (nodes + 1)).tolist()
    mf_args = mean_field(binding)
    mf_doc = mf_args["task"]["handoff"]
    del mf_doc["time_s"]
    mf_doc["potential_protocol"] = dict(
        evidence="synthetic pH pulse",
        stages=[dict(duration_s=0.02, ph=ph, sample_times_s=grid) for ph in (1, 0, 1, 0)],
    )
    segments = invoke(mf_args, 5)["required_followups"][0]["segments"]
    for state, value in zip(("*", "Hp*", "H*"), predicted[3:] / 0.08, strict=True):
        assert mean[state] == pytest.approx(value, abs=0.035)
        integrated = 0.0
        for segment in segments:
            history = segment["prediction"]["history"][:-1]  # Omit the extra endpoint.
            assert [row["time_s"] for row in history] == grid
            integrated += 0.01 * np.dot(weights, [row["coverage"][state] for row in history])
        assert integrated / 0.08 == pytest.approx(value, abs=1e-8)


def test_spatial_activity_replaces_ideal_solution_once(invoke):
    args = skill_example("chem-reaction-kinetics", TOOL, case="spatial_fixed_potential")
    binding = args["task"]["handoff"]["document"]["network"]
    reservoir = binding["document"]["species"]["C(g)"]
    reservoir["ideal_solution"] = {
        "concentration_mol_L": reservoir.pop("activity"),
        "standard_concentration_mol_L": 1.0, "evidence": "synthetic",
    }
    binding["potential_protocol"] = {
        "stages": [
            dict(end_time_s=4, potential_v=0.1),
            dict(end_time_s=8, potential_v=0.1, reservoir_activities={"C(g)": 0.70}),
            dict(end_time_s=12, potential_v=0.1),
        ],
        "evidence": "synthetic pulse",
    }
    stages = invoke(args, 4)["required_followups"][0]["potential_protocol"]["stages"]
    first, pulse, final = (row["rates"][0] for row in stages)
    assert pulse["forward_s_inv"] == pytest.approx(2 * first["forward_s_inv"])
    assert pulse["reverse_s_inv"] == first["reverse_s_inv"]
    assert first == final


def test_grid_reference_and_per_rule_stage_balance(invoke):
    args = skill_example("chem-reaction-kinetics", TOOL, case="spatial_fixed_potential")
    doc = args["task"]["handoff"]["document"]
    binding = doc["network"]
    network = binding["document"]
    grid = binding["potential_response"]
    grid["potential_v"] = 0.2
    network["species"]["C"]["g_ev"] = grid["points"][0]["surface_ev"]["C"] = 0.8
    assert "negative_directional_barrier_at_reference" in repr(invoke(args, 4)["caveats"])
    network["species"]["C"]["g_ev"] = grid["points"][0]["surface_ev"]["C"] = 0
    grid["potential_v"] = 0
    binding["potential_protocol"] = {
        "stages": [dict(end_time_s=6, potential_v=0), dict(end_time_s=12, potential_v=0.2)],
        "evidence": "synthetic grid switch",
    }
    doc["thermodynamics"] = dict(temperature_k=300, reference_state="1bar", source="synthetic")
    network["species"]["C(g)"]["activity"] = 1
    network["species"]["C2*"] = dict(network["species"]["C"], formula="C")
    network["steps"].append(dict(
        network["steps"][0], reactants={"C": 1}, products={"C2*": 1}, ts="hop",
    ))
    network["initial"]["C2*"] = 0
    for point in grid["points"]:
        point["surface_ev"]["C2*"] = 0
        point["transition_ev"]["hop"] = 0.76
    doc["site_types"]["A"].append("C2*")
    first = doc["rules"][0]
    first["local_balance"] = dict(delta_omega_ev=0, source="adsorption")
    doc["rules"].append(dict(
        first, id="hop", roles=[dict(site_type="A", before="C", after="C2*")],
        rate=dict(first["rate"], ts="hop"),
        local_balance=dict(delta_omega_ev=0, source="rearrangement"),
    ))
    result = invoke(args, 5)["required_followups"][0]
    stage = result["potential_protocol"]["stages"][1]
    balances = [row["potential_response"]["local_balance_at_stage"] for row in stage["rates"]]
    assert [row["source"] for row in balances] == ["adsorption", "rearrangement"]
    assert [row["delta_omega_ev"] for row in balances] == pytest.approx([-0.06, 0.06])


def mapped(case, field):
    handoff = skill_example("chem-reaction-kinetics", TOOL, case=case)["task"]["handoff"]
    doc = handoff["document"]
    source = doc["network"].pop("document")
    source[field] = doc["network"].pop(field)
    source["sample_times_s"] = [doc["equilibration_s"]]
    doc["network"].pop("potential_protocol", None)
    label = doc["network"].pop("source")
    doc["lattice"] = dict(mode="explicit", source=label, sites=[
        dict(id=f"s{i}", site_type="A", initial="*") for i in range(4)
    ])
    doc["rules"][0].pop("local_balance", None)
    handoff["options"].update(event_budget=1000, detail="replicas")
    parent = dict(task_id="mean", task_family="microkinetics", gate_status="PASS", handoff=source)
    gas = "H+" if field == "che" else "C(g)"
    child = dict(task_id="sites", task_family="microkinetics", gate_status="PASS", handoff=handoff,
                 depends_on=["mean"], spatial_from_task=dict(task_id="mean", mapping_ref=label, products=[gas]))
    return parent, child


def test_linked_spatial_conditions_replay_unshifted_model_and_protect_reservoirs(invoke):
    from chem_compute_core.electrochemistry import nernst_ev_per_ph

    serial = iter(range(5, 80))

    def batch(parent, child):
        task = dict(task_family="bridge_batch", items=[child, parent], detail_ids=["sites", "mean"])
        return invoke(dict(task=task), next(serial))["details"]

    def evaluate(parent, child, field):
        results = batch(parent, child)
        assert results["sites"]["status"] == "ok", results["sites"]["caveats"]
        mean, = results["mean"]["required_followups"]
        spatial, = results["sites"]["required_followups"]
        direct = deepcopy(child["handoff"])
        doc = direct["document"]
        doc["network"]["source"] = doc["lattice"]["source"]
        raw = deepcopy(parent["handoff"])
        doc["network"][field] = raw.pop(field)
        doc["network"]["document"] = raw
        direct_out = invoke({"task": dict(parent, handoff=direct)}, next(serial))["required_followups"][0]
        key = field + "_sha256"
        assert spatial["input_receipt"][key] == direct_out["input_receipt"][key]
        assert spatial["input_receipt"]["network_input_sha256"] == direct_out["input_receipt"]["network_input_sha256"]
        assert spatial["windows"] == direct_out["windows"]
        rate, = spatial["rates"]
        proof = rate["provenance"][field]
        assert proof["input_sha256"] == spatial["input_receipt"][key]
        assert proof["constant_potential_verified"] is False
        for direction in ("forward_s_inv", "reverse_s_inv"):
            assert rate["provenance"]["upstream_rate"][direction] == mean["rates"][0][direction]
        return proof, spatial

    parent, child = mapped("spatial_che_protocol", "che")
    reference, initial = evaluate(parent, child, "che")
    assert reference["reaction_shift_ev"] == pytest.approx(0.04)
    assert reference["convention"]["potential_scale"] == "RHE" and reference["ph"] == 7
    proposal = deepcopy(child)
    proposal["handoff"]["document"]["inventory"] = {"e": dict(initial_amount=1, source="fixture")}
    failed = batch(parent, proposal)
    assert "lattice_CHE_reservoir_cannot_use_finite_inventory" in str(failed["sites"]["caveats"])
    che = parent["handoff"]["che"]
    che["convention"]["potential_scale"] = "SHE"
    che["potential_v"] = 0.04 - 7 * nernst_ev_per_ph(300)
    converted, equivalent = evaluate(parent, child, "che")
    assert converted["reaction_shift_ev"] == pytest.approx(reference["reaction_shift_ev"])
    assert converted["input_sha256"] != reference["input_sha256"]
    for key in ("forward_s_inv", "reverse_s_inv"):
        assert equivalent["rates"][0][key] == pytest.approx(initial["rates"][0][key])
    che["potential_v"] += 0.02
    changed, _ = evaluate(parent, child, "che")
    assert changed["reaction_shift_ev"] == pytest.approx(0.06)
    assert changed["evaluated_network_sha256"] != converted["evaluated_network_sha256"]
    parent, child = mapped("spatial_fixed_potential", "potential_response")
    grid, model = evaluate(parent, child, "potential_response")
    assert grid["interpolation_bracket_v"] == [0.0, 0.2]
    assert model["rates"][0]["forward_s_inv"] == pytest.approx(0.810147, rel=2e-6)


def test_spatial_from_saved_full_sweep_without_resolving_parent(invoke):
    parent, child = mapped("spatial_che_protocol", "che")
    parent["handoff"].update(
        condition_sweep=dict(potentials_v=[0, 0.04], ph_values=[6, 7]),
        page=dict(offset=2, limit=1, detail="full"),
    )
    second = deepcopy(parent)
    second["task_id"] = "second"
    second["handoff"]["page"]["offset"] = 3
    compact = deepcopy(parent)
    compact["task_id"] = "compact"
    compact["handoff"]["page"]["detail"] = "summary"
    scope = dict(task_family="bridge_batch", batch_ref="spatial", project_id="test",
                 source_ref="synthetic", changes_only=True)
    initial = invoke(dict(task=dict(scope, items=[parent, second, compact], detail_ids=["mean", "second"])), 4)
    assert initial["status"] == "ok", initial
    page, = initial["details"]["mean"]["required_followups"]
    later, = initial["details"]["second"]["required_followups"]

    def select(index, source="mean"):
        link = dict(child["spatial_from_task"], condition_index=index, task_id=source)
        return dict(child, task_id=f"site-{index}", depends_on=[source], spatial_from_task=link)

    def add(token, changes, serial):
        return invoke(dict(task=dict(scope, since_token=token, changes=changes,
                                    detail_ids=[row["task_id"] for row in changes])), serial)

    failed = add(initial["snapshot_token"], [select(1), select(2, "compact")], 5)
    assert "spatial_condition_not_on_recorded_page" in str(failed["details"]["site-1"]["caveats"])
    assert "spatial_condition_requires_full_window_history" in str(failed["details"]["site-2"]["caveats"])
    corrected = select(3, "second")
    corrected["task_id"] = "site-1"
    good = add(failed["snapshot_token"], [corrected, select(2)], 6)
    assert good["status"] == "ok", good["rows"]
    assert (good["reused"], good["solver_invocations"]) == (3, 2)
    designs = set()
    points = page["conditions"] + later["conditions"]
    for key, point in zip(["site-2", "site-1"], points, strict=True):
        output, = good["details"][key]["required_followups"]
        comparison = output["mean_field_comparison"]
        condition = comparison["condition"]
        assert condition["condition_index"] == point["index"]
        assert condition["grid_sha256"] == page["grid_sha256"]
        assert (condition["potential_v"], condition["potential_scale"]) == (0.04, "RHE")
        assert condition["ph"] == point["ph"]
        rate, = output["rates"]
        assert rate["provenance"]["che"]["ph"] == point["ph"]
        assert rate["provenance"]["upstream_rate"]["forward_s_inv"] == point["prediction"]["rates"][0]["forward_s_inv"]
        designs.add(comparison["spatial_design_sha256"])
    assert len(designs) == 2


def test_spatial_comparison_is_not_limited_to_visible_reservoir_page(invoke):
    parent, child = mapped("spatial_che_protocol", "che")
    handoff = child["handoff"]
    handoff["document"]["production_blocks"] = 4
    serial = iter(range(10, 20))

    def project(detail, offset=0):
        handoff["options"].update(detail=detail, row_offset=offset, row_limit=1)
        batch = dict(task_family="bridge_batch", items=[child, parent], detail_ids=["sites"])
        return invoke(dict(task=batch), next(serial))["details"]["sites"]

    complete, = project("summary")["required_followups"]
    assert set(complete["mean_field_comparison"]["kmc_flux_per_site_s"]) == {"H+"}
    handoff["checkpoint"] = complete["checkpoint"]
    for offset, visible in enumerate([["H+"], ["e"], []]):
        result = project("compact", offset)
        assert result["status"] == "ok", result["caveats"]
        page, = result["required_followups"]
        assert all(row["events_this_call"] == 0 for row in page["replicas"])
        assert page["checkpoint"] == complete["checkpoint"]
        assert page["mean_field_comparison"] == complete["mean_field_comparison"]
        window = page["windows"]["production"]
        assert window["row_counts"]["reservoir_fluxes"] == 2
        assert [row["reservoir"] for row in window["reservoir_fluxes"]] == visible

    # Declared but not exchanged by any lattice event: not an observed zero.
    del handoff["checkpoint"]
    species = parent["handoff"]["species"]
    species["Ar"] = dict(species["H+"], formula="Ar", charge=0)
    child["spatial_from_task"]["products"] = ["Ar"]
    for detail in ("compact", "summary"):
        missing = project(detail)
        assert missing["status"] == "BLOCK"
        assert missing["caveats"] == ["spatial_bridge_requires_matching_reservoir_products"]
