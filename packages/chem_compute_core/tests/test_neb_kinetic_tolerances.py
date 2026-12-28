"""Replay the NEB producer receipt. No VASP execution or endpoint inference."""

import math

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from chem_compute_campaign.periodic_handoff import bind_neb
from scipy.constants import Avogadro, Boltzmann, elementary_charge
from test_periodic_neb_handoff import network, receipt

TOOL = "chem_compute_campaign_plan_followups"


def bind_thermal_states(binding, transition_ev):
    factor = elementary_charge * Avogadro / 1000
    binding["enthalpy_evidence"] = {}
    binding["gibbs_entropy_evidence"] = {}
    for name, enthalpy, gibbs in (
        ("initial", 0.12, 0), ("transition", 1.0, transition_ev), ("final", 0.33, 0.200005)
    ):
        source = dict(temperature_k=300, reference_state=binding["reference_state"],
                      source_sha256=binding["report"]["harmonic_barriers"]["states"][name]["outcar_sha256"])
        binding["enthalpy_evidence"][name] = dict(
            source, kind="standard_enthalpy", unit="eV", value=enthalpy, evidence_ref=f"H:{name}",
        )
        binding["gibbs_entropy_evidence"][name] = {
            "gibbs": dict(source, kind="standard_gibbs", unit="kJ/mol", value=gibbs * factor,
                          evidence_ref=f"G:{name}"),
            "entropy": dict(source, kind="standard_entropy", unit="J/mol/K",
                            value=(enthalpy - gibbs) * factor / 0.3, evidence_ref=f"S:{name}"),
        }


@pytest.fixture
def mcp_process(tmp_path):
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
    })
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["status"] == "ok"
        listing = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "compute", "tool": TOOL, "detail": "full",
        }, 3)
        assert listing["tools"][0]["inputSchema"]["required"] == ["task"]
        yield process
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_historical_periodic_inputs_use_numeric_evidence(mcp_process):
    args = skill_example("chem-reaction-kinetics", TOOL, case="kinetic-parent-energy")
    point = args["task"]["handoff"]
    harmonic = receipt()
    parent = {"neb_qualification": harmonic, "system_ref": "test"}
    summary = dict(completed=True, source_sha256="f" * 64, error_markers=[], energy_sigma0_ev=0)
    context = dict(temperature_k=300, method_profile="test", unit="eV")
    state = dict(context, state_id="A", reference_state="test", evidence=["static"], delta_g_ev=0,
                 delta_static_ev=0, delta_frequency_ev=0, delta_reference_ev=0,
                 reference_stoichiometry={"H": 1})
    free = dict(context, status="ok", rows=[state], state_checks={
        "A": {"identity": "graph_preserved", "element_balance": "balanced"}
    })
    for i, (doc, row, field, value, error) in enumerate((
        (point, point, "energy_ev", False, "invalid_static_point"),
        (summary, summary, "energy_sigma0_ev", True, "incomplete_static_output"),
        (free, state, "delta_frequency_ev", False, "free_energy_evidence_mismatch"),
        (free, state, "delta_g_ev", math.nan, "free_energy_evidence_mismatch"),
        (parent, harmonic["harmonic_barriers"], "temperature_k", True,
         "reviewable_system_bound_NEB_receipt_required"),
        (parent, harmonic["harmonic_barriers"], "temperature_k", -1,
         "reviewable_system_bound_NEB_receipt_required"),
    )):
        args["task"]["handoff"] = doc
        saved, row[field] = row[field], value
        failed = call_mcp_tool(mcp_process, TOOL, args, 4 + 2 * i)
        assert failed["status"] == "BLOCK" and failed["caveats"] == [error]
        assert not failed["required_followups"]
        row[field] = saved
        result = call_mcp_tool(mcp_process, TOOL, args, 5 + 2 * i)
        assert result["status"] == "ok" and result["caveats"] == ["historical_observation_only"]
        observation = result["required_followups"][0]
        assert observation["scientific_qualification_passed"] is False
        if doc is point:
            assert observation["energy_sigma0_ev"] == 0


def test_neb_handoff_reconciles_numeric_modes_with_zpe_and_path(mcp_process):
    report = receipt()
    doc = network(report)
    binding = doc["steps"][-1]["neb"]
    states = report["harmonic_barriers"]["states"]
    for label, state in states.items():
        state["modes"] = [dict(index=1, imaginary=False, cm1=161.31, energy_ev=0.02)]
        if label == "transition":
            state["modes"].append(dict(index=2, imaginary=True, cm1=80.65, energy_ev=0.01))
            state["excluded_imaginary_mode_indices"] = [2]
    task = dict(task_family="microkinetics", task_id="hopping", gate_status="PASS", handoff=doc)

    def invoke(i):
        return call_mcp_tool(mcp_process, TOOL, {"task": task}, i)

    initial = states["initial"]
    baseline = invoke(50)
    assert baseline["status"] == "ok", baseline
    assert baseline["required_followups"][0]["rates"][-1]["neb_evidence"]["zero_point_from_modes_checked"]
    mode = initial["modes"][0]
    for i, (row, changed, reason) in enumerate((
        (mode, dict(cm1=0.0, energy_ev=1e-6), "invalid_neb_frequency_evidence"),
        (mode, dict(cm1=322.62, energy_ev=0.04), "invalid_neb_frequency_evidence"),
        (initial, dict(modes=[mode, dict(index=2, imaginary=False)]), "invalid_neb_frequency_evidence"),
        (report, dict(image_ids=["00", "01", " 00"], relative_energies_ev=[0, 0.8, 0.2]),
         "neb_image_path_identity_mismatch"),
    ), 51):
        saved = row.copy()
        row.update(changed)
        result = invoke(i)
        assert result["status"] == "BLOCK" and result["caveats"] == [reason], result
        row.clear()
        row.update(saved)
    assert invoke(55)["required_followups"][0]["rates"] == baseline["required_followups"][0]["rates"]
    report["method_profile"]["profile_version"] = binding["method_version"] = "   "
    assert invoke(56)["caveats"] == ["neb_context_or_direction_mismatch"]
    report["method_profile"]["profile_version"] = binding["method_version"] = "1"
    for state in states.values():
        state.pop("modes")
        state["zero_point_energy_ev"] = -0.6
    assert invoke(57)["caveats"] == ["invalid_neb_frequency_evidence"]
    for state in states.values():
        state["zero_point_energy_ev"] = 0.01
    assert not invoke(58)["required_followups"][0]["rates"][-1]["neb_evidence"]["zero_point_from_modes_checked"]
    for direction in ("forward", "reverse"):
        report[direction + "_barrier_ev"] -= 0.61
        terms = report["harmonic_barriers"][direction]
        for key in ("electronic_barrier_ev", "zero_point_corrected_barrier_ev", "harmonic_free_energy_barrier_ev"):
            terms[key] -= 0.61
    assert invoke(59)["caveats"] == ["neb_discrete_energy_path_mismatch"]


def test_neb_tolerance_and_actual_reverse_barriers_stdio(mcp_process):
    doc = network(receipt())
    step = doc["steps"][-1]
    binding = step["neb"]
    example = skill_example("chem-reaction-kinetics", TOOL, case="strict-neb-directions")
    fragment = example["task"]["handoff"]["steps"][0]["neb"]
    task = dict(task_family="microkinetics", task_id="diffusion", gate_status="PASS", handoff=doc)

    def run(i):
        return call_mcp_tool(mcp_process, TOOL, {"task": task}, i)

    def blocked(i, reason):
        failed = run(i)
        assert failed["status"] == failed["gate_status"] == "BLOCK"
        assert not failed["required_followups"] and failed["caveats"] == [reason]
        assert failed["can_promote_to_success"] is False

    doc["species"]["H_bridge"]["g_ev"] = 0.70
    for i, bad in enumerate((True, False, None, 0, -1, "NaN", "Infinity", "1e-5"), 4):
        binding["tolerance_ev"] = bad
        blocked(i, "neb_tolerance_requires_positive_finite_eV")
    binding["tolerance_ev"] = fragment["tolerance_ev"]
    blocked(12, "network_neb_free_energy_mismatch")
    doc["species"]["H_bridge"]["g_ev"] = 0.200005
    comparison = binding["report"]["endpoint_comparison"]
    comparison["closure_error_ev"] = False
    blocked(13, "invalid_neb_numeric_evidence")
    comparison["closure_error_ev"] = 0.0
    for i, direction in enumerate(("forward", "reverse"), 14):
        binding["direction"] = direction
        if direction == "reverse":
            step["products"], step["reactants"] = step["reactants"], step["products"]
        sign = 1 if direction == "forward" else -1
        rate = run(i)["required_followups"][0]["rates"][-1]
        evidence = rate["neb_evidence"]
        assert evidence["network_forward_source_direction"] == direction
        assert evidence["tolerance_ev"] == 1e-5
        assert evidence["network_reaction_ev"] == pytest.approx(sign * 0.200005)
        assert rate["forward_barrier_ev"] == pytest.approx(0.83 if sign == 1 else 0.63)
        assert evidence["reverse_barrier_adjustment_ev"] == pytest.approx(-sign * 5e-6)
        assert rate["reverse_barrier_ev"] == pytest.approx(0.629995 if sign == 1 else 0.830005)
        assert math.log(rate["forward_s_inv"] / rate["reverse_s_inv"]) == pytest.approx(
            -sign * 0.200005 * elementary_charge / (Boltzmann * 300)
        )
    doc["species"]["H_bridge"]["g_ev"] = 0.20002
    blocked(16, "network_neb_free_energy_mismatch")
    doc["species"]["H_bridge"]["g_ev"] = 0.2
    assert run(17)["status"] == "ok"
    for i, value in enumerate((math.nan, math.inf, -math.inf, 10**400), 30):
        binding["tolerance_ev"] = value
        blocked(i, "neb_tolerance_requires_positive_finite_eV")
    # Recompute the closure even when the supplied zero is within
    # numerical roundoff of the actual endpoint mismatch.
    binding["tolerance_ev"] = 1e-12
    comparison["reaction_free_energy_ev"] = 0.2000000005
    blocked(21, "network_neb_free_energy_mismatch")
    comparison["reaction_free_energy_ev"] = 0.2
    doc["species"]["H_bridge"]["g_ev"] = 0.200005
    delta = (0.8 + 0.03) - (0.6 + 0.03)
    limit = abs(delta - 0.200005)
    binding["tolerance_ev"] = math.nextafter(limit, 0.0)
    blocked(22, "network_neb_free_energy_mismatch")
    binding["tolerance_ev"] = limit
    assert run(23)["status"] == "ok"
    # In the reversed network the actual saddle is reached from H_bridge.
    bind_thermal_states(binding, 0.83)
    blocked(24, "independent_gibbs_disagrees_with_stationary_state")
    bind_thermal_states(binding, 0.830005)
    reversed_rate = run(25)["required_followups"][0]["rates"][-1]
    for side in ("forward", "reverse"):
        energy = reversed_rate[f"{side}_activation_enthalpy_kj_mol"]
        energy -= 0.3 * reversed_rate[f"{side}_activation_entropy_j_mol_k"]
        assert energy * 1000 / (Avogadro * elementary_charge) == pytest.approx(
            reversed_rate[f"{side}_barrier_ev"], abs=1e-12
        )


@pytest.mark.parametrize("value", [True, False, math.inf, -math.inf, math.nan])
def test_untyped_neb_receipt_rejects_nonfinite_or_boolean_numbers(value):
    report = receipt()
    doc = network(report)
    step = doc["steps"][-1]
    step["neb"]["tolerance_ev"] = value
    with pytest.raises(ValueError, match="neb_tolerance_requires_positive_finite"):
        bind_neb(doc)
    step["neb"]["tolerance_ev"] = 1e-5
    for row, key in (
        (report, "reaction_energy_ev"),
        (report["endpoint_comparison"], "closure_error_ev"),
        (report["harmonic_barriers"]["states"]["initial"], "frequency_correction_ev"),
        (report["harmonic_barriers"]["reverse"], "harmonic_free_energy_barrier_ev"),
    ):
        old, row[key] = row[key], value
        with pytest.raises(ValueError, match="invalid_neb_numeric_evidence"):
            bind_neb(doc)
        row[key] = old
