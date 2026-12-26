"""Reserved and source-bound correction components must stay unique on replay."""

import json
import math

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from chem_compute_core.electrochemical_bookkeeping import ELECTRON_CONDITION_COMPONENT
from chem_compute_core.electrochemical_uncertainty import electrochemical_uncertainty_inputs
from scipy.constants import Boltzmann, elementary_charge
from test_vasp_electrochemistry_mcp import PREFIX, _add_v4_accounting, _reaction_json, _request


def test_electrochemical_reserved_components_and_balance_stdio(tmp_path):
    process = start_mcp_server(
        "compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}
    )
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["status"] == "ok"
        listing = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "vasp", "tools": [PREFIX + "bind_state", PREFIX + "derive_label"],
            "detail": "full",
        }, 3)
        assert listing["tool_count"] == 2
        assert all("request" in row["inputSchema"]["required"] for row in listing["tools"])
        phase = skill_example("chem-electrocatalysis", "vasp_task_family_check",
                              case="che_rhe_closed_bounds")
        definition = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": phase["server"], "tool": phase["tool"], "detail": "full",
        }, 30)
        assert "surface_phase_diagram" in definition["tools"][0]["inputSchema"]["properties"]
        phase["arguments"]["workdir"] = str(tmp_path)
        response = call_mcp_tool(process, "chem_compute_call_tool", phase, 31)
        assert response["call_status"] == "ok" and not response["can_promote_to_success"]
        rows = response["result"]["conditions"]
        assert rows[0]["lowest_phase_ids"] == ["clean"]
        assert [row["lowest_phase_ids"] for row in rows[1:]] == [["clean", "H*"]] * 3

        def invoke(operation, number, **payload):
            return call_mcp_tool(process, "chem_compute_call_tool", {
                "server": "vasp", "tool": PREFIX + operation,
                "arguments": {"project_root": str(tmp_path), **payload},
            }, number)

        receipts = []
        for i, request in enumerate((_request(tmp_path), _request(tmp_path, state="product", energy=-18)), 4):
            bound = invoke("bind_state", i, request=request.model_dump(mode="json"))
            receipts.append(bound["result"]["receipt"])
        reaction = _reaction_json(receipts)
        _add_v4_accounting(reaction)

        def derive(i):
            return invoke("derive_label", i, request=reaction, energy_receipts=receipts)

        clean = derive(6)
        row = clean["result"]["dataset_row"]
        assert row["reaction_free_energy_ev"] == pytest.approx(2.0)
        assert row["correction_accounting_result"]["gate"]["status"] == "pass"
        component = reaction["correction_accounting"]["bindings"][0]["component_keys"][0]
        original = component["component_ref"]
        component["component_ref"] = " " + ELECTRON_CONDITION_COMPONENT + "\t"
        invalid = derive(7)
        assert invalid["result_status"] != "ok"
        assert "automatic energy component" in json.dumps(invalid)
        component["component_ref"] = original
        state = reaction["reaction_bookkeeping"]["state_species"][1]
        state["charge_e"] = 1
        assert "reaction_charge_imbalance" in json.dumps(derive(8))
        state["charge_e"] = 0
        state["element_counts"]["O"] = 2
        assert "reaction_element_imbalance" in json.dumps(derive(9))
        state["element_counts"]["O"] = 1
        assert derive(10)["result"]["dataset_row"] == row
        # Add H+ + e- -> 1/2 H2 to the two supplied states. Reservoir
        # energies contribute (-1)(-0.3) + (-1)(-0.2) + 0.5(-0.6) eV.
        book = reaction["reaction_bookkeeping"]
        book["reservoirs"] = [
            {
                "species": {
                    "species_ref": name, "element_counts": elements, "charge_e": charge,
                    "identity_ref": f"species.{name}", "composition_source_ref": f"review.{name}",
                },
                "coefficient": coefficient, "chemical_potential_ev": mu,
                "chemical_potential_source_ref": f"baseline.{name}",
                "reference_state_ref": "reference.synthetic.v1", "role": role,
            }
            for name, role, charge, elements, coefficient, mu in (
                ("e", "electron", -1, {}, -1, -0.3),
                ("H+", "proton", 1, {"H": 1}, -1, -0.2),
                ("H2", "fixed", 0, {"H": 2}, 0.5, -0.6),
            )
        ]
        reaction.update(electrons_consumed=1, protons_consumed=1, potential_v=-0.4, ph=7)
        reaction["reservoir_convention"]["potential_scale"] = "RHE"
        for number, ph in enumerate([7, 14], 11):
            reaction["ph"] = ph
            label = derive(number)["result"]["dataset_row"]
            assert label["baseline_reservoir_energy_ev"] == pytest.approx(0.2)
            assert label["reaction_free_energy_ev"] == pytest.approx(1.8)
            assert label["reaction_bookkeeping_result"]["charge_residual_e"] == 0
        reaction["ph_reference"] = 1.0
        assert "baseline conditions differ" in json.dumps(derive(13))
        reaction["ph_reference"] = 0.0
        reaction["protons_consumed"] = 2
        assert "proton coefficient differs" in json.dumps(derive(14))
        reaction.update(
            protons_consumed=1, potential_reference_v=0, temperature_k=298.15, ph=7,
            potential_evidence_ref="target.V", potential_reference_evidence_ref="reference.V",
            ph_evidence_ref="target.pH", ph_reference_evidence_ref="reference.pH",
            temperature_evidence_ref="temperature",
        )
        # One synthetic common error moves U by +0.01 V and pH by -0.20.
        # Keep every quantity bound, even the zero-sensitivity RHE pH term.
        shifts = {"potential_v": 0.01, "ph": -0.2}
        uncertainty = reaction["uncertainty"] = dict(
            method_profile_ref="synthetic.linear.v1", basis_assumption="uncorrelated_unit_variance_sources",
            sources=[dict(source_ref="common", evidence_ref="synthetic", review_ref="review")],
            bindings=[],
        )
        for item in electrochemical_uncertainty_inputs(reaction):
            key = item.key.quantity_kind
            uncertainty["bindings"].append(dict(
                key=item.key.model_dump(mode="json"), unit=item.unit, evidence_ref=item.evidence_ref,
                review_ref="review", status="estimated" if key in shifts else "exact",
                source_loadings={"common": shifts[key]} if key in shifts else {},
            ))
        nernst = Boltzmann * 298.15 * math.log(10) / elementary_charge
        for i, (scale, expected) in enumerate((("RHE", 0.01), ("SHE", 0.01 - 0.2 * nernst))):
            reaction["reservoir_convention"]["potential_scale"] = scale
            reaction.update(potential_v=-0.4, ph=7)
            label = derive(15 + 2 * i)["result"]["label"]
            response = label["uncertainty_result"]
            assert response["source_responses"]["common"] == pytest.approx(expected)
            assert response["standard_uncertainty"] == pytest.approx(abs(expected))
            assert response["scientifically_calibrated"] is False
            reaction.update(potential_v=-0.39, ph=6.8)
            shifted = derive(16 + 2 * i)["result"]["label"]
            assert shifted["reaction_free_energy_ev"] - label["reaction_free_energy_ev"] == pytest.approx(
                expected, abs=1e-12
            )
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_repeated_manual_component_with_padding_keeps_evidence_exact():
    from chem_compute_core.energy_corrections import (
        EnergyContributionInput,
        EnergyCorrectionAccountingSpec,
        evaluate_energy_correction_accounting,
    )

    terms = (
        EnergyContributionInput(input_kind="state_energy", subject_ref="A", evidence_ref="energy"),
        EnergyContributionInput(input_kind="edge_correction", subject_ref="edge", term_index=0,
                                evidence_ref="source"),
    )
    bindings = [
        dict(**term.model_dump(), review_ref="review", component_keys=[
            {"subject_ref": "A", "component_ref": component}
        ])
        for term, component in zip(terms, ["zpe", " zpe\t"], strict=True)
    ]

    def evaluate():
        spec = EnergyCorrectionAccountingSpec(method_profile_ref="profile", bindings=bindings)
        return evaluate_energy_correction_accounting(spec, inputs=terms, reaction_ref="edge")

    result = evaluate()
    assert result.gate.blockers == ["energy_component_counted_more_than_once"]
    assert [key.key() for key in result.conflicting_component_keys] == [("A", "zpe")]
    bindings[1]["evidence_ref"] = " source"
    with pytest.raises(ValueError, match="source differs"):
        evaluate()
