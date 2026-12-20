import pytest
from test_campaign_handoffs import plan
from test_campaign_molecular_kinetics import model
from test_periodic_neb_handoff import network, receipt


def case():
    data = model()
    run = data.pop("molecular")
    r = run["reactions"][0]
    r.update(label="f", stoichiometry={"A": -1, "B": 1}, cycle_energy_kj_mol=r["delta_g_kj_mol"])
    run["reactions"].append(
        dict(
            status="complete",
            label="b",
            reactants={"B": 1},
            products={"A": 1},
            stoichiometry={"A": 1, "B": -1},
            delta_g_kj_mol=-r["delta_g_kj_mol"],
            cycle_energy_kj_mol=-r["delta_g_kj_mol"],
        )
    )
    run.update(id="gas", closures=[dict(terms={"f": 1, "b": 1}, residual_kj_mol=0.0)])
    data.update(
        molecular=dict(schema_version="molecular.cycles.v1", analysis_id="batch", runs=[run]),
        case_id="gas",
    )
    return data


def test_closure():
    data = case()
    r = plan(data, "microkinetics")
    assert r["status"] == "ok", r
    result = r["required_followups"][0]
    assert len(result["rates"]) == 1 and result["cycle"]["case_id"] == "gas"
    assert result["fractions"] == pytest.approx(
        plan(model(), "microkinetics")["required_followups"][0]["fractions"]
    )


@pytest.mark.parametrize("bad", ["1.0", False, None, float("nan")])
def test_electronic_enthalpy_evidence_must_be_numeric_before_conversion(bad):
    from chem_compute_campaign.bridge_thermochemistry import checked_enthalpy

    evidence = dict(
        kind="standard_enthalpy", temperature_k=300, reference_state="1atm",
        source_sha256="a" * 64, evidence_ref="components", unit="eV",
        components=dict(electronic=bad, zero_point=0.0, thermal_enthalpy_excluding_zpe=0.0),
    )
    with pytest.raises(ValueError, match="nonfinite_enthalpy_term"):
        checked_enthalpy(evidence, temperature=300, reference="1atm", source="a" * 64,
                         electronic_kj_mol=0.0)


def test_enthalpy_components_and_closed_cycle():
    data = case()
    run = data["molecular"]["runs"][0]
    data["enthalpy_evidence"] = {
        row["sha256"]: {
            "0": dict(
                kind="standard_enthalpy",
                temperature_k=300.0,
                reference_state="1atm",
                source_sha256=row["sha256"],
                evidence_ref=row["species"],
                unit="hartree",
                components=dict(
                    electronic=row["electronic_hartree"],
                    zero_point=0.003,
                    thermal_enthalpy_excluding_zpe=0.001,
                ),
            )
        }
        for row in run["conformers"]
    }
    result = plan(data, "microkinetics")["required_followups"][0]
    audit = result["cycle"]
    assert audit["enthalpy_closure_residuals_kj_mol"] == [0]
    assert audit["reaction_enthalpies_kj_mol"]["b"] == -audit["reaction_enthalpies_kj_mol"]["f"]
    assert result["rates"][0]["reaction_enthalpy_kj_mol"] == pytest.approx(
        audit["reaction_enthalpies_kj_mol"]["f"]
    )
    from scipy.constants import physical_constants

    factor = physical_constants["Hartree energy in eV"][0] * 96.485332123
    data["gibbs_entropy_evidence"] = {}
    for row in run["conformers"]:
        sha = row["sha256"]
        base = dict(temperature_k=300.0, reference_state="1atm", source_sha256=sha)
        data["gibbs_entropy_evidence"][sha] = {
            "0": dict(
                gibbs=dict(
                    base,
                    kind="standard_gibbs",
                    unit="kJ/mol",
                    value=row["g_hartree"] * factor,
                    evidence_ref="independent-G",
                ),
                entropy=dict(
                    base,
                    kind="standard_entropy",
                    unit="J/mol/K",
                    value=0.004 * factor / 0.3,
                    evidence_ref="independent-S",
                ),
            )
        }
    checked = plan(data, "microkinetics")
    assert checked["status"] == "ok", checked
    assert checked["required_followups"][0]["standard_entropies_j_mol_k"]["A"] == pytest.approx(
        0.004 * factor / 0.3
    )
    bad = data["gibbs_entropy_evidence"]["0" * 64]["0"]["entropy"]
    bad["value"] += 1
    assert plan(data, "microkinetics")["caveats"] == ["enthalpy_gibbs_entropy_closure_failed"]
    bad["value"] -= 1
    source = data["enthalpy_evidence"]["0" * 64]["0"]
    source["components"]["electronic"] += 0.1
    assert plan(data, "microkinetics")["caveats"] == ["enthalpy_electronic_reference_mismatch"]
    source["components"]["electronic"] -= 0.1
    source["components"]["thermal_enthalpy_including_zpe"] = 0.004
    assert plan(data, "microkinetics")["caveats"] == [
        "enthalpy_requires_distinct_electronic_zpe_and_thermal_terms"
    ]


@pytest.mark.parametrize("change", ["stoich", "energy", "id", "repeat"])
def test_block(change):
    data = case()
    run = data["molecular"]["runs"][0]
    if change == "stoich":
        run["closures"][0]["terms"]["b"] = -1
    if change == "energy":
        run["reactions"][1]["cycle_energy_kj_mol"] += 1
    if change == "id":
        data["case_id"] = "other"
    if change == "repeat":
        data["molecular"]["runs"].append(run)
    assert plan(data, "microkinetics")["status"] == "BLOCK"


def test_tst_direction():
    r = receipt()
    r["endpoint_comparison"]["tst"] = dict(
        status="review",
        transmission_coefficient=1.0,
        scope="unimolecular_harmonic",
        forward_s_inv=1.0,
        reverse_s_inv=1.0,
        forward_log_s_inv=0.0,
        reverse_log_s_inv=0.0,
    )
    assert plan(network(r), "microkinetics")["status"] == "BLOCK"


def test_periodic_frequency_receipt_to_directional_rates_stdio(tmp_path, monkeypatch):
    import hashlib
    import math
    from copy import deepcopy

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from chem_compute_vasp.neb_observation import parse_neb_structure_fingerprint
    from packages.chem_compute_vasp.tests.test_neb_barrier_qualification import (
        _observation,
        _request,
    )
    from scipy.constants import Boltzmann, Planck, elementary_charge

    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    obs = _observation()
    correction = dict(temperature_k=300, expected_mode_count=2, temperatures_k=[250, 300, 400])
    images, structures, endpoints = [], [], {}
    for state, image, x in zip(
        ("initial", "transition", "final"), obs.images, (9.8, 0, 0.2), strict=True
    ):
        geometry = f"H\n1\n10 0 0\n0 10 0\n0 0 10\nH\n2\nCartesian\n{x} 0 0\n5 5 5\n"
        directory = tmp_path / state
        directory.mkdir()
        structure = directory / "POSCAR"
        structure.write_text(geometry)
        structures.append(str(structure))
        fingerprint = parse_neb_structure_fingerprint(
            geometry, source_file=image.structure.source_file
        )
        images.append(image.model_copy(update={"structure": fingerprint}))
        path = directory / "OUTCAR"
        label = "f/i" if state == "transition" else "f"
        path.write_text(
            "Iteration 1( 1)\naborting loop because EDIFF is reached\n"
            f"1 {label} = 2 THz 66.7 cm-1 8.3 meV\n X Y Z dx dy dz\n"
            "0 0 0 -1 0 0\n5 5 5 0 0 0\n2 f = 3 THz 100 cm-1 12.4 meV\n"
            "General timing and accounting informations\n"
        )
        correction[state + "_outcar"] = str(path)
        if state != "transition":
            endpoints[state] = dict(
                structure_representation_sha256=fingerprint.structure_representation_sha256,
                frequency_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                frequency_poscar_sha256=hashlib.sha256(structure.read_bytes()).hexdigest(),
                energy_ev=image.final_energy_ev,
                adsorption_free_energy_ev_per_cell=image.final_energy_ev + 9,
                conditions={"temperature_k": 300},
                fixed_settings={"ENCUT": 500},
                clean_reference="relaxed_clean",
                reference_states={"clean": "same"},
            )
    correction.update(
        direction=dict(image_structures=structures, min_overlap=0.9, displacement_angstrom=0.05),
        frequency_structures=dict(zip(("initial", "transition", "final"), structures, strict=True)),
        endpoint_comparison=dict(endpoints, tolerance_ev=1e-5),
    )
    qualification = _request(observation=obs.model_copy(update={"images": tuple(images)}))
    domain = dict(server="vasp", tool="vasp_neb_qualify_barrier")
    campaign = "chem_compute_campaign_plan_followups"
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["status"] == "ok"
        listing = call_mcp_tool(
            process,
            "chem_compute_list_tools",
            dict(
                detail="full",
                selections={"vasp": [domain["tool"]], "chem-compute": [campaign]},
            ),
            3,
        )
        assert listing["status"] == "ok", listing
        args = dict(request=qualification.model_dump(mode="json"), harmonic_correction=correction)
        report = call_mcp_tool(process, "chem_compute_call_tool", dict(domain, arguments=args), 4)[
            "result"
        ]
        assert report["gate"]["status"] == "pass", report
        assert report["endpoint_comparison"]["tst"]["mode_direction_verified"] is True
        data = network(report)
        binding = data["steps"][-1]["neb"]
        binding["enthalpy_evidence"] = {
            name: dict(
                kind="standard_enthalpy",
                value=value,
                unit="eV",
                temperature_k=300,
                reference_state=binding["reference_state"],
                evidence_ref=f"fixture-{name}-H",
                source_sha256=report["harmonic_barriers"]["states"][name]["outcar_sha256"],
            )
            for name, value in (("initial", 0.25), ("transition", 1.25), ("final", 0.55))
        }
        factor = elementary_charge * 6.02214076e23 / 1000
        mapped = dict(
            initial=data["species"]["H_top"]["g_ev"],
            final=data["species"]["H_bridge"]["g_ev"],
        )
        mapped["transition"] = (
            mapped["initial"]
            + report["harmonic_barriers"]["forward"]["harmonic_free_energy_barrier_ev"]
        )
        binding["gibbs_entropy_evidence"] = {}
        for name, g in mapped.items():
            state = binding["enthalpy_evidence"][name]
            source = {
                key: state[key] for key in ("temperature_k", "reference_state", "source_sha256")
            }
            binding["gibbs_entropy_evidence"][name] = dict(
                gibbs=dict(
                    source,
                    kind="standard_gibbs",
                    unit="kJ/mol",
                    value=g * factor,
                    evidence_ref=f"fixture-{name}-G",
                ),
                entropy=dict(
                    source,
                    kind="standard_entropy",
                    unit="J/mol/K",
                    value=(state["value"] - g) * factor * 1000 / 300,
                    evidence_ref=f"fixture-{name}-S",
                ),
            )
        call = dict(
            task=dict(
                task_id="hydrogen-hop",
                task_family="microkinetics",
                gate_status="PASS",
                handoff=data,
            )
        )
        reply = call_mcp_tool(process, campaign, call, 5)
        assert reply["status"] == "ok", reply
        step = reply["required_followups"][0]["rates"][-1]
        grid = step["neb_evidence"]["thermal_grid"]
        assert [row["temperature_k"] for row in grid["rows"]] == [250, 300, 400]
        for row in grid["network_tst"]["rows"]:
            kt = Boltzmann * row["temperature_k"]
            assert row["status"] == "review"
            for direction in ("forward", "reverse"):
                expected = (
                    kt / Planck * math.exp(-row[direction + "_barrier_ev"] * elementary_charge / kt)
                )
                assert row[direction + "_s_inv"] == pytest.approx(expected, rel=1e-10)
        assert grid["rows"][1]["forward"]["harmonic_free_energy_barrier_ev"] == pytest.approx(
            step["forward_barrier_ev"]
        )
        assert step["neb_evidence"]["qualification_id"] == report["qualification_id"]
        enthalpy = step["neb_evidence"]["enthalpy"]
        assert enthalpy["reaction_enthalpy_kj_mol"] == pytest.approx(0.3 * 96.48533212)
        assert enthalpy["forward_activation_enthalpy_kj_mol"] == pytest.approx(
            enthalpy["reverse_activation_enthalpy_kj_mol"] + enthalpy["reaction_enthalpy_kj_mol"]
        )
        checked = step["neb_evidence"]["thermal_closure"]
        reconstructed = (
            enthalpy["forward_activation_enthalpy_kj_mol"]
            - 0.3 * checked["forward_activation_entropy_j_mol_k"]
        )
        assert reconstructed / factor == pytest.approx(step["forward_barrier_ev"])
        assert step["forward_barrier_ev"] - step["reverse_barrier_ev"] == pytest.approx(0.2)
        thermal = Boltzmann * 300
        for direction in ("forward", "reverse"):
            terms = report["harmonic_barriers"][direction]
            expected = (
                thermal
                / Planck
                * math.exp(-terms["harmonic_free_energy_barrier_ev"] * elementary_charge / thermal)
            )
            assert step[direction + "_s_inv"] == pytest.approx(expected, rel=1e-10)
        reversed_call = deepcopy(call)
        reversed_step = reversed_call["task"]["handoff"]["steps"][-1]
        reverse_fragment = skill_example(
            "chem-real-compute-orchestration", campaign, case="reverse-neb-channel"
        )["task"]["handoff"]["steps"][0]
        reversed_step.update(
            reactants=reverse_fragment["reactants"], products=reverse_fragment["products"]
        )
        assert call_mcp_tool(process, campaign, reversed_call, 80)["caveats"] == [
            "neb_context_or_direction_mismatch"
        ]
        reversed_step["neb"].update(reverse_fragment["neb"])
        reversed_output = call_mcp_tool(process, campaign, reversed_call, 81)
        assert reversed_output["status"] == "ok", reversed_output
        reverse_rate = reversed_output["required_followups"][0]["rates"][-1]
        assert reverse_rate["forward_s_inv"] == pytest.approx(step["reverse_s_inv"], rel=1e-10)
        assert reverse_rate["reverse_s_inv"] == pytest.approx(step["forward_s_inv"], rel=1e-10)
        assert reverse_rate["reaction_ev"] == pytest.approx(-step["reaction_ev"])
        reverse_evidence = reverse_rate["neb_evidence"]
        assert reverse_evidence["network_forward_source_direction"] == "reverse"
        assert reverse_evidence["source_endpoint_species"] == dict(
            initial="H_top", final="H_bridge"
        )
        reverse_grid = reverse_evidence["thermal_grid"]
        assert reverse_grid["rows"] == grid["rows"]
        assert reverse_evidence["enthalpy"] == step["neb_evidence"]["enthalpy"]
        assert reverse_rate["reaction_enthalpy_kj_mol"] == -step["reaction_enthalpy_kj_mol"]
        assert (
            reverse_rate["forward_activation_enthalpy_kj_mol"]
            == (step["reverse_activation_enthalpy_kj_mol"])
        )
        assert (
            reverse_rate["reverse_activation_enthalpy_kj_mol"]
            == (step["forward_activation_enthalpy_kj_mol"])
        )
        assert reverse_rate["reaction_enthalpy_status"] == "source_bound"
        assert reverse_evidence["thermal_closure"] == checked
        assert reverse_rate["reaction_entropy_j_mol_k"] == pytest.approx(-checked["reaction_entropy_j_mol_k"])
        for side, original in (("forward", "reverse"), ("reverse", "forward")):
            entropy = reverse_rate[side + "_activation_entropy_j_mol_k"]
            assert entropy == checked[original + "_activation_entropy_j_mol_k"]
            assert (reverse_rate[side + "_activation_enthalpy_kj_mol"] - 0.3 * entropy) / factor == pytest.approx(
                reverse_rate[side + "_barrier_ev"]
            )
        for forward, reverse in zip(
            grid["network_tst"]["rows"], reverse_grid["network_tst"]["rows"], strict=True
        ):
            assert forward["forward_s_inv"] == reverse["reverse_s_inv"]
            assert forward["reverse_s_inv"] == reverse["forward_s_inv"]
            assert forward["reaction_free_energy_ev"] == -reverse["reaction_free_energy_ev"]
        data["species"]["H_bridge"]["g_ev"] += 0.02
        assert call_mcp_tool(process, campaign, call, 6)["caveats"] == [
            "network_neb_free_energy_mismatch"
        ]
        data["species"]["H_bridge"]["g_ev"] -= 0.02
        binding["enthalpy_evidence"]["final"]["reference_state"] = "other"
        assert call_mcp_tool(process, campaign, call, 7)["caveats"] == [
            "enthalpy_source_temperature_or_standard_state_mismatch"
        ]
        binding["enthalpy_evidence"]["final"]["reference_state"] = binding["reference_state"]
        evidence = binding["gibbs_entropy_evidence"]["initial"]["entropy"]
        evidence["value"] += 1
        assert call_mcp_tool(process, campaign, call, 9)["caveats"] == [
            "enthalpy_gibbs_entropy_closure_failed"
        ]
        evidence["value"] -= 1
        assert call_mcp_tool(process, campaign, call, 10)["status"] == "ok"
        requested = skill_example(
            "chem-real-compute-orchestration", campaign, case="neb-channel-parent"
        )["task"]
        periodic, kinetic, control = requested.pop("items")
        periodic["handoff"]["neb_qualification"] = report
        assembled = deepcopy(data)
        saddle = assembled["steps"][-1]
        saddle.pop("connectivity_evidence")
        saddle["neb"].pop("report")
        saddle["neb"].pop("method_version")
        kinetic["handoff"] = assembled | {"model": "open"}
        first = call_mcp_tool(
            process, campaign, dict(task=dict(requested, items=[periodic, kinetic, control])), 11
        )
        assert first["status"] == "ok", first
        mapped = first["details"]["mkm"]["required_followups"][0]["rates"][-1]
        assert mapped == step
        other = deepcopy(periodic)
        other["handoff"]["system_ref"] = "alien-potential-system"
        bad = call_mcp_tool(
            process,
            campaign,
            dict(task=dict(requested, since_token=first["snapshot_token"], changes=[other])),
            12,
        )
        assert bad["details"]["mkm"]["caveats"] == [
            "NEB_parent_system_channel_or_inline_evidence_mismatch"
        ]
        fixed = call_mcp_tool(
            process,
            campaign,
            dict(task=dict(requested, since_token=bad["snapshot_token"], changes=[periodic])),
            13,
        )
        assert fixed["snapshot_token"] == first["snapshot_token"]
        assert fixed["reused"] == 1 and fixed["solver_invocations"] == 2
        duplicated = deepcopy(kinetic)
        duplicated["handoff"]["steps"].append(dict(saddle, ts="second-hop"))
        duplicated["neb_from_task_ids"]["second-hop"] = periodic["task_id"]
        rejected = call_mcp_tool(
            process,
            campaign,
            dict(task=dict(requested, since_token=fixed["snapshot_token"], changes=[duplicated])),
            22,
        )
        assert rejected["details"]["mkm"]["caveats"] == [
            "periodic_qualification_already_bound_to_channel"
        ]
        restored = call_mcp_tool(
            process,
            campaign,
            dict(task=dict(requested, since_token=rejected["snapshot_token"], changes=[kinetic])),
            23,
        )
        assert restored["snapshot_token"] == first["snapshot_token"]
        enriched = deepcopy(args)
        enriched["harmonic_correction"]["fixed_cell_enthalpy"] = dict(
            pressure_gpa=0.0001,
            reference_state="fixture-1bar",
        )
        produced = call_mcp_tool(
            process,
            "chem_compute_call_tool",
            dict(domain, arguments=enriched),
            14,
        )["result"]
        assert produced["harmonic_barriers"]["enthalpy_evidence"]
        source_bound = network(produced) | {"model": "open"}
        call["task"]["handoff"] = source_bound
        result = call_mcp_tool(process, campaign, call, 15)
        assert result["status"] == "ok", result
        receipt_h = result["required_followups"][0]["rates"][-1]["neb_evidence"]["enthalpy"]
        expected = produced["harmonic_barriers"]["forward"]["fixed_cell_activation_enthalpy_ev"]
        assert receipt_h["forward_activation_enthalpy_kj_mol"] == pytest.approx(expected * factor)
        report_h = produced["harmonic_barriers"]
        report_h["reverse"]["fixed_cell_activation_enthalpy_ev"] += 0.01
        assert call_mcp_tool(process, campaign, call, 16)["caveats"] == [
            "periodic_producer_directional_enthalpy_mismatch"
        ]
        report_h["reverse"]["fixed_cell_activation_enthalpy_ev"] -= 0.01
        assert call_mcp_tool(process, campaign, call, 17)["status"] == "ok"
        grid_enthalpies = report_h["temperature_rows"][0]["enthalpy_evidence"]
        for entry in grid_enthalpies.values():
            entry["value"] += 0.01
        assert call_mcp_tool(process, campaign, call, 18)["caveats"] == [
            "periodic_producer_absolute_enthalpy_mismatch"
        ]
        for entry in grid_enthalpies.values():
            entry["value"] -= 0.01
        assert call_mcp_tool(process, campaign, call, 19)["status"] == "ok"
        enthalpy_conditions = report_h["fixed_cell_enthalpy_conditions"]
        pressure = enthalpy_conditions["pressure_gpa"]
        enthalpy_conditions["pressure_gpa"] = 0.0
        assert call_mcp_tool(process, campaign, call, 20)["caveats"] == [
            "periodic_producer_enthalpy_conditions_mismatch"
        ]
        enthalpy_conditions["pressure_gpa"] = pressure
        assert call_mcp_tool(process, campaign, call, 21)["status"] == "ok"
        call["task"]["handoff"] = data
        grid_row = report["harmonic_barriers"]["temperature_rows"][0]
        grid_row["forward"]["delta_entropy_ev_per_k"] += 1e-4
        assert call_mcp_tool(process, campaign, call, 8)["caveats"] == [
            "neb_temperature_grid_thermal_closure_failed"
        ]
        enriched["harmonic_correction"]["fixed_cell_enthalpy"]["reference_state"] = "solution-1M"
        _check_actual_sources_to_spatial(process, campaign, domain, enriched, tmp_path)
    finally:
        process.terminate()
        process.communicate(timeout=10)


def _check_actual_sources_to_spatial(process, campaign, periodic_domain, periodic_args, project):
    import math

    import numpy as np
    from _mcp_test_helpers import call_mcp_tool, skill_example
    from packages.chem_compute_ops.tests.test_molecular_reactions import batch
    from scipy.constants import Boltzmann, elementary_charge, physical_constants
    from scipy.linalg import expm
    from test_bridge_snapshots import item as static_item

    project = project / "molecular-project"
    project.mkdir()
    tool = "visualization_molecular_analysis"
    molecular_domain = dict(server="visualization", tool=tool)
    listing = call_mcp_tool(
        process,
        "chem_compute_list_tools",
        dict(molecular_domain, detail="full"),
        24,
    )
    assert listing["tools"][0]["inputSchema"]
    molecular_args = dict(batch(project, "gaussian"), project_root=str(project))
    molecular_args["parameters"].update(
        temperature_k=300.0,
        include_enthalpy_evidence=True,
        rrho_confirmed=True,
    )
    for label, h in (
        ("reactant", -112.43),
        ("second", -112.42),
        ("product", -112.41),
        ("ts", -112.38),
    ):
        path = project / f"{label}.out"
        path.write_text(
            path.read_text()
            .replace("Temperature 298.15 Kelvin.", "Temperature 300.00 Kelvin.")
            .replace(
                "Normal termination",
                f"Sum of electronic and thermal Enthalpies= {h}\nNormal termination",
            )
        )
    molecular_args = dict(
        project_root=str(project),
        operation="reaction_free_energies",
        parameters={
            "cases": [
                {"id": "ambient", "engine": "gaussian", "parameters": molecular_args["parameters"]}
            ]
        },
    )
    molecular_reply = call_mcp_tool(
        process,
        "chem_compute_call_tool",
        dict(molecular_domain, arguments=molecular_args),
        25,
    )
    assert molecular_reply["status"] == "ok", repr(molecular_reply)
    assert "result" in molecular_reply["result"], molecular_reply["result"]
    molecular = molecular_reply["result"]["result"]
    molecular_case = molecular["runs"][0]
    periodic = call_mcp_tool(
        process,
        "chem_compute_call_tool",
        dict(periodic_domain, arguments=periodic_args),
        26,
    )["result"]
    assert molecular_case["enthalpy_evidence_status"] == "complete"
    assert periodic["harmonic_barriers"]["enthalpy_evidence"]
    system = "controlled-CHO-competition"
    envelop = skill_example("chem-real-compute-orchestration", campaign, case="neb-channel-parent")[
        "task"
    ]
    saddle, kinetic, control = envelop.pop("items")
    saddle["handoff"].update(system_ref=system, neb_qualification=periodic)
    saddle["system_ref"] = kinetic["system_ref"] = system
    data = network(periodic)
    del data["species"]["N2"], data["species"]["N2*"], data["initial"]["N2*"]
    data["steps"].pop(1)
    for row in [*data["species"].values(), *data["steps"]]:
        row["reference_state"] = "solution-1M"
    hydrogen_context = dict(data["species"]["H"])
    del hydrogen_context["pressure_bar"], hydrogen_context["standard_pressure_bar"]
    data["species"]["H"] = dict(hydrogen_context, activity=0.65)
    data["species"]["CO"] = dict(hydrogen_context, formula="CO", activity=0.85)
    data["species"]["product"] = dict(hydrogen_context, formula="CHO", activity=0.01)
    del data["species"]["product"]["g_ev"]
    data["species"]["alternative"] = dict(hydrogen_context, formula="CHO", activity=0, g_ev=-0.15)
    for surface, product, rate in (("H_top", "product", 0.76), ("H_bridge", "alternative", 0.63)):
        data["steps"].append(
            dict(
                data["steps"][0],
                ts=product,
                reactants={surface: 1, "CO": 1},
                products={"*": 1, product: 1},
                forward_barrier_ev=rate,
                connectivity_evidence=product,
            )
        )
    hop = data["steps"][1]
    hop.pop("connectivity_evidence")
    hop["neb"].pop("report")
    hop["neb"].pop("method_version")
    hop["neb"]["reference_state"] = "solution-1M"
    conformer = next(row for row in molecular_case["conformers"] if row["species"] == "product")
    data["molecular_thermal"] = dict(
        species="product",
        sha256=conformer["sha256"],
        required_environment="gas",
        method_profile=hydrogen_context["method_profile"],
        formula="CHO",
        aligned_electronic_ev=-2.0,
        alignment_ref="synthetic shared state zero",
    )
    data.update(time_s=8.0, sample_times_s=[1.0])
    kinetic["handoff"] = data
    kinetic["molecular_from_task_id"] = "molecule"
    kinetic["depends_on"].append("molecule")
    molecular_parent = dict(
        task_id="molecule",
        task_family="microkinetics",
        gate_status="PASS",
        system_ref=system,
        handoff=dict(
            molecular=molecular,
            case_id="ambient",
            time_s=0.25,
            initial=dict(reactant=1.0, product=0.0),
        ),
    )
    spatial = skill_example(
        "chem-reaction-kinetics",
        campaign,
        case="synthetic-sites-from-mkm",
    )["task"]
    spatial["system_ref"] = system
    spatial["handoff"]["document"].update(
        site_types={"A": ["*", "H_top", "H_bridge"]},
        rules=[
            dict(
                id=step["ts"],
                roles=[
                    dict(
                        site_type="A",
                        before=next(iter(step["reactants"].keys() & data["initial"].keys())),
                        after=next(iter(step["products"].keys() & data["initial"].keys())),
                    )
                ],
                rate=dict(
                    mode="open_network",
                    ts=step["ts"],
                    factor_per_assignment=1.0,
                    mapping_source="one site per assignment",
                ),
            )
            for step in data["steps"]
        ],
    )
    controls = [control, *(static_item(f"unrelated-{i}") for i in range(1078))]
    envelop.update(detail_ids=["mkm", "geometry"], summary_limit=8)
    first = call_mcp_tool(
        process,
        campaign,
        dict(task=dict(envelop, items=[spatial, kinetic, molecular_parent, saddle, *controls])),
        27,
    )
    assert first["status"] == "ok", first["details"]
    fitted = first["details"]["mkm"]["required_followups"][0]
    lattice = first["details"]["geometry"]["required_followups"][0]
    compared = lattice["mean_field_comparison"]
    assert lattice["chemical_balance"]["status"] == "checked"
    assert compared["geometry_basis"] == "caller_synthetic_sites"
    assert compared["molecular_source"]["sha256"] == conformer["sha256"]
    assert compared["neb_qualifications"] == {"diffusion": periodic["qualification_id"]}
    enthalpy = compared["reaction_enthalpy_conditions"]["diffusion"]
    source_rate = next(row for row in fitted["rates"] if row["ts"] == "diffusion")
    assert enthalpy == {
        "temperature_k": 300,
        "reference_state": source_rate["reference_state"],
        "reaction_enthalpy_status": "source_bound",
        "reaction_enthalpy_kj_mol": source_rate["reaction_enthalpy_kj_mol"],
        "reactant_activities": {},
        "product_activities": {},
    }
    hartree_ev = physical_constants["Hartree energy in eV"][0]
    expected_g = -2.0 + (conformer["g_hartree"] - conformer["electronic_hartree"]) * hartree_ev
    assert fitted["species"]["product"]["g_ev"] == pytest.approx(expected_g, abs=1e-8)
    rates = {row["ts"]: row for row in fitted["rates"]}
    surface = list(data["initial"])
    outputs = ["product", "alternative"]
    state_count = len(surface)
    transition = np.zeros((state_count + len(outputs),) * 2)
    for row in lattice["rates"]:
        rate = rates[row["rule_id"]]
        reactant, product = (
            surface.index(next(iter(rate[side].keys() & data["initial"].keys())))
            for side in ("reactants", "products")
        )
        exchanged = [rate["products"].get(k, 0) - rate["reactants"].get(k, 0) for k in outputs]
        for direction, side in (("forward", "reactants"), ("reverse", "products")):
            activity = math.prod(
                fitted["reservoir_activities"][name] ** coefficient
                for name, coefficient in rate[side].items()
                if name in fitted["reservoir_activities"]
            )
            assert row[direction + "_s_inv"] == pytest.approx(rate[direction + "_s_inv"] * activity)
        forward, reverse = row["forward_s_inv"], row["reverse_s_inv"]
        transition[reactant, reactant] -= forward
        transition[product, reactant] += forward
        transition[product, product] -= reverse
        transition[reactant, product] += reverse
        transition[state_count:, reactant] += forward * np.asarray(exchanged)
        transition[state_count:, product] -= reverse * np.asarray(exchanged)
        delta = rate["reaction_ev"]
        assert rate["forward_s_inv"] / rate["reverse_s_inv"] == pytest.approx(
            math.exp(-delta * elementary_charge / (Boltzmann * 300))
        )
    start = np.r_[list(data["initial"].values()), [0.0] * len(outputs)]
    production = ((expm(8 * transition) - expm(transition)) @ start)[state_count:] / 7
    assert [compared["mean_field_flux_per_site_s"][key] for key in outputs] == pytest.approx(
        production
    )
    selectivity = compared["mean_field_window_selectivity"]
    assert [selectivity["values"][key] for key in outputs] == pytest.approx(
        production / production.sum()
    )
    wrong = dict(molecular_parent, system_ref="unrelated", task_id="molecule")
    blocked = call_mcp_tool(
        process,
        campaign,
        dict(
            task=dict(
                envelop,
                since_token=first["snapshot_token"],
                changes=[wrong],
            )
        ),
        28,
    )
    assert blocked["details"]["mkm"]["caveats"] == ["molecular_dependency_system_mismatch"]
    assert blocked["details"]["geometry"]["caveats"] == ["dependency_failed_or_missing:['mkm']"]
    assert blocked["recomputed"] == 3 and blocked["solver_invocations"] == 1
    repaired = call_mcp_tool(
        process,
        campaign,
        dict(
            task=dict(
                envelop,
                since_token=blocked["snapshot_token"],
                changes=[molecular_parent],
            )
        ),
        29,
    )
    assert repaired["snapshot_token"] == first["snapshot_token"]
    assert repaired["solver_invocations"] == 3 and repaired["reused"] == 1080
    assert repaired["details"] == first["details"]
    withdrawn = call_mcp_tool(
        process,
        campaign,
        dict(
            task=dict(
                envelop,
                since_token=repaired["snapshot_token"],
                changes=[],
                removed_ids=["saddle"],
            )
        ),
        30,
    )
    assert withdrawn["removed_ids"] == ["saddle"] and withdrawn["solver_invocations"] == 0
    assert {row["task_id"] for row in withdrawn["rows"]} == {"mkm", "geometry"}
    recovered = call_mcp_tool(
        process,
        campaign,
        dict(
            task=dict(
                envelop,
                since_token=withdrawn["snapshot_token"],
                changes=[saddle],
            )
        ),
        31,
    )
    assert recovered["snapshot_token"] == first["snapshot_token"]
    assert recovered["details"] == first["details"]


def test_no_repeated_correction():
    from test_kinetic_conditions import thermal
    from test_open_kinetics import competition

    data = thermal(competition.__wrapped__())
    out = plan(data, "microkinetics")["required_followups"][0]["molecular_thermal"]
    assert sum(out["components_ev"].values()) == pytest.approx(out["correction_ev"])
    data["molecular_thermal"]["applied_corrections"] = ["standard_state"]
    assert plan(data, "microkinetics")["status"] == "BLOCK"


def test_molecular_thermal_requires_matching_isotope_alignment():
    from test_kinetic_conditions import thermal
    from test_open_kinetics import competition

    data = thermal(competition.__wrapped__())
    binding = data["molecular_thermal"]
    masses = [13.003, 15.995]
    reactant, product, saddle = binding["report"]["conformers"]
    for row in (reactant, product, saddle):
        row["isotope_masses_amu"] = masses
    path = saddle["irc"]
    path["atomnos"] = [6, 8]
    for role in ("forward", "reverse", "reactant", "product"):
        path["records"].setdefault(role, {}).update(isotope_masses_amu=masses, atom_map=[0, 1])
    assert plan(data, "microkinetics")["status"] == "BLOCK"
    binding["isotope_masses_amu"] = [12, 15.995]
    assert plan(data, "microkinetics")["caveats"] == [
        "molecular_thermal_isotope_alignment_mismatch"
    ]
    binding["isotope_masses_amu"] = masses
    out = plan(data, "microkinetics")
    assert out["status"] == "ok", out
    assert out["required_followups"][0]["molecular_thermal"]["isotope_masses_amu"] == masses


def test_source_isotopic_rotor_and_composite_rates(tmp_path, monkeypatch):
    import hashlib
    import math

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
    from packages.chem_compute_ops.tests.test_molecular_reactions import batch
    from scipy.constants import Boltzmann, Planck, R, physical_constants

    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(root))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    args = dict(batch(root, "gaussian"), project_root=str(root))
    params = args["parameters"]
    params.update(
        rrho_confirmed=True,
        single_point_model=dict(
            method="MP2", basis="def2-TZVP", environment="gas", max_rmsd_angstrom=1e-4
        ),
    )
    for source in root.glob("*.out"):
        source.write_text(" AtmWgt= 12.0000000 15.9949146 2.0141018\n" + source.read_text())
    for species in params["species"].values():
        species["isotope_masses_amu"] = [12.0, 15.995, 2.014]
        for conformer in species["conformers"]:
            path = root / conformer["path"]
            point = path.with_name("sp-" + path.name)
            text = path.read_text().split("Optimization completed")[0]
            point.write_text(
                text.replace("HF", "MP2").replace("def2-SVP", "def2-TZVP")
                + "EUMP2 = -112.7\nNormal termination of Gaussian\n"
            )
            conformer["single_point"] = {"path": point.name}
    params["species"]["ts"]["conformers"][0]["degeneracy"] = 3
    params["species"]["product"]["conformers"][0]["degeneracy"] = 2
    scan = root / "torsion.csv"
    scan.write_text("degree,kj_mol\n0,0\n90,2\n180,4\n270,2\n360,0\n")
    product = root / "product.out"
    params["species"]["product"]["conformers"][0]["rotor"] = dict(
        mode_index=0,
        frequency_cm1=100,
        segment_index=0,
        temperature_k=298.15,
        stationary_sha256=hashlib.sha256(product.read_bytes()).hexdigest(),
        scan_path=scan.name,
        scan_sha256=hashlib.sha256(scan.read_bytes()).hexdigest(),
        method="fixture",
        replacement_minus_rrho_kj_mol=2,
    )
    process = start_mcp_server("compute")
    campaign = "chem_compute_campaign_plan_followups"
    target = dict(server="visualization", tool="visualization_molecular_analysis")
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["status"] == "ok"
        schemas = call_mcp_tool(
            process,
            "chem_compute_list_tools",
            dict(
                detail="full",
                selections={"visualization": [target["tool"]], "chem-compute": [campaign]},
            ),
            3,
        )
        assert schemas["status"] == "ok", schemas
        reply = call_mcp_tool(process, "chem_compute_call_tool", dict(target, arguments=args), 4)
        report = reply["result"]["result"]
        assert report["status"] == "complete", report["conformers"]
        transient = dict(molecular=report, time_s=0.25, initial=dict(reactant=0, product=1))
        request = dict(
            task=dict(
                task_id="isotopic",
                task_family="microkinetics",
                gate_status="PASS",
                handoff=transient,
            )
        )
        out = call_mcp_tool(process, campaign, request, 5)
        assert out["status"] == "ok", out
        result = out["required_followups"][0]
        (rates,) = result["rates"]
        assert rates["isotope_evidence"] == "mapped_stationary_and_bidirectional_irc"
        assert rates["reaction_enthalpy_kj_mol"] is None
        assert rates["reaction_enthalpy_status"] == "independent_enthalpy_evidence_unavailable"
        state_h = {"reactant": (-45, -41), "product": (-49,), "ts": (-30,)}
        indices = dict.fromkeys(state_h, 0)
        supplied = {}
        for row in report["conformers"]:
            species = row["species"]
            supplied.setdefault(row["sha256"], {})[str(row["segment_index"])] = dict(
                kind="standard_enthalpy",
                unit="kJ/mol",
                temperature_k=params["temperature_k"],
                reference_state="1M",
                evidence_ref="fixture-H-" + species,
                source_sha256=row["sha256"],
                value=state_h[species][indices[species]],
            )
            indices[species] += 1
        transient["enthalpy_evidence"] = supplied
        thermal_reply = call_mcp_tool(process, campaign, request, 11)
        assert thermal_reply["status"] == "ok", thermal_reply
        thermal_rates = thermal_reply["required_followups"][0]["rates"][0]
        assert thermal_rates["reaction_enthalpy_kj_mol"] == pytest.approx(-7)
        assert thermal_rates["forward_activation_enthalpy_kj_mol"] == pytest.approx(12)
        assert thermal_rates["reverse_activation_enthalpy_kj_mol"] == pytest.approx(19)
        source_h = next(iter(next(iter(supplied.values())).values()))
        source_h["components"] = dict(electronic=-1, zero_point=0, thermal_enthalpy_excluding_zpe=0)
        assert call_mcp_tool(process, campaign, request, 12)["caveats"] == [
            "choose_total_or_component_enthalpy"
        ]
        transient.pop("enthalpy_evidence")
        t = params["temperature_k"]
        eh = physical_constants["Hartree energy"][0]
        rt = Boltzmann * t
        # All single points have the same electronic energy. The reactant has
        # two identical thermal corrections with weights 1 and 3.
        expected_forward = (3 / 4) * (rt / Planck) * math.exp(-0.02 * eh / rt)
        expected_reverse = (3 / 2) * (rt / Planck) * math.exp(-0.03 * eh / rt + 2000 / (R * t))
        assert rates["forward_s_inv"] == pytest.approx(expected_forward, rel=1e-8)
        assert rates["reverse_s_inv"] == pytest.approx(expected_reverse, rel=1e-8)
        total = expected_forward + expected_reverse
        assert result["fractions"]["reactant"] == pytest.approx(
            expected_reverse / total * -math.expm1(-total * transient["time_s"])
        )
        ts = report["conformers"][-1]
        reverse = ts["irc"]["records"]["reverse"]
        reverse["isotope_masses_amu"][-1] = 1.008
        assert call_mcp_tool(process, campaign, request, 6)["caveats"] == [
            "molecular_irc_isotope_mismatch:reverse"
        ]
        reverse["isotope_masses_amu"][-1] = 2.0141
        ts["observed_pressure_atm"] = 2.0
        assert call_mcp_tool(process, campaign, request, 7)["caveats"] == [
            "molecular_observed_standard_state_mismatch"
        ]
        ts["observed_pressure_atm"] = 1.0
        ts["g_hartree"] += ts["standard_shift_hartree"]
        assert call_mcp_tool(process, campaign, request, 8)["caveats"] == [
            "inconsistent_thermal_components"
        ]
    finally:
        process.terminate()
        process.communicate(timeout=10)


def test_source_molecular_enthalpy_receipt_without_copy(tmp_path, monkeypatch):
    from copy import deepcopy

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
    from packages.chem_compute_ops.tests.test_molecular_reactions import batch
    from scipy.constants import Avogadro, physical_constants

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(project))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    args = dict(batch(project, "gaussian"), project_root=str(project))
    args["parameters"].update(include_enthalpy_evidence=True, rrho_confirmed=True)
    args["parameters"]["reactions"].append(
        dict(label="reverse", reactants={"product": 1}, products={"reactant": 1})
    )
    args = dict(
        project_root=str(project),
        operation="reaction_free_energies",
        parameters={
            "cases": [
                dict(
                    id="ambient",
                    engine="gaussian",
                    parameters=args["parameters"],
                    cycles=[dict(terms={"transfer": 1, "reverse": 1})],
                )
            ]
        },
    )
    for label, h in (
        ("reactant", -112.43),
        ("second", -112.42),
        ("product", -112.41),
        ("ts", -112.38),
    ):
        path = project / f"{label}.out"
        path.write_text(
            path.read_text().replace(
                "Normal termination",
                f"Sum of electronic and thermal Enthalpies= {h}\nNormal termination",
            )
        )
    process = start_mcp_server("compute")
    tool = "visualization_molecular_analysis"
    campaign = "chem_compute_campaign_plan_followups"
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        schema = call_mcp_tool(
            process,
            "chem_compute_list_tools",
            dict(
                detail="full",
                selections={"visualization": [tool], "chem-compute": [campaign]},
            ),
            2,
        )
        assert all(row["inputSchema"] for row in schema["tools"])
        producer = call_mcp_tool(
            process,
            "chem_compute_call_tool",
            dict(
                server="visualization",
                tool=tool,
                arguments=args,
            ),
            3,
        )
        assert producer["status"] == "ok", str(producer)
        assert "result" in producer["result"], producer
        receipt = producer["result"]["result"]
        producer_case = receipt["runs"][0]
        assert producer_case["enthalpy_evidence_status"] == "complete", producer_case
        handoff = dict(
            molecular=receipt, case_id="ambient", time_s=0.25, initial=dict(reactant=1, product=0)
        )
        request = dict(
            task=dict(
                task_id="producer-H",
                task_family="microkinetics",
                gate_status="PASS",
                handoff=handoff,
            )
        )
        reply = call_mcp_tool(process, campaign, request, 4)
        assert reply["status"] == "ok", reply
        rates = reply["required_followups"][0]["rates"][0]
        factor = physical_constants["Hartree energy"][0] * Avogadro / 1000
        assert rates["reverse_activation_enthalpy_kj_mol"] == pytest.approx(0.03 * factor)
        handoff["enthalpy_evidence"] = deepcopy(producer_case["enthalpy_evidence"])
        record = next(iter(next(iter(handoff["enthalpy_evidence"].values())).values()))
        record["value"] += 0.001
        assert call_mcp_tool(process, campaign, request, 5)["caveats"] == [
            "conflicting_molecular_enthalpy_sources"
        ]
        del handoff["enthalpy_evidence"]
        assert call_mcp_tool(process, campaign, request, 6) == reply
        _check_molecular_ensemble_temperatures(process, campaign, tool, args, receipt, project)
    finally:
        process.terminate()
        process.communicate(timeout=10)


def _check_molecular_ensemble_temperatures(process, campaign, tool, args, ambient, project):
    import math
    from copy import deepcopy

    import numpy as np
    from _mcp_test_helpers import call_mcp_tool, skill_example
    from scipy.constants import Avogadro, Boltzmann, elementary_charge, physical_constants
    from test_open_kinetics import competition

    config = deepcopy(args)
    spec = config["parameters"]["cases"][0]
    spec["id"] = "warmer"
    spec["parameters"]["temperature_k"] = 315.0
    for path in project.glob("*.out"):
        text = path.read_text()
        if "Temperature 298.15 Kelvin." in text:
            path.write_text(
                text.replace("Temperature 298.15 Kelvin.", "Temperature 315.00 Kelvin.")
            )
    reply = call_mcp_tool(
        process,
        "chem_compute_call_tool",
        dict(server="visualization", tool=tool, arguments=config),
        7,
    )
    assert reply["status"] == "ok", reply.get("result")
    warmer = reply["result"]["result"]
    fragment = skill_example(
        "chem-reaction-kinetics", campaign, case="molecular-conformer-reservoir"
    )
    options = fragment["task"]["handoff"]["molecular_thermal"]
    checked = []
    for i, source in enumerate((ambient, warmer)):
        (run,) = source["runs"]
        t = run["conditions"]["temperature_k"]
        members = [r for r in run["conformers"] if r["species"] == "reactant"]
        anchor, other = members
        network = competition.__wrapped__()
        network["species"]["reactant"] = dict(network["species"].pop("CO"), formula="CHO")
        network["species"]["CO*"]["formula"] = "CHO"
        network["steps"][0]["reactants"] = {"reactant": 1, "*": 1}
        del network["species"]["reactant"]["g_ev"]
        for row in [*network["species"].values(), *network["steps"]]:
            row.update(temperature_k=t, reference_state="solution-1M")
        network["molecular_thermal"] = dict(
            options,
            report=source,
            case_id=run["id"],
            sha256=anchor["sha256"],
            segment_index=anchor["segment_index"],
        )
        ha_kj = physical_constants["Hartree energy"][0] * Avogadro / 1000
        if i == 1:
            physical_ledger = {}
            for state in run["conformers"]:
                digest, segment = state["sha256"], str(state["segment_index"])
                enthalpy = run["enthalpy_evidence"][digest][segment]["value"] * ha_kj
                gibbs = state["g_hartree"] * ha_kj
                common = dict(
                    source_sha256=digest,
                    temperature_k=t,
                    reference_state="1M",
                    evidence_ref="constructed thermal closure reference",
                )
                physical_ledger.setdefault(digest, {})[segment] = dict(
                    gibbs=dict(common, kind="standard_gibbs", unit="kJ/mol", value=gibbs),
                    entropy=dict(
                        common,
                        kind="standard_entropy",
                        unit="J/mol/K",
                        value=1000 * (enthalpy - gibbs) / t,
                    ),
                )
            network["molecular_thermal"]["gibbs_entropy_evidence"] = physical_ledger
        task = dict(fragment["task"], handoff=network)
        prediction = call_mcp_tool(process, campaign, dict(task=task), 8 + i)
        assert prediction["status"] == "ok", prediction.get("caveats")
        result = prediction["required_followups"][0]
        aligned = result["molecular_thermal"]
        assert len(aligned["conformer_ensemble"]) == 2
        assert aligned["segment_index"] == anchor["segment_index"]
        assert aligned["isotope_evidence_status"] == "not_verified"
        assert {row["stationary_identity"] for row in aligned["conformer_ensemble"]} == {
            row["stationary_identity"] for row in members
        }
        ha = physical_constants["Hartree energy in eV"][0]
        base = anchor["electronic_hartree"]
        kt = Boltzmann * t / elementary_charge
        correction = (anchor["g_hartree"] - base) * ha - kt * math.log(
            anchor["degeneracy"]
            + other["degeneracy"] * math.exp(-(other["g_hartree"] - anchor["g_hartree"]) * ha / kt)
        )
        assert sum(aligned["components_ev"].values()) == pytest.approx(correction, abs=2e-10)
        assert aligned["standard_gibbs_ev"] == pytest.approx(
            options["aligned_electronic_ev"] + correction, abs=2e-10
        )
        probabilities = np.asarray(
            [
                row["degeneracy"] * math.exp(-(row["g_hartree"] - anchor["g_hartree"]) * ha / kt)
                for row in members
            ]
        )
        enthalpies = [
            run["enthalpy_evidence"][row["sha256"]][str(row["segment_index"])]["value"]
            for row in members
        ]
        expected_h = (
            options["aligned_electronic_ev"]
            + (np.average(enthalpies, weights=probabilities) - base) * ha
        )
        assert aligned["standard_enthalpy_ev"] == pytest.approx(expected_h, abs=2e-10)
        entropy = aligned["standard_entropy_ev_per_k"]
        if i == 0:
            assert entropy is None
        else:
            assert aligned["standard_gibbs_ev"] == pytest.approx(
                expected_h - t * entropy, abs=2e-10
            )
        rate = result["rates"][0]
        assert math.log(rate["forward_s_inv"] / rate["reverse_s_inv"]) == pytest.approx(
            -rate["reaction_ev"] / kt
        )
        checked.append((task, prediction))
    assert (
        checked[0][1]["required_followups"][0]["molecular_thermal"]["sha256"]
        != (checked[1][1]["required_followups"][0]["molecular_thermal"]["sha256"])
    )
    task, prediction = checked[1]
    binding = task["handoff"]["molecular_thermal"]
    binding["conformer_ensemble"] = False
    assert call_mcp_tool(process, campaign, dict(task=task), 10)["caveats"] == [
        "molecular_reference_or_species_mismatch"
    ]
    binding["conformer_ensemble"] = True
    source = binding["report"]
    binding.update(report=ambient, case_id="ambient")
    assert call_mcp_tool(process, campaign, dict(task=task), 11)["caveats"] == [
        "molecular_reference_or_species_mismatch"
    ]
    binding.update(report=source, case_id="warmer")
    assert call_mcp_tool(process, campaign, dict(task=task), 12) == prediction
    binding["report"] = deepcopy(source)
    first, second = [
        row for row in binding["report"]["runs"][0]["conformers"] if row["species"] == "reactant"
    ]
    second["stationary_identity"] = first["stationary_identity"]
    assert call_mcp_tool(process, campaign, dict(task=task), 13)["caveats"] == [
        "molecular_ensemble_requires_distinct_stationary_sources_and_environment"
    ]
    binding["report"] = source
    segment = binding["segment_index"]
    binding["segment_index"] += 1
    assert call_mcp_tool(process, campaign, dict(task=task), 14)["caveats"] == [
        "molecular_reference_or_species_mismatch"
    ]
    binding["segment_index"] = segment
    assert call_mcp_tool(process, campaign, dict(task=task), 15) == prediction


@pytest.mark.parametrize("integrated", [False, True])
def test_rotor_replacement_in_kinetic_receipt(integrated):
    import numpy as np
    from chem_compute_core.molecular_thermochemistry import classical_rotor
    from scipy.constants import Avogadro, elementary_charge, physical_constants
    from test_kinetic_conditions import thermal
    from test_open_kinetics import competition

    data = thermal(competition.__wrapped__())
    report = data["molecular_thermal"]["report"]
    conditions = report["conditions"]
    conditions["rrho_confirmed"] = True
    state = report["conformers"][0]
    state.update(frequencies_cm1=[100.0], scan_max_step_deg=15.0, scan_closure_kj_mol=0.0)
    rotor = dict(
        mode_index=0,
        frequency_cm1=100.0,
        stationary_sha256=state["sha256"],
        segment_index=0,
        temperature_k=300.0,
        scan_path="scan.csv",
        scan_sha256="a" * 64,
        method=conditions["method"],
        basis=conditions["basis"],
        environment=conditions["environment"],
    )
    if integrated:
        rotor.update(moment_amu_angstrom2=12.0, symmetry_number=2, separate_conformer_wells=False)
        scan = np.column_stack((np.arange(0, 361, 15), np.zeros(25)))
        rotor.update(classical_rotor(scan, 100.0, 300.0, rotor))
        state["integrated_rotor"] = rotor
    else:
        rotor["replacement_minus_rrho_kj_mol"] = 2.0
        state["external_rotor"] = rotor
    delta = rotor["replacement_minus_rrho_kj_mol"]
    state["g_hartree"] += delta * 1000 / (Avogadro * physical_constants["Hartree energy"][0])
    report["ensembles"]["A"]["g_hartree"] = state["g_hartree"]
    for key in ("forward_barrier_kj_mol", "delta_g_kj_mol"):
        report["reactions"][0][key] -= delta
    out = plan(data, "microkinetics")
    assert out["status"] == "ok", out.get("caveats")
    value = out["required_followups"][0]["molecular_thermal"]
    assert value["components_ev"]["rotor"] == pytest.approx(
        delta * 1000 / (Avogadro * elementary_charge)
    )
    assert sum(value["components_ev"].values()) == pytest.approx(value["correction_ev"])
    rotor["scan_sha256"] = state["sha256"]
    assert plan(data, "microkinetics")["status"] == "BLOCK"
