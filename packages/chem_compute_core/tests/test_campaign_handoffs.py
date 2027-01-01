import json
from io import StringIO
from pathlib import Path

import pytest
from _mcp_router_helpers import load_mcp_module
from ase.io import read


def plan(data, family="md_interface", gate="PASS"):
    module = load_mcp_module("mcp_campaign_tools")
    assert Path(module.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[3])
    return module.chem_compute_campaign_plan_followups(
        {"task": {"task_id": "run1", "task_family": family, "gate_status": gate, "handoff": data}}
    )


@pytest.fixture
def interface():
    return dict(
        source="run1.xtc",
        topology="run1.tpr",
        length_unit="nm",
        center=9,
        neighbors=[7],
        cutoff_angstrom=2.0,
        target="aimd",
        equilibrated_after_ps=1,
        pbc=[True, True, True],
        frames=[
            dict(
                time_ps=i,
                particle_ids=[9, 7],
                symbols=["Pt", "O"],
                cell=[[1, 0, 0], [0, 1, 0], [0, 0, 2]],
                positions=[[0, 0, 0], [x, 0, 0]],
            )
            for i, x in enumerate([0.4, 0.4, 0.9, 0.85])
        ],
    )


def test_modal_environment_and_poscar(interface):
    out = plan(interface)
    assert out["can_promote_to_success"] is False
    entry = out["required_followups"][0]
    assert entry["coordination_histogram"] == {"0": 1, "1": 2}
    assert entry["time_ps"] == 2 and entry["particle_ids"] == [9, 7]
    atoms = read(StringIO(entry["poscar"]), format="vasp")
    assert atoms.get_chemical_symbols() == ["Pt", "O"]
    assert atoms.get_distance(0, 1, mic=True) == pytest.approx(1)
    assert entry["geometry_only"]


@pytest.mark.parametrize(
    "change",
    [
        dict(particle_ids=[7, 9]),
        dict(symbols=["Pt", "H"]),
        dict(time_ps=2),
        dict(positions=[[0, 0, 0], [float("nan"), 0, 0]]),
        dict(cell=[[0, 0, 0]] * 3),
    ],
)
def test_bad_frame(interface, change):
    interface["frames"][-1].update(change)
    assert plan(interface)["status"] == "BLOCK"


def test_no_gate_or_wrong_unit(interface):
    assert plan(interface, gate="PENDING")["status"] == "BLOCK"
    assert plan(dict(interface, length_unit="bohr"))["status"] == "BLOCK"
    assert plan({})["status"] == "BLOCK"


def test_exact_molecular_frame_not_modal_representative(interface):
    interface.update(
        target="dft", pbc=[False] * 3, charge=0, spin=0, exports=["pyscf"],
    )
    for i, frame in enumerate(interface["frames"]):
        frame["symbols"] = ["H", "H"]
        frame["positions"][1][0] = 0.072 + 0.001 * i
        frame.update(joined_frame=i * 4, step=10 + i * 8)
    modal = plan(interface)["required_followups"][0]
    assert modal["time_ps"] == 1
    result = plan(dict(interface, frame_time_ps=3))
    assert "single_frame_only_not_sampling_convergence" in result["caveats"]
    selected = result["required_followups"][0]
    assert selected["time_ps"] == 3 and selected["input_frame_index"] == 3
    assert selected["input_frame_count"] == 4 and selected["input_time_window_ps"] == [0, 3]
    assert selected["counts_scope"] == "selected_frame_only"
    assert selected["joined_frame"] == 12 and selected["step"] == 34
    assert selected["coordination_histogram"] == {"1": 1}
    assert selected["particle_ids"] == [9, 7]
    assert selected["fragments"]["pyscf"]["atom"][1][1][0] == pytest.approx(0.75)
    assert selected["fragment_sha256"] != modal["fragment_sha256"]
    single = dict(interface, frames=interface["frames"][-1:])
    assert plan(single)["status"] == "BLOCK"
    only = plan(dict(single, frame_time_ps=3))["required_followups"][0]
    assert only["fragment_sha256"] == selected["fragment_sha256"]
    for time in (0, 2.999999):
        assert plan(dict(interface, frame_time_ps=time))["status"] == "BLOCK"
    for change in (
        dict(time_ps=2), dict(joined_frame=8), dict(particle_ids=[7, 9]), dict(particle_ids=[9, 9])
    ):
        frames = [*interface["frames"][:3], interface["frames"][3] | change]
        assert plan(dict(interface, frame_time_ps=1, frames=frames))["status"] == "BLOCK"


def test_missing_time_brackets_only_supplied_retained_frames(interface):
    # Nonuniform times and frame IDs: never infer an index from a stride.
    interface["frames"][-1].update(time_ps=5, joined_frame=31, step=117)
    interface["frames"][2].update(joined_frame=13, step=62)
    result = plan(dict(interface, frame_time_ps=3))
    assert result["status"] == "BLOCK" and not result["required_followups"]
    assert result["caveats"] == ["requested_time_ps_not_in_retained_frames"]
    assert result["frame_lookup"] == {
        "requested_time_ps": 3,
        "equilibrated_after_ps": 1,
        "retained_neighbors": [
            dict(time_ps=2, input_frame_index=2, joined_frame=13, step=62),
            dict(time_ps=5, input_frame_index=3, joined_frame=31, step=117),
        ],
    }
    for t, cutoff, indices in [(0, 1, [1]), (2, 3, [3]), (6, 1, [3]), (3, 6, [])]:
        miss = plan(dict(interface, frame_time_ps=t, equilibrated_after_ps=cutoff))
        neighbors = miss["frame_lookup"]["retained_neighbors"]
        assert [f["input_frame_index"] for f in neighbors] == indices
        for neighbor in neighbors:
            exact = plan(
                dict(interface, frame_time_ps=neighbor["time_ps"], equilibrated_after_ps=cutoff)
            )
            assert neighbor.items() <= exact["required_followups"][0].items()
    interface["frames"][-1]["particle_ids"].reverse()
    assert "frame_lookup" not in plan(dict(interface, frame_time_ps=3))


def test_joint_cn(interface):
    interface.update(neighbors=[7, 11], resolve_elements=["C", "N"])
    for f in interface["frames"]:
        f.update(
            symbols=["Pt", "C", "N"],
            particle_ids=[9, 7, 11],
            positions=[
                [0, 0, 0],
                [0.1 if f["time_ps"] == 1 else 0.4, 0, 0],
                [0, 0.4 if f["time_ps"] == 1 else 0.9, 0],
            ],
        )
    out = plan(interface)["required_followups"][0]
    assert out["time_ps"] == 2 and out["contact_ids"] == [11]
    assert out["coordination_histogram"] == {"1": 3}
    assert out["joint_counts"] == [
        {"counts": {"C": 1, "N": 0}, "frames": 1},
        {"counts": {"C": 0, "N": 1}, "frames": 2},
    ]
    assert plan(dict(interface, resolve_elements=["C"]))["status"] == "BLOCK"


@pytest.fixture
def kinetics():
    action = load_mcp_module("project_vasp")._ProjectVaspActions(None)
    states = [
        dict(
            state_id=name,
            unit="eV",
            method_profile="test",
            temperature_k=300,
            delta_static_ev=energy,
            delta_frequency_ev=0.0,
            delta_reference_ev=0.0,
            evidence=[name + "-freq"],
            net_formula="H2",
            charge=0,
            site="top",
            reference_state="gas-1bar",
            imaginary_modes=int(name == "TS"),
            trajectory=dict(
                identity="graph_preserved",
                retain_original_label=True,
                initial={"bonds": [[0, 1]]},
                final={"bonds": [[0, 1]]},
            ),
        )
        for name, energy in [("A", 0.0), ("B", 0.02), ("TS", 0.8)]
    ]
    energy = action.free_energy(
        dict(
            states=states,
            method_profile="test",
            temperature_k=300,
            reference_stoichiometry={s["state_id"]: {"H2": -1} for s in states},
        )
    )
    return dict(
        free_energy=energy,
        steps=[
            dict(
                reactant="A",
                product="B",
                ts="TS",
                verified_endpoints=["A", "B"],
                connectivity_evidence="irc.log",
            )
        ],
        initial={"A": 1.0, "B": 0.0},
        time_s=1.0,
    )


def test_signed_free_energy_skill_through_stdio(tmp_path):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    name = "chem_compute_project_free_energy"
    args = skill_example("chem-scientific-analysis", name, case="signed_components")
    with start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path), "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
    }) as process:
        initialize_mcp(process)
        receipt = call_mcp_tool(process, name, args, 2)
        assert receipt["rows"][0]["delta_g_ev"] == pytest.approx(-0.08)
        assert receipt["state_checks"]["H*"] == {"identity": "not_evaluated", "element_balance": "balanced"}
        args["states"][0]["delta_frequency_ev"] = True
        assert call_mcp_tool(process, name, args, 3)["status"] == "blocked"


def test_free_energy_rechecks_trajectory_and_reference_before_kinetics(kinetics):
    import copy

    action = load_mcp_module("project_vasp")._ProjectVaspActions(None)
    original = kinetics["free_energy"]
    state = original["rows"][0]
    args = dict(states=[state], reference_stoichiometry={"A": {"H2": -1}},
                method_profile="test", temperature_k=300)
    for initial, final in [(None, None), ([[1, 1]], [[1, 1]]), ([[0, 1]], [])]:
        bad = copy.deepcopy(state)
        bad["trajectory"].update(initial={"bonds": initial}, final={"bonds": final})
        with pytest.raises(ValueError, match="target_"):
            action.free_energy({**args, "states": [bad]})
    for flag in ({"endpoint_graph_matches_initial": False}, {"endpoint_has_more_fragments": True},
                 {"final": {"bonds": [[0, 1]], "incomplete": ["bonds"]}}):
        bad = dict(state, trajectory={**state["trajectory"], **flag})
        with pytest.raises(ValueError, match="target_"):
            action.free_energy({**args, "states": [bad]})
    with pytest.raises(ValueError, match="reference"):
        action.free_energy({**args, "states": [dict(state, reference_stoichiometry={"H2": 1})]})
    state["trajectory"]["final"]["bonds"] = [[1, 0]]
    checked = action.free_energy(args)
    assert checked["state_checks"]["A"]["identity"] == "graph_preserved"
    original["rows"][0] = checked["rows"][0]
    assert plan(kinetics, "microkinetics")["status"] == "ok"


@pytest.mark.parametrize("change", ["broken_bond", "wrong_formula", "no_trajectory", "missing_check"])
def test_kinetics_rechecks_saved_receipt(kinetics, change):
    receipt = kinetics["free_energy"]
    if change == "broken_bond":
        receipt["rows"][0]["trajectory"]["final"]["bonds"] = []
    elif change == "wrong_formula":
        for row in receipt["rows"]:
            row["net_formula"] = "O2"
    elif change == "no_trajectory":
        receipt["rows"][0].pop("trajectory")
    else:
        del receipt["state_checks"]["TS"]
    reply = plan(kinetics, "microkinetics")
    assert reply["status"] == "BLOCK"
    assert not reply["required_followups"]


def test_transient(kinetics):
    import math

    result = plan(kinetics, "microkinetics")["required_followups"][0]
    step = result["rates"][0]
    kf, kr = step["forward_s_inv"], step["reverse_s_inv"]
    assert kf / kr == pytest.approx(math.exp(-0.02 / (8.617333262e-5 * 300)))
    assert result["coverage"]["B"] == pytest.approx(kf / (kf + kr) * (1 - math.exp(-(kf + kr))))
    assert result["residual_s_inv"] > 0


@pytest.mark.parametrize(
    "change",
    [
        {"unit": "Ha"},
        {"reference_state": "solution"},
        {"reference_stoichiometry": {"H": -2}},
        {"temperature_k": 310},
        {"charge": 1},
        {"imaginary_modes": 0},
        {"evidence": []},
        {"delta_g_ev": 0.9},
        {"delta_static_ev": 0.01, "delta_g_ev": 0.01},
    ],
)
def test_bad_ts(kinetics, change):
    kinetics["free_energy"]["rows"][-1].update(change)
    assert plan(kinetics, "microkinetics")["status"] == "BLOCK"


def test_source_router(interface, kinetics):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        for i, (family, data) in enumerate(
            [("md_interface", interface), ("microkinetics", kinetics)], 1
        ):
            out = call_mcp_tool(
                process,
                "chem_compute_campaign_plan_followups",
                {
                    "task": {
                        "task_id": "run1",
                        "task_family": family,
                        "gate_status": "PASS",
                        "handoff": data,
                    }
                },
                i,
            )
            assert out["required_followups"] == plan(data, family)["required_followups"]
    finally:
        process.kill()
        process.wait()


def test_periodic_fragments(interface):
    entry = plan(dict(interface, exports=["cp2k", "qe", "plumed"]))["required_followups"][0]
    files = entry["fragments"]
    cp = read(StringIO(files["cp2k"]), format="cp2k-restart")
    assert cp.get_distance(0, 1, mic=True) == pytest.approx(1)
    prefix = "&SYSTEM\n ibrav=0, nat=2, ntyp=2\n/\nATOMIC_SPECIES\nPt 195 Pt.upf\nO 16 O.upf\n"
    qe = read(StringIO(prefix + files["qe"]), format="espresso-in")
    assert qe.get_distance(0, 1, mic=True) == pytest.approx(1)
    assert "DISTANCE ATOMS=1,2" in files["plumed"]


def test_molecular_exports(interface):
    data = dict(interface, exports=["xtb", "crest", "pyscf"], charge=0, spin=0, target="dft")
    assert plan(data)["status"] == "BLOCK"
    data.update(pbc=[False] * 3)
    for frame in data["frames"]:
        frame["symbols"] = ["H", "H"]
        frame["positions"][1][0] = 0.074
    files = plan(data)["required_followups"][0]["fragments"]
    assert read(StringIO(files["xtb"]["xyz"]), format="xyz").get_distance(0, 1) == pytest.approx(
        0.74
    )
    assert files["crest"]["args"] == ["--chrg", "0", "--uhf", "0"]
    assert files["pyscf"]["atom"][1][1][0] == pytest.approx(0.74)
    assert plan(dict(data, spin=1))["status"] == "BLOCK"


def test_native_receipt(interface):
    import hashlib

    data = dict(interface, exports=["xtb"], charge=0, spin=0, target="dft", pbc=[False] * 3)
    blob = plan(data)["required_followups"][0]["fragments"]["xtb"]["xyz"]
    receipt = dict(
        input_sha256=hashlib.sha256(blob.encode()).hexdigest(),
        exit_code=0,
        stdout="program call : xtb input.xyz --chrg 0 --uhf 0 --sp\n*** convergence criteria satisfied after 3 iterations ***\n| TOTAL ENERGY -1.0 Eh |",
        stderr="normal termination of xtb",
    )
    data["single_points"] = {"xtb": receipt}
    assert plan(data)["required_followups"][0]["single_points"]["xtb"]["energy_eh"] == -1.0
    for change in [
        dict(stderr=""),
        dict(input_sha256="0" * 64),
        dict(exit_code=1),
        dict(stdout=receipt["stdout"] * 2),
        dict(stdout=receipt["stdout"].replace("uhf 0", "uhf 2")),
    ]:
        assert plan(dict(data, single_points={"xtb": dict(receipt, **change)}))["status"] == "BLOCK"


def test_bad_connectivity(kinetics):
    kinetics["steps"][0]["verified_endpoints"] = ["B", "C"]
    assert plan(kinetics, "microkinetics")["status"] == "BLOCK"


def test_external_coverages(kinetics):
    common = dict(
        source="external",
        temperature_k=300,
        reference_state="gas-1bar",
        method_profile="test",
        site="top",
        species_names=["B", "A"],
        source_version="synthetic fixture version",
        source_sha256="0" * 64,
    )
    cantera = dict(
        common, engine="cantera", time_s=1, coverages=[0.2, 0.8], initial=kinetics["initial"]
    )
    catmap = dict(
        common, engine="catmap", descriptor=[1.0, 2.0], coverage_map=[[[1.0, 2.0], [0.3, 0.7]]]
    )
    kinetics["observations"] = [cantera, catmap]
    result = plan(kinetics, "microkinetics")["required_followups"][0]
    a, b = result["observations"]
    assert a["source_version"] == b["source_version"] == "synthetic fixture version"
    assert a["source_sha256"] == b["source_sha256"] == "0" * 64
    assert a["evidence_kind"] == b["evidence_kind"] == "caller_supplied_replay"
    assert a["coverage"]["B"] == 0.2
    assert a["max_abs_difference"] == pytest.approx(abs(result["coverage"]["B"] - 0.2))
    assert "max_abs_difference" not in b and b["residual_s_inv"] > 0
    catmap["coverage_map"] *= 2
    assert plan(kinetics, "microkinetics")["status"] == "BLOCK"
    kinetics["observations"] = [dict(cantera, time_s=2)]
    assert plan(kinetics, "microkinetics")["status"] == "BLOCK"


def test_source_mcp_kinetics_backend_probe_and_replay(kinetics):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    tool = "chem_compute_campaign_plan_followups"
    args = skill_example("chem-reaction-kinetics", tool, case="kinetics-backend-probe")
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["status"] == "ok"
        found = call_mcp_tool(
            process, "chem_compute_list_tools",
            dict(server="chem-compute", tool=tool, detail="full"), 3,
        )
        assert found["tools"][0]["inputSchema"]["required"] == ["task"]
        assert "backend_probe" in found["tools"][0]["description"]
        result = call_mcp_tool(process, tool, args, 4)
        assert result["status"] == "ok" and not result["can_promote_to_success"]
        assert result["scientific_qualification"] == "not_assessed"
        assert set(result["backends"]) == {"catmap", "cantera"}
        ready = result["backends"]["cantera"]
        external = result["backends"]["catmap"]
        assert external["import_status"] == "not_tested"
        assert external["runtime_status"] == "external_replay_only"
        assert external["condition_limits"]["electrochemical_potential"] == "unsupported"
        assert external["condition_limits"]["non_equilibrium"] == "caller_supplied_signed_net_gas_flux"
        assert external["condition_limits"]["rate_control"] == "unavailable_in_data_replay"
        assert external["recovery"]["sequence"][-1] == "catmap_readback"
        assert ready["runtime_status"] in {"available", "unavailable"}
        assert not ready["native_model_executed"]
        assert ready["native_handoff_schemas"]["cantera_surface"] == {
            "cantera_schema": "surface"
        }
        bad = call_mcp_tool(process, tool, {"task": dict(args["task"], run_model=True)}, 5)
        assert bad["status"] == "BLOCK"
        assert call_mcp_tool(process, tool, args, 6) == result
        replay_schema = result["backends"]["cantera"]["evidence_schema"]
        schema = call_mcp_tool(
            process, tool, {"task": {"task_family": "microkinetics", "schema": replay_schema}}, 7
        )["schema"]
        assert "source_sha256" in schema["$defs"]["Cantera"]["properties"]
        replay = skill_example("chem-reaction-kinetics", tool, case="external-kinetics-replay")
        observations = replay["task"]["handoff"]["observations"]
        replay["task"]["handoff"] = dict(kinetics, observations=observations)
        receipt = call_mcp_tool(process, tool, replay, 8)
        cantera, catmap = receipt["required_followups"][0]["observations"]
        assert cantera["evidence_kind"] == catmap["evidence_kind"] == "caller_supplied_replay"
        assert cantera["coverage"]["B"] == 0.2 and catmap["coverage"]["B"] == 0.3
        observations[0]["time_s"] = 2.0
        rejected = call_mcp_tool(process, tool, replay, 9)
        assert rejected["status"] == "BLOCK"
        assert "transient_context_mismatch" in rejected["caveats"]
        observations[0]["time_s"] = 1.0
        assert call_mcp_tool(process, tool, replay, 10) == receipt
        print({name: row["module_discovery"] for name, row in result["backends"].items()})
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_native_catmap_nonequilibrium_co_oxidation_replay(tmp_path, monkeypatch):
    """Run the upstream CO oxidation fixture with an open CO2 reservoir."""
    import math
    from collections import Counter
    from pathlib import Path

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from chem_compute_campaign.kinetics_inference_forward import digest
    from scipy.constants import Boltzmann, Planck, elementary_charge

    catmap = pytest.importorskip("catmap")
    tutorials = Path(catmap.__file__).resolve().parents[1] / "tutorials" / "2-creating_microkinetic_model"
    if not (tutorials / "CO_oxidation.mkm").is_file():
        pytest.skip("CatMAP tutorial fixtures are unavailable in this runtime")
    monkeypatch.chdir(tmp_path)
    setup = (tutorials / "CO_oxidation.mkm").read_text()
    setup = setup.replace("resolution = 15", "resolution = 2")
    (tmp_path / "CO_oxidation.mkm").write_text(setup)
    (tmp_path / "energies.txt").write_text((tutorials / "energies.txt").read_text())
    model = catmap.ReactionModel(setup_file="CO_oxidation.mkm")
    model.use_numbers_solver = False
    model.descriptor_ranges = [[1.5, 1.6], [2.3, 2.4]]
    model.output_variables = ["coverage", "production_rate", "turnover_frequency", "rate_constant"]
    model.run(recalculate=True)
    assert model.coverage_map and model.production_rate_map and model.turnover_frequency_map
    descriptor, coverage = model.coverage_map[0]
    signed = dict((tuple(point), values) for point, values in model.turnover_frequency_map)
    gas_flux = dict(zip(model.gas_names, map(float, signed[tuple(descriptor)]), strict=True))
    assert gas_flux["CO2_g"] > 1e-12
    assert gas_flux["CO_g"] == pytest.approx(-gas_flux["CO2_g"], rel=1e-8, abs=1e-14)
    assert gas_flux["O2_g"] == pytest.approx(-0.5 * gas_flux["CO2_g"], rel=1e-8, abs=1e-14)
    adsorbates = dict(
        zip(model.adsorbate_names, map(float, coverage[: len(model.adsorbate_names)]), strict=True)
    )
    assert 0 <= sum(adsorbates.values()) <= 1
    descriptor = list(map(float, descriptor))
    steps = []
    rate_constants = list(map(float, model.rate_constant_map[0][1]))
    elementary = model.elementary_rxns
    temperature = float(model.temperature)
    thermal_ev = Boltzmann * temperature / elementary_charge
    prefactor = Boltzmann * temperature / Planck
    for index, reaction in enumerate(elementary):
        forward = rate_constants[index]
        reverse = rate_constants[index + len(elementary)]
        assert 0 < forward <= prefactor and 0 < reverse <= prefactor
        steps.append(
            dict(
                id=f"catmap-rxn-{index}",
                reactants=dict(Counter(reaction[0])),
                products=dict(Counter(reaction[-1])),
                forward_barrier_ev=-thermal_ev * math.log(forward / prefactor),
                reverse_barrier_ev=-thermal_ev * math.log(reverse / prefactor),
                evidence="CatMAP upstream rate_constant_map",
            )
        )
    species_names = list(dict.fromkeys(
        name for step in steps for side in ("reactants", "products") for name in step[side]
    ))
    pressures = {name: float(model.species_definitions[name]["pressure"]) for name in model.gas_names}
    args = skill_example(
        "chem-reaction-kinetics",
        "chem_compute_campaign_plan_followups",
        case="catmap-data-export",
    )
    export = args["task"]["handoff"]["catmap_export"]
    export.update(
        model_profile="CatMAP upstream CO oxidation non-equilibrium",
        temperature_k=temperature,
        pressure_bar=sum(pressures.values()),
        gas_partial_pressures_bar=pressures,
        descriptor_names=list(model.descriptor_names),
        descriptor_values=[descriptor],
        barrier_reference_descriptor=descriptor,
        species_names=species_names,
        coverage_species=list(model.adsorbate_names),
        selectivity_products=["CO2_g"],
        steps=steps,
        source="CatMAP upstream CO oxidation fixture with CO2_g pressure zero",
    )
    # Use surface energies as a gauge and recover the three gas energies
    # from the signed forward/reverse barrier differences at this descriptor.
    gas_energies = {}
    for step in steps:
        gas_name, = (step["reactants"].keys() | step["products"].keys()) & pressures.keys()
        nu = step["products"].get(gas_name, 0) - step["reactants"].get(gas_name, 0)
        gas_energies[gas_name] = (step["forward_barrier_ev"] - step["reverse_barrier_ev"]) / nu
    context = dict(temperature_k=temperature, unit="eV", method_profile="CatMAP reference rates",
                   reference_state="ideal gas 1 bar")
    active = set(species_names) - pressures.keys()
    vacancy, = active - adsorbates.keys()
    net = dict(
        model="open", pools={"s": 1.0},
        initial=adsorbates | {vacancy: 1.0 - sum(adsorbates.values())},
        time_s=1.0, sample_times_s=[0.5, 1.0],
        residual_tolerance_s_inv=1e-5,
        species={
            name: dict(
                **context, formula=name.rsplit("_", 1)[0] if name != vacancy else "",
                sites={"s": 1} if name in active else {}, charge=0,
                g_ev=gas_energies.get(name, 0.0), evidence="CatMAP reference rate ratio",
                **({"pressure_bar": pressures[name], "standard_pressure_bar": 1.0}
                   if name in pressures else {}),
            )
            for name in species_names
        },
        steps=[
            dict(
                **context, ts=step["id"], reactants=step["reactants"], products=step["products"],
                forward_barrier_ev=step["forward_barrier_ev"], imaginary_modes=1,
                connectivity_evidence=step["evidence"],
            )
            for step in steps
        ],
    )
    process = start_mcp_server(
        "compute",
        env_overrides={
            "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
        },
    )
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        listing = call_mcp_tool(
            process,
            "chem_compute_list_tools",
            {"server": "chem-compute", "tool": "chem_compute_campaign_plan_followups", "detail": "full"},
            2,
        )
        assert listing["tools"][0]["inputSchema"]["required"] == ["task"]
        exported = call_mcp_tool(process, "chem_compute_campaign_plan_followups", args, 3)
        assert exported["status"] == "ok"
        receipt = exported["required_followups"][0]
        result = dict(
            source_version=getattr(catmap, "__version__", "unknown"),
            source_sha256=digest(
                {"descriptor": descriptor, "coverage": adsorbates, "gas_flux": gas_flux}
            ),
            points=[
                dict(
                    descriptor=descriptor,
                    coverage=adsorbates,
                    net_gas_flux_per_site_s=gas_flux,
                )
            ],
        )
        read = {
            "task": dict(
                args["task"],
                handoff={
                    "catmap_readback": {
                        "payload": receipt["payload"],
                        "payload_sha256": receipt["payload_sha256"],
                        "result": result,
                        "comparison": {"network": net, "flux_tolerance_per_site_s": 1e-5},
                    }
                },
            )
        }
        replayed = call_mcp_tool(process, "chem_compute_campaign_plan_followups", read, 4)
        assert replayed["status"] == "ok"
        output = replayed["required_followups"][0]
        assert output["readback"]["non_equilibrium"]["status"] == "reservoir_driven"
        assert output["readback"]["non_equilibrium"]["positive_flux_points"] == 1
        assert output["readback"]["non_equilibrium"]["negative_flux_points"] == 2
        selectivity = output["readback"]["non_equilibrium"]["selectivity"][0]
        assert selectivity["status"] == "resolved"
        assert selectivity["values"] == {"CO2_g": pytest.approx(1.0)}
        assert output["result"]["points"][0]["net_gas_flux_per_site_s"] == gas_flux
        assert output["readback"]["evaluated_points"] == 1
        compared = output["comparison"]
        assert compared["status"] == "compared", compared
        assert compared["flow_status"] == "within_tolerance", compared
        assert max(map(abs, compared["coverage_external_minus_internal"].values())) < 1e-11
        net["residual_tolerance_s_inv"] = 1e-14
        unresolved = call_mcp_tool(process, "chem_compute_campaign_plan_followups", read, 7)
        assert unresolved["required_followups"][0]["comparison"]["status"] == (
            "external_steady_state_unresolved"
        )
        net["residual_tolerance_s_inv"] = 1e-5
        net["species"]["CO_g"]["standard_pressure_bar"] = 2.0
        mismatched = call_mcp_tool(process, "chem_compute_campaign_plan_followups", read, 5)
        assert mismatched["required_followups"][0]["comparison"]["status"] == "condition_mismatch"
        net["species"]["CO_g"]["standard_pressure_bar"] = 1.0
        assert call_mcp_tool(process, "chem_compute_campaign_plan_followups", read, 6) == replayed
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_catmap_selectivity_requires_gas_product_and_withholds_consumed_product(tmp_path):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    tool = "chem_compute_campaign_plan_followups"
    args = skill_example("chem-reaction-kinetics", tool, case="catmap-data-export")
    export = args["task"]["handoff"]["catmap_export"]
    export["selectivity_products"] = ["A*"]
    process = start_mcp_server(
        "compute",
        env_overrides={
            "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
        },
    )
    try:
        initialize_mcp(process)
        rejected = call_mcp_tool(process, tool, args, 1)
        assert "selectivity_products_must_be_declared_gas_species" in repr(rejected["caveats"])
        export["selectivity_products"] = []
        export["species_names"].append("A")
        export["gas_partial_pressures_bar"] = {"A": 1.0}
        export["pressure_bar"] = 1.0
        exported = call_mcp_tool(process, tool, args, 2)["required_followups"][0]
        bound = args["task"]["handoff"]["catmap_export"]
        read = {
            "task": dict(
                args["task"],
                handoff={
                    "catmap_readback": {
                        "payload": exported["payload"],
                        "payload_sha256": exported["payload_sha256"],
                        "result": {
                            "source_version": "fixture",
                            "source_sha256": "0" * 64,
                            "points": [
                                {
                                    "descriptor": bound["descriptor_values"][0],
                                    "coverage": {"A*": 0.3},
                                    "net_gas_flux_per_site_s": {"A": -1.0},
                                }
                            ],
                        },
                    }
                },
            )
        }
        # Re-export with a declared product to exercise the unresolved branch.
        payload = dict(exported["payload"], selectivity_products=["A"])
        import hashlib
        import json

        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        read["task"]["handoff"]["catmap_readback"]["payload"] = payload
        read["task"]["handoff"]["catmap_readback"]["payload_sha256"] = digest
        result = call_mcp_tool(process, tool, read, 3)["required_followups"][0]
        row = result["readback"]["non_equilibrium"]["selectivity"][0]
        assert row["status"] == "negative_net_product"
        assert row["values"] is None
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_source_mcp_kinetics_probe_import_failure_keeps_replay_reachable(
    kinetics, tmp_path, monkeypatch
):
    from _mcp_test_helpers import (
        call_mcp_tool,
        initialize_mcp,
        portable_test_binding,
        skill_example,
        start_mcp_server,
    )

    if portable_test_binding() is not None:
        pytest.skip("fault injection requires a source stdio server with configurable import path")
    (tmp_path / "cantera.py").write_text("raise ImportError('injected binary import failure')\n")
    (tmp_path / "catmap.py").write_text("raise RuntimeError('external adapter must not import')\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    tool = "chem_compute_campaign_plan_followups"
    args = skill_example("chem-reaction-kinetics", tool, case="kinetics-backend-probe")
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path)
    })
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        listing = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "chem-compute", "tool": tool, "detail": "full"
        }, 2)
        assert listing["tools"][0]["inputSchema"]["required"] == ["task"]
        backends = call_mcp_tool(process, tool, args, 3)["backends"]
        result = backends["cantera"]
        assert backends["catmap"]["module_discovery"] == "found"
        assert backends["catmap"]["import_status"] == "not_tested"
        assert backends["catmap"]["runtime_status"] == "external_replay_only"
        assert result["module_discovery"] == "found"
        assert result["import_status"] == "import_failed"
        assert result["runtime_status"] == "unavailable"
        assert result["unavailable_reason"] == "dependency_import_failed"
        assert result["recovery"]["retry_discovery"] == args
        native = skill_example("chem-reaction-kinetics", tool, case="cantera-surface-native")
        failure = call_mcp_tool(process, tool, native, 4)
        assert failure["status"] == "BLOCK"
        assert "cantera_dependency_unavailable" in repr(failure["caveats"])
        schema = {"task": {"task_family": "microkinetics", "schema": result["evidence_schema"]}}
        recovered = call_mcp_tool(process, tool, schema, 5)
        assert "Cantera" in recovered["schema"]["$defs"]
        replay = skill_example("chem-reaction-kinetics", tool, case="external-kinetics-replay")
        handoff = replay["task"]["handoff"]
        replay["task"]["handoff"] = dict(kinetics, **handoff)
        replayed = call_mcp_tool(process, tool, replay, 6)["required_followups"][0]["observations"]
        assert [row["evidence_kind"] for row in replayed] == ["caller_supplied_replay"] * 2
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_kinetics_probe_distinguishes_missing_cantera_from_external_catmap(monkeypatch):
    from chem_compute_campaign import kinetic_handoff

    monkeypatch.setattr(kinetic_handoff, "find_spec", lambda name: None)
    backends = kinetic_handoff.kinetics_backend_probe()["backends"]
    assert backends["cantera"]["runtime_status"] == "unavailable"
    assert backends["cantera"]["unavailable_reason"] == "module_not_found"
    assert backends["catmap"]["module_discovery"] == "not_found"
    assert backends["catmap"]["runtime_status"] == "external_replay_only"


def test_stdio_cantera_surface_native_transient_and_rejects_unlisted_mechanism(tmp_path):
    pytest.importorskip("cantera")
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    tool = "chem_compute_campaign_plan_followups"
    arguments = skill_example("chem-reaction-kinetics", tool, case="cantera-surface-native")
    process = start_mcp_server(
        "compute",
        env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
                       "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path)},
    )
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        listing = call_mcp_tool(
            process, "chem_compute_list_tools",
            {"server": "chem-compute", "tool": tool, "detail": "full"}, 2
        )
        assert listing["tools"][0]["inputSchema"]["required"] == ["task"]
        schema = {"task": dict(arguments["task"], handoff={"cantera_schema": "surface"})}
        discovery = call_mcp_tool(process, tool, schema, 8)
        assert discovery["caveats"] == ["input_schema_only_no_calculation"]
        fields = discovery["required_followups"][0]["properties"]
        assert "gas_mole_fractions" in fields and "expected_site_density_mol_cm2" in fields
        probe_args = skill_example("chem-reaction-kinetics", tool, case="kinetics-backend-probe")
        runtime = call_mcp_tool(process, tool, probe_args, 9)["backends"]["cantera"]
        assert runtime["runtime_status"] == "available"
        assert "ptcombust.yaml" in runtime["native_operations"]["cantera_surface"]["mechanisms"]
        assert runtime["native_operations"]["cantera_mapped"]["status"] == "available"
        assert runtime["condition_limits"]["potential_protocol"] == "unsupported_use_internal_open_kinetics"
        assert runtime["condition_limits"]["non_equilibrium"] == "fixed_gas_reservoirs"
        result = call_mcp_tool(process, tool, arguments, 3)
        assert result["status"] == "ok"
        prediction = result["required_followups"][0]
        assert prediction["engine"] == "Cantera"
        assert result["caveats"] == ["fixed_gas_reservoir_transient_check_endpoint_residuals"]
        assert prediction["cantera_version"]
        assert prediction["standard_state"]["site_density_mol_cm2"] == pytest.approx(2.7063e-9)
        assert len(prediction["history"]) == 2
        assert sum(prediction["coverage"].values()) == pytest.approx(1.0)
        assert prediction["steady"]["status"] == "within_tolerance"
        assert prediction["non_equilibrium"]["status"] == "reservoir_driven"
        assert prediction["non_equilibrium"]["gas_net_interface_fluxes"]
        assert prediction["non_equilibrium"]["gas_net_interface_fluxes"]["CO2"] > 0
        assert prediction["non_equilibrium"]["gas_net_interface_fluxes"]["H2O"] > 0
        assert any(
            value > 0 for value in prediction["non_equilibrium"]["gas_net_interface_fluxes"].values()
        )
        assert prediction["history"][-1]["time_s"] == 1e-4
        assert prediction["history"][-1]["rates"]["max_abs_coverage_derivative_s_inv"] > 1e-7
        assert prediction["selectivity"] is not None
        assert sum(prediction["selectivity"].values()) == pytest.approx(1.0)
        shifted = json.loads(json.dumps(arguments))
        shifted["task"]["handoff"]["cantera_surface"]["temperature_k"] = 850.0
        colder = call_mcp_tool(process, tool, shifted, 4)["required_followups"][0]
        assert colder["coverage"] != prediction["coverage"]
        assert colder["rates"]["max_abs_coverage_derivative_s_inv"] <= 1e-7
        assert prediction["provenance"]["configuration_policy"] == "allowlisted_bundled_mechanism"
        bad = json.loads(json.dumps(arguments))
        bad["task"]["handoff"]["cantera_surface"]["mechanism"] = "untrusted.yaml"
        blocked = call_mcp_tool(process, tool, bad, 5)
        assert blocked["status"] == "BLOCK"
        assert "literal_error" in repr(blocked["caveats"]) or "cantera" in repr(blocked["caveats"])
        assert call_mcp_tool(process, tool, arguments, 6) == result
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_catmap_export_readback_is_data_only_and_digest_bound(tmp_path):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    tool = "chem_compute_campaign_plan_followups"
    args = skill_example("chem-reaction-kinetics", tool, case="catmap-data-export")
    process = start_mcp_server(
        "compute",
        env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
                       "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path)},
    )
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        listing = call_mcp_tool(process, "chem_compute_list_tools",
            {"server": "chem-compute", "tool": tool, "detail": "full"}, 2)
        assert listing["tools"][0]["inputSchema"]["required"] == ["task"]
        base = args["task"]
        schema = {"task": dict(base, handoff={"catmap_schema": "export"})}
        fields = call_mcp_tool(process, tool, schema, 3)["required_followups"][0]["properties"]
        assert "descriptor_values" in fields
        exported = call_mcp_tool(process, tool, args, 4)
        assert exported["caveats"] == ["catmap_input_export_only_no_solver_run"]
        result = exported["required_followups"][0]
        assert result["type"] == "catmap_data_export"
        assert result["readback"]["status"] == "validated_data_only"
        bound = {k: result[k] for k in ("payload", "payload_sha256")}
        readback = {"task": dict(base, handoff={"catmap_readback": bound})}
        receipt = call_mcp_tool(process, tool, readback, 5)
        assert receipt["caveats"] == ["catmap_external_data_check_source_and_conditions"]
        replay = receipt["required_followups"][0]
        assert replay["type"] == "catmap_data_readback"
        assert replay["payload_sha256"] == result["payload_sha256"]
        bound["payload"]["descriptors"]["values"][0][0] = -0.3
        rejected = call_mcp_tool(process, tool, readback, 6)
        assert rejected["status"] == "BLOCK"
        assert "digest_mismatch" in repr(rejected["caveats"])
        bound["payload"]["descriptors"]["values"][0][0] = -0.2
        assert call_mcp_tool(process, tool, readback, 7)["required_followups"][0] == replay
        bound["result"] = {
            "source_version": "synthetic coverage fixture",
            "source_sha256": "1" * 64,
            "points": [{"descriptor": [-0.2], "coverage": {"A*": 0.25}}],
        }
        reported = call_mcp_tool(process, tool, readback, 10)["required_followups"][0]
        assert reported["readback"]["status"] == "external_coverage_replayed"
        assert reported["readback"]["non_equilibrium"]["status"] == "net_flux_unresolved"
        assert reported["readback"]["missing_points"] == 1
        bound["result"]["points"][0]["descriptor"] = [-0.21]
        rejected = call_mcp_tool(process, tool, readback, 11)
        assert "requires_distinct_exported_descriptor_points" in repr(rejected["caveats"])
        base["handoff"]["catmap_export"]["potential_v"] = 0.1
        assert call_mcp_tool(process, tool, args, 8)["status"] == "BLOCK"
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_catmap_reference_comparison_matches_steady_coverage_and_flux(tmp_path):
    from copy import deepcopy

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from test_open_kinetics import competition

    tool = "chem_compute_campaign_plan_followups"
    args = skill_example("chem-reaction-kinetics", tool, case="catmap-data-export")
    task = args["task"]
    net = competition.__wrapped__()
    for name in ("N2", "N2*"):
        net["species"].pop(name)
    net["initial"].pop("N2*")
    net["steps"] = net["steps"][:1]
    net.update(time_s=50.0, sample_times_s=[25.0, 50.0])
    export = task["handoff"]["catmap_export"]
    export.update(
        temperature_k=300.0,
        pressure_bar=2.0,
        gas_partial_pressures_bar={"CO": 2.0},
        species_names=["*", "CO*", "CO"],
        coverage_species=["CO*"],
        steps=[dict(id="tsC", reactants={"CO": 1, "*": 1}, products={"CO*": 1},
                    forward_barrier_ev=0.76, reverse_barrier_ev=0.76, evidence="analytic")],
    )
    process = start_mcp_server(
        "compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
                                  "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path)}
    )
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        listing = call_mcp_tool(process, "chem_compute_list_tools",
            {"server": "chem-compute", "tool": tool, "detail": "full"}, 2)
        assert listing["tools"][0]["inputSchema"]["required"] == ["task"]
        discovery = {"task": dict(task, handoff={"catmap_schema": "readback"})}
        assert "comparison" in call_mcp_tool(process, tool, discovery, 3)[
            "required_followups"
        ][0]["properties"]
        exported = call_mcp_tool(process, tool, args, 4)["required_followups"][0]
        receipt = {k: exported[k] for k in ("payload", "payload_sha256")}
        receipt["result"] = dict(
            source_version="analytic_fixture", source_sha256="1" * 64,
            points=[dict(descriptor=[-0.2], coverage={"CO*": 2 / 3},
                         net_gas_flux_per_site_s={"CO": 0.0})],
        )
        receipt["comparison"] = dict(network=net, flux_tolerance_per_site_s=5e-8)
        read = {"task": dict(task, handoff={"catmap_readback": receipt})}
        verified = call_mcp_tool(process, tool, read, 5)["required_followups"][0]
        row = verified["comparison"]
        assert row["status"] == "compared" and row["flow_status"] == "within_tolerance"
        assert row["coverage_external_minus_internal"]["CO*"] == pytest.approx(0, abs=1e-10)
        wrong = deepcopy(verified["result"])
        receipt["result"] = wrong
        wrong["points"][0]["coverage"]["CO*"] = 0.1
        failed = call_mcp_tool(process, tool, read, 6)["required_followups"][0]
        assert failed["comparison"]["status"] == "external_steady_state_unresolved"
        receipt["result"] = verified["result"]
        net["species"]["CO"]["standard_pressure_bar"] = 2.0
        failed = call_mcp_tool(process, tool, read, 7)["required_followups"][0]
        assert failed["readback"]["evaluated_points"] == 1
        assert failed["comparison"]["status"] == "condition_mismatch"
        net["species"]["CO"]["standard_pressure_bar"] = 1.0
        assert call_mcp_tool(process, tool, read, 8)["required_followups"][0] == verified
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_native_catmap_dissociative_adsorption_replay(tmp_path, monkeypatch):
    """Run only the local, source-authored fixture when CatMAP is importable."""
    import math

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from chem_compute_campaign.kinetics_inference_forward import digest

    catmap = pytest.importorskip("catmap")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "fixture.mkm").write_text(
        "rxn_expressions = ['2*_s + H2_g <-> H-H_s + *_s -> 2H_s']\n"
        "surface_names = ['fixture']\n"
        "descriptor_names = ['temperature', 'logPressure']\n"
        "descriptor_ranges = [[300, 330], [-0.2, 0.2]]\n"
        "resolution = 2\n"
        "temperature = 300\n"
        "species_definitions = {'H2_g': {'pressure': 1.0, 'concentration': 1.0}, "
        "'s': {'site_names': ['111'], 'total': 1}}\n"
        "input_file = 'energies.txt'\n"
        "gas_thermo_mode = 'frozen_gas'\n"
        "adsorbate_thermo_mode = 'frozen_adsorbate'\n"
        "scaler = 'ThermodynamicScaler'\n"
        "tolerance = 1e-13\n"
    )
    (tmp_path / "energies.txt").write_text(
        "surface_name\tsite_name\tspecies_name\tformation_energy\tfrequencies\treference\n"
        "None\tgas\tH2\t0.0\t[]\tfixture\n"
        "fixture\t111\tH\t0.0\t[]\tfixture\n"
        "fixture\t111\tH-H\t0.76\t[]\tfixture\n"
    )
    model = catmap.ReactionModel(setup_file="fixture.mkm")
    model.output_variables = ["coverage", "turnover_frequency"]
    model.run(recalculate=True)
    coverage = {tuple(map(float, point)): float(values[0]) for point, values in model.coverage_map}
    turnover = {
        tuple(map(float, point)): float(values[0]) for point, values in model.turnover_frequency_map
    }
    assert len(coverage) == len(turnover) == 4
    tool = "chem_compute_campaign_plan_followups"
    args = skill_example("chem-reaction-kinetics", tool, case="catmap-data-export")
    task = args["task"]
    process = start_mcp_server(
        "compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
                                  "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path)}
    )
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        listing = call_mcp_tool(process, "chem_compute_list_tools",
            {"server": "chem-compute", "tool": tool, "detail": "full"}, 2)
        assert listing["tools"][0]["inputSchema"]["required"] == ["task"]
        for index, (point, fraction) in enumerate(sorted(coverage.items()), 3):
            temperature, log_pressure = point
            pressure = 10**log_pressure
            assert fraction == pytest.approx(math.sqrt(pressure) / (1 + math.sqrt(pressure)))
            species = {
                name: dict(formula=formula, sites=sites, charge=0, g_ev=0.0,
                           evidence="frozen synthetic formation energy", **boundary)
                for name, formula, sites, boundary in (
                    ("H2_g", "H2", {}, dict(pressure_bar=pressure, standard_pressure_bar=1.0)),
                    ("H_s", "H", {"M": 1}, {}),
                    ("s", "", {"M": 1}, {}),
                )
            }
            context = dict(temperature_k=temperature, method_profile="frozen_fixture",
                           reference_state="1 bar", unit="eV")
            for row in species.values():
                row.update(context)
            step = dict(
                id="dissociation", reactants={"H2_g": 1, "s": 2}, products={"H_s": 2},
                forward_barrier_ev=0.76, reverse_barrier_ev=0.76, evidence="frozen fixture",
            )
            net = dict(
                model="open", pools={"M": 1}, initial={"s": 1.0, "H_s": 0.0}, species=species,
                steps=[dict(context, ts=step["id"], reactants=step["reactants"],
                            products=step["products"], forward_barrier_ev=0.76, imaginary_modes=1,
                            connectivity_evidence="synthetic dissociation")],
                time_s=30.0, sample_times_s=[20.0, 30.0], residual_tolerance_s_inv=1e-8,
            )
            task["handoff"]["catmap_export"].update(
                temperature_k=temperature, pressure_bar=pressure, gas_partial_pressures_bar={"H2_g": pressure},
                descriptor_names=list(model.descriptor_names), descriptor_values=[list(point)],
                barrier_reference_descriptor=list(point), species_names=list(species),
                coverage_species=["H_s"], steps=[step],
            )
            reply = call_mcp_tool(process, tool, args, 2 * index)
            assert reply["status"] == "ok", reply
            export = reply["required_followups"][0]
            points = [dict(descriptor=list(point), coverage={"H_s": fraction},
                           net_gas_flux_per_site_s={"H2_g": turnover[point]})]
            receipt = {k: export[k] for k in ("payload", "payload_sha256")}
            receipt.update(
                result=dict(source_version=catmap.__version__, source_sha256=digest(points), points=points),
                comparison=dict(network=net, flux_tolerance_per_site_s=1e-7),
            )
            result = call_mcp_tool(process, tool,
                {"task": dict(task, handoff={"catmap_readback": receipt})}, 2 * index + 1)
            assert result["status"] == "ok", result
            compared = result["required_followups"][0]["comparison"]
            assert compared["status"] == "compared", compared
            assert compared["flow_status"] == "within_tolerance"
            assert compared["coverage_external_minus_internal"]["H_s"] == pytest.approx(0, abs=1e-9)
    finally:
        process.terminate()
        process.wait(timeout=10)
