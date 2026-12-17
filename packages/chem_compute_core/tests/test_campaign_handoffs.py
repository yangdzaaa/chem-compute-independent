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
        fields = call_mcp_tool(process, tool, schema, 8)["required_followups"][0]["properties"]
        assert "gas_mole_fractions" in fields and "expected_site_density_mol_cm2" in fields
        probe_args = skill_example("chem-reaction-kinetics", tool, case="kinetics-backend-probe")
        runtime = call_mcp_tool(process, tool, probe_args, 9)["backends"]["cantera"]
        assert runtime["runtime_status"] == "available"
        assert "ptcombust.yaml" in runtime["native_operations"]["cantera_surface"]["mechanisms"]
        assert runtime["native_operations"]["cantera_mapped"]["status"] == "available"
        result = call_mcp_tool(process, tool, arguments, 3)
        assert result["status"] == "ok"
        prediction = result["required_followups"][0]
        assert prediction["engine"] == "Cantera"
        assert prediction["cantera_version"]
        assert prediction["standard_state"]["site_density_mol_cm2"] == pytest.approx(2.7063e-9)
        assert len(prediction["history"]) == 2
        assert sum(prediction["coverage"].values()) == pytest.approx(1.0)
        assert prediction["steady"]["status"] == "within_tolerance"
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
        result = call_mcp_tool(process, tool, args, 4)["required_followups"][0]
        assert result["type"] == "catmap_data_export"
        assert result["readback"]["status"] == "validated_data_only"
        bound = {k: result[k] for k in ("payload", "payload_sha256")}
        readback = {"task": dict(base, handoff={"catmap_readback": bound})}
        replay = call_mcp_tool(process, tool, readback, 5)["required_followups"][0]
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
        assert reported["readback"]["missing_points"] == 1
        bound["result"]["points"][0]["descriptor"] = [-0.21]
        rejected = call_mcp_tool(process, tool, readback, 11)
        assert "requires_distinct_exported_descriptor_points" in repr(rejected["caveats"])
        base["handoff"]["catmap_export"]["potential_v"] = 0.1
        assert call_mcp_tool(process, tool, args, 8)["status"] == "BLOCK"
    finally:
        process.terminate()
        process.wait(timeout=10)
