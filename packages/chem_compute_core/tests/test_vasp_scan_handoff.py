"""Replay a mesh/cutoff series through the catalog and real local compiler."""

import hashlib
import json
from pathlib import Path

import pytest
from _mcp_router_helpers import load_chem_mcp_server
from _mcp_test_helpers import skill_example
from jsonschema import validate
from pymatgen.io.vasp.inputs import Incar, Kpoints, Poscar

POSCAR = (
    "scan\n1\n4 0 0\n0 19 0\n1 0 5\nCu O\n2 1\nSelective dynamics\nDirect\n"
    ".5 .5 .5 F F F\n.2 .6 .2 T F T\n.4 .7 .4 T T T\n"
)
CHECK = "vasp_task_family_check"
COMPILE = "vasp_input_bundle_compile"


def call(tool, args):
    server = load_chem_mcp_server()
    request = {"server": "vasp", "tool": tool}
    [spec] = server.chem_compute_list_tools({**request, "detail": "input"})["tools"]
    validate(args, spec["inputSchema"])
    reply = server.chem_compute_call_tool({**request, "arguments": args, "execution_mode": "assist"})
    assert reply["call_status"] == "ok", reply.get("error")
    return reply["result"]


def test_poscar_mesh_series_is_directly_compilable(tmp_path):
    plans = load_chem_mcp_server().chem_compute_list_tools(
        {"server": "vasp", "detail": "index", "query": "收敛测试 K点"}
    )
    assert CHECK in {r["name"] for r in plans["tools"]}
    source = tmp_path / "POSCAR"
    source.write_text(POSCAR)
    args = skill_example("chem-vasp-real-compute-runbook", CHECK, case="local_mesh_scan")["arguments"]
    args["workdir"] = str(tmp_path)
    result = call(CHECK, args)
    assert result["status"] == "ok", result
    receipt = result["structure_source"]
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert receipt["expected_structure_sha256"] == digest
    assert receipt["fixed_atoms"] == receipt["partial_atoms"] == 1
    assert "poscar_content" not in json.dumps(result)
    assert [p["key"] for p in result["points"]] == ["point-000", "point-001", "point-002"]
    requests = [p["input_bundle_arguments"] for p in result["points"]]
    for n, req in enumerate(requests):
        assert req["workdir"] == str(tmp_path / f"point-{n:03d}")
        assert req["kpoints"] == [3+n, 1, 3+n]
        assert req["expected_structure_sha256"] == digest
        assert req["periodic_boundary_flags"] == [True, False, True]
    req = requests[1]
    preview = call(COMPILE, req)
    assert preview["status"] == "preview", preview
    assert list(tmp_path.iterdir()) == [source]
    reasons = {name: f"合成网格系列静态计算复核 {name}" for name in preview["missing_incar_parameter_reasons"]}
    saved = call(COMPILE, dict(req, parameter_reasons=reasons, write=True, project_root=str(tmp_path)))
    assert saved["status"] == "partial", saved
    directory = Path(req["workdir"])
    assert (directory / "POSCAR").read_text() == POSCAR
    poscar = Poscar.from_file(directory / "POSCAR", check_for_potcar=False)
    assert [site.specie.symbol for site in poscar.structure] == ["Cu", "Cu", "O"]
    assert [list(row) for row in poscar.selective_dynamics] == [[False]*3, [True, False, True], [True]*3]
    incar = Incar.from_file(directory / "INCAR")
    assert (incar["ENCUT"], incar["ISMEAR"], incar["SIGMA"]) == (480, 0, .05)
    assert (incar["NSW"], incar["IBRION"]) == (0, -1)
    assert list(Kpoints.from_file(directory / "KPOINTS").kpts[0]) == [4, 1, 4]
    args["modeling_request"]["expected_structure_sha256"] = digest
    readback = call(CHECK, dict(args, mode="acceptance"))
    assert readback["status"] == "needs_attention" and len(readback["retry_points"]) == 3
    assert [p["input_bundle_arguments"] for p in readback["points"]] == requests
    source.write_text(POSCAR.replace("T F T", "F T T"))
    assert call(COMPILE, requests[2])["blockers"] == ["structure_identity_changed"]
    assert call(CHECK, dict(args, mode="acceptance"))["blockers"] == ["structure_identity_changed"]


def test_cutoff_cross_scan_pins_common_tags_and_order(tmp_path):
    source = tmp_path / "input.vasp"
    source.write_text(POSCAR)
    args = skill_example("chem-vasp-real-compute-runbook", CHECK, case="local_mesh_scan")["arguments"]
    args["workdir"] = str(tmp_path)
    model = args["modeling_request"]
    params = args["analysis_parameters"]
    model.update(request_id="cross", structure_path=source.name, axis="encut_kpoints",
                 periodic_boundary_flags=[True]*3, values={"encut": [400, 500], "kpoints": [[3]*3, [5]*3]})
    params.update(expected_settings={"scheme": "Monkhorst", "ISPIN": 1}, interaction_tolerance_ev_per_atom=.002)
    result = call(CHECK, args)
    assert result["status"] == "ok", result
    scans = [p["input_bundle_arguments"] for p in result["points"]]
    assert [(s["incar_overrides"]["ENCUT"], s["kpoints"]) for s in scans] == [
        (400, [3]*3), (400, [5]*3), (500, [3]*3), (500, [5]*3)
    ]
    assert all(s["incar_overrides"]["ISPIN"] == 1 for s in scans)
    assert call(COMPILE, scans[-1])["status"] == "preview"
    model.update(axis="encut", values=[400, 450, 500])
    del params["interaction_tolerance_ev_per_atom"]
    assert call(CHECK, args)["blockers"] == ["convergence_encut_requires_expected_settings_mesh"]
    params["expected_settings"]["mesh"] = [4, 4, 4]
    cutoff = call(CHECK, args)
    assert all(p["input_bundle_arguments"]["kpoints"] == [4]*3 for p in cutoff["points"])
    assert len(cutoff["points"]) == 3
    model.update(selective_dynamics_flags=[[True]*3]*3)
    assert call(CHECK, args)["blockers"] == ["structure_path_requires_single_fixed_geometry_scan"]


def test_collected_local_scan_matches_snapshot_and_isolates_wrong_mask(tmp_path):
    from chem_compute_vasp.modeling.specialized import build_specialized_series
    from packages.chem_compute_campaign.tests.test_specialized_vasp_workflow import (
        inputs_for,
        write_outputs,
    )

    inputs = inputs_for(tmp_path, "convergence")
    request, params = inputs["modeling_request"], inputs["analysis_parameters"]
    request.update(selective_dynamics_flags=[[True]*3, [True, False, False]])
    params.update(expected_settings={"mesh": [1]*3})
    series = build_specialized_series("convergence", request, params)
    for entry in series:
        directory = tmp_path / entry["key"]
        write_outputs(directory, entry)
        (directory / "INCAR").write_text(f"ENCUT={entry['metadata']['value']}\n")
        (directory / "KPOINTS").write_text("Gamma\n0\nGamma\n1 1 1\n0 0 0\n")
    source = tmp_path / "POSCAR"
    source.write_text(series[0]["poscar"])
    args = dict(workdir=str(tmp_path), task_family="convergence", mode="acceptance", backend="local",
                modeling_request=request, analysis_parameters=params)
    old = call(CHECK, args)
    assert old["status"] == "ok", old
    args["modeling_request"] = dict(axis="encut", values=request["values"], structure_path="POSCAR",
                                    periodic_boundary_flags=[True]*3)
    local = call(CHECK, args)
    # The snapshot digest includes structure_id ("si-series" vs the file-derived ID).
    for report in (local, old):
        assert report["status"] == "ok", report["blockers"]
        selected = next(p for p in report["points"] if p["key"] == report["details"]["selected_key"])
        assert report["details"].pop("selected_structure_sha256") == selected["structure_sha256"]
    assert local["details"] == old["details"]
    assert local["ready_points"] == old["ready_points"] == ["point-000", "point-001", "point-002"]
    assert [r["energy_ev"] for r in local["points"]] == [r["energy_ev"] for r in old["points"]]
    bad = tmp_path / "point-002" / "CONTCAR"
    bad.write_text(bad.read_text().replace("T   F   F", "F   T   F"))
    retry = call(CHECK, args)
    assert retry["retry_points"] == ["point-002"]
    assert retry["points"][2]["blocker"] == "specialized_output_constraint_mismatch"
    preview = retry["points"][2]["input_bundle_arguments"]
    assert preview["incar_overrides"]["ENCUT"] == 600
    assert preview["poscar_path"] == str(source) and preview["write"] is False


def _joint_fixture(tmp_path, axis, energies, *, flags=None):
    """Use independent final energy and free-energy series on a skew three-site cell."""
    from packages.chem_compute_campaign.tests.test_specialized_vasp_workflow import xml_for

    poscar = (
        "Al scan\n1\n6 0 0\n1 7 0\n2 1 8\nAl\n3\nDirect\n"
        "0 0 0\n0.25 0.25 0.25\n0.5 0.5 0.5\n"
    )
    (tmp_path / "POSCAR").write_text(poscar)
    fixture = {"structure": {
        "lattice_angstrom": [[6, 0, 0], [1, 7, 0], [2, 1, 8]], "species": ["Al"] * 3,
        "fractional_coordinates": [[0, 0, 0], [.25, .25, .25], [.5, .5, .5]],
    }}
    params = dict(policy="static-specialized-series.v1", tolerance_ev_per_atom=.001)
    flags = flags if flags is not None else [True] * 3
    meshes = [[n if active else 1 for n, active in zip(mesh, flags, strict=True)]
              for mesh in ([3, 2, 2], [6, 4, 4])]
    if axis == "encut_kpoints":
        values = {"encut": [380, 520], "kpoints": meshes}
        params["interaction_tolerance_ev_per_atom"] = .0004
    else:
        values = [380, 420, 480, 520]
        params["expected_settings"] = {"mesh": meshes[-1]}
    args = dict(workdir=str(tmp_path), task_family="convergence", backend="local", mode="preflight",
                modeling_request=dict(axis=axis, values=values, request_id="Al-grid",
                                      structure_path="POSCAR", periodic_boundary_flags=flags),
                analysis_parameters=params)
    planned = call(CHECK, args)
    assert planned["status"] == "ok", planned
    bindings = {}
    for i, (point, energy) in enumerate(zip(planned["points"], energies, strict=True)):
        req = point["input_bundle_arguments"]
        directory = Path(req["workdir"])
        directory.mkdir()
        cutoff = req["incar_overrides"]["ENCUT"]
        mesh = " ".join(map(str, req["kpoints"]))
        (directory / "INCAR").write_text(f"ENCUT={cutoff}\nNSW=0\nIBRION=-1\n")
        (directory / "KPOINTS").write_text(f"Gamma\n0\nGamma\n{mesh}\n0 0 0\n")
        (directory / "POTCAR").write_text("synthetic dataset A\n")
        (directory / "POSCAR").write_text(poscar)
        (directory / "CONTCAR").write_text(poscar)
        (directory / "OUTCAR").write_text("vasp.6.test\nGeneral timing and accounting informations\n")
        xml = xml_for(fixture).replace(">-12<", f">{energy}<").replace(
            f'name="e_fr_energy">{energy}<', f'name="e_fr_energy">{-22 - i}<'
        ).replace("</parameters>", f'<i name="ENCUT">{cutoff}</i></parameters>').replace(
            'type="int">1 1 1</v>', f'type="int">{mesh}</v>'
        ).replace("</atominfo>", '<array name="atomtypes"><set><rc>'
                  '<c>3</c><c>Al</c><c>27</c><c>3</c><c>PAW_PBE Al</c></rc></set></array></atominfo>')
        (directory / "vasprun.xml").write_text(xml)
        bindings[point["key"]] = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                                  for name in ("POSCAR", "INCAR", "KPOINTS", "POTCAR")}
    args["modeling_request"]["expected_structure_sha256"] = planned["structure_source"]["expected_structure_sha256"]
    return dict(args, mode="acceptance", reuse_observations=True, input_sha256_by_point=bindings)


def test_joint_review_distinguishes_pinned_datasets_with_identical_titles(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    args = _joint_fixture(tmp_path, "encut_kpoints", [-21, -21.0009, -21.0015, -21.0021])
    complete = call(CHECK, args)
    report = complete["details"]
    assert report["status"] == "review", report
    assert report["cutoff_shifts_ev_per_atom"] == pytest.approx([-.0005, -.0004])
    assert report["mesh_shifts_ev_per_atom"] == pytest.approx([-.0003, -.0002])
    assert report["interaction_ev_per_atom"] == pytest.approx(.0001)
    assert report["shift_pairs_from_to"] == {
        "cutoff": [["point-000", "point-002"], ["point-001", "point-003"]],
        "mesh": [["point-000", "point-001"], ["point-002", "point-003"]],
    }
    assert complete["points"][3]["energy_kind"] == "e_0_energy"
    assert complete["points"][3]["electronic_free_energy_ev"] == -25
    assert not complete["can_promote_to_success"]

    path = tmp_path / "point-001" / "POTCAR"
    path.write_text("synthetic dataset B\n")
    damaged = call(CHECK, args)
    assert damaged["retry_points"] == ["point-001"]
    assert damaged["replay"]["hits"] == 3
    assert damaged["points"][1]["review_artifacts"] == ["POTCAR"]
    args["input_sha256_by_point"]["point-001"]["POTCAR"] = hashlib.sha256(path.read_bytes()).hexdigest()
    mixed = call(CHECK, args)
    assert mixed["details"]["status"] == "incomparable_settings", mixed["details"]
    assert mixed["details"]["differing_settings"] == ["potcar_sha256"]
    assert mixed["details"]["comparable_point_groups"] == [["point-000", "point-002", "point-003"], ["point-001"]]
    assert "interaction_ev_per_atom" not in mixed["details"]


def test_joint_scan_does_not_hide_large_shift_or_two_point_tail(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    cross = _joint_fixture(tmp_path, "encut_kpoints", [-21.0, -20.976, -21.0, -21.0])
    report = call(CHECK, cross)["details"]
    assert report["status"] == "extend_series"
    assert report["mesh_shifts_ev_per_atom"] == pytest.approx([.008, 0])
    assert report["interaction_ev_per_atom"] == pytest.approx(-.008)
    assert not report.get("recommended_input")
    series = tmp_path / "encut"
    series.mkdir()
    single = _joint_fixture(series, "encut", [-21.0, -20.976, -21.0, -21.0])
    tail = call(CHECK, single)["details"]
    assert tail["status"] == "extend_series" and tail["recommended_value"] is None
    assert tail["remaining_range_ev_per_atom"] == pytest.approx([.008, .008, 0, 0])
    assert tail["refinement"]["stable_suffix_points"] == 2


@pytest.mark.parametrize("axis,flags", [
    ("encut", [False, False, True]),
    ("encut_kpoints", [True, False, True]),
    ("encut", [False, False, False]),
])
def test_skew_fixed_scans_recheck_vacuum_even_when_xml_matches_kpoints(tmp_path, axis, flags):
    args = _joint_fixture(tmp_path, axis, [-21, -21.0009, -21.0015, -21.0021], flags=flags)
    report = call(CHECK, args)
    assert report["status"] == "ok", report
    # Simulate a consistent but physically wrong original calculation, not file tampering.
    i = flags.index(False)
    shift = ["0"] * 3
    shift[i] = "0.5"
    offset = " ".join(shift)
    directory = tmp_path / "point-001"
    grid = directory / "KPOINTS"
    grid.write_text(grid.read_text().replace("0 0 0", offset))
    xml = directory / "vasprun.xml"
    xml.write_text(xml.read_text().replace('name="usershift">0 0 0', f'name="usershift">{offset}'))
    args["input_sha256_by_point"]["point-001"]["KPOINTS"] = hashlib.sha256(grid.read_bytes()).hexdigest()
    retry = call(CHECK, args)
    assert retry["retry_points"] == ["point-001"]
    reason = f"vacuum_axis_{'abc'[i]}_requires_one_point_zero_shift"
    assert retry["points"][1]["blocker"] == reason
    bundle = retry["points"][1]["input_bundle_arguments"]
    assert bundle["periodic_boundary_flags"] == flags
    assert bundle["shift"] == [0, 0, 0]
    assert bundle["kpoints"] == [n if active else 1 for n, active in zip([6, 4, 4], flags, strict=True)]
    request = args["modeling_request"]
    if axis == "encut":
        args["analysis_parameters"]["expected_settings"]["mesh"][i] = 2
    else:
        request["values"]["kpoints"][1][i] = 2
    assert call(CHECK, dict(args, mode="preflight"))["blockers"] == [reason]


def test_rigid_height_readback_through_periodic_scan(tmp_path):
    from ase import Atoms
    from ase.calculators.lj import LennardJones

    example = skill_example("chem-vasp-real-compute-runbook", CHECK, case="rigid_height")
    args = dict(example["arguments"], workdir=str(tmp_path))
    result = call(CHECK, args)
    assert result["status"] == "review" and not result["can_promote_to_success"]
    assert result["details"]["candidate_heights_angstrom"] == [2]
    assert result["details"]["points"][1]["force_plus_gradient_ev_per_ang"] == pytest.approx(0)
    assert not result["details"]["source_verified"]
    assert call(CHECK, dict(args, mode="preflight"))["blockers"]
    assert call(CHECK, dict(args, axis_checks={}))["blockers"]

    # One atom per layer, no images inside the cutoff. r_min = 2**(1/6) * sigma.
    pair = Atoms("Ar2", positions=[[2, 4, 1], [2, 4, 3]], cell=[[10, 0, 0], [2, 10, 0], [0, 0, 22]], pbc=True)
    pair.calc = LennardJones(epsilon=.2, sigma=2/2**(1/6), rc=5.5)
    heights = [1.96, 1.98, 2., 2.02, 2.04, 6., 7., 8.]
    energies, forces = [], []
    for z in heights:
        pair.positions[1, 2] = 1 + z
        energies.append(float(pair.get_potential_energy(force_consistent=True)))
        forces.append(float(pair.get_forces(apply_constraint=False)[1, 2]))

    def read(indices, force=forces):
        model = dict(axis="height", values=[heights[i] for i in indices],
                     energy_ev=[energies[i] for i in indices], normal_force_ev_per_ang=[force[i] for i in indices])
        return call(CHECK, dict(args, modeling_request=model))["details"]

    well = read(range(8))
    assert well["candidate_heights_angstrom"] == [2]
    assert well["weak_flat_tail_angstrom"] == [6, 8]
    for indices, side in (([2, 3, 4], "lower"), ([0, 1, 2], "higher")):
        edge = read(indices)
        assert edge["minimum_edges"][0]["extend_toward"] == side
        assert not edge["candidate_heights_angstrom"]
    tail = read([5, 6, 7])
    assert tail["weak_flat_scan"] and not tail["candidate_heights_angstrom"]
    between = read([0, 1, 3, 4])
    assert between["restoring_force_intervals_angstrom"] == [[1.98, 2.02]]
    assert not between["candidate_heights_angstrom"]
    inverted = read(range(5), [-f for f in forces])
    assert not inverted["local_minima"][0]["checks"]["restoring_force"]
    assert not inverted["candidate_heights_angstrom"]
    forces[2] = 1
    conflict = read(range(5))
    assert not conflict["candidate_heights_angstrom"]
    assert not conflict["local_minima"][0]["checks"]["derivative_agreement"]
    assert conflict["points"][2]["normal_force_ev_per_ang"] == 1
    assert not list(tmp_path.iterdir())
