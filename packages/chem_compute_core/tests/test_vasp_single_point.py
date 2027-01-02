"""Read a VASP geometry through the actual QE/CP2K local preparation route."""

import hashlib
import io

import numpy as np
import pytest
from _mcp_router_helpers import load_chem_mcp_server
from _mcp_test_helpers import skill_example
from ase.io import read
from jsonschema import Draft202012Validator

TOOL = "md_engine_aimd_run"
REQUEST = {"server": "md-engine", "tool": TOOL}
TILTED = """synthetic
2
2.5 0 0
.5 2.5 0
0 0 3
Si O Si
1 1 1
Selective Dynamics
Direct
0 0 0 F F F
.25 .5 .5 T F T
-.1 0 .25 T T T

0 0 0
0 0 0
0 0 0
"""


def _call(args):
    reply = load_chem_mcp_server().chem_compute_call_tool({
        **REQUEST, "arguments": args, "execution_mode": "assist",
    })
    assert reply["call_status"] == "ok", reply.get("error")
    return reply["result"]


def _request(root):
    request = skill_example("chem-vasp-real-compute-runbook", TOOL, case="vasp-single-point")
    request["project_root"] = str(root)
    return request


def test_direct_geometry_preview_matches_independent_coordinates_and_pins_source(tmp_path):
    [tool] = load_chem_mcp_server().chem_compute_list_tools({**REQUEST, "detail": "input"})["tools"]
    schema = Draft202012Validator(tool["inputSchema"])
    source = tmp_path / "relax" / "CONTCAR"
    source.parent.mkdir()
    source.write_text(TILTED)
    args = _request(tmp_path)
    schema.validate(args)
    qe = _call(args)
    assert qe["state"] == "geometry_preview" and not qe["execution_performed"]
    assert "input_sha256" not in qe
    receipt = qe["geometry_source"]
    assert receipt["geometry"]["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert receipt["symbols"] == ["Si", "O", "Si"]
    fields = qe["prepare_review"]["required_protocol_fields_to_supply"]
    assert fields.count("method.kinds.Si.potential.sha256") == 1 and "method.kinds.O.mass_amu" in fields
    assert receipt["selective_free_direct"] == [[False]*3, [True, False, True], [True]*3]
    lines = qe["geometry_text"].splitlines()
    assert lines[0] == "CELL_PARAMETERS angstrom" and lines[4] == "ATOMIC_POSITIONS angstrom"
    assert np.allclose(np.loadtxt(lines[1:4]), [[5, 0, 0], [1, 5, 0], [0, 0, 6]])
    assert [line.split()[0] for line in lines[5:]] == receipt["symbols"]
    coords = np.loadtxt(lines[5:], usecols=[1, 2, 3])
    assert np.allclose(coords, [[0, 0, 0], [1.75, 2.5, 3], [-.5, 0, 1.5]])
    args["protocol"].update(method={"engine": "cp2k"}, geometry=receipt["geometry"])
    schema.validate(args)
    cp = _call(args)
    atoms = read(io.StringIO(cp["geometry_text"]), format="xyz")
    assert atoms.get_chemical_symbols() == receipt["symbols"]
    assert np.allclose(coords, atoms.positions)
    assert np.allclose(cp["geometry_source"]["cell_angstrom"], np.loadtxt(lines[1:4]))
    source.write_text(TILTED.replace("-.1 0 .25", "-.15 0 .25"))
    assert "SHA-256 changed" in _call(args)["diagnostic"]
    args["protocol"]["geometry"]["periodic_boundary_flags"][-1] = False
    assert not schema.is_valid(args)
    args["protocol"]["geometry"]["periodic_boundary_flags"][-1] = True
    args["protocol"]["task"] = "optimization"
    assert not schema.is_valid(args)
    assert list(source.parent.iterdir()) == [source]


@pytest.mark.parametrize("engine", ["cp2k", "qe"])
def test_prepare_with_pinned_geometry_still_requires_real_assets(tmp_path, engine, monkeypatch):
    from chem_compute_md import aimd_local_run

    # Record the actual native input before the normal asset checks. Neither
    # the renderer nor the file checks get replacement data.
    decks = []
    render = aimd_local_run.render

    def record(*args, **kwargs):
        deck, required = render(*args, **kwargs)
        decks.append(deck)
        return deck, required

    monkeypatch.setattr(aimd_local_run, "render", record)
    # The documented H2 method references local assets that are deliberately absent.
    source = tmp_path / "POSCAR"
    source.write_text("H2\n2\n3 0 0\n0 3 0\n0 0 3\nH\n2\nCartesian\n0 0 0\n.37 0 0\n")
    args = _request(tmp_path)
    args["protocol"]["geometry"]["vasp_path"] = "POSCAR"
    preview = _call(args)
    assert np.allclose(np.loadtxt(preview["geometry_text"].splitlines()[5:], usecols=[1, 2, 3])[1],
                       [.74, 0, 0])
    full = skill_example("chem-md-real-compute-runbook", TOOL, case="local-aimd-prepare", reference="cases.md")
    full["project_root"] = str(tmp_path)
    if engine == "qe":
        qe = skill_example("chem-md-real-compute-runbook", TOOL, case="local-qe-nvt-prepare", reference="cases.md")
        full["protocol"].update(method=qe["protocol"]["method"], expected_version=qe["protocol"]["expected_version"],
                                method_ref="qe-single-point-h2")
    inline = _call(full)
    full["protocol"]["geometry"] = preview["geometry_source"]["geometry"]
    pinned = _call(full)
    assert pinned["status"] == inline["status"] == "blocked"
    assert pinned["diagnostic"] == inline["diagnostic"]
    assert ("BASIS_MOLOPT" if engine == "cp2k" else "H.upf") in pinned["diagnostic"]
    assert len(decks) == 2 and decks[0] == decks[1]
    deck = decks[1]
    if engine == "qe":
        atoms = read(io.StringIO(deck), format="espresso-in")
        assert atoms.get_chemical_symbols() == ["H", "H"]
        assert np.allclose(atoms.positions, [[0, 0, 0], [.74, 0, 0]])
        assert np.allclose(atoms.cell.array, np.eye(3) * 6)
        assert "K_POINTS gamma" in deck and "'scf'" in deck
    else:
        assert "RUN_TYPE ENERGY_FORCE" in deck and "PERIODIC XYZ" in deck
        assert "H 0.74 0 0" in deck and "A 6 0 0" in deck
    assert pinned["geometry_source"] == preview["geometry_source"]
    full["protocol"]["geometry"]["vasp_path"] = "../POSCAR"
    assert _call(full)["blockers"] == ["vasp_geometry_invalid"]
    assert list(tmp_path.iterdir()) == [source]


@pytest.mark.parametrize("engine", ["qe", "cp2k"])
def test_recovered_frame_preview_reopens_as_the_same_native_single_point(tmp_path, engine, monkeypatch):
    import json

    from packages.chem_compute_vasp.tests.test_relaxation_segments import _call as vasp
    from packages.chem_compute_vasp.tests.test_relaxation_segments import _run

    from chem_compute_md import aimd_local_run

    folder = tmp_path / "relax"
    _run(folder, [0., .2, .4], [.7, .3, .1], stop="")
    poscar, outcar = folder / "POSCAR", folder / "OUTCAR"
    poscar.write_text(poscar.read_text().replace("Cu H\n1 1", "H\n2")
                      .replace("T T T", "T F F").replace("0 5 0", "1 5 0"))
    outcar.write_text(outcar.read_text().replace("VRHFIN =Cu:\n", "")
                      .replace("ions per type = 1 1", "ions per type = 2").replace("0 5 0", "1 5 0"))
    selected = vasp(workdir=str(folder), compact=True, candidate_iteration=2)["geometry_candidate"]
    frame = selected["preview"]["arguments"]
    selection = {key: frame[key] for key in ("recovery_frame", "poscar_content", "expected_structure_sha256")}
    selection["periodic_boundary_flags"] = [True] * 3
    folder.rename(tmp_path / "archive")
    args = _request(tmp_path)
    args["protocol"].update(geometry=selection, method={"engine": engine})
    [tool] = load_chem_mcp_server().chem_compute_list_tools({**REQUEST, "detail": "input"})["tools"]
    schema = Draft202012Validator(tool["inputSchema"])
    schema.validate(args)
    preview = _call(args)
    assert preview["state"] == "geometry_preview" and not preview["execution_performed"]
    assert "input_sha256" not in preview
    receipt = json.loads(json.dumps(preview["geometry_source"]))
    assert receipt["geometry"] == selection
    assert receipt["selective_free_direct"] == [[False]*3, [True, False, False]]
    assert not receipt["source_files_rechecked"] and receipt["selected_ionic_convergence"] == "not_assessed"
    assert receipt["cell_angstrom"] == [[5, 0, 0], [1, 5, 0], [0, 0, 5]]
    assert receipt["symbols"] == ["H", "H"]
    assert np.allclose([float(x) for x in preview["geometry_text"].splitlines()[-1].split()[1:]], [.2, 0, 1])
    for key, value in (
        ("vasp_path", "archive/POSCAR"), ("periodic_boundary_flags", [True, True, False]),
    ):
        args["protocol"]["geometry"] = {**selection, key: value}
        assert not schema.is_valid(args)
    for key, value in (
        ("poscar_content", selection["poscar_content"].replace("0.2 ", "0.3 ")),
        ("recovery_frame", dict(selection["recovery_frame"], ionic_iteration=1)),
    ):
        args["protocol"]["geometry"] = {**selection, key: value}
        assert _call(args)["diagnostic"] == "recovery_frame_mismatch"

    decks = []
    render = aimd_local_run.render

    def observe(*args, **kwargs):
        result = render(*args, **kwargs)
        decks.append(result[0])
        return result

    monkeypatch.setattr(aimd_local_run, "render", observe)
    full = skill_example("chem-md-real-compute-runbook", TOOL, case="local-aimd-prepare", reference="cases.md")
    full["project_root"] = str(tmp_path)
    if engine == "qe":
        qe = skill_example("chem-md-real-compute-runbook", TOOL, case="local-qe-nvt-prepare", reference="cases.md")
        full["protocol"].update(method=qe["protocol"]["method"], expected_version=qe["protocol"]["expected_version"],
                                method_ref="qe-single-point-h2")
    full["protocol"]["geometry"] = receipt["geometry"]
    review = preview["prepare_review"]
    assert review["operation"] == "prepare" and review["engine"] == engine
    assert review["units"]["cutoffs"] == "Ry" and review["units"]["cell_and_positions"] == "angstrom"
    for field in review["required_protocol_fields_to_supply"]:
        value = full["protocol"]
        for key in field.split("."):
            value = value[key]
        assert value
    schema.validate(full)
    prepared = _call(full)
    assert prepared["geometry_source"] == receipt
    assert prepared["status"] == "blocked" and "input_sha256" not in prepared
    assert ("BASIS_MOLOPT" if engine == "cp2k" else "H.upf") in prepared["diagnostic"]
    [deck] = decks
    if engine == "qe":
        atoms = read(io.StringIO(deck), format="espresso-in")
        assert np.allclose(atoms.cell.array, receipt["cell_angstrom"])
        assert np.allclose(atoms.positions[1], [.2, 0, 1]) and not atoms.constraints
    else:
        assert "B 1 5 0" in deck and "H 0.2 0 1" in deck and "FIXED_ATOMS" not in deck
    assert list(tmp_path.iterdir()) == [tmp_path / "archive"]


def test_qe_surface_sampling_reaches_pwscf(tmp_path, monkeypatch):
    import os
    from pathlib import Path

    project = tmp_path / "project"
    project.mkdir()
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(evidence))
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(project))
    pw = os.environ.get("CHEM_COMPUTE_TEST_PW_X")
    pseudo = os.environ.get("CHEM_COMPUTE_TEST_H_UPF")
    if pw and pseudo:
        monkeypatch.setenv("PATH", str(Path(pw).parent) + os.pathsep + os.defpath)
        data = Path(pseudo).read_bytes()
    else:
        # Header for the preparation checks only; never launch an engine with it.
        data = b'<PP_HEADER element="H" functional="PBE"/>'
    (project / "H.upf").write_bytes(data)
    (project / "POSCAR").write_text("H2 layer\n1\n0 4 0\n0 0 12\n4 0 0\nH\n2\nDirect\n.5 .5 .4\n.5 .5 .6\n")
    args = _request(project)
    protocol = args["protocol"]
    protocol["geometry"] = dict(vasp_path="POSCAR", periodic_boundary_flags=[True, False, True])
    method = protocol["method"] = dict(engine="qe", kpoints_strategy="gamma", kpoints=[3, 1, 3])
    [tool] = load_chem_mcp_server().chem_compute_list_tools({**REQUEST, "detail": "input"})["tools"]
    schema = Draft202012Validator(tool["inputSchema"])
    schema.validate(args)
    preview = _call(args)
    assert preview["state"] == "geometry_preview"
    assert preview["prepare_review"]["qe_sampling"]["mesh"] == [3, 1, 3]
    protocol.update(geometry=preview["geometry_source"]["geometry"], method_ref="qe-h2-layer",
                    expected_version=os.environ.get("CHEM_COMPUTE_TEST_QE_VERSION", "7.6"))
    method.update(cutoff_ry=46, density_cutoff_ry=240, kinds={"H": dict(
        mass_amu=1.008, potential=dict(path="H.upf", sha256=hashlib.sha256(data).hexdigest()))})
    schema.validate(args)
    plan = _call(args)
    assert plan["state"] == "prepared", plan
    # Same Cartesian geometry, different source mobility: bind the review
    # metadata without changing any actual PWscf input or projecting the forces.
    masked = project / "masked.POSCAR"
    masked.write_text((project / "POSCAR").read_text().replace(
        "Direct\n.5 .5 .4\n.5 .5 .6", "Selective dynamics\nDirect\n.5 .5 .4 F F F\n.5 .5 .6 T T T"
    ))
    digest = hashlib.sha256(masked.read_bytes()).hexdigest()
    source = protocol["geometry"]
    protocol["geometry"] = dict(source, vasp_path=masked.name, sha256=digest)
    marked = _call(args)
    assert marked["input_text"] == plan["input_text"] and marked["input_sha256"] != plan["input_sha256"]
    assert marked["geometry_source"]["qe_source_mobility"]["applied_to_pwscf"] is False
    protocol["geometry"] = source
    assert plan["geometry_source"]["qe_sampling"] == preview["prepare_review"]["qe_sampling"]
    assert plan["input_text"].split("K_POINTS automatic")[1].split()[:6] == ["3", "1", "3", "0", "0", "0"]
    assert not list(evidence.glob("aimd-*"))
    for strategy, mesh, reason in (
        ("gamma-only", [3, 1, 3], "gamma_only"),
        ("gamma", [3, 3, 1], "vacuum_axis_b"),
        ("gamma", [65536, 1, 65536], "indexing range"),
    ):
        method.update(kpoints_strategy=strategy, kpoints=mesh)
        assert reason in _call(args)["diagnostic"]
    method.update(kpoints_strategy="gamma", kpoints=[9, 1, 9])
    larger = _call(args)
    assert larger["geometry_source"]["qe_sampling"]["full_grid_points"] == 81
    assert not larger["execution_performed"]
    method.update(kpoints_strategy="monkhorst-pack", kpoints=[2, 1, 3])
    changed = _call(args)
    assert changed["input_text"].split("K_POINTS automatic")[1].split()[:6] == ["2", "1", "3", "1", "0", "0"]
    assert changed["input_sha256"] != plan["input_sha256"]
    if pw and pseudo:
        run = dict(args, operation="run", run_id="layer", execute=True, expected_input_sha256=plan["input_sha256"])
        assert "input changed" in _call(run)["diagnostic"]
        assert not list(evidence.glob("aimd-*"))
        method.update(kpoints_strategy="gamma", kpoints=[3, 1, 3])
        result = _call(run)
        assert result["state"] == "finished", result
        attempt = Path(result["attempt_path"])
        assert (attempt / "aimd.in").read_text() == plan["input_text"]
        atoms = read(attempt / "stdout.log", format="espresso-out", index=0)
        points = atoms.calc.get_ibz_k_points()
        assert len(points) > 1 and np.any(np.all(np.isclose(points, 0), axis=1))
        np.testing.assert_allclose(points[:, 1], 0, atol=1e-6)
        np.testing.assert_allclose(points * 3, np.round(points * 3), atol=1e-5)
        point = result["parsed_trajectory"]["qe_single_point"]
        assert point["verification"] == "xml_and_stdout"
        assert point["irreducible_kpoints"] == len(points)
        assert point["total_energy_ev"] == pytest.approx(atoms.get_potential_energy(), abs=1e-7)
        method.update(kpoints=[2, 1, 2])
        protocol["geometry"] = dict(source, vasp_path=masked.name, sha256=digest)
        second = _call(args)
        coarse = _call(dict(run, run_id="coarse", expected_input_sha256=second["input_sha256"]))
        assert hashlib.sha256(masked.read_bytes()).hexdigest() == digest
        masked.rename(project / "archived.POSCAR")
        replay = _call(dict(project_root=str(project), operation="status", run_id="coarse"))
        marked_review = replay["qe_force_review"]
        assert marked_review["source_poscar_sha256"] == digest
        assert marked_review["periodic_boundary_flags"] == [True, False, True]
        assert marked_review["source_groups"] == dict(fixed=[0], partially_free=[], fully_free=[1])
        assert marked_review["fully_free_max_atom_indices"] == [1]
        assert marked_review["atoms"][0]["norm_ev_per_angstrom"] > 0
        reference = dict(run_id="coarse", attempt=1, receipt_sha256=coarse["receipt_sha256"])
        status = dict(project_root=str(project), operation="status", run_id="layer", compare_qe_to=reference)
        schema.validate(status)
        observed = _call(status)
        assert observed["receipt_sha256"] == result["receipt_sha256"]
        review = observed["qe_force_review"]
        assert review["xml_force_check"] == "matched"
        assert review["mobility_status"] == "no_sealed_selective_flags"
        np.testing.assert_allclose(
            [row["force_ev_per_angstrom"] for row in review["atoms"]], atoms.get_forces()
        )
        assert review["max_norm_ev_per_angstrom"] == pytest.approx(
            np.linalg.norm(atoms.get_forces(), axis=1).max()
        )
        comparison = observed["qe_mesh_comparison"]
        assert comparison["status"] == "compared", comparison
        assert comparison["scientific_qualification"] == "not_evaluated"
        folder = Path(coarse["attempt_path"])
        other = read(folder / "stdout.log", format="espresso-out", index=0)
        delta = atoms.get_potential_energy() - other.get_potential_energy()
        assert comparison["delta_ev_per_cell"] == pytest.approx(delta, abs=4e-7)
        assert comparison["delta_mev_per_atom"] == pytest.approx(delta * 500, abs=2e-4)
        xml = folder / "scratch" / "aimd.save" / "data-file-schema.xml"
        xml.write_bytes(xml.read_bytes() + b"\n")
        stale = _call(status)
        assert stale["state"] == "finished" and stale["qe_mesh_comparison"]["status"] == "incomparable"
        assert "delta_ev_per_cell" not in stale["qe_mesh_comparison"]


def test_regular_vasp_mesh_readback_to_qe_half_grid_offsets(tmp_path, monkeypatch):
    from test_vasp_defect_handoff import call

    root = tmp_path / "project"
    root.mkdir()
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(evidence))
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(root))
    flags = [True, False, True]
    (root / "POSCAR").write_text(
        "layer\n1\n0 4 0\n0 0 12\n4 0 0\nH\n2\nSelective Dynamics\nDirect\n.5 .5 .4 F F F\n.5 .5 .6 F T T\n"
    )
    (root / "INCAR").write_text("ENCUT=400\nEDIFF=1E-6\nKSPACING=.18\n")
    (root / "POTCAR").write_text("TITEL = PAW_PBE H 01Jan2000\nVRHFIN = H: s1\nEnd of Dataset\n")
    data = b'<PP_HEADER element="H" functional="PBE"/>'
    (root / "H.upf").write_bytes(data)
    [tool] = load_chem_mcp_server().chem_compute_list_tools({**REQUEST, "detail": "input"})["tools"]
    schema = Draft202012Validator(tool["inputSchema"])
    for mode, mesh, shift, expected in (
        ("Gamma", "3 1 3", "0 0 0.5", "3 1 3  0 0 1"),
        ("Monkhorst-Pack", "2 1 3", "0.5 0 -0.5", "2 1 3  0 0 1"),
    ):
        (root / "KPOINTS").write_text(f"grid\n0\n{mode}\n{mesh}\n{shift}\n")
        result = call("vasp_validate_input_set", workdir=str(root), periodic_boundary_flags=flags)
        assert result["status"] == "ok" and "incar_kspacing_ignored_by_kpoints" in result["warnings"]
        grid = result["input_settings"]["kpoints"]
        args = _request(root)
        protocol = args["protocol"]
        protocol["geometry"] = dict(vasp_path="POSCAR", periodic_boundary_flags=flags)
        method = protocol["method"] = dict(engine="qe", vasp_kpoints=grid)
        schema.validate(args)
        preview = _call(args)
        sampling = preview["prepare_review"]["qe_sampling"]
        assert sampling["offsets"] == [0, 0, 1] and sampling["vasp_kpoints"] == grid
        protocol.update(geometry=preview["geometry_source"]["geometry"], method_ref="qe-layer",
                        expected_version="7.6")
        method.update(cutoff_ry=46, density_cutoff_ry=240, kinds={"H": dict(
            mass_amu=1.008, potential=dict(path="H.upf", sha256=hashlib.sha256(data).hexdigest()))})
        schema.validate(args)
        prepared = _call(args)
        assert "K_POINTS automatic\n" + expected in prepared["input_text"]
        assert "nosym=.true." in prepared["input_text"].replace(" ", "")
        assert prepared["geometry_source"]["qe_source_mobility"]["selective_free_direct"][1] == [False, True, True]
    assert "occupations='fixed'" in prepared["input_text"].replace(" ", "")
    assert "degauss" not in prepared["input_text"]
    method["gaussian_smearing_ry"] = .02
    schema.validate(args)
    smeared = _call(args)
    deck = smeared["input_text"].replace(" ", "")
    assert "occupations='smearing'" in deck and "smearing='gaussian'" in deck and "degauss=0.02" in deck
    assert prepared["input_sha256"] != smeared["input_sha256"]
    assert prepared["geometry_source"] == smeared["geometry_source"]
    for invalid in (True, 0, -.02):
        method["gaussian_smearing_ry"] = invalid
        assert not schema.is_valid(args)
    method.pop("gaussian_smearing_ry")
    for shift, reason in (([0, 0, 1/3], "not representable"), ([0, .5, 0], "vacuum_axis_b")):
        method["vasp_kpoints"] = dict(grid, shift=shift)
        assert reason in _call(args)["diagnostic"]
    method.update(vasp_kpoints=grid, kpoints_strategy="gamma")
    assert "not both" in _call(args)["diagnostic"]


def test_qe_surface_cards_beyond_local_job_size_do_not_enable_full_prepare(tmp_path):
    source = tmp_path / "POSCAR"
    rows = [f"{i % 6} {i // 6} 4 " + ("F F F" if i < 18 else "T T T") for i in range(33)]
    header = "surface\n1\n8 0 0\n1 8 0\n0 0 20\nCu O H N\n27 2 3 1\nSelective Dynamics\nCartesian\n"
    source.write_text(header + "\n".join(rows) + "\n")
    args = _request(tmp_path)
    protocol = args["protocol"]
    protocol.update(geometry=dict(vasp_path="POSCAR", periodic_boundary_flags=[True, True, False]),
                    method=dict(engine="qe", kpoints=[3, 3, 1]))
    preview = _call(args)
    assert preview["state"] == "geometry_preview" and not preview["execution_performed"]
    assert "input_sha256" not in preview and "input_text" not in preview
    review = preview["prepare_review"]
    assert review["local_size_blocker"] == dict(atom_count=33, max_atoms=32, scope="full_prepare_and_run")
    assert review["qe_sampling"]["mesh"] == [3, 3, 1]
    for kind in ("Cu", "O", "H", "N"):
        assert f"method.kinds.{kind}.potential.sha256" in review["required_protocol_fields_to_supply"]
    source_data = preview["geometry_source"]
    mask = source_data["qe_source_mobility"]
    assert not mask["applied_to_pwscf"] and mask["selective_free_direct"] == [[False]*3]*18 + [[True]*3]*15
    cards = preview["geometry_text"].splitlines()
    assert [r.split()[0] for r in cards[5:]] == ["Cu"]*27 + ["O"]*2 + ["H"]*3 + ["N"]
    assert np.allclose(np.loadtxt(cards[5:], usecols=[1, 2, 3]), read(source, format="vasp").positions)

    # A full-method request must still fail on size before opening any assets.
    example = skill_example("chem-md-real-compute-runbook", TOOL, case="local-qe-nvt-prepare", reference="cases.md")
    full = dict(protocol, geometry=source_data["geometry"], expected_version=example["protocol"]["expected_version"],
                method_ref="size-check", method={**example["protocol"]["method"], **protocol["method"]})
    assert "at most 32" in _call(dict(args, protocol=full))["diagnostic"]
    protocol.update(geometry=dict(vasp_path="POSCAR", periodic_boundary_flags=[True]*3), method=dict(engine="cp2k"))
    assert "at most 32" in _call(args)["diagnostic"]
    protocol["method"] = dict(engine="qe")
    rows[-1] = "8 0 4 T T T"
    source.write_text(header + "\n".join(rows) + "\n")
    assert "closer than 0.3" in _call(args)["diagnostic"]
