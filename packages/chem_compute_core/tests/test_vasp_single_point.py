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
