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
