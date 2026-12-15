import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from _mcp_router_helpers import load_mcp_module


def test_descriptor_batch(tmp_path, monkeypatch):
    from pymatgen.core import Lattice, Structure
    from pymatgen.electronic_structure.core import Orbital, Spin

    from chem_compute_vasp import dos

    assert Path(dos.__file__).resolve().is_relative_to(Path.cwd())
    module = load_mcp_module("servers.electronic_post")
    spec = next(t for t in module.tools() if t.name == "sumo_band_dos_render")
    assert "dos_batch" in spec.input_schema["properties"]
    path = tmp_path / "vasprun.xml"
    path.write_bytes(b"fixture")
    channels = {Spin.up: [1, 1, 1], Spin.down: [2, 2, 2]}
    structure = Structure(Lattice.cubic(4), ["Fe", "O"], [[0] * 3, [0.5] * 3])
    run = SimpleNamespace(
        parameters={"ISPIN": 2},
        efermi=4,
        final_structure=structure,
        atomic_symbols=["Fe", "O"],
        tdos=SimpleNamespace(energies=[3, 4, 5], densities=channels),
        pdos=[{o: channels for o in Orbital if o.name.startswith("d")}, {Orbital.px: channels}],
    )
    monkeypatch.setattr(dos, "_load_vasprun", lambda _: run)
    sample = {
        "id": "A",
        "path": "vasprun.xml",
        "source_sha256": hashlib.sha256(b"fixture").hexdigest(),
    }
    args = {
        "workdir": str(tmp_path),
        "parse_only": True,
        "dos_batch": {
            "samples": [sample, dict(sample, id="B", source_sha256="0" * 64)],
            "window_ev": [-1, 1],
            "near_fermi_ev": 0.25,
            "selections": [
                {"site": "metal", "element": "Fe", "orbital": "d"},
                {"site": "ads", "atoms": [2], "orbital": "px"},
                {"site": "absent", "atoms": [1], "orbital": "p"},
            ],
        },
    }
    result = spec.handler(args)
    assert result["status"] == "partial"
    assert result["errors"][0]["id"] == "B"
    rows = result["rows"]
    assert [r["spin"] for r in rows[:3]] == ["up", "down", "sum"]
    assert rows[2]["near_fermi_states"] == pytest.approx(7.5)
    assert rows[2]["center_ev"] == pytest.approx(0)
    assert rows[2]["width_ev"] == pytest.approx(3**-0.5)
    assert rows[4]["states"] == pytest.approx(4)
    assert rows[-1]["center_ev"] is None
    assert rows[-1]["missing"]
