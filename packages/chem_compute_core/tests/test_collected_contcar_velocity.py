from __future__ import annotations

import pytest
from _mcp_router_helpers import load_mcp_module


@pytest.mark.parametrize("header", ["", "Cartesian\n", "Direct\n"])
def test_collected_contcar_velocity_block_preserves_structure(tmp_path, header):
    load_mcp_module("mcp_results")
    from servers.structure_poscar import parse_poscar
    from servers.vasp_audit_utils import parse_poscar as audit_poscar

    text = "Cu\n1\n4 0 0\n0 4 0\n0 0 4\nCu\n2\nSelective dynamics\nDirect\n0 0 0 F F F\n.5 .5 .5 T T T\n"
    output = tmp_path / "CONTCAR"
    output.write_text(text + "\n" + header + "0 0 0\n1e-5 -2e-5 0\n")
    original = output.read_bytes()
    parsed = parse_poscar(output)
    assert parsed["atom_symbols"] == ["Cu", "Cu"]
    assert parsed["selective_flags"] == [[False, False, False], [True, True, True]]
    assert audit_poscar(output)["parseable"] is True
    assert output.read_bytes() == original
    input_path = tmp_path / "POSCAR"
    input_path.write_bytes(original)
    with pytest.raises(ValueError, match="poscar_nonempty_trailing_content"):
        parse_poscar(input_path)
    assert audit_poscar(input_path)["parseable"] is False


@pytest.mark.parametrize("tail", ["garbage\n", "0 0 0\n", "0 0 0\nNaN 0 0\n", "0 0 0\n0 0 0\nextra\n"])
def test_collected_contcar_still_rejects_invalid_tail(tmp_path, tail):
    load_mcp_module("mcp_results")
    from servers.structure_poscar import parse_poscar

    output = tmp_path / "CONTCAR"
    output.write_text("Cu\n1\n4 0 0\n0 4 0\n0 0 4\nCu\n2\nDirect\n0 0 0\n.5 .5 .5\n\n" + tail)
    with pytest.raises(ValueError, match="poscar_nonempty_trailing_content"):
        parse_poscar(output)
