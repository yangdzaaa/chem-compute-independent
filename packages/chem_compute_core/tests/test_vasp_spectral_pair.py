"""A collected digest proves file identity, not DOSCAR/EIGENVAL spin compatibility."""

import hashlib

import pytest
from _mcp_router_helpers import load_chem_mcp_server
from jsonschema import validate


def call(folder, tool, **options):
    server = load_chem_mcp_server()
    request = {"server": "vasp", "tool": tool}
    [spec] = server.chem_compute_list_tools({**request, "detail": "input"})["tools"]
    args = dict(workdir=str(folder), **options)
    validate(args, spec["inputSchema"])
    reply = server.chem_compute_call_tool({**request, "arguments": args, "execution_mode": "assist"})
    assert reply["call_status"] == "ok", reply.get("error")
    return reply["result"]


@pytest.mark.parametrize("dos_spin,band_spin", [(1, 2), (2, 1), (1, 1), (2, 2), (None, 2)])
def test_native_spin_layout_does_not_mix_reference_files(tmp_path, dos_spin, band_spin):
    dos, eigen = tmp_path / "DOSCAR", tmp_path / "EIGENVAL"
    density = {
        1: "-3 1 0\n3 1 2\n",
        2: "-3 1 1 0 0\n3 1 1 1 1\n",
        None: "-3 1\n3 1\n",
    }
    bands = "1 -1 2\n2 1 0\n" if band_spin == 1 else "1 -1 -3 1 1\n2 2 1 0 0\n"
    dos.write_text("2 2 0 0\n" + "header\n"*4 + "3 -3 2 .5 1\n" + density[dos_spin])
    eigen.write_text(f"2 2 1 {band_spin}\n" + "header\n"*4 + "2 1 2\n0 0 0 1\n" + bands)
    hashes = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in (dos, eigen)}
    parsed = call(tmp_path, "vasp_parse_dos_band", source_sha256=hashes)
    conflict = dos_spin is not None and dos_spin != band_spin
    assert parsed["status"] == ("partial" if conflict else "ok")
    blocker = "doscar_eigenval_spin_channel_mismatch"
    assert parsed["parser_blockers"] == ([blocker] if conflict else [])
    assert parsed["spin_layout"] == {
        "doscar_total_channels": dos_spin, "eigenval_channels": band_spin,
        "comparison": "unknown" if dos_spin is None else "conflict" if conflict else "compatible",
        "common_origin_verified": False,
    }
    assert parsed["energy_sources"]["fermi_energy"] == "DOSCAR"
    assert parsed["energy_sources"]["vbm_cbm"] == "EIGENVAL_as_stored"
    assert parsed["fermi_energy"] == .5 and parsed["vbm"] == -1 and parsed["cbm"] == 1
    assert parsed["fundamental_band_gap"] == 2 and parsed["band_gap"] == (3 if band_spin == 2 else 2)
    assert (blocker in call(tmp_path, "vasp_dos_band_check")["blockers"]) == conflict
    dos.unlink()
    separate = call(tmp_path, "vasp_parse_dos_band")
    assert separate["spin_layout"]["comparison"] == "unknown"
    assert separate["fermi_energy"] is None and separate["fundamental_band_gap"] == 2
