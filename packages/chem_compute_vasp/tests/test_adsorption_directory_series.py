"""Collected adsorption comparisons, using synthetic files and the public compute router."""

from hashlib import sha256

import pytest
from jsonschema import validate
from packages.chem_compute_core.tests._mcp_router_helpers import load_chem_mcp_server
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example

from .test_real_adsorption_outputs import _write_run


def _inputs(root):
    args = skill_example("chem-vasp-real-compute-runbook", "vasp_real_adsorption_qualify", case="three_runs")["arguments"]
    for role, energy, atoms in (
        ("clean_slab", -10, (0,)), ("isolated_adsorbate", -1.5, (1,)), ("slab_adsorbate", -13.8, (0, 1, 2)),
    ):
        directory = _write_run(root, role, energy, atoms=atoms)
        for filename in ("POSCAR", "CONTCAR"):
            path = directory / filename
            path.write_text(path.read_text().replace("Pt C O\n1 1 1", "Pt C\n1 2"))
            args[role]["expected_" + filename.lower() + "_sha256"] = sha256(path.read_bytes()).hexdigest()
        args[role].update(output_directory=str(directory), expected_atom_count=len(atoms))
    return args


def _call(args, tool="vasp_real_adsorption_qualify"):
    server = load_chem_mcp_server()
    request = {"server": tool.split("_")[0], "tool": tool}
    [spec] = server.chem_compute_list_tools({**request, "detail": "input"})["tools"]
    validate(args, spec["inputSchema"])
    reply = server.chem_compute_call_tool({**request, "execution_mode": "assist", "arguments": args})
    assert reply["call_status"] == "ok", reply.get("error")
    return reply["result"]


def test_multiple_isolated_units_are_explicit_and_checked_against_atom_balance(tmp_path):
    args = _inputs(tmp_path)
    for count in (None, 3):
        result = _call(args if count is None else dict(args, isolated_reference_units=count))
        assert "adsorption_reference_composition_mismatch" in result["report"]["blockers"]
        assert result["report"]["adsorption_energy_ev"] is None
        assert result["report"]["adsorption_energy_ev_per_reference_unit"] is None
    result = _call(dict(args, isolated_reference_units=2))
    assert result["status"] == "PASS", result
    assert not result["publication_ready"]
    assert result["report"]["adsorption_energy_ev"] == pytest.approx(-.8)
    assert result["report"]["adsorption_energy_ev_per_reference_unit"] == pytest.approx(-.4)
