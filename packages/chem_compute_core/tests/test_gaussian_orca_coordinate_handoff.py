"""Round-trip an XYZ conformer through both product input writers and readers."""

import hashlib

import numpy as np
import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from ase.units import Bohr
from chem_compute_gaussian.workbench_adapter import GaussianWorkbenchAdapter
from chem_compute_orca.workbench_adapter import OrcaWorkbenchAdapter
from jsonschema import validate


def test_water_handoff_uses_the_same_physical_xyz_for_both_engines(tmp_path):
    project = tmp_path / "project"
    folder = project / "prepare"
    folder.mkdir(parents=True)
    source = folder / "candidates.extxyz"
    source.write_text("3\nwater\nO 0 0 0\nH 0 0 0.97\nH 0.938 0 -0.244\n")
    original = np.array([[0, 0, 0], [0, 0, 0.97], [0.938, 0, -0.244]])
    tool = "visualization_molecular_analysis"
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(project), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    })
    try:
        initialize_mcp(process)
        assert "visualization" in call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["servers"]
        schema = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "visualization", "tool": tool, "detail": "input",
        }, 3)["tools"][0]["inputSchema"]
        identities = set()
        for skill, adapter, start in [
            ("chem-gaussian-real-compute-runbook", GaussianWorkbenchAdapter(), 4),
            ("chem-orca", OrcaWorkbenchAdapter(), 8),
        ]:
            request = skill_example(skill, tool, case="candidate_bohr")
            args = request["arguments"]
            args["project_root"] = str(project)
            validate(args, schema)
            response = call_mcp_tool(process, "chem_compute_call_tool", request, start)["result"]
            result = response["result"]
            assert not result["scientifically_qualified"] and result["status"] == "complete"
            assert result["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
            row, = result["candidates"]
            identities.add(row["candidate_id"])
            path = project / row["artifact"]["path"]
            structure = adapter.read_structure(path.name, path.read_bytes())
            np.testing.assert_allclose(structure["positions"], original, rtol=0, atol=1e-9)
            assert structure["symbols"] == ["O", "H", "H"]
            values = path.read_text().splitlines()
            assert float(next(line for line in values if line.startswith("H ")).split()[-1]) == pytest.approx(0.97 / Bohr)
            again = call_mcp_tool(process, "chem_compute_call_tool", request, start + 1)["result"]
            assert again["result"]["candidates"][0]["artifact"]["reused"]
            args["output_stem"] = "conflicting"
            if adapter.engine == "gaussian":
                args["parameters"]["route"] += " Units=Angstrom"
            else:
                args["parameters"]["keywords"] += " Angs"
            bad = call_mcp_tool(process, "chem_compute_call_tool", request, start + 2)["result"]
            assert bad["status"] == "blocked" and "conflicting_coordinate_units" in str(bad["blockers"])
            assert not list(project.glob("conflicting-*"))
            if adapter.engine == "gaussian":
                args["parameters"]["route"] = "# HF/STO-3G Units=Nanometer"
                invalid = call_mcp_tool(process, "chem_compute_call_tool", request, start + 3)["result"]
                assert "gaussian_coordinate_units_not_supported" in str(invalid["blockers"])
                assert not list(project.glob("conflicting-*"))
        assert len(identities) == 1
    finally:
        process.stdin.close()
        process.wait(timeout=30)
