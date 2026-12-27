"""A second job truncated before its first energy must invalidate the original total."""

import importlib

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from jsonschema import validate

COMPLETED = {
    "gaussian": b"SCF Done: E(RHF) = -75.0\nNormal termination of Gaussian 16\n",
    "orca": b"FINAL SINGLE POINT ENERGY -75.0\n****ORCA TERMINATED NORMALLY****\n",
}


@pytest.mark.parametrize("engine,tail", [
    ("gaussian", b" (Enter /software/g16/l101.exe)\n"),
    ("gaussian", b" Entering Link 1 = /software/g16/l1.exe PID=123\n"),
    ("gaussian", b" Symbolic Z-matrix:\n"),
    ("gaussian", b" Charge = -1 Multiplicity = 2\n"),
    ("orca", b" Total Charge           Charge    ....   -1\n"),
    ("orca", b" Multiplicity           Mult      ....    2\n"),
])
def test_early_restart_detected_in_full_and_incremental_review(engine, tail):
    reader = importlib.import_module(f"chem_compute_{engine}.scientific_reader").read_scientific
    level = "SCF" if engine == "gaussian" else "FINAL"
    name = "water.log" if engine == "gaussian" else "water.out"
    first = COMPLETED[engine]
    assert reader(name, first, summary_level=level)["energy_hartree"] == -75.0
    for options in ({}, {"review_blocks": [first, tail]}):
        with pytest.raises(ValueError, match="ambiguous_restart_after_termination"):
            reader(name, first + tail, summary_level=level, **options)


def test_poll_skill_invalidates_cached_energy_then_recovers_on_complete_new_job(tmp_path):
    tool = "visualization_molecular_analysis"
    project = tmp_path / "project"
    project.mkdir()
    server = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(project), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    })
    try:
        initialize_mcp(server)
        assert "visualization" in call_mcp_tool(server, "chem_compute_list_servers", {}, 2)["servers"]
        schema = call_mcp_tool(server, "chem_compute_list_tools", {
            "server": "visualization", "tool": tool, "detail": "input",
        }, 3)["tools"][0]["inputSchema"]
        for i, (engine, skill, fragment, marker) in enumerate([
            ("gaussian", "chem-gaussian-real-compute-runbook", b" Symbolic Z-matrix:\n", b"Entering Gaussian System\n"),
            ("orca", "chem-orca", b"Total Charge Charge .... 0\n", b"Program Version 6.1\n"),
        ]):
            request = skill_example(skill, tool, case="poll")
            args = request["arguments"]
            args["project_root"] = str(project)
            validate(args, schema)
            path = project / args["parameters"]["sources"][0]["path"]
            path.write_bytes(COMPLETED[engine])
            for step, more in enumerate([b"", b"", fragment[:4], fragment[4:], b"", marker + COMPLETED[engine]]):
                if more:
                    with path.open("ab") as stream:
                        stream.write(more)
                payload = call_mcp_tool(server, "chem_compute_call_tool", request, 10 + i * 10 + step)
                assert "result" in payload["result"], (engine, step, payload["result"].get("blockers"))
                result = payload["result"]["result"]
                row, = result["rows"]
                assert not result["scientifically_qualified"]
                if step in (0, 1, 5):
                    assert row["status"] == "available" and row["energy_hartree"] == -75.0
                    assert row["progress"]["segment"] == int(step == 5)
                else:
                    assert row["status"] == "blocked" and "energy_hartree" not in row
                    if step > 2:
                        assert row["progress"]["reason"] == "ambiguous_restart_after_termination"
    finally:
        server.stdin.close()
        server.wait(timeout=30)
