"""ORCA scans, constraints and restarts must survive project preparation."""

import pytest
from chem_compute_orca.inputs import audit_input
from chem_compute_orca.project_engine import OrcaProjectEngine
from chem_compute_orca.results import assess_output, parse_output

XYZ = "3\nwater\nO 0 0 0\nH 0 0 1\nH 0 1 0\n"
INPUT = '! HF STO-3G Opt\n%maxcore 256\n'
RESOURCES = {"nodes": 1, "ntasks": 1, "mem": "1GB", "partition": "test", "walltime": "00:05:00"}


def check(options, *, external=False, extra=None):
    text = INPUT + options + "\n"
    text += "* xyzfile 0 1 water.xyz\n" if external else "* xyz 0 1\n" + XYZ.split("\n", 2)[2] + "*\n"
    files = {"scan.inp": text.encode(), **(extra or {})}
    if external:
        files["water.xyz"] = XYZ.encode()
    return OrcaProjectEngine(None).check(files, {"resources": RESOURCES})


@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize(("spec", "reason"), [
    ("Constraints { B 0 3 C } end", "orca_constraint_atom_index_invalid"),
    ("Constraints { A 1 0 1 104.5 C } end", "orca_constraint_atom_index_invalid"),
    ("Constraints { C 3 C } end", "orca_constraint_atom_index_invalid"),
    ("Scan B 0 3 = 0.8, 1.2, 3 end", "orca_scan_atom_index_invalid"),
    ("Scan B 0 0 = 0.8, 1.2, 3 end", "orca_scan_atom_index_invalid"),
    ("Scan A 0 1 = 90, 110, 3 end", "orca_scan_atom_index_invalid"),
    ("Scan B 0 1 = 0.8, 1D999, 3 end", "orca_scan_grid_invalid"),
    ("Scan B 0 1 = 0.8, 1.2, 0 end", "orca_scan_grid_invalid"),
    ("Scan B 0 1 = 0.8, 1.2, 1 end", "orca_scan_grid_invalid"),
])
def test_geometry_reference_errors_before_submission(external, spec, reason):
    result = check("%geom " + spec + " end", external=external)
    assert reason in result["blockers"] and not result["can_submit"]


@pytest.mark.parametrize("external", [False, True])
def test_scan_after_constraint_keeps_grid_for_result_review(tmp_path, external):
    result = check("%geom\n Constraints { B 0 2 1.0 C } end\n"
                   " Scan B 0 1 = 8D-1, 1.2, 3 end\nend", external=external)
    request = result["input_audit"]
    assert result["can_submit"] and request["scan_requested"] and request["scan_point_count"] == 3
    assert request["constraints_requested"]
    path = tmp_path / "scan.out"
    for n in (1, 3):
        path.write_text("".join(
            f"RELAXED SURFACE SCAN STEP {i}\nFINAL SINGLE POINT ENERGY -75.0\n"
            "THE OPTIMIZATION HAS CONVERGED\n" for i in range(1, n+1)
        ) + "****ORCA TERMINATED NORMALLY****\n")
        assessment = assess_output(parse_output(path, use_cclib=False), request)
        assert (assessment["status"] == "pass") == (n == 3)


def test_orbital_and_hessian_cannot_share_one_input_even_with_case_difference():
    options = '! MOREAD\n%moinp "Old.gbw"\n%geom InHess Read InHessName "old.gbw" end'
    result = check(options, extra={"Old.gbw": b"gbw", "old.gbw": b"hess"})
    assert "orca_restart_dependency_has_conflicting_role" in result["blockers"]
    assert not result["can_submit"]
    accepted = check(options.replace("old.gbw", "old.hess"), extra={"Old.gbw": b"gbw", "old.hess": b"hess"})
    assert accepted["can_submit"]


def test_comments_and_hessian_filenames_are_not_scan_or_constraints():
    request = audit_input(INPUT + '%geom InHess Read InHessName "scan.hess" end\n'
                          '# Constraints { C 9 C } end\n* xyzfile 0 1 water.xyz\n')
    assert not request["scan_requested"] and not request["constraints_requested"]
    assert request["dependencies"] == ["water.xyz", "scan.hess"]


def test_constrained_scan_skill_preview(tmp_path):
    import jsonschema
    from packages.chem_compute_core.tests._mcp_test_helpers import (
        call_mcp_tool,
        initialize_mcp,
        mcp_request,
        skill_example,
        start_mcp_server,
    )

    project = tmp_path / "project"
    project.mkdir()
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(project),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
        "CHEM_COMPUTE_EXECUTION_MODE": "assist",
    })
    try:
        initialize_mcp(process)
        name = "chem_compute_project_prepare"
        listing = mcp_request(process, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        schema = next(item["inputSchema"] for item in listing["result"]["tools"] if item["name"] == name)
        args = skill_example("chem-orca", name, case="orca_constrained_scan")
        args.update(project_root=str(project))
        assert args["execute"] is False
        jsonschema.validate(args, schema)
        file = project / args["input_path"]
        source = (INPUT + "%geom Constraints { B 0 2 C } end Scan B 0 1 = 0.9, 1.1, 3 end end\n"
                  + "* xyz 0 1\n" + XYZ.split("\n", 2)[2] + "*\n")
        file.write_text(source)
        result = call_mcp_tool(process, name, args, 3)
        assert result["status"] == "planned" and not result["blockers"], result.get("blockers")
        audit = result["input_audit"]
        assert audit["constraints_requested"] and audit["scan_requested"] and audit["scan_point_count"] == 3
        file.write_text(source.replace("B 0 2", "B 0 3"))
        rejected = call_mcp_tool(process, name, args, 4)
        assert "orca_constraint_atom_index_invalid" in rejected["blockers"]
        assert not rejected["can_submit"]
    finally:
        process.stdin.close()
        process.wait(timeout=30)
