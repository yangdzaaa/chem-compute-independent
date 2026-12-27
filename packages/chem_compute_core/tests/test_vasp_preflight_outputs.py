"""A postprocessing artifact cannot be required before the calculation."""

import pytest
from _mcp_router_helpers import load_mcp_module


@pytest.mark.parametrize("family", ["phonon", "dos_band"])
def test_preflight_does_not_demand_future_outputs(tmp_path, family):
    audit = load_mcp_module("servers.vasp_audit")
    compute = load_mcp_module("servers.vasp_compute_audit")
    names = ["vasprun.xml", "EIGENVAL", "FORCE_CONSTANTS"]
    context = dict(family=family, workdir=tmp_path, files={
        name: {"exists": False, "path": str(tmp_path / name)} for name in names
    })
    for stage in ("preflight", "postprocess", "acceptance"):
        findings = []
        audit.check_postprocess_readiness({**context, "stage": stage}, findings)
        assert [f["risk"] for f in findings] == ([] if stage == "preflight" else ["BLOCK"])
    plan = load_mcp_module("servers.vasp_output_routes").build_postprocess_route(tmp_path, family)
    assert compute.postprocess_status_to_risk(plan) == "BLOCK"
    assert compute.postprocess_status_to_risk(plan, future_outputs=True) == "REVIEW"


def test_zero_displacement_mode_cannot_be_accepted_as_a_minimum(tmp_path):
    from _mcp_test_helpers import import_vasp_server, write_minimal_vasp_input_set

    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text("ENCUT=350\nEDIFF=1E-8\nIBRION=5\nNSW=1\nNFREE=2\n")
    out = tmp_path / "OUTCAR"
    out.write_text(
        "Iteration 1( 1)\naborting loop because EDIFF is reached\n"
        "free energy TOTEN = -10.223 eV\n"
        "1 f = 0 THz 0.000000 cm-1 0.000000 meV\n"
        "General timing and accounting informations for this job:\n"
    )
    args = dict(workdir=str(tmp_path), task_family="frequency", mode="acceptance", expected_frequency_modes=1)
    check = import_vasp_server().vasp_task_family_check
    row = check(args)
    assert "zero_frequency_requires_explicit_method" in row["blockers"]
    assert row["details"]["energy_ev"] is None
    assert row["details"]["diagnostic_last_cycle_toten_ev"] == -10.223
    out.write_text(out.read_text().replace("0.000000 cm-1 0.000000", "50.000000 cm-1 6.200000"))
    assert not check(args)["blockers"]
