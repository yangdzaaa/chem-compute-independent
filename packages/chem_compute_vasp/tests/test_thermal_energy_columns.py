"""A change of units must not silently change a state correction."""

import math

import pytest
from packages.chem_compute_core.tests._mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    start_mcp_server,
)

from .test_calculation_analysis import directory, spec


def test_project_assessment_checks_mode_energy_before_issuing_correction(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    env = {
        "CHEM_COMPUTE_PROJECT_ROOT": str(project),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    }
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        for i, (mev, problem) in enumerate(
            [
                ("1.24", None),
                ("124.00", "frequency_wavenumber_and_mev_disagree"),
                ("-1.24", "nonpositive_or_nonfinite_frequency_energy"),
                ("1.2", None),
            ],
            2,
        ):
            task = f"vib-{i}"
            run = project / "03_计算" / task
            run.mkdir(parents=True)
            directory(run, cycles=7)
            (run / "INCAR").write_text("IBRION=5\nNSW=1\nNFREE=2\n")
            path = run / "OUTCAR"
            path.write_text(
                path.read_text()
                .replace("1 THz 6 2PiTHz", "0.29979246 THz 1.88365157 2PiTHz")
                .replace("1.24 meV", mev + " meV")
            )
            result = call_mcp_tool(
                server,
                "chem_compute_project_vasp_assess",
                dict(
                    project_root=str(project),
                    task_id=task,
                    source_dir=str(run),
                    stage="frequency",
                    scientific_spec=spec(),
                ),
                i,
            )
            if problem:
                assert problem in result["blockers"]
                assert result["thermochemistry"] is None
            else:
                assert result["status"] == "accepted"
                thermal = result["thermochemistry"]
                energy = float(mev) * 1e-3
                kt = 8.617333262145e-5 * 298.15
                expected = 3 * (energy / 2 + kt * math.log(-math.expm1(-energy / kt)))
                assert thermal["correction_term"]["energy_ev"] == pytest.approx(expected, abs=1e-6)
                assert thermal["zero_point_energy_ev"] == pytest.approx(3 * energy / 2)
