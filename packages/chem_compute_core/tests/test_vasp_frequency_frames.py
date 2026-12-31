"""The displaced force table is not the reference geometry for a Hessian."""

import pytest
from _mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    start_mcp_server,
    write_minimal_vasp_input_set,
)
from test_vasp_axial_handoff import AXIAL


def test_frequency_frame_conflicts_across_receipt_acceptance_and_thermal_readback(tmp_path):
    write_minimal_vasp_input_set(tmp_path)
    poscar = AXIAL.replace("Fe", "H")
    (tmp_path / "POSCAR").write_text(poscar)
    (tmp_path / "INCAR").write_text("ENCUT=400\nEDIFF=1E-6\nIBRION=5\nNSW=1\nPOTIM=.015\nNFREE=2\n")
    (tmp_path / "runbook.md").write_text("method_profile: phonon\n")
    (tmp_path / "OSZICAR").write_text("1 F= -1.0 E0= -1.0\n")
    ref = (
        "direct lattice vectors     reciprocal lattice vectors\n3 0 0\n1 3 0\n1 0 3\n"
        "position of ions in fractional coordinates (direct lattice)\n0 0 0\n0.25 0.25 0.25\n\n"
    )
    with start_mcp_server(
        "compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}
    ) as server:
        initialize_mcp(server)

        def run(i, tool, **opts):
            payload = dict(server="vasp", tool=tool, arguments=dict(workdir=str(tmp_path), **opts))
            response = call_mcp_tool(server, "chem_compute_call_tool", payload, i)
            assert response.get("result"), response
            return response["result"]

        for i, (header, reason) in enumerate(
            [
                (
                    ref.replace("0.25 0.25 0.25", "0.5 0.25 0.25"),
                    "frequency_parent_executed_positions_mismatch",
                ),
                (ref.replace("3 0 0", "3.2 0 0"), "frequency_parent_executed_lattice_mismatch"),
                (ref.replace("0.25 0.25 0.25", "1.25 0.25 0.25"), None),
                ("", None),
            ],
            1,
        ):
            (tmp_path / "OUTCAR").write_text(
                " IBRION = 5\n"
                + header
                + "Iteration 1( 1)\naborting loop because EDIFF is reached\n"
                "POSITION TOTAL-FORCE (eV/Angst)\n--------\n"
                "0 0 0 0 0 0\n1.265 0.75 0.75 0.03 0 0\n--------\n"
                "1 f = 3 THz 100 cm-1 12.4 meV\nGeneral timing and accounting informations\n"
            )
            parsed = run(
                i * 4,
                "vasp_parse_phonon",
                expected_mode_count=1,
                temperature_k=298.15,
                transition_state=False,
            )
            assert parsed["frequency_count"] == 1
            family = run(
                i * 4 + 1,
                "vasp_task_family_check",
                task_family="frequency",
                mode="acceptance",
                expected_frequency_modes=1,
                temperature_k=298.15,
            )
            review = run(
                i * 4 + 2,
                "vasp_acceptance_check",
                task_type="frequency",
                expected_frequency_modes=1,
                allowed_imaginary_mode_count=0,
            )["frequency_review"]
            assert review["displacement_review"]["requested_components"] == 1
            if reason:
                assert reason in parsed["state_mode_review"]["blockers"]
                assert parsed["harmonic_thermochemistry"]["reason"] == reason
                assert reason in family["blockers"] and "thermochemistry" not in family["details"]
                assert reason in review["blockers"]
                counts = run(
                    i * 4 + 3, "vasp_parse_phonon", expected_mode_count=1, transition_state=False
                )
                assert reason in counts["state_mode_review"]["blockers"]
            else:
                assert parsed["state_mode_review"]["status"] == "counts_match"
                assert review["status"] == "pass"
                for terms in (
                    parsed["harmonic_thermochemistry"],
                    family["details"]["thermochemistry"],
                ):
                    assert terms["zero_point_energy_ev"] == pytest.approx(0.0062)
