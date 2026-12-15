import pytest
from _mcp_router_helpers import load_mcp_module


def test_band_evidence():
    from chem_compute_vasp.electronic_bands import edges

    k = [[0, 0, 0], [0.5, 0, 0]]
    a = [[[-1, 1], [2, 0]], [[-2, 1], [1, 0]]]
    result = edges(a, k, 0)
    assert result["type"] == "indirect" and result["gap_ev"] == 2
    assert result["minimum_direct_ev"] == 3
    assert edges(a, [[0, 0, 0], [1, 0, 0]], 0)["type"] == "direct"
    a[1][0][1] = 0.6
    assert edges(a, k, 0)["gap_ev"] is None
    a[1][0] = [0.3, 0]
    assert edges(a, k, 0)["type"] == "metal"
    assert edges(a, k, None)["type"] == "unknown"


def test_followup_preserves_spin_and_path():
    from types import SimpleNamespace

    from chem_compute_vasp.electronic_bands import preview
    from pymatgen.core import Lattice, Structure

    run = SimpleNamespace(
        incar={"ISPIN": 2, "LSORBIT": True, "EDIFFG": -0.02},
        parameters={"NSW": 0, "ICHARG": 2},
        converged_ionic=True,
        converged_electronic=True,
        final_structure=Structure(Lattice.cubic(3), ["Fe"], [[0, 0, 0]]),
    )
    path = "line\n10\nLine-mode\nReciprocal\n0 0 0 ! G\n0.5 0 0 ! X\n"
    result = preview(run, dict(target="bands", kpath=path))
    assert "LSORBIT = True" in result["inputs"]["INCAR"]
    assert "ICHARG = 11" in result["inputs"]["INCAR"]
    assert "EDIFFG" not in result["inputs"]["INCAR"]
    run.converged_electronic = False
    assert preview(run, dict(target="dos", mesh=[4, 4, 1], nedos=500))["inputs"] is None


def test_wannier_timing_is_not_spread(tmp_path):
    module = load_mcp_module("servers.electronic_post")
    (tmp_path / "wannier90.win").write_text("num_wann = 2")
    (tmp_path / "wannier90.wout").write_text("Omega Total = 3.5\nTotal time 999.2\n")
    assert module.wannier90_postprocess_check(dict(workdir=str(tmp_path)))["summary"][
        "total_spread"
    ] == pytest.approx(3.5)
