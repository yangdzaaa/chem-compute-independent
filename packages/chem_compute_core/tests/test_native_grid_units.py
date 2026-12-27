"""Quantitative CUBE readback and ordered native orbital handoff."""

import os

import numpy as np
import pytest
from ase.units import Bohr
from chem_compute_core.scalar_analysis import integrate
from test_ester_excitation_identity import MOLDEN
from test_ester_native_handoff import _example
from test_plot_analysis_protocol import ANALYSIS
from test_plot_analysis_protocol import router as router


def test_density_volume_and_amplitude_are_distinct():
    grid = dict(
        dimensions=[2, 2, 2],
        step_vectors=(np.array([[1, 1, 0], [0, 1, 0], [0, 0, -1]]) * Bohr).tolist(),
        origin=[0, 0, 0],
        values=[0.5, -0.5, 0, 0, 0, 0, 0, 0],
    )
    density = integrate(dict(grid, unit="e/bohr^3"), bounds=[[0, 0, -0.1], [0.1] * 3])
    assert density["selected_points"] == 1
    assert density["integral"] == pytest.approx(0.5 * Bohr**3)
    assert density["integral_e"] == pytest.approx(0.5)
    assert "squared_norm" not in density
    amplitude = integrate(dict(grid, unit="bohr^-3/2"))
    assert amplitude["integral"] == pytest.approx(0)
    assert amplitude["squared_norm"] == pytest.approx(0.5)
    assert "integral_e" not in amplitude
    assert "integral_e" not in integrate(dict(grid, unit="a.u."))
    with pytest.raises(ValueError, match="full_grid"):
        integrate(dict(grid, unit="e/bohr^3", source_dimensions=[3] * 3))


@pytest.mark.skipif(not os.getenv("CHEM_COMPUTE_MULTIWFN_EXECUTABLE"), reason="needs local Multiwfn")
def test_selected_orbitals_keep_order_values_and_source(router):
    project, invoke = router
    (project / "h2.molden").write_text(MOLDEN)
    request = _example("native_orbital")
    ids = ["restricted:2", "restricted:1"]
    request["parameters"]["orbital_ids"] = ids
    result = invoke(ANALYSIS, **request)
    assert result["status"] == "ok", result
    rows = result["result"]["result"]
    assert [row["orbital"]["id"] for row in rows] == ids
    cubes = [a for a in result["result"]["artifacts"] if a["path"].endswith(".cube")]
    assert len(cubes) == 2
    assert len({c["sha256"] for c in cubes}) == 2
    for row in rows:
        key = row["orbital"]["id"]
        cube = next(c for c in cubes if key.replace(":", "_") in c["path"])
        assert key in (project / cube["path"]).read_text().splitlines()[0]
        readback = invoke(
            ANALYSIS, operation="integrate", field_path=cube["path"], scalar_unit="bohr^-3/2"
        )["result"]
        assert readback["source_sha256"] == cube["sha256"]
        values = np.array(row["values"]).ravel()
        assert readback["squared_norm"] == pytest.approx(values @ values * 0.5**3)
    for invalid in ([], ids[:1] * 2, ["restricted:1", "restricted:12"]):
        request["parameters"]["orbital_ids"] = invalid
        assert invoke(ANALYSIS, **request)["status"] == "blocked"
