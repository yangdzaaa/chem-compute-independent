import numpy as np
import pytest
from chem_compute_md.interface import analyze_frames


def cell_case():
    cells = np.array([[[a, 0, 0], [1, 2, 0], [0.2, 0.4, 3]] for a in (2, 3, 2, 3)])
    uvw = np.array([[[0, 0, 0.95], [0.25, 0, 0.05], [0.25, 0, 0.15]]] * 4)
    return dict(
        times_ps=[0, 1, 2, 3],
        boxes_nm=cells,
        xyz_nm=uvw @ cells,
        surface=[0],
        carbon=[1],
        nitrogen=[2],
        edges_nm=[0, 0.45, 0.9],
        block_frames=2,
        orientation=[[1, 2]],
        max_lag_frames=2,
    )


def test_rotating_basis_and_affine_scaling():
    data = cell_case()
    rotation = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    for k in ("xyz_nm", "boxes_nm"):
        data[k] = data[k] @ rotation
    result = analyze_frames(**data)
    assert result["C"]["mol_L"][0] == pytest.approx((1 / 4 + 1 / 6) / 2 / 0.45 / 0.602214076)
    assert result["orientation_cos_normal"][0] == pytest.approx(3 / np.sqrt(9.2))
    assert max(result["nonaffine_msd_nm2"]) < 1e-20
    assert result["lab_msd_nm2"][1] == pytest.approx(0.25**2)
    assert "mobile_msd_nm2" not in result


def test_crossing_and_mic():
    from chem_compute_md.interface import _vectors
    from MDAnalysis.lib.distances import minimize_vectors

    data = cell_case()
    cell = data["boxes_nm"][0]
    vector = np.array([[0.49, 0.49, 0]]) @ cell
    expected = minimize_vectors(
        vector, np.array([2, np.sqrt(5), 3, 90, 90, np.degrees(np.arctan2(2, 1))])
    )
    assert _vectors(vector, cell) == pytest.approx(expected, abs=1e-6)
    data["xyz_nm"][:, 1, 0] = np.array([0.9, 0.0, 0.1, 0.2]) * data["boxes_nm"][:, 0, 0] + 0.01
    result = analyze_frames(**data)
    assert result["C"]["lateral_msd_nm2"][1] == pytest.approx((0.3**2 + 0.2**2 + 0.3**2) / 3)
