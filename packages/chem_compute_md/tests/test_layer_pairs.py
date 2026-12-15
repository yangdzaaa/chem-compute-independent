import numpy as np
import pytest
from chem_compute_md.interface import analyze_frames


def test_lateral_images_and_area():
    cells = np.array([[[2, 0, 0], [0.4, b, 0], [0.7, 0, 2]] for b in [2, 2, 3, 3]])
    x = np.tile([[0.0, 0, 0], [1.95, 0, 0.1], [0.75, 0, 2.15]], (4, 1, 1))
    args = dict(
        xyz_nm=x,
        boxes_nm=cells,
        times_ps=[0, 1, 2, 3],
        surface=[0],
        carbon=[1],
        nitrogen=[2],
        edges_nm=[0, 0.3, 0.6],
        block_frames=2,
    )
    result = analyze_frames(**args, layer_rdf_edges_nm=[0, 0.2, 0.5])["layer_CN"]
    assert result["coordination"] == [[1, 1], [None, None]]
    assert result["rdf"][0][0] == pytest.approx(4 / ((2 / 4 + 2 / 6) * np.pi * 0.04))
    assert result["rdf_block_sem"][0][0] == pytest.approx(1 / (np.pi * 0.04))
    assert result["rdf"][1] == [None, None]
    thin = analyze_frames(**args, layer_rdf_edges_nm=[0, 0.2, 0.5], layer_geometry="slab")[
        "layer_CN"
    ]
    ball = 4 * np.pi * 0.2**3 / 3
    cap = np.pi * 0.1**2 * (0.2 - 0.1 / 3)
    assert thin["rdf"][0][0] == pytest.approx(4 * 0.3 / ((2 / 4 + 2 / 6) * (ball - cap)))
    assert thin["coordination"][0] == [1, 1]
    with pytest.raises(ValueError):
        analyze_frames(**args, layer_rdf_edges_nm=[0, 1.2])
