import numpy as np
import pytest
from chem_compute_md.interface import analyze_frames


@pytest.mark.parametrize("shear", [0, 0.45])
def test_tiled_rdf(shear):
    from itertools import product

    from chem_compute_md.interface import _vectors
    from chem_compute_md.online import pair_counts

    rng = np.random.default_rng(24)
    cells = np.array([[[2, 0, 0], [shear, 2.1, 0], [0, shear, h]] for h in [2.0, 2.2]])
    xyz = rng.random((2, 366, 3)) @ cells
    c, n = list(range(180)), list(range(180, 366))
    edges = [0, 0.15, 0.3, 0.45, 0.6]
    observed = pair_counts(xyz, cells, c, n, edges, _vectors)
    expected = np.zeros(4)
    for frame, cell in zip(xyz, cells, strict=True):
        delta = frame[c, None] - frame[None, n]
        nearest = np.full(delta.shape[:2], np.inf)
        for shift in product((-1, 0, 1), repeat=3):
            nearest = np.minimum(nearest, np.linalg.norm(delta + shift @ cell, axis=-1))
        expected += np.histogram(nearest, edges)[0]
    np.testing.assert_array_equal(observed, expected)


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


def test_elapsed_coordination_uses_pair_and_center_exposure():
    cells = np.array([[[2, 0, 0], [0.4, b, 0], [0.7, 0, 2]] for b in [2, 2, 3, 3]])
    x = np.tile([[0.0, 0, 0], [1.95, 0, 0.1], [0.75, 0, 2.15]], (4, 1, 1))
    x[1, 2, 0] += 0.5
    result = analyze_frames(
        xyz_nm=x,
        boxes_nm=cells,
        times_ps=[0, 1, 4, 5],
        surface=[0],
        carbon=[1],
        nitrogen=[2],
        edges_nm=[0, 0.3, 0.6],
        block_frames=2,
        sampling_tick_ps=1,
        max_interval_ps=3,
        layer_rdf_edges_nm=[0, 0.2],
    )["layer_CN"]
    assert result["coordination"] == [[0.75], [None]]
    assert result["time_coordination"] == [[0.4], [None]]
    assert result["time_center_exposure_ps"] == [5, 0]
    assert result["time_rdf"][0] == pytest.approx([2 / ((4 / 4 + 1 / 6) * np.pi * 0.04)])
