"""Periodic CV support, block uncertainty and restart identity on two-dimensional PMFs."""

import numpy as np
import pytest
from chem_compute_md.bias_surface import surface_profile

PHI = dict(name="phi", unit="deg", period=360, edges=[-180, 0, 180])
Z = dict(name="z", unit="nm", edges=[0, 1, 3])
AXES = [PHI, Z]
SAMPLES = [[180, 0.5], [120, 1.5], [-180, 0.5], [480, 1.5]]
BIAS = dict(samples=SAMPLES, rbias_kj_mol=[0] * 4)
BASE = dict(axes=AXES, reweight=BIAS)
WIN = dict(center=[-135, 0.5], k=[0.001, 4], samples=SAMPLES)


def test_periodic_endpoint_and_cell_area_survive_uniform_time_blocks():
    result = surface_profile(dict(BASE, reference_cell=[0, 0]), 300, blocks=2)
    np.testing.assert_allclose(result["probability_mass"], [[0.5, 0], [0, 0.5]])
    delta = 300 * 0.00831446261815324 * np.log(2)
    assert result["relative_pmf_kj_mol"][1][1] == pytest.approx(delta)
    ci = result["block_uncertainty"]["relative_ci95_kj_mol"]
    np.testing.assert_allclose(ci[1][1], [delta, delta])
    assert ci[0][1] is None and result["weight_ess"] == pytest.approx(4)
    assert not result["scientific_qualification_passed"]
    assert SAMPLES[0][0] == 180 and SAMPLES[3][0] == 480


@pytest.mark.parametrize(
    "axes,error",
    [
        ([Z, Z], "distinct"),
        ([PHI, dict(Z, edges=[1, 1])], "strictly increasing"),
        ([dict(PHI, period=180), Z], "span exactly"),
        ([dict(PHI, edges=np.linspace(-180, 180, 66)), dict(Z, edges=range(66))], "4096"),
    ],
)
def test_grid_aliases_and_invalid_areas(axes, error):
    with pytest.raises(ValueError, match=error):
        surface_profile(dict(BASE, axes=axes), 300)


@pytest.mark.parametrize(
    "changes,error",
    [
        (dict(samples=[[0, float("nan")]]), "finite pairs"),
        (dict(samples=[[0, -0.1]]), "outside"),
        (dict(rbias_kj_mol=[0.5, 0.4]), "one finite rbias"),
        (dict(temperature_k=299), "temperature mismatch"),
        (dict(colvar={}), "COLVAR or paired"),
    ],
)
def test_unsupported_reweighting_inputs(changes, error):
    with pytest.raises(ValueError, match=error):
        surface_profile(dict(BASE, reweight=BIAS | changes), 300)


def test_surface_uncertainty_needs_reference_in_every_block():
    req = dict(BASE, reference_cell=[0, 0])
    with pytest.raises(ValueError, match="equal blocks"):
        surface_profile(req, 300, blocks=3)
    with pytest.raises(ValueError, match="occupied"):
        surface_profile(dict(req, reference_cell=[0, 1]), 300, blocks=2)
    reordered = dict(BIAS, samples=[SAMPLES[i] for i in [0, 2, 1, 3]])
    with pytest.raises(ValueError, match="block 2: reference cell missing"):
        surface_profile(dict(req, reweight=reordered), 300, blocks=2)
    with pytest.raises(ValueError, match="time selection"):
        surface_profile(req, 300, time_range_ps=[0, 3])


def test_surface_colvar_cannot_reuse_another_windows_segment(tmp_path):
    path = tmp_path / "window.colvar"
    path.write_text("#! FIELDS time phi z\n0 180 0.1\n1 120 1.5\n2 -180 0.5\n3 120 1.5\n")
    spec = dict(colvar=dict(path=str(path), time_unit="ps"), center=WIN["center"], k=WIN["k"])
    req = dict(axes=AXES, windows=[spec, dict(spec, center=[135, 1.5])])
    with pytest.raises(ValueError, match="explicit equilibrated"):
        surface_profile(req, 300)
    with pytest.raises(ValueError, match="reused COLVAR"):
        surface_profile(req, 300, time_range_ps=[0, 3])
    with pytest.raises(ValueError, match="rbias only"):
        surface_profile(
            dict(BASE, reweight=dict(spec, rbias_kj_mol=[0] * 4)), 300, time_range_ps=[0, 3]
        )


@pytest.mark.parametrize(
    "other,error",
    [
        (WIN, "distinct finite centers"),
        (dict(WIN, center=[180, 1.5]), "half-open"),
        (dict(WIN, center=[120, 1.5], k=[0, 2]), "positive k"),
    ],
)
def test_disallow_degenerate_and_periodic_alias_centers(other, error):
    with pytest.raises(ValueError, match=error):
        surface_profile(dict(axes=AXES, windows=[WIN, other]), 300)
