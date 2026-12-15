import pytest
from chem_compute_md.bias import profile


def test_wham():
    options = dict(edges=[0, 1, 2], temperature_k=300)
    left = dict(center=0.5, k=10, samples=[0.5] * 8 + [1.5])
    right = dict(center=1.5, k=10, samples=[1.5] * 8 + [0.5])
    result = profile(**options, windows=[left, right])
    assert result["pmf_kj_mol"] == pytest.approx([0, 0])
    assert result["neighbor_overlap"] == pytest.approx([2 / 9])
    with pytest.raises(ValueError, match="overlap"):
        profile(**options, windows=[dict(left, samples=[0.5]), dict(right, samples=[1.5])])


def test_meta():
    result = profile(
        edges=[0, 1, 2, 3],
        temperature_k=300,
        metadynamics=dict(samples=[0.5, 1.5], rbias_kj_mol=[1, 3]),
    )
    assert result["pmf_kj_mol"] == [pytest.approx(2), 0, None]
    assert 1 < result["weight_ess"] < 2


def test_pmf_uncertainty_uses_common_reference():
    result = profile(
        edges=[0, 1, 2, 3],
        temperature_k=300,
        blocks=2,
        reference_bin=0,
        metadynamics=dict(samples=[0.5, 1.5, 0.5, 1.5], rbias_kj_mol=[1, 3, 3, 1]),
    )
    assert result["relative_sem_kj_mol"] == [0, pytest.approx(2), None]
    with pytest.raises(ValueError, match="reference"):
        profile(
            edges=[0, 1, 2],
            temperature_k=300,
            blocks=2,
            reference_bin=0,
            metadynamics=dict(samples=[0.5, 1.5], rbias_kj_mol=[1, 3]),
        )
