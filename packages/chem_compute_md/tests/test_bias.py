import pytest
from chem_compute_md.bias import profile


def test_wham_known_occupations_and_block_overlap():
    import math

    rt = 300 * 0.00831446261815324
    k = 2 * rt * math.log(2)
    args = dict(edges=[0, 1, 2], temperature_k=300, blocks=2, reference_bin=0)
    # Bias halves occupation at the opposite center. Unbiased ratio is 3:1.
    left = dict(center=0.5, k=k, samples=([0.5] * 6 + [1.5]) * 2)
    right = dict(center=1.5, k=k, samples=([0.5] * 3 + [1.5] * 2) * 2)
    pmf = profile(**args, windows=[left, right])
    assert pmf["probability_mass"] == pytest.approx([0.75, 0.25])
    assert pmf["relative_ci95_kj_mol"][1] == pytest.approx([rt * math.log(3)] * 2)
    left["samples"] = [0.5] * 9 + [1.5] + [1.5] * 9 + [0.5]
    right["samples"] = [1.5] * 9 + [0.5] + [0.5] * 9 + [1.5]
    with pytest.raises(ValueError, match="overlap"):
        profile(**args, windows=[left, right], min_overlap=0.5)


@pytest.mark.parametrize("rows", ["1 2 9\n2 3 1", "3 2 1\n4 3 1", "0 1 1\n1 2 1"])
def test_invalid_restart(tmp_path, rows):
    head = "#! FIELDS time cv rbias\n"
    first = tmp_path / "first"
    first.write_text(head + "0 1 1\n1 2 1")
    second = tmp_path / "second"
    second.write_text(head + rows)
    with pytest.raises(ValueError, match="COLVAR"):
        profile(
            [0, 2, 4],
            300,
            colvar=dict(
                path=str(first),
                continuations=[str(second)],
                time_unit="ps",
                cv_unit="nm",
                energy_unit="kJ/mol",
                cv="cv",
                bias="rbias",
            ),
        )


def test_periodic_bias():
    args = dict(edges=[-180, -90, 0, 90, 180], temperature_k=300, period=360, cv_unit="deg")
    result = profile(
        **args, metadynamics=dict(samples=[180, -180, 135, -225], rbias_kj_mol=[0] * 4)
    )
    assert result["probability_mass"] == pytest.approx([0.5, 0, 0, 0.5])
    assert result["empty_bins"] == [1, 2]
    windows = [
        dict(center=c, k=0.0001, samples=[c - 90, c, c + 90], temperature_k=300, cv_unit="deg")
        for c in [-135, -45, 45, 135]
    ]
    result = profile(**args, windows=windows)
    assert result["probability_mass"] == pytest.approx([0.25] * 4)
    assert len(result["neighbor_overlap"]) == 4
    windows[1]["temperature_k"] = 350
    with pytest.raises(ValueError, match="temperature"):
        profile(**args, windows=windows)
    with pytest.raises(ValueError, match="period"):
        profile(**(args | dict(period=180)), windows=windows)


def test_colvar_interval_after_unit_conversion(tmp_path):
    path = tmp_path / "COLVAR"
    path.write_text("#! FIELDS time d rbias\n1000 .5 0\n2000 1.5 0\n")
    source = dict(
        path=str(path), cv="d", bias="rbias", cv_unit="nm", time_unit="fs", energy_unit="kJ/mol"
    )
    assert profile([0, 1, 2], 300, colvar=source, time_range_ps=[1, 2])["probability_mass"] == [
        0.5,
        0.5,
    ]
    with pytest.raises(ValueError, match="requested time range"):
        profile([0, 1, 2], 300, colvar=source, time_range_ps=[0, 2])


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
