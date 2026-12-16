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


def test_periodic_colvar_restart_matches_wrapped_cv_and_rejects_changed_bias(tmp_path):
    import math

    first, second, third = (tmp_path / name for name in ("first", "second", "third"))
    header = "#! FIELDS time phi rbias\n"
    first.write_text(header + "0 -135 0\n1 180 1\n2 135 0\n")
    second.write_text(header + "1 -180 1\n2 -225 0\n3 45 0\n")
    third.write_text(header + "1 540 1\n2 495 0\n3 -315 0\n4 -135 0\n")
    options = dict(
        edges=[-180, -90, 0, 90, 180],
        temperature_k=300,
        period=360,
        cv_unit="deg",
        colvar=dict(
            path=str(first),
            continuations=[str(second), str(third)],
            time_unit="ps",
            cv_unit="deg",
            cv="phi",
            bias="rbias",
            energy_unit="kJ/mol",
        ),
    )
    result = profile(**options)
    assert result["source"]["duplicates_removed"] == 5
    assert result["source"]["samples"] == 5
    assert result["empty_bins"] == [1]
    weight = math.exp(1 / (300 * 0.00831446261815324))
    assert result["probability_mass"] == pytest.approx(
        [(2 + weight) / (4 + weight), 0, 1 / (4 + weight), 1 / (4 + weight)]
    )
    third.write_text(header + "1 540 2\n2 495 0\n3 -315 0\n4 -135 0\n")
    with pytest.raises(ValueError, match="conflicting"):
        profile(**options)


def test_uncached_colvar_rejects_source_changed_while_joining(tmp_path, monkeypatch):
    from chem_compute_md import trajectory_sources

    first, second = (tmp_path / name for name in ("first", "second"))
    header = "#! FIELDS time phi rbias\n"
    first.write_text(header + "0 0.5 0\n1 0.5 0\n")
    second.write_text(header + "1 0.5 0\n2 1.5 0\n")
    parse = trajectory_sources._colvar_segment

    def change_after_parse(spec, path, columns):
        data = parse(spec, path, columns)
        if path == second:
            first.write_text(header + "0 1.5 0\n1 0.5 0\n")
        return data

    monkeypatch.setattr(trajectory_sources, "_colvar_segment", change_after_parse)
    with pytest.raises(ValueError, match="COLVAR changed during read: first"):
        profile(
            [0, 1, 2],
            300,
            colvar=dict(
                path=str(first),
                continuations=[str(second)],
                time_unit="ps",
                cv="phi",
                bias="rbias",
                energy_unit="kJ/mol",
            ),
        )


def test_wham():
    options = dict(edges=[0, 1, 2], temperature_k=300)
    left = dict(center=0.5, k=10, samples=[0.5] * 8 + [1.5])
    right = dict(center=1.5, k=10, samples=[1.5] * 8 + [0.5])
    result = profile(**options, windows=[left, right])
    assert result["pmf_kj_mol"] == pytest.approx([0, 0])
    assert result["neighbor_overlap"] == pytest.approx([2 / 9])
    with pytest.raises(ValueError, match="overlap"):
        profile(**options, windows=[dict(left, samples=[0.5]), dict(right, samples=[1.5])])


def test_wham_uses_connected_support_when_neighbor_is_missing():
    args = dict(edges=[0, 1, 2, 3, 4], temperature_k=300)
    windows = [
        dict(center=0.5, k=1, samples=[0.5, 1.5] * 16),
        dict(center=1.5, k=1, samples=[2.5, 3.5] * 16),
        dict(center=2.5, k=1, samples=[0.5, 2.5] * 16),
    ]
    result = profile(**args, windows=windows)
    assert result["neighbor_overlap"] == [0.0, 0.5]
    assert result["coverage"]["occupied_bins"] == 4
    assert result["coverage"]["connected_windows"] == 3
    assert sum(result["probability_mass"]) == pytest.approx(1)
    with pytest.raises(ValueError, match="overlap below"):
        profile(**args, windows=windows, min_overlap=0.1)


def test_replicate_wham_uses_common_reference_and_equal_replica_weights():
    import math

    rt = 300 * 0.00831446261815324
    k = 2 * rt * math.log(2)
    windows = [
        dict(center=0.5, k=k, samples=[0.5] * 6 + [1.5]),
        dict(center=1.5, k=k, samples=[0.5] * 3 + [1.5] * 2),
        dict(center=0.5, k=k, samples=([0.5] * 2 + [1.5] * 3) * 5),
        dict(center=1.5, k=k, samples=([0.5] + [1.5] * 6) * 10),
    ]
    # The second replica has more samples and the opposite PMF.
    result = profile([0, 1, 2], 300, windows=windows, reference_bin=0, contrast_path_bins=[0, 1])
    delta = rt * math.log(3)
    replicas = result["replica_uncertainty"]
    assert replicas["relative_mean_kj_mol"] == pytest.approx([0, 0], abs=1e-8)
    assert replicas["relative_sem_kj_mol"] == pytest.approx([0, delta])
    assert replicas["relative_ci95_kj_mol"][1] == pytest.approx(
        [-12.706204736 * delta, 12.706204736 * delta]
    )
    contrast = replicas["path_contrast"]
    assert contrast["difference"]["ci95_kj_mol"] == pytest.approx(
        [-12.706204736 * delta, 12.706204736 * delta]
    )
    assert contrast["barrier"]["mean_kj_mol"] == pytest.approx(delta / 2)
    assert result["probability_mass"] != pytest.approx([0.5, 0.5])
    with pytest.raises(ValueError, match="same ordered centers"):
        profile([0, 1, 2], 300, windows=windows[:-1], reference_bin=0)


def test_periodic_replicate_wham_reports_partial_bin_support():
    first = dict(center=-135, k=0.0001, samples=[225, -45, 45, 135])
    second = dict(center=135, k=0.0001, samples=[-225, 45, -135])
    reduced = dict(first, samples=[-135, 45, 135])
    args = dict(
        edges=[-180, -90, 0, 90, 180],
        temperature_k=300,
        period=360,
        cv_unit="deg",
        windows=[first, second, reduced, second],
    )
    result = profile(**args, reference_bin=0)
    assert result["replica_uncertainty"]["contributing_replicas"] == [2, 1, 2, 2]
    assert result["pmf_kj_mol"][1] is not None
    assert result["replica_uncertainty"]["relative_ci95_kj_mol"][1] is None
    with pytest.raises(ValueError, match="replicate 2: reference"):
        profile(**args, reference_bin=1)


def test_periodic_block_wham_matches_exact_two_state_weights_and_diagnoses_block():
    import math

    import numpy as np

    rt = 300 * 0.00831446261815324
    k = 2 * rt * math.log(2) / 90**2
    left = dict(center=-135, k=k, samples=([225] * 6 + [135]) * 2)
    right = dict(center=135, k=k, samples=([-135] * 3 + [-225] * 2) * 2)
    options = dict(
        edges=[-180, -90, 0, 90, 180],
        temperature_k=300,
        period=360,
        cv_unit="deg",
        reference_bin=0,
        blocks=2,
        contrast_path_bins=[0, 3],
    )
    result = profile(**options, windows=[left, right, left, right])
    assert result["probability_mass"] == pytest.approx([0.75, 0, 0, 0.25])
    assert result["path_contrast"]["barrier_kj_mol"] == pytest.approx(rt * math.log(3))
    pymbar = pytest.importorskip("pymbar")
    samples = np.array(left["samples"] + right["samples"])
    centers = np.array([-135, 135])[:, None]
    displacement = (samples - centers + 180) % 360 - 180
    energies = np.vstack((k * displacement**2 / (2 * rt), np.zeros(len(samples))))
    model = pymbar.MBAR(energies, [len(left["samples"]), len(right["samples"]), 0])
    weights = model.weights()[:, -1]
    reference_mass = weights[(samples + 180) % 360 - 180 == -135].sum()
    assert result["probability_mass"][0] == pytest.approx(reference_mass)
    observed = profile(**options, windows=[left, right], estimator="mbar")["state_overlap"]
    pymbar_overlap = model.compute_overlap()
    assert observed["spectral_gap"] == pytest.approx(pymbar_overlap["scalar"].real)
    symmetric_pair = np.sqrt(pymbar_overlap["matrix"][0, 1] * pymbar_overlap["matrix"][1, 0])
    assert observed["neighbor_overlap"] == pytest.approx([symmetric_pair, symmetric_pair])
    first = result["replica_uncertainty"]["replicas"][0]["time_blocks"]
    assert first["relative_ci95_kj_mol"][-1] == pytest.approx([rt * math.log(3)] * 2)
    assert first["path_contrast"]["barrier"]["ci95_kj_mol"] == pytest.approx([rt * math.log(3)] * 2)
    samples4 = [dict(row, samples=row["samples"] * 2) for row in (left, right)]
    boot_args = options | dict(blocks=4, contrast_bootstrap={"draws": 32, "seed": 361})
    resampled = profile(windows=samples4, **boot_args)["path_contrast"]["bootstrap"]
    assert resampled["failed_draws"] == 0
    assert resampled["barrier"]["ci95_kj_mol"] == pytest.approx([rt * math.log(3)] * 2)
    with_gap = profile(windows=samples4, **(boot_args | dict(contrast_path_bins=[0, 1, 2, 3])))
    gap_contrast = with_gap["path_contrast"]["bootstrap"]
    assert gap_contrast["barrier"] == {"ci95_kj_mol": None, "contributing_draws": 0}
    assert gap_contrast["difference"]["ci95_kj_mol"] == pytest.approx([rt * math.log(3)] * 2)
    empty_path = profile(
        **(options | dict(contrast_path_bins=[0, 1, 2, 3])), windows=[left, right, left, right]
    )
    assert empty_path["path_contrast"]["barrier_kj_mol"] is None
    assert empty_path["path_contrast"]["difference_kj_mol"] == pytest.approx(rt * math.log(3))
    assert (
        empty_path["replica_uncertainty"]["path_contrast"]["barrier"]["contributing_estimates"] == 0
    )
    left_bad = dict(left, samples=[225] * 7 + [225] * 5 + [135] * 2)
    right_bad = dict(right, samples=[135] * 5 + [-135] * 5)
    with pytest.raises(ValueError, match="replicate 2 block 1: disconnected"):
        profile(**options, windows=[left, right, left_bad, right_bad])


def test_colvar_effective_samples_for_wrapped_correlated_trace(tmp_path):
    import math

    first = tmp_path / "COLVAR"
    series = [179 + math.sin(i / 10) * 8 for i in range(192)]
    first.write_text(
        "#! FIELDS time phi rbias\n"
        + "".join(f"{i} {(value + 180) % 360 - 180:.12g} 0\n" for i, value in enumerate(series))
    )
    source = dict(
        path=str(first),
        cv="phi",
        bias="rbias",
        cv_unit="deg",
        time_unit="ps",
        energy_unit="kJ/mol",
    )
    result = profile(
        [-180, 0, 180],
        300,
        colvar=source,
        period=360,
        contrast_path_bins=[0, 1],
        blocks=4,
        reference_bin=0,
    )
    assert result["weight_ess"] == pytest.approx(192)
    assert 1 < result["source"]["effective_samples"] < 96
    assert result["path_contrast"]["time_blocks"]["difference"]["ci95_kj_mol"] == pytest.approx(
        result["relative_ci95_kj_mol"][1]
    )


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
