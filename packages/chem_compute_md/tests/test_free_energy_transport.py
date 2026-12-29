import asyncio

import numpy as np
import pytest


def test_alchemical_estimators_have_crosschecks_and_reject_bad_overlap():
    from chem_compute_md.free_energy import estimate, mbar_delta

    forward = [1.0] * 16
    reverse = [-1.0] * 16
    result = estimate(
        dict(
            method="bar",
            temperature_k=300,
            forward_delta_u_kj_mol=forward,
            reverse_delta_u_kj_mol=reverse,
            blocks=4,
        )
    )
    assert result["delta_kj_mol"] == pytest.approx(1)
    assert result["fep_crosscheck_kj_mol"]["forward"] == pytest.approx(1)
    assert result["hysteresis_kj_mol"] == pytest.approx(0)
    assert result["cycle_closure_kj_mol"] == pytest.approx(0)
    assert result["cycle_closure_diagnostic"]["status"] == "descriptive"
    assert result["uncertainty"]["ci95_kj_mol"] == pytest.approx([1, 1])
    ti = estimate(
        dict(
            method="ti",
            temperature_k=300,
            **{"lambda": [0, 0.25, 0.5, 0.75, 1], "dudlambda_kj_mol": [0, 2, 4, 6, 8]},
        )
    )
    assert ti["delta_kj_mol"] == pytest.approx(4)
    with pytest.raises(ValueError, match="overlap"):
        estimate(
            dict(
                method="bar",
                temperature_k=300,
                forward_delta_u_kj_mol=[100] * 16,
                reverse_delta_u_kj_mol=[100] * 16,
            )
        )
    reduced = np.zeros((3, 32), dtype=float)
    reduced[0, 16:] = 1
    reduced[1, :16] = 1
    mbar = mbar_delta(
        dict(temperature_k=300, reduced_potentials=reduced.tolist(), sample_counts=[16, 16])
    )
    assert mbar["method"] == "mbar"
    assert np.asarray(mbar["free_energy_differences_kj_mol"]).shape == (3, 3)
    assert np.asarray(mbar["uncertainty_kj_mol"]).shape == (3, 3)
    assert mbar["overlap"][0][1] > 0


def test_forward_reference_and_unequal_sample_counts():
    from chem_compute_md.free_energy import estimate

    spec = dict(temperature_k=300, reverse_delta_u_kj_mol=[-2.0] * 8)
    assert estimate(dict(spec, method="fep_reverse", blocks=2))["delta_kj_mol"] == pytest.approx(2)
    result = estimate(dict(spec, method="bar", forward_delta_u_kj_mol=[2.0] * 16))
    assert list(result["fep_crosscheck_kj_mol"].values()) == pytest.approx([2.0] * 3)
    from pymbar.other_estimators import bar, bar_overlap

    forward = np.linspace(-1, 3, 30)
    reverse = np.linspace(-2, 1, 12)
    rt = 2.494338785445972
    expected = rt * bar(forward / rt, reverse / rt, compute_uncertainty=False)["Delta_f"]
    observed = estimate(
        dict(
            method="bar",
            temperature_k=300,
            forward_delta_u_kj_mol=forward,
            reverse_delta_u_kj_mol=reverse,
        )
    )
    assert observed["delta_kj_mol"] == pytest.approx(expected)
    assert observed["bar_overlap"]["two_state_overlap"] == pytest.approx(
        bar_overlap(forward / rt, reverse / rt)
    )
    assert observed["cycle_closure_kj_mol"] == pytest.approx(
        observed["fep_crosscheck_kj_mol"]["forward"]
        - observed["fep_crosscheck_kj_mol"]["reverse"]
    )
    weights = np.exp(-forward / rt)
    normalized = weights / weights.sum()
    assert observed["work_weight_diagnostics"]["forward"] == pytest.approx(
        dict(
            weight_effective_sample_count=1 / (normalized**2).sum(),
            max_normalized_weight=normalized.max(),
        )
    )
    with pytest.raises(ValueError, match="TI"):
        estimate(
            {
                "method": "ti",
                "temperature_k": 300,
                "blocks": 2,
                "lambda": [0, 0.25, 0.5, 1],
                "dudlambda_kj_mol": [1] * 4,
            }
        )


def test_mbar_converts_reduced_energy_to_kj_per_mole():
    from chem_compute_md.free_energy import mbar_delta

    out = mbar_delta(
        dict(
            temperature_k=300, reduced_potentials=[[0] * 8, [1] * 8, [2] * 8], sample_counts=[4, 4]
        )
    )
    assert out["free_energy_differences_kj_mol"][0][1] == pytest.approx(2.4943387854)
    sampled = mbar_delta(
        dict(
            temperature_k=300,
            reduced_potentials=[[0] * 8, [1] * 8],
            sample_counts=[4, 4],
        )
    )
    assert sampled["target_state_indices"] == []
    assert sampled["free_energy_differences_kj_mol"][0][1] == pytest.approx(2.4943387854)
    constant = mbar_delta(
        dict(
            temperature_k=300,
            reduced_potentials=[[0] * 8, [7] * 8],
            sample_counts=[4, 4],
        )
    )
    assert constant["overlap_diagnostics"]["identifiability"] == "connected"
    assert constant["overlap_diagnostics"]["threshold_source"] == "floating_point_floor"
    assert constant["overlap_diagnostics"]["requested_threshold"] is None
    near_neighbor = mbar_delta(
        dict(
            temperature_k=300,
            reduced_potentials=[[0, 0, 0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0, 0, 0]],
            sample_counts=[4, 4],
            minimum_sampled_overlap=1e-12,
        )
    )
    assert near_neighbor["overlap_diagnostics"]["threshold_source"] == "explicit"
    assert near_neighbor["overlap_diagnostics"]["requested_threshold"] == pytest.approx(1e-12)
    with pytest.raises(ValueError, match="numerically disconnected"):
        mbar_delta(
            dict(
                temperature_k=300,
                reduced_potentials=[
                    [0, 0, 0, 0, 50, 50, 50, 50],
                    [50, 50, 50, 50, 0, 0, 0, 0],
                ],
                sample_counts=[4, 4],
            )
        )


def test_ti_equal_duration_blocks_weight_irregular_samples():
    from chem_compute_md.free_energy import estimate

    result = estimate(
        dict(
            method="ti",
            temperature_k=300,
            blocks=2,
            ti_windows=[
                {
                    "lambda": 1,
                    "time_ps": [4, 4.5, 5.5, 6.5, 8],
                    "dudlambda_kj_mol": [3, 3, 3, 3, 3],
                },
                {
                    "lambda": 0,
                    "time_ps": [10, 10.25, 11.5, 13, 14],
                    "dudlambda_kj_mol": [0, 0.25, 1.5, 3, 4],
                },
                {"lambda": 0.25, "time_ps": [0, 1, 3, 4, 6], "dudlambda_kj_mol": [0, 1, 3, 4, 6]},
            ],
        )
    )
    uncertainty = result["uncertainty"]
    assert result["delta_kj_mol"] == pytest.approx(2.875)
    assert uncertainty["mean_dudlambda"] == pytest.approx([2, 3, 3])
    assert uncertainty["windows"][0]["block_means_kj_mol"] == pytest.approx([1, 3])
    assert uncertainty["windows"][1]["block_means_kj_mol"] == pytest.approx([1.5, 4.5])
    assert uncertainty["sem_kj_mol"] == pytest.approx(np.hypot(0.125, 0.5 * 1.5))
    assert uncertainty["ci95_kj_mol"][0] < result["delta_kj_mol"]


def test_mbar_identifies_endpoints_through_an_intermediate_window():
    from chem_compute_md.free_energy import FreeEnergyIdentifiabilityError, mbar_delta

    # Two equal-volume basins. State 1 samples both, states 0 and 2 one each.
    spec = dict(
        temperature_k=300,
        reduced_potentials=[[0] * 8 + [80] * 8, [0] * 16, [80] * 8 + [0] * 8],
        sample_counts=[4, 8, 4],
    )
    for threshold in (0, 0.1):
        result = mbar_delta(dict(spec, minimum_sampled_overlap=threshold))
        assert result["overlap"][0][2] < np.finfo(float).eps
        assert result["overlap_diagnostics"]["identifiability"] == "connected"
        assert result["free_energy_differences_kj_mol"][0][2] == pytest.approx(0)
        assert result["uncertainty_kj_mol"][0][2] > 0
    with pytest.raises(FreeEnergyIdentifiabilityError) as exc:
        mbar_delta(dict(spec, minimum_sampled_overlap=0.3))
    assert exc.value.diagnostic["status"] == "disconnected_at_requested_threshold"
    assert exc.value.diagnostic["threshold_source"] == "explicit"
    assert exc.value.diagnostic["weakest_adjacent_link_state_indices"] == [0, 1]
    assert "weakest adjacent" in exc.value.diagnostic["suggestion"]


def test_mbar_tracks_decorrelated_columns_and_checks_sampled_overlap():
    from chem_compute_md.free_energy import R_KJ_MOL_K, mbar_delta
    from pymbar import MBAR

    rng = np.random.default_rng(908)
    counts = [40, 52, 44]
    center = np.array([0.0, 0.6, 1.3, 2.0, 2.5])
    trajectories = [rng.normal(loc=c, size=n) for c, n in zip(center[:3], counts, strict=True)]
    coordinates = np.concatenate(trajectories)
    reduced = (coordinates - center[:, None]) ** 2 / 2 + np.arange(5)[:, None] / 3
    observables = [
        np.cumsum(series - mean) for series, mean in zip(trajectories, center[:3], strict=True)
    ]
    spec = dict(
        temperature_k=300,
        reduced_potentials=reduced,
        sample_counts=counts,
        equilibration_start_indices=[2, 4, 8],
        decorrelation_observables=observables,
        include_sample_indices=True,
    )
    result = mbar_delta(spec)
    selected = result["selected_input_column_indices"]
    assert result["target_state_indices"] == [3, 4]
    assert selected[0][0] == 2
    assert selected[1][0] == counts[0] + 4
    assert selected[2][0] == sum(counts[:2]) + 8
    assert all(len(indices) < n for indices, n in zip(selected, counts, strict=True))
    reference = MBAR(reduced[:, np.concatenate(selected)], [*map(len, selected), 0, 0])
    expected = reference.compute_free_energy_differences()
    for key, reference_key in [
        ("free_energy_differences_kj_mol", "Delta_f"),
        ("uncertainty_kj_mol", "dDelta_f"),
    ]:
        np.testing.assert_allclose(
            result[key], expected[reference_key] * R_KJ_MOL_K * 300, atol=1e-8
        )
    assert np.min(result["weight_effective_sample_count"]) > 1
    with pytest.raises(ValueError, match="disconnected"):
        mbar_delta(dict(spec, minimum_sampled_overlap=0.99))
    with pytest.raises(ValueError, match="match its original"):
        mbar_delta(dict(spec, decorrelation_observables=[observables[0][1:], *observables[1:]]))


def test_mbar_numeric_solver_failure_returns_identifiability_diagnostic(monkeypatch):
    import pymbar
    from chem_compute_md.free_energy import FreeEnergyIdentifiabilityError, mbar_delta

    class BrokenMbar:
        def __init__(self, *args, **kwargs):
            raise pymbar.utils.ConvergenceError("fixture solver failure")

    monkeypatch.setattr(pymbar, "MBAR", BrokenMbar)
    with pytest.raises(FreeEnergyIdentifiabilityError) as exc:
        mbar_delta(
            dict(
                temperature_k=300,
                reduced_potentials=[[0] * 8, [1] * 8],
                sample_counts=[4, 4],
            )
        )
    assert exc.value.diagnostic["status"] == "numerically_unstable"
    assert "intermediate windows" in exc.value.diagnostic["suggestion"]


def test_work_decorrelation_reduces_correlated_samples():
    from chem_compute_md.free_energy import estimate

    forward = 2 + np.repeat([0.4, 0.1, -0.2, -0.4, 0.2, 0.1], 24)
    reverse = -2 + np.repeat([-0.4, -0.1, 0.2, 0.4, -0.2, -0.1], 16)
    spec = dict(
        method="bar",
        temperature_k=300,
        forward_delta_u_kj_mol=forward,
        reverse_delta_u_kj_mol=reverse,
        decorrelate_work=True,
    )
    result = estimate(spec)
    assert 2 <= result["sample_counts"]["forward"] < len(forward)
    assert 2 <= result["sample_counts"]["reverse"] < len(reverse)
    assert result["sampling"]["forward"]["statistical_inefficiency"] > 1
    assert result["delta_kj_mol"] == pytest.approx(2, abs=0.3)
    with pytest.raises(ValueError, match="contiguous raw work blocks"):
        estimate(dict(spec, blocks=2))


def test_green_kubo_si_prefactors_and_time_grid():
    from chem_compute_md.transport_properties import green_kubo

    spec = dict(
        temperature_k=300,
        volume_nm3=8,
        time_ps=list(range(16)),
        max_lag=1,
        observable=[[v] for v in [-1] * 8 + [1] * 8],
    )
    # Lag zero is 1, lag one is 13/15. Independent SI conversion for a single component.
    integral = 14 / 15 * 1e-12
    kt = 1.380649e-23 * 300
    shear = green_kubo(dict(spec, property="viscosity", observable_unit="bar"))
    expected = integral * 1e10 * 8e-27 / kt * 1000
    assert shear["estimate"][0] == pytest.approx(expected, abs=1e-18)
    current = dict(spec, property="conductivity", observable_unit="e_nm_ps")
    assert green_kubo(current)["estimate"][0] == pytest.approx(
        integral * (1.602176634e-19 * 1e3) ** 2 / (8e-27 * kt)
    )
    with pytest.raises(ValueError, match="uniform"):
        green_kubo(dict(current, time_ps=[*range(15), 16]))


def test_green_kubo_and_einstein_helfand_keep_units_and_blocks():
    from chem_compute_md.transport_properties import einstein_helfand, green_kubo

    time = np.arange(64, dtype=float)
    observable = np.column_stack((np.cos(time / 5), np.zeros((len(time), 5))))
    result = green_kubo(
        dict(
            property="viscosity",
            temperature_k=300,
            volume_nm3=8,
            observable_unit="bar",
            time_ps=time.tolist(),
            observable=observable.tolist(),
            max_lag=16,
            blocks=2,
        )
    )
    assert result["units"] == "mPa*s"
    assert len(result["lag_ps"]) == 17
    assert result["block_uncertainty"]["status"] == "descriptive_blocks"
    helfand = einstein_helfand(
        dict(
            property="conductivity",
            flux_unit="e_nm_ps",
            time_ps=time.tolist(),
            flux=np.column_stack((np.ones(len(time)), np.zeros((len(time), 2)))).tolist(),
            fit_start_ps=16,
            fit_end_ps=63,
        )
    )
    assert helfand["method"] == "einstein_helfand"
    assert helfand["msd_flux_units"][0] > 0


def test_transport_decomposition_plateau_and_invalid_segments():
    from chem_compute_md.transport_properties import green_kubo

    time = np.arange(64) * 0.25
    ion = np.sin(time)[:, None]
    spec = dict(
        property="conductivity",
        observable_unit="e_nm_ps",
        temperature_k=300,
        volume_nm3=8,
        time_ps=time,
        observable=ion * 3,
        max_lag=6,
        blocks=2,
        plateau_window_ps=[0.5, 1.25],
        current_contributors={"a": ion, "b": ion * 2},
    )
    result = green_kubo(spec)
    plateau = result["plateau"]
    assert plateau["lag_bounds_ps"] == [0.5, 1.25]
    total = plateau["mean"][0]
    parts = result["current_decomposition"]
    assert parts["contributor_auto"]["a"] == pytest.approx([total / 9])
    assert parts["aggregate_auto"] == pytest.approx([total * 5 / 9])
    assert parts["aggregate_cross"] == pytest.approx([total * 4 / 9])
    assert len(plateau["block_uncertainty"]["ci95"][0]) == 2
    assert green_kubo(dict(spec, volume_nm3=16))["estimate"] == pytest.approx(
        np.asarray(result["estimate"]) / 2
    )
    for override, error in [
        (dict(variable_volume=True), "fixed-volume"),
        (dict(plateau_window_ps=[0.5, 0.75]), "three lag points"),
        (dict(current_contributors={"a": ion, "b": ion}), "must sum"),
        (dict(max_lag=31), "longer blocks"),
    ]:
        with pytest.raises(ValueError, match=error):
            green_kubo(dict(spec, **override))


def test_helfand_matches_explicit_origins_with_shear_and_blocks():
    from chem_compute_md.transport_properties import einstein_helfand

    rng = np.random.default_rng(8)
    time = np.arange(96) * 0.25 + 100
    values = rng.normal(size=(96, 6))
    spec = dict(
        property="viscosity",
        flux_unit="bar",
        time_ps=time,
        flux=values,
        fit_start_ps=0.5,
        fit_end_ps=2,
        max_lag=8,
        blocks=3,
    )
    result = einstein_helfand(spec)
    integrated = np.vstack((np.zeros(3), np.cumsum((values[:-1, 3:] + values[1:, 3:]) / 8, axis=0)))
    expected = [np.zeros(3)]
    for lag in range(1, 9):
        expected.append(np.mean((integrated[lag:] - integrated[:-lag]) ** 2, axis=0))
    np.testing.assert_allclose(result["helfand_msd"], expected, atol=1e-12)
    np.testing.assert_allclose(
        result["fit_slope"], np.polyfit(np.arange(2, 9) * 0.25, expected[2:], 1)[0]
    )
    assert result["components"] == ["xy", "xz", "yz"]
    assert result["origin_counts"] == list(range(96, 87, -1))
    assert len(result["block_uncertainty"]["estimates"]) == 3
    assert result["qualification"] == "not_evaluated"
    with pytest.raises(ValueError, match="uniform"):
        einstein_helfand(dict(spec, time_ps=[*time[:-1], time[-1] + 0.05]))


def test_ti_clipped_time_windows_and_independent_fep_failure():
    from chem_compute_md.free_energy import estimate

    window = dict(
        time_ps=[0, 1, 2, 3, 4, 5, 6],
        dudlambda_kj_mol=[0, 1, 2, 3, 4, 5, 6],
        time_range_ps=[0.5, 5.5],
        max_sample_gap_ps=1,
    )
    result = estimate(
        dict(
            method="ti",
            temperature_k=300,
            blocks=2,
            ti_windows=[dict(window, **{"lambda": x}) for x in [0, 1]],
        )
    )
    assert result["delta_kj_mol"] == pytest.approx(3)
    row = result["uncertainty"]["windows"][0]
    assert row["sample_count"] == 5
    assert row["block_means_kj_mol"] == pytest.approx([1.75, 4.25])
    with pytest.raises(ValueError, match="exceeds max_sample_gap_ps"):
        estimate(
            dict(
                method="ti",
                temperature_k=300,
                ti_windows=[
                    dict(window, **{"lambda": 0}),
                    dict(window, max_sample_gap_ps=0.8, **{"lambda": 1}),
                ],
            )
        )
    forward = estimate(
        dict(
            method="fep_forward",
            temperature_k=300,
            forward_delta_u_kj_mol=[100] * 16,
            reverse_delta_u_kj_mol=[101] * 16,
        )
    )
    assert forward["delta_kj_mol"] == pytest.approx(100)
    assert forward["fep_crosscheck_kj_mol"]["bar"] is None
    assert "overlap" in forward["bar_crosscheck_diagnostic"]


def test_irregular_helfand_linear_flux_and_integration_weights():
    from chem_compute_md.transport_properties import einstein_helfand

    time = np.cumsum(np.resize([0.4, 0.2, 0.5, 0.4, 0.3], 64))
    time -= time[0]
    lags = np.array([0, 0.3, 0.6, 1.1, 1.9, 2.4])
    spec = dict(
        property="conductivity",
        flux_unit="e_nm_ps",
        time_ps=time + 100,
        flux=time[:, None],
        fit_start_ps=0.3,
        fit_end_ps=1.9,
        lags_ps=lags,
        max_sample_gap_ps=0.51,
        blocks=2,
    )
    full = einstein_helfand(spec)
    expected = []
    for lag in lags:
        start = time[time + lag <= time[-1] + 1e-12]
        expected.append(np.mean(((start + lag) ** 2 / 2 - start**2 / 2) ** 2))
    np.testing.assert_allclose(np.asarray(full["helfand_msd"])[:, 0], expected, atol=1e-11)
    assert len(full["block_uncertainty"]["estimates"]) == 2
    page = einstein_helfand(dict(spec, curve_page={"offset": 4, "limit": 2}))
    assert page["helfand_msd"] == full["helfand_msd"][4:]
    assert page["origin_counts"] == full["origin_counts"][4:]
    assert page["fit_slope"] == full["fit_slope"]
    assert page["curve_page"] == {"offset": 4, "count": 2, "total": 6, "next_offset": None}
    with pytest.raises(ValueError, match="exceeds max_sample_gap_ps"):
        einstein_helfand(dict(spec, max_sample_gap_ps=0.4))


def test_green_kubo_reports_plateau_span_and_supports_summary():
    from chem_compute_md.transport_properties import green_kubo

    rng = np.random.default_rng(33)
    spec = dict(
        property="viscosity",
        observable_unit="bar",
        temperature_k=300,
        volume_nm3=30,
        time_ps=np.arange(5000) * 0.2,
        observable=rng.normal(size=(5000, 3)),
        max_lag=2000,
        plateau_window_ps=[1, 2],
        plateau_tolerance=1e-12,
    )
    full = green_kubo(spec)
    small = green_kubo(dict(spec, curve_page={"limit": 0}))
    assert small["estimate"] == full["estimate"]
    assert small["plateau"] == full["plateau"]
    assert small["plateau"]["component_within_tolerance"] == [False, False, False]
    assert small["lag_ps"] == small["correlation"] == small["cumulative_integral"] == []
    assert small["curve_page"]["total"] == 2001
    from json import dumps

    assert len(dumps(full)) > 100 * len(dumps(small))


def test_alchemlyb_references_for_time_block_ti_bar_and_mbar():
    estimators = pytest.importorskip("alchemlyb.estimators")
    pd = pytest.importorskip("pandas")

    from chem_compute_md.free_energy import R_KJ_MOL_K, estimate, mbar_delta

    rt = R_KJ_MOL_K * 300
    states = [0.0, 0.3, 1.0]
    means = [[1.0, 4.0], [1.0, 3.0], [5.0, 7.0]]
    windows = [
        {
            "lambda": state,
            "time_ps": [0, 1, 2, 3, 4],
            "dudlambda_kj_mol": [first, first, first, 2 * second - first, first],
        }
        for state, (first, second) in zip(states, means, strict=True)
    ]
    ti = estimate(dict(method="ti", temperature_k=300, blocks=2, ti_windows=windows))
    ti_index = pd.MultiIndex.from_product(([0, 1], states), names=["time", "fep-lambda"])
    ti_frame = pd.DataFrame({"fep": np.asarray(means).T.ravel() / rt}, index=ti_index)
    ti_ref = estimators.TI().fit(ti_frame)
    assert ti["delta_kj_mol"] == pytest.approx(ti_ref.delta_f_.iloc[0, -1] * rt)
    assert ti["uncertainty"]["sem_kj_mol"] == pytest.approx(ti_ref.d_delta_f_.iloc[0, -1] * rt)

    rng = np.random.default_rng(42)
    counts = [11, 19, 23]
    samples = np.concatenate(
        [rng.normal(state, 1, count) for state, count in zip(states, counts, strict=True)]
    )
    potentials = (samples - np.asarray(states)[:, None]) ** 2 / 2
    indices = pd.MultiIndex.from_tuples(
        [
            (step, state)
            for state, count in zip(states, counts, strict=True)
            for step in range(count)
        ],
        names=["time", "fep-lambda"],
    )
    u_nk = pd.DataFrame(potentials.T, columns=states, index=indices)
    mbar = mbar_delta(dict(temperature_k=300, reduced_potentials=potentials, sample_counts=counts))
    mbar_ref = estimators.MBAR(initial_f_k=None).fit(u_nk)
    np.testing.assert_allclose(
        mbar["free_energy_differences_kj_mol"], mbar_ref.delta_f_ * rt, atol=1e-8
    )
    first, second = np.split(rt * (potentials[1] - potentials[0])[: sum(counts[:2])], [counts[0]])
    bar = estimate(
        dict(
            method="bar",
            temperature_k=300,
            forward_delta_u_kj_mol=first,
            reverse_delta_u_kj_mol=-second,
        )
    )
    bar_ref = estimators.BAR().fit(u_nk.iloc[: sum(counts[:2]), :2])
    assert bar["delta_kj_mol"] == pytest.approx(bar_ref.delta_f_.iloc[0, 1] * rt)


def test_openmm_lambda_sampling_feeds_ti_bar_and_mbar_over_mcp(tmp_path):
    openmm = pytest.importorskip("openmm")
    from mcp.client.stdio import stdio_client
    from openmm import app, unit
    from packages.chem_compute_core.tests._mcp_test_helpers import (
        router_stdio_parameters,
        skill_example,
    )

    from mcp import ClientSession

    temperature = 300.0
    force_constant = 0.01
    lambdas = [0.0, 0.5, 1.0]
    topology = app.Topology()
    chain = topology.addChain()
    residue = topology.addResidue("X", chain)
    topology.addAtom("X", app.element.carbon, residue)
    system = openmm.System()
    system.addParticle(39.0 * unit.dalton)
    force = openmm.CustomCompoundBondForce(1, "0.5*k*(x1-lambda)^2+2*lambda+0.5*lambda^2")
    force.addGlobalParameter("k", force_constant)
    force.addGlobalParameter("lambda", 0.0)
    force.addEnergyParameterDerivative("lambda")
    force.addBond([0], [])
    system.addForce(force)
    reduced_replicas_by_window = []
    derivative_replicas_by_window = []
    time_replicas_by_window = []
    for state_lambda in lambdas:
        replica_reduced, replica_derivatives, replica_times = [], [], []
        for seed in (2027, 2028):
            integrator = openmm.LangevinMiddleIntegrator(
                temperature * unit.kelvin, 1 / unit.picosecond, 0.002 * unit.picoseconds
            )
            integrator.setRandomNumberSeed(seed)
            simulation = app.Simulation(
                topology, system, integrator, openmm.Platform.getPlatformByName("Reference")
            )
            simulation.context.setParameter("lambda", state_lambda)
            simulation.context.setPositions([[state_lambda, 0, 0]] * unit.nanometer)
            simulation.context.setVelocitiesToTemperature(
                temperature * unit.kelvin, seed + int(state_lambda * 100)
            )
            simulation.step(200)
            positions = []
            derivatives = []
            times = []
            for frame in range(120):
                simulation.step(2)
                state = simulation.context.getState(positions=True, parameterDerivatives=True)
                x = float(state.getPositions(asNumpy=True)[0, 0] / unit.nanometer)
                positions.append(x)
                derivative = state.getEnergyParameterDerivatives()["lambda"]
                assert derivative == pytest.approx(
                    -force_constant * (x - state_lambda) + 2 + state_lambda
                )
                derivatives.append(derivative)
                times.append(frame * 0.004)
            energies = []
            for target_lambda in lambdas:
                simulation.context.setParameter("lambda", target_lambda)
                target_energies = []
                for x in positions:
                    simulation.context.setPositions([[x, 0, 0]] * unit.nanometer)
                    target_energies.append(
                        float(
                            simulation.context.getState(getEnergy=True).getPotentialEnergy()
                            / unit.kilojoule_per_mole
                        )
                    )
                energies.append(target_energies)
            replica_reduced.append(
                np.asarray(energies) / (0.00831446261815324 * temperature)
            )
            replica_derivatives.append(derivatives)
            replica_times.append(times)
        reduced_replicas_by_window.append(replica_reduced)
        derivative_replicas_by_window.append(replica_derivatives)
        time_replicas_by_window.append(replica_times)
    reduced_by_window = [
        np.concatenate(replicas, axis=1) for replicas in reduced_replicas_by_window
    ]
    derivative_by_window = [replicas[0] for replicas in derivative_replicas_by_window]
    time_by_window = [replicas[0] for replicas in time_replicas_by_window]
    reduced = np.concatenate(reduced_by_window, axis=1)
    counts = [values.shape[1] for values in reduced_by_window]
    rt = 0.00831446261815324 * temperature
    forward = (reduced_by_window[0][1] - reduced_by_window[0][0]) * rt
    reverse = (reduced_by_window[1][0] - reduced_by_window[1][1]) * rt
    ti_windows = [
        {"lambda": value, "time_ps": times, "dudlambda_kj_mol": derivatives}
        for value, times, derivatives in zip(
            lambdas, time_by_window, derivative_by_window, strict=True
        )
    ]

    async def invoke():
        async with (
            stdio_client(router_stdio_parameters(tmp_path)) as streams,
            ClientSession(*streams) as session,
        ):
            await session.initialize()
            await session.call_tool("chem_compute_list_servers", {})
            tool = "md_analysis_free_energy"

            async def call(arguments):
                response = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-analysis", tool=tool, arguments=arguments),
                )
                assert response.structuredContent["status"] == "ok", response.structuredContent
                return response.structuredContent["result"]

            mbar = await call(
                skill_example("chem-md-real-compute-runbook", tool, case="openmm_lambda_windows")
                | dict(reduced_potentials=reduced.tolist(), sample_counts=counts)
            )
            bar = await call(
                dict(
                    method="bar",
                    temperature_k=temperature,
                    forward_delta_u_kj_mol=forward.tolist(),
                    reverse_delta_u_kj_mol=reverse.tolist(),
                )
            )
            ti = await call(
                dict(method="ti", temperature_k=temperature, ti_windows=ti_windows, blocks=4)
            )
            return mbar, bar, ti

    mbar, bar, ti = asyncio.run(invoke())
    assert mbar["overlap_diagnostics"]["identifiability"] in {"connected", "weak_overlap"}
    # Translating an unbounded harmonic well leaves its partition-function factor unchanged.
    exact = np.asarray(lambdas) * 2 + np.asarray(lambdas) ** 2 / 2
    np.testing.assert_allclose(
        mbar["free_energy_differences_kj_mol"], exact[None, :] - exact[:, None], atol=0.03
    )
    assert bar["cycle_closure_kj_mol"] == pytest.approx(
        bar["fep_crosscheck_kj_mol"]["forward"] - bar["fep_crosscheck_kj_mol"]["reverse"]
    )
    assert bar["cycle_closure_diagnostic"]["requires_equilibrated_bidirectional_samples"]
    assert bar["delta_kj_mol"] == pytest.approx(exact[1] - exact[0], abs=0.03)
    assert ti["delta_kj_mol"] == pytest.approx(exact[-1] - exact[0], abs=0.03)


def test_gromacs_dhdl_xvg_ti_matches_explicit_window_input(tmp_path):
    from mcp.client.stdio import stdio_client
    from packages.chem_compute_core.tests._mcp_test_helpers import (
        router_stdio_parameters,
        skill_example,
    )

    from mcp import ClientSession

    rows = ["# synthetic GROMACS dhdl", '@ s0 legend "dH/dl"']
    for time, value in zip(range(8), [0, 1, 2, 3, 0, 1, 2, 3], strict=True):
        rows.append(f"{time} {value}")
    left = tmp_path / "lambda0.dhdl.xvg"
    right = tmp_path / "lambda1.dhdl.xvg"
    left.write_text("\n".join(rows) + "\n")
    right.write_text(
        "\n".join(
            f"{time} {value + 2}"
            for time, value in zip(range(8), [0, 1, 2, 3, 0, 1, 2, 3], strict=True)
        )
        + "\n"
    )
    args = skill_example(
        "chem-md-real-compute-runbook", "md_analysis_free_energy", case="gromacs_dhdl_ti"
    )
    args["gromacs_dhdl_windows"] = [
        {"path": str(left), "lambda": 0},
        {"path": str(right), "lambda": 1},
    ]
    explicit = dict(
        method="ti",
        temperature_k=300,
        blocks=2,
        ti_windows=[
            {"lambda": 0, "time_ps": list(range(8)), "dudlambda_kj_mol": [0, 1, 2, 3, 0, 1, 2, 3]},
            {"lambda": 1, "time_ps": list(range(8)), "dudlambda_kj_mol": [2, 3, 4, 5, 2, 3, 4, 5]},
        ],
    )

    async def invoke():
        async with (
            stdio_client(router_stdio_parameters(tmp_path)) as streams,
            ClientSession(*streams) as session,
        ):
            await session.initialize()
            await session.call_tool("chem_compute_list_servers", {})

            async def call(arguments):
                response = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-analysis", tool="md_analysis_free_energy", arguments=arguments),
                )
                assert response.structuredContent["status"] == "ok", response.structuredContent
                return response.structuredContent["result"]

            return await call(args), await call(explicit)

    parsed, reference = asyncio.run(invoke())
    assert parsed["delta_kj_mol"] == pytest.approx(reference["delta_kj_mol"])
    assert parsed["uncertainty"]["windows"][0]["sample_count"] == 8
    assert parsed["scientific_qualification_passed"] is False


def test_green_kubo_stream_matches_full_centered_result():
    from chem_compute_md.transport_properties import green_kubo

    time = np.arange(240) * 0.125 + 20
    data = np.random.default_rng(907).normal(size=(len(time), 3)) + 1000
    spec = dict(
        property="viscosity",
        observable_unit="bar",
        temperature_k=300,
        volume_nm3=8,
        max_lag=16,
        plateau_window_ps=[1, 2],
    )
    full = green_kubo(dict(spec, time_ps=time, observable=data))
    state = {}
    for selection in (slice(0, 40), slice(39, 67), slice(67, 68), slice(68, None)):
        incremental = green_kubo(
            dict(spec, time_ps=time[selection], observable=data[selection], gk_stream_state=state)
        )
        state = incremental["gk_stream_state"]
    assert incremental["stream_samples"] == {
        "total": 240,
        "appended": 172,
        "boundary_duplicates": 0,
    }
    for key in ("correlation", "cumulative_integral", "estimate"):
        np.testing.assert_allclose(full[key], incremental[key], rtol=1e-11, atol=1e-12)
    repeat = green_kubo(dict(spec, time_ps=time[-1:], observable=data[-1:], gk_stream_state=state))
    assert repeat["stream_samples"] == {"total": 240, "appended": 0, "boundary_duplicates": 1}
    assert repeat["gk_stream_state"] == state
    with pytest.raises(ValueError, match="settings changed"):
        green_kubo(
            dict(spec, time_ps=time[-1:], observable=data[-1:], volume_nm3=9, gk_stream_state=state)
        )


@pytest.mark.parametrize(
    ("kind", "unit", "volume_power"),
    [("viscosity", "bar", 1), ("conductivity", "e_nm_ps", -1)],
)
def test_transport_short_lags_match_direct_origins_and_volume_scaling(kind, unit, volume_power):
    from chem_compute_md.transport_properties import einstein_helfand, green_kubo
    from scipy.constants import Boltzmann, elementary_charge

    size, dt, volume = 384, 0.125, 8
    signal = np.random.default_rng(88).normal(size=(size, 3)) * [1, 2, 3]
    time = np.arange(size) * dt
    setup = dict(property=kind, time_ps=time, temperature_k=300, volume_nm3=volume, max_lag=8)
    observed = green_kubo(dict(setup, observable=signal, observable_unit=unit))
    centered = signal - np.mean(signal, axis=0)
    acf = np.array([
        np.mean([centered[i] * centered[i + lag] for i in range(size - lag)], axis=0)
        for lag in range(9)
    ])
    if kind == "viscosity":
        factor = volume * 1e-27 * (10**5)**2 * 1e-12 * 1000 / (Boltzmann * 300)
    else:
        current_scale = elementary_charge * 1e-9 / 1e-12
        factor = current_scale**2 * 1e-12 / (volume * 1e-27 * Boltzmann * 300)
    integral = (acf[0] / 2 + acf[1:-1].sum(axis=0) + acf[-1] / 2) * dt
    np.testing.assert_allclose(observed["correlation"], acf, rtol=1e-12)
    np.testing.assert_allclose(observed["estimate"], integral * factor, rtol=1e-12)

    helfand = dict(setup, flux=signal, flux_unit=unit, fit_start_ps=0.25, fit_end_ps=1, blocks=4)
    first = einstein_helfand(helfand)
    second = einstein_helfand(helfand | dict(volume_nm3=2 * volume))
    moments = np.vstack((np.zeros(3), np.cumsum((signal[:-1] + signal[1:]) * dt / 2, axis=0)))
    expected_msd = np.array([
        np.mean([(moments[i + lag] - moments[i]) ** 2 for i in range(size - lag)], axis=0)
        for lag in range(9)
    ])
    fit_lags = np.arange(2, 9) * dt
    slope = np.linalg.lstsq(
        np.column_stack((fit_lags, np.ones(len(fit_lags)))), expected_msd[2:], rcond=None
    )[0][0]
    np.testing.assert_allclose(first["helfand_msd"], expected_msd, rtol=1e-12)
    np.testing.assert_allclose(first["estimate"], slope * factor / 2, rtol=1e-12)
    np.testing.assert_allclose(second["estimate"], np.asarray(first["estimate"]) * 2**volume_power)
    assert len(first["estimate_block_uncertainty"]["ci95"]) == 3
    assert first["fit_support"]["origin_count_at_longest_lag"] == size - 8


def test_source_stdio_exposes_alchemical_and_transport_tools(tmp_path):
    from mcp.client.stdio import stdio_client
    from packages.chem_compute_core.tests._mcp_test_helpers import (
        router_stdio_parameters,
        skill_example,
    )

    from mcp import ClientSession

    skill = "chem-md-real-compute-runbook"

    async def invoke():
        server = router_stdio_parameters(tmp_path)
        async with stdio_client(server) as streams, ClientSession(*streams) as session:
            await session.initialize()
            await session.call_tool("chem_compute_list_servers", {})
            schema = await session.call_tool(
                "chem_compute_list_tools",
                dict(
                    server="md-analysis",
                    tools=[
                        "md_analysis_free_energy",
                        "md_analysis_transport_properties",
                        "md_analysis_python_probe",
                    ],
                    detail="full",
                ),
            )
            names = {row["name"] for row in schema.structuredContent["tools"]}
            assert {"md_analysis_free_energy", "md_analysis_transport_properties"} <= names
            by_name = {row["name"]: row["inputSchema"] for row in schema.structuredContent["tools"]}
            assert "lags_ps" in by_name["md_analysis_transport_properties"]["properties"]

            async def call(tool, arguments):
                response = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-analysis", tool=tool, arguments=arguments),
                )
                assert response.structuredContent["status"] == "ok", response.structuredContent
                return response.structuredContent["result"]

            free = await call(
                "md_analysis_free_energy",
                skill_example(skill, "md_analysis_free_energy", case="bar_bidirectional"),
            )
            unequal_directions = await call(
                "md_analysis_free_energy",
                dict(
                    method="fep_forward",
                    temperature_k=300,
                    forward_delta_u_kj_mol=[1.0] * 16,
                    reverse_delta_u_kj_mol=[-2.0] * 16,
                ),
            )
            assert free["delta_kj_mol"] == pytest.approx(1)
            assert free["bar_overlap"]["two_state_overlap"] == pytest.approx(1)
            assert free["cycle_closure_kj_mol"] == pytest.approx(0)
            assert free["cycle_closure_diagnostic"]["status"] == "descriptive"
            assert unequal_directions["cycle_closure_kj_mol"] == pytest.approx(-1)
            assert unequal_directions["uncertainty"]["ci95_kj_mol"] is None
            assert free["work_weight_diagnostics"]["forward"][
                "weight_effective_sample_count"
            ] == pytest.approx(16)
            free_tool = "md_analysis_free_energy"
            ti_args = skill_example(skill, free_tool, case="ti_timed_windows")
            invalid = dict(
                ti_args,
                ti_windows=[
                    dict(ti_args["ti_windows"][0], time_ps=[-1, 0, 2, 1, 3, 4]),
                    ti_args["ti_windows"][1],
                ],
            )
            rejected = await session.call_tool(
                "chem_compute_call_tool",
                dict(server="md-analysis", tool=free_tool, arguments=invalid),
            )
            assert "strictly increase" in str(rejected.structuredContent or rejected.content)
            ti = await call(free_tool, ti_args)
            assert ti["delta_kj_mol"] == pytest.approx(3)
            assert ti["uncertainty"]["windows"][0]["sample_count"] == 5
            mbar = await call(free_tool, skill_example(skill, free_tool, case="mbar_targets"))
            assert mbar["target_state_indices"] == [2, 3]
            assert mbar["selected_input_column_indices"] == [[1, 2, 3], [5, 6, 7]]
            bridged = await call(free_tool, skill_example(skill, free_tool, case="mbar_bridge"))
            assert bridged["overlap_diagnostics"]["identifiability"] == "connected"
            assert bridged["free_energy_differences_kj_mol"][0][2] == pytest.approx(0)
            disconnected = skill_example(skill, free_tool, case="mbar_targets")
            disconnected["reduced_potentials"] = [
                [0, 0, 0, 0, 50, 50, 50, 50],
                [50, 50, 50, 50, 0, 0, 0, 0],
            ]
            disconnected["sample_counts"] = [4, 4]
            disconnected.pop("include_sample_indices", None)
            blocked = (
                await session.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-analysis", tool=free_tool, arguments=disconnected),
                )
            ).structuredContent
            assert blocked["status"] == "blocked"
            assert blocked["result"]["identifiability"]["status"] == "numerically_disconnected"
            assert "intermediate lambda" in blocked["result"]["identifiability"]["suggestion"]
            assert blocked["result"]["identifiability"]["threshold_source"] == "floating_point_floor"
            explicit = await session.call_tool(
                "chem_compute_call_tool",
                dict(
                    server="md-analysis",
                    tool=free_tool,
                    arguments=disconnected | {"minimum_sampled_overlap": 1e-12},
                ),
            )
            assert explicit.structuredContent["status"] == "blocked"
            assert (
                explicit.structuredContent["result"]["identifiability"]["status"]
                == "disconnected_at_requested_threshold"
            )
            assert (
                explicit.structuredContent["result"]["identifiability"]["threshold_source"]
                == "explicit"
            )
            sampled_only = skill_example(skill, free_tool, case="mbar_targets")
            sampled_only["reduced_potentials"] = sampled_only["reduced_potentials"][:2]
            assert (await call(free_tool, sampled_only))["target_state_indices"] == []
            transport = await call(
                "md_analysis_transport_properties",
                skill_example(
                    skill, "md_analysis_transport_properties", case="green_kubo_viscosity"
                ),
            )
            assert transport["property"] == "viscosity"
            assert transport["estimate"] == pytest.approx([1.8026948839921577e-5])
            assert transport["qualification"] == "not_evaluated"
            tool = "md_analysis_transport_properties"
            prefix = skill_example(skill, tool, case="gk_stream")
            cold = await call(tool, prefix)
            saved = cold["gk_stream_state"]
            suffix = dict(prefix, time_ps=[15, 16, 17], observable=[[1], [1], [-1]])
            for case, message in (
                ({"gk_stream_state": dict(saved, samples=99)}, "state digest"),
                ({"gk_stream_state": saved, "time_ps": [18, 19, 20]}, "adjacent sample"),
                ({"gk_stream_state": saved, "observable": [[0], [1], [-1]]}, "boundary sample"),
            ):
                failed = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-analysis", tool=tool, arguments=suffix | case),
                )
                assert failed.structuredContent["status"] == "error"
                assert message in str(failed.structuredContent["error"])
                error = failed.structuredContent["error"]
                assert error["code"] == "continuation_mismatch" and not error["retryable"]
                assert "gk_stream_state" in error["expected_fields"]
                assert error["details"]["next_action"] == "restore_or_rebuild"
            continued = await call(tool, suffix | {"gk_stream_state": saved})
            refs = dict(
                topology_ref="top", force_field_ref="ff", method_profile_ref="nvt",
                sampling_ref="one-series", trajectory_ref="production", replica_id="11",
            )
            bound = (await call(tool, prefix | refs))["gk_stream_state"]
            append = suffix | refs | {"gk_stream_state": bound}
            for key in refs:
                failed = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-analysis", tool=tool, arguments=append | {key: "other"}),
                )
                assert failed.structuredContent["status"] == "error"
                assert key in str(failed.structuredContent["error"])
                error = failed.structuredContent["error"]
                assert error["code"] == "continuation_mismatch"
                assert error["expected_fields"] == ["gk_stream_state", key]
                assert key in error["message"] and "other" not in error["message"]
            recovered = await call(tool, append)
            assert recovered["stream_samples"] == continued["stream_samples"]
            assert recovered["estimate"] == continued["estimate"]
            all_samples = dict(
                prefix,
                time_ps=[*prefix["time_ps"], 16, 17],
                observable=[*prefix["observable"], [1], [-1]],
            )
            all_samples.pop("gk_stream_state")
            direct = await call(tool, all_samples)
            assert continued["stream_samples"] == {
                "total": 18,
                "appended": 2,
                "boundary_duplicates": 1,
            }
            assert continued["estimate"] == pytest.approx(direct["estimate"])
            arguments = skill_example(skill, tool, case="helfand_origins")
            rejected = await session.call_tool(
                "chem_compute_call_tool",
                dict(
                    server="md-analysis", tool=tool, arguments=dict(arguments, variable_volume=True)
                ),
            )
            assert "fixed-volume" in str(rejected.structuredContent or rejected.content)
            assert (rejected.structuredContent or {}).get("status") != "ok"
            helfand = await call(tool, arguments)
            assert helfand["origin_counts"] == [16, 15, 14, 13, 12, 11]
            assert helfand["fit_slope"] == pytest.approx([6])
            assert helfand["fit_support"]["log_log_exponents"] == pytest.approx([2])
            single_origin = await call(tool, dict(arguments, fit_end_ps=15, max_lag=15))
            assert single_origin["fit_support"]["status"] == "single_origin_at_longest_fit_lag"
            irregular = skill_example(skill, tool, case="helfand_irregular_page")
            rejected = await session.call_tool(
                "chem_compute_call_tool",
                dict(
                    server="md-analysis",
                    tool=tool,
                    arguments=dict(irregular, max_sample_gap_ps=0.5),
                ),
            )
            assert "max_sample_gap_ps" in str(rejected.structuredContent)
            recovered = await call(tool, irregular)
            assert recovered["lag_ps"] == [0.8, 1.2]
            assert np.asarray(recovered["helfand_msd"])[:, 0] == pytest.approx([0.64, 1.44])
            assert recovered["fit_slope"] == pytest.approx([1.6])
            replica_args = skill_example(skill, tool, case="gk_replicas")
            left, right = replica_args["replicas"]
            bad_replica = dict(right, time_ps=[*right["time_ps"][:-1], 36])
            partial = await session.call_tool(
                "chem_compute_call_tool",
                dict(
                    server="md-analysis",
                    tool=tool,
                    arguments=dict(replica_args, replicas=[left, bad_replica]),
                ),
            )
            assert partial.structuredContent["status"] == "partial"
            partial_result = partial.structuredContent["result"]
            assert partial_result["evaluated_replicas"] == 1
            assert "uniform time" in partial_result["replicas"][1]["diagnostic"]
            assert "replica_summary" not in partial_result
            combined = await call(tool, replica_args)
            assert combined["replica_summary"]["mean"] == pytest.approx(
                np.asarray(transport["estimate"]) * 2.5
            )
            assert combined["replica_summary"]["lag_point_count"] == 2
            different = await call(
                tool,
                dict(
                    replica_args,
                    replicas=[
                        left,
                        dict(right, time_ps=[t * 2 for t in right["time_ps"]]),
                    ],
                ),
            )
            assert different["replica_summary_status"] == "different_lag_support_or_components"
            assert "replica_summary" not in different
            probe_tool = "md_analysis_python_probe"
            probe = await call(
                probe_tool, skill_example(skill, probe_tool, case="classical_backends")
            )
            assert probe["libraries"]["numpy"]["available"]
            assert "available" in probe["libraries"]["openff.toolkit"]
            assert set(probe["executables"]) == {
                "gromacs",
                "lammps",
                "plumed",
                "ambertools",
                "packmol",
            }
            assert all(not exe["executed"] for exe in probe["executables"].values())
            assert "executables" not in await call(probe_tool, {})

    asyncio.run(invoke())
