import asyncio
import os
import sys
from pathlib import Path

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
    from pymbar.other_estimators import bar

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


def test_source_stdio_exposes_alchemical_and_transport_tools(tmp_path, monkeypatch):
    from mcp.client.stdio import stdio_client

    from mcp import ClientSession, StdioServerParameters

    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "packages/chem_compute_core/tests"))
    from _mcp_test_helpers import skill_example

    skill = "chem-md-real-compute-runbook"

    async def invoke():
        server = StdioServerParameters(
            command=sys.executable,
            args=[str(root / "tools/mcp/chem_mcp_server.py")],
            env={
                "PYTHONPATH": os.pathsep.join(str(p) for p in (root / "packages").glob("*/src")),
                "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
            },
        )
        async with stdio_client(server) as streams, ClientSession(*streams) as session:
            await session.initialize()
            await session.call_tool("chem_compute_list_servers", {})
            schema = await session.call_tool(
                "chem_compute_list_tools",
                dict(
                    server="md-analysis",
                    tools=["md_analysis_free_energy", "md_analysis_transport_properties"],
                    detail="full",
                ),
            )
            names = {row["name"] for row in schema.structuredContent["tools"]}
            assert {"md_analysis_free_energy", "md_analysis_transport_properties"} <= names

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
            assert free["delta_kj_mol"] == pytest.approx(1)
            free_tool = "md_analysis_free_energy"
            ti_args = skill_example(skill, free_tool, case="ti_timed_windows")
            invalid = dict(
                ti_args,
                ti_windows=[
                    dict(ti_args["ti_windows"][0], time_ps=[0, 2, 1, 3]),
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
            mbar = await call(free_tool, skill_example(skill, free_tool, case="mbar_targets"))
            assert mbar["target_state_indices"] == [2, 3]
            assert mbar["selected_input_column_indices"] == [[1, 2, 3], [5, 6, 7]]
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

    asyncio.run(invoke())
