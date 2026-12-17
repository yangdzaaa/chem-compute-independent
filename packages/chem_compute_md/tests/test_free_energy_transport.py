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
            transport = await call(
                "md_analysis_transport_properties",
                skill_example(
                    skill, "md_analysis_transport_properties", case="green_kubo_viscosity"
                ),
            )
            assert transport["property"] == "viscosity"
            assert transport["estimate"] == pytest.approx([1.8026948839921577e-5])
            assert transport["qualification"] == "not_evaluated"

    asyncio.run(invoke())
