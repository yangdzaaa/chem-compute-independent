"""Recover ensemble transport diagnostics from measured streaming moments."""

import asyncio
import copy

import numpy as np
import pytest
from chem_compute_md.transport_properties import analyze_transport, green_kubo
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_md.tests.test_aimd_mcp import _router
from scipy.constants import Boltzmann

TOOL = "md_analysis_transport_properties"


def _source(seed, length, spacing=0.25):
    series = np.random.default_rng(seed).normal(size=length)
    args = skill_example("chem-md-real-compute-runbook", TOOL, case="gk_stream")
    return args | dict(
        max_lag=6,
        trajectory_ref=f"parent-{seed}",
        replica_id=f"r-{seed}",
        time_ps=(100 * seed + np.arange(length) * spacing).tolist(),
        observable=series[:, None].tolist(),
    )


def _review():
    return dict(
        method="green_kubo",
        property="viscosity",
        temperature_k=300,
        observable_unit="bar",
        plateau_window_ps=[0.5, 1],
        curve_page=dict(limit=0),
    )


def _reference(args):
    x = np.ravel(args["observable"])
    x = x - x.mean()
    acf = np.array([np.dot(x[: len(x) - i], x[i:]) / (len(x) - i) for i in range(7)])
    integral = np.cumsum((acf[:-1] + acf[1:]) * 0.125)
    return integral * 8e-27 * 1e10 * 1e-12 * 1e3 / (300 * Boltzmann)


def test_plateau_review_stdio(tmp_path):
    async def run():
        async with _router(tmp_path) as session:
            await session.call_tool("chem_compute_list_servers", {"compact": True})
            route = dict(server="md-analysis", tool=TOOL)
            schema = await session.call_tool("chem_compute_list_tools", dict(route, detail="full"))
            assert (
                "gk_stream_states"
                in schema.structuredContent["tools"][0]["inputSchema"]["properties"]
            )

            async def call(arguments, error=False):
                reply = await session.call_tool(
                    "chem_compute_call_tool", dict(route, arguments=arguments)
                )
                content = reply.structuredContent
                assert content["status"] == ("error" if error else "ok"), str(content)[:900]
                return content.get("result")

            states = []
            reference = []
            for seed, n in ((11, 48), (19, 80)):
                source = _source(seed, n)
                reference.append(_reference(source))
                first = await call(source | {k: source[k][:24] for k in ("time_ps", "observable")})
                tail = source | {k: source[k][23:] for k in ("time_ps", "observable")}
                last = await call(tail | dict(gk_stream_state=first["gk_stream_state"]))
                assert last["stream_samples"]["boundary_duplicates"] == 1
                states.append(last["gk_stream_state"])

            request = _review() | dict(gk_stream_states=states)
            review = await call(request)
            summary = review["replica_summary"]
            assert review["samples_appended"] == 0
            assert summary["statistic"] == "plateau_mean" and summary["units"] == "mPa*s"
            assert summary["lag_point_count"] == 5
            assert summary["plateau_lag_point_count"] == 3
            assert summary["plateau_lag_bounds_ps"] == [0.5, 1]
            assert summary["lag_bounds_ps"] == [0, 1]
            plateau = np.array([arr[1:4].mean() for arr in reference])
            assert summary["mean"] == pytest.approx([plateau.mean()], rel=1e-10, abs=1e-20)
            assert summary["sem"] == pytest.approx(
                [abs(plateau[0] - plateau[1]) / 2], rel=1e-10, abs=1e-20
            )
            for row, receipt in zip(review["replicas"], states, strict=True):
                assert row["state_sha256"] == receipt["sha256"]
                assert row["samples"] == receipt["samples"]
                assert row["result"]["lag_ps"] == [] and "gk_stream_state" not in row["result"]
            archived = await call(
                request
                | dict(
                    project_root=str(tmp_path), execute=True, gk_report=dict(destination="stored")
                )
            )
            assert archived["report"]["units"] == "mPa*s"
            assert (tmp_path / "stored/gk-shear.png").is_file()
            assert archived["replica_summary"] == summary
            request.pop("plateau_window_ps")
            endpoint = (await call(request))["replica_summary"]
            assert endpoint["statistic"] == "endpoint"
            assert endpoint["mean"] == pytest.approx(
                [np.mean([arr[-1] for arr in reference])], rel=1e-10, abs=1e-20
            )
            corrupted = copy.deepcopy(request)
            corrupted["gk_stream_states"][0]["products"][0][0] += 1
            await call(corrupted, error=True)
            await call(request | dict(volume_nm3=9), error=True)
            await call(request | dict(time_ps=[0], observable=[[1]]), error=True)
            assert (await call(request))["replica_summary"] == endpoint

    asyncio.run(run())


def test_stream_review_keeps_partials_separate():
    first = _source(11, 48)
    second = _source(19, 80)
    pristine = green_kubo(first)["gk_stream_state"]
    out = _review()
    out.pop("method")
    unidentified = second.copy()
    unidentified.pop("trajectory_ref")
    for source, status in (
        (unidentified, "missing_trajectory_ref"),
        (second | dict(trajectory_ref=first["trajectory_ref"]), "reused_trajectory_ref"),
        (second | dict(replica_id=first["replica_id"]), "reused_replica_id"),
        (second | dict(topology_ref="different"), "different_stream_conditions"),
        (_source(19, 48) | dict(observable=first["observable"]), "reused_signal"),
        (_source(19, 48) | dict(observable=first["observable"], max_lag=9), "reused_signal"),
        (_source(19, 80, 0.125) | dict(max_lag=10), "different_lag_support_or_components"),
    ):
        other = green_kubo(source)["gk_stream_state"]
        result = analyze_transport("green_kubo", out | dict(gk_stream_states=[pristine, other]))
        assert result["replica_summary_status"] == status
        assert len(result["replicas"]) == 2 and "replica_summary" not in result


@pytest.mark.parametrize("kind", ["viscosity", "conductivity"])
def test_running_units_and_components(kind):
    from scipy.constants import elementary_charge

    viscosity = kind == "viscosity"
    source = _source(11, 48)
    source.pop("gk_stream_state")
    data = np.random.default_rng(13).normal(size=(48, 6 if viscosity else 3))
    source.update(
        property=kind,
        observable_unit="bar" if viscosity else "e_nm_ps",
        observable=data,
        curve_page=dict(offset=2, limit=3),
    )
    result = green_kubo(source)
    expected_factor = (
        8e-26 / (300 * Boltzmann)
        if viscosity
        else elementary_charge**2 * 1e-6 / (8e-27 * 300 * Boltzmann)
    )
    assert result["integral_to_estimate_factor"] == pytest.approx(expected_factor, rel=1e-12, abs=0)
    assert result["lag_ps"] == [0.5, 0.75, 1]
    assert result["lag_pair_counts"] == [46, 45, 44]
    assert result["components"] == (["xy", "xz", "yz"] if viscosity else ["jx", "jy", "jz"])
    raw = np.array(result["cumulative_integral"])
    assert raw.shape == data[:3].shape
    np.testing.assert_allclose(
        result["running_estimate"], raw[:, -3:] * expected_factor, rtol=1e-12
    )
    assert result["estimate"] != result["running_estimate"][-1]


def test_matching_plateau_does_not_imply_matching_display_grid():
    options = _review()
    options.pop("method")
    options.pop("curve_page")
    states = [
        green_kubo(_source(seed, 48) | dict(max_lag=lag))["gk_stream_state"]
        for seed, lag in ((11, 6), (19, 9))
    ]
    result = analyze_transport("green_kubo", options | dict(gk_stream_states=states))
    summary = result["replica_summary"]
    assert summary["running"] == dict(status="different_lag_pages")
    assert summary["plateau_lag_bounds_ps"] == [0.5, 1]
