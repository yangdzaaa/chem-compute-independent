"""Hydrogen residence and rebindings in bulk water without a fictitious interface."""

import asyncio

import numpy as np
import pytest
from chem_compute_md.interface import analyze_segments
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_md.tests.test_aimd_mcp import _router

TOOL = "md_analysis_interface"
OCCUPIED = np.array([1, 1, 0, 0, 1, 1, 0, 1], bool)
TICKS = np.array([0, 1, 2, 4, 5, 7, 8, 9])
TIME = TICKS * 0.25


def _water(root):
    md = pytest.importorskip("mdtraj")
    (root / "water.gro").write_text(
        "water\n6\n    1HOH      O    1   1.900   0.400   0.500\n"
        "    1HOH     H1    2   0.000   0.400   0.500\n"
        "    1HOH     H2    3   1.870   0.490   0.500\n"
        "    2HOH      O    4   0.180   0.400   0.500\n"
        "    2HOH     H1    5   0.280   0.400   0.500\n"
        "    2HOH     H2    6   0.150   0.490   0.500\n 2 2 2\n"
    )
    xyz = np.tile(md.load(str(root / "water.gro")).xyz, (len(TIME), 1, 1))
    for name, sl, mask in [
        ("first.trr", slice(0, 5), OCCUPIED),
        ("second.trr", slice(4, None), OCCUPIED),
        ("other.trr", slice(None), ~OCCUPIED),
    ]:
        samples = xyz.copy()
        samples[~mask, 3:, 0] += 0.3
        x = samples[sl]
        with md.open(str(root / name), "w") as writer:
            writer.write(
                x,
                time=TIME[sl],
                step=TICKS[sl].astype("i"),
                box=np.tile(np.eye(3) * 2, (len(x), 1, 1)),
            )
    args = skill_example("chem-md-real-compute-runbook", TOOL, case="bulk_hydrogen")
    args.update(paths=[str(root / p) for p in args["paths"]], topology=str(root / args["topology"]))
    return args


def test_bulk_hydrogen_replicas(tmp_path):
    args = _water(tmp_path)
    other = dict(seed=2, paths=[str(tmp_path / "other.trr")])
    result = analyze_segments(**args, seed=1, replicas=[other])
    assert result["detail"] == "hydrogen"
    row = result["hydrogen_dynamics"]["triples"][0]
    assert row["time_occupancy"]["mean"] == 0.5
    assert row["time_occupancy"]["sem"] == pytest.approx(1 / 18)
    assert row["continuous_survival"][0]["mean"] == 1
    assert result["residence_at_horizon"]["hydrogen"][0]["contributing_replicas"] == 2
    other["time_grid"] = dict(sampling_tick_ps=0.125, max_interval_ps=0.5)
    split = analyze_segments(**args, seed=1, replicas=[other])
    assert split["hydrogen_dynamics"]["status"] == "incompatible_lag_grids"
    assert "continuous_survival" not in split["hydrogen_dynamics"]["triples"][0]
    with pytest.raises(ValueError, match="stride"):
        analyze_segments(**(args | dict(stride=2)))


def test_bulk_hydrogen_stdio(tmp_path):
    args = _water(tmp_path)

    async def invoke():
        async with _router(tmp_path) as session:
            await session.call_tool("chem_compute_list_servers", {"compact": True})

            async def call(**updates):
                reply = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-analysis", tool=TOOL, arguments=args | updates),
                )
                data = reply.structuredContent
                assert data["status"] == "ok", str(data)[:700]
                return data["result"]

            # The final segment index (1) is not the requested D-H-A index (0).
            clocked = await call(
                step_clock=dict(first_step=0, dt_ps=0.25, origin_ps=0, max_step_gap=2),
                chunk_frames=1,
            )
            assert clocked["residence_event_page"]["selection"] == args["residence_events"]
            assert clocked["residence_event_page"]["events"][0]["observed_end_ps"] == TIME[2]

            prefix = await call(
                paths=args["paths"][:1], chunk_frames=1, resume_encoding="gzip_base64"
            )
            result = await call(resume_state=prefix["resume_state"], chunk_frames=2)
            assert result["frames"] == 8 and result["duplicates_removed"] == 1
            assert "edges_nm" not in result and "C" not in result and "N" not in result
            net = result["hydrogen_network"]
            assert net["mean_edges"] == OCCUPIED.mean() and net["elapsed"][
                "mean_edges"
            ] == pytest.approx(5 / 9)
            bond, other = result["hydrogen_residence"]
            assert other["time_occupancy"] == 0 and other["mean_complete_residence_ps"] is None
            assert bond["time_occupancy"] == pytest.approx(5 / 9)
            assert bond["mean_complete_residence_ps"] == 0.75
            assert bond["left_censored"] == bond["right_censored"] == 1
            lags = bond["lag_correlations"]
            for k in range(4):
                pairs = [
                    (i, j)
                    for i in range(8)
                    for j in range(i, 8)
                    if OCCUPIED[i] and TICKS[j] - TICKS[i] == k
                ]
                assert lags["occupied_origins"][k] == len(pairs)
                for key, observations in (
                    ("continuous_survival", [OCCUPIED[i : j + 1].all() for i, j in pairs]),
                    ("intermittent_correlation", [OCCUPIED[j] for i, j in pairs]),
                ):
                    expected = np.mean(observations) if pairs else None
                    assert lags[key][k] == expected
            first = result["residence_event_page"]
            assert first["events"][0]["left_censored"] and first["next_offset"] == 1
            page = await call(
                resume_state=result["resume_state"],
                residence_event_page=dict(offset=1, limit=2),
                resume_response="delta",
            )
            assert page["recovery"]["decoded_frames"] == 0
            tail = page["residence_event_page"]["events"]
            assert tail[0]["observed_span_ps"] == 0.75 and tail[1]["right_censored"]

    asyncio.run(invoke())
