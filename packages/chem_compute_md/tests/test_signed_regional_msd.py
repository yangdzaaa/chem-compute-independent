"""Do not report the positive tail of a signed survivor-MSD slope distribution."""

import asyncio

import numpy as np
import pytest
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_md.tests.test_aimd_mcp import _router


def test_irregular_regional_slopes_stdio(tmp_path):
    md = pytest.importorskip("mdtraj")
    top = tmp_path / "top.gro"
    top.write_text(
        "cell\n3\n    1ELE     AU    1   0.000   0.000   0.000\n    2MOL      C    2   0.100   0.100   0.100\n    2MOL      N    3   0.200   0.100   0.100\n 2 2 2\n"
    )
    ticks = np.array([0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14], dtype=np.int32)
    paths = []
    slopes = []
    for i, x in enumerate([0.125 * ticks, 0.5 * (ticks % 3 == 1)]):
        coords = np.tile(
            [[0.0, 0.0, 0.0], [0.25, 0.0, 0.125], [0.5, 0.0, 0.25]], (len(ticks), 1, 1)
        )
        coords[:, 1, 0] = (x + 0.25) % 2
        path = tmp_path / f"trace-{i}.trr"
        with md.open(str(path), "w") as writer:
            writer.write(
                coords,
                time=ticks * 0.25,
                step=ticks,
                box=np.tile(2 * np.eye(3), (len(ticks), 1, 1)),
            )
        paths.append(str(path))
        # Independent native endpoint pairs, not the lag of the saved-frame index.
        msd = [
            np.mean(
                [
                    float(x[j] - x[k]) ** 2
                    for k, t in enumerate(ticks)
                    for j, u in enumerate(ticks)
                    if u - t == lag
                ]
            )
            for lag in (1, 2, 3)
        ]
        slopes.append(float((msd[2] - msd[0]) / 0.5))
    assert slopes == pytest.approx([0.25, -0.375])

    async def invoke():
        async with _router(tmp_path) as client:
            await client.call_tool("chem_compute_list_servers", {"compact": True})
            target = dict(server="md-analysis", tool="md_analysis_interface")
            schema = await client.call_tool("chem_compute_list_tools", dict(target, detail="full"))
            assert (
                "transport_fit_ps"
                in schema.structuredContent["tools"][0]["inputSchema"]["properties"]
            )
            args = skill_example(
                "chem-md-real-compute-runbook", "md_analysis_interface", case="signed_transport"
            )
            args.update(topology=str(top), paths=paths[:1])
            args["replicas"][0]["paths"] = paths[1:]
            reply = await client.call_tool("chem_compute_call_tool", dict(target, arguments=args))
            payload = reply.structuredContent
            assert payload["status"] == "ok", str(payload)
            return payload["result"]

    result = asyncio.run(invoke())
    layers = [row["transport"]["C"][0] for row in result["replicas"]]
    assert layers[0]["candidate_diffusion_cm2_s"] == pytest.approx(0.000625)
    assert layers[1]["status"] == "negative_msd_slope"
    ensemble = result["transport"]["C"][0]
    assert ensemble["candidate_diffusion_cm2_s"]["mean"] is None
    assert ensemble["candidate_diffusion_cm2_s"]["status"] == "negative_member_slope"
    assert ensemble["survivor_minus_cohort_cm2_s"]["mean"] is None
    signed = ensemble["signed_slope_nm2_ps"]
    assert signed["mean"] == pytest.approx(np.mean(slopes))
    assert signed["sem"] == pytest.approx(0.3125)
    assert signed["contributing_replicas"] == 2 and signed["negative_members"] == 1
    assert signed["lags_ps"] == [0.25, 0.5, 0.75]
    assert ensemble["signed_survivor_minus_cohort_slope_nm2_ps"]["mean"] == pytest.approx(0)
    blocks = layers[1]["blocks"]["signed_slope_nm2_ps"]
    assert blocks["contributing_blocks"] == 2 and "contributing_replicas" not in blocks
