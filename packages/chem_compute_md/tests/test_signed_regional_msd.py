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


def test_sparse_msd_report_and_archived_cohort(tmp_path):
    import csv
    import hashlib
    import json

    md = pytest.importorskip("mdtraj")
    args = skill_example(
        "chem-md-real-compute-runbook", "md_analysis_interface", case="regional_msd"
    )
    args["project_root"] = str(tmp_path)
    top = tmp_path / args["topology"]
    top.write_text(
        "cell\n3\n    1ELE     AU    1   0.000   0.000   0.000\n    2MOL      C    2   0.100   0.100   0.100\n    2MOL      N    3   0.200   0.100   0.100\n 2 2 2\n"
    )
    path = tmp_path / args["paths"][0]
    ticks = np.array([0, 2, 4, 7, 8, 9, 11, 12], dtype=np.int32)
    coords = np.zeros((len(ticks), 3, 3))
    coords[:, 1, 0] = (1.875 + 0.0625 * ticks) % 2
    coords[:, 1, 2] = [0.125, 0.125, 0.125, 0.75, 0.125, 0.75, 0.75, 0.75]
    coords[:, 2, 2] = 0.25
    with md.open(str(path), "w") as writer:
        writer.write(
            coords,
            time=ticks.astype(float),
            step=ticks,
            box=np.tile(2 * np.eye(3), (len(ticks), 1, 1)),
        )

    async def invoke():
        async with _router(tmp_path) as client:
            await client.call_tool("chem_compute_list_servers", {"compact": True})
            target = dict(server="md-analysis", tool="md_analysis_interface")
            schema = await client.call_tool("chem_compute_list_tools", dict(target, detail="full"))
            assert (
                "msd_comparison"
                in schema.structuredContent["tools"][0]["inputSchema"]["properties"]
            )

            async def call(options, tool="md_analysis_interface", error=None):
                reply = await client.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-analysis", tool=tool, arguments=options),
                )
                content = reply.structuredContent
                if error:
                    assert content["status"] == "error" and error in str(content["error"]), str(
                        content
                    )
                    return None
                assert content["status"] == "ok", str(content)
                return content["result"]

            fresh = await call(args)
            layer = fresh["profile_report"]["conditions"][0]
            curve = layer["msd_comparison"]
            assert curve["msd_nm2"] == [0, None, 0.015625, None, 0.0625]
            assert curve["replicas"][0]["origin_pairs"] == [4, 0, 2, 0, 1]
            assert curve["fit_handoff"]["arguments"]["time"] == [0, 2, 4]
            fit = await call(curve["fit_handoff"]["arguments"], curve["fit_handoff"]["tool"])
            assert fit["msd_fit_diagnostics"]["candidate_diffusion_cm2_s"] == pytest.approx(
                0.0000390625
            )
            review = tmp_path / "layer"
            plot = json.loads((review / "msd-0.plot.json").read_text())
            primary, other = plot["datasets"]
            assert [p["y"] for p in primary["points"]] == curve["msd_nm2"]
            assert other["style"]["dash"] == "dash"
            assert [p["y"] for p in other["points"]] == pytest.approx((0.0625 * np.arange(5)) ** 2)
            with (review / "msd.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            assert rows[1]["msd_nm2"] == "" and rows[1]["origin_pairs"] == "0"
            assert float(rows[1]["other_cohort_msd_nm2"]) == pytest.approx(0.0625**2)
            occupied = coords[:, 1, 2] < 0.5
            for lag, row in enumerate(rows):
                pairs = [
                    (i, j)
                    for i, x in enumerate(ticks)
                    for j, y in enumerate(ticks)
                    if y - x == lag and occupied[i]
                ]
                stay = sum(all(occupied[i : j + 1]) for i, j in pairs)
                end = sum(occupied[j] for _, j in pairs)
                assert int(row["initially_occupied_origins"]) == len(pairs)
                assert int(row["surviving_origins"]) == stay
                assert int(row["reentered_origins"]) == end - stay
                assert float(row["endpoint_occupied_fraction"]) == pytest.approx(end / len(pairs))
            assert rows[4]["reentered_origins"] == "1"
            top.unlink()
            path.unlink()
            archive = review / layer["profile_file"]
            request = dict(
                project_root=str(tmp_path),
                saved_profiles=[
                    dict(
                        path=str(archive),
                        label="Layer",
                        sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                    )
                ],
            )
            selection = args["msd_comparison"] | dict(cohort="initial")
            reply = await call(
                request
                | dict(
                    msd_comparison=selection, execute=True, profile_report=dict(destination="again")
                )
            )
            for slug, last in [("msd-retained", 1 / 3), ("msd-endpoint", 2 / 3)]:
                plot = json.loads((tmp_path / "again" / f"{slug}.plot.json").read_text())
                series = plot["datasets"][0]
                assert series["points"][-1]["y"] == pytest.approx(last)
                assert series["points"][-1]["x"] == 4 and series["style"]["width_pt"] == 0
                assert (tmp_path / "again" / f"{slug}.png").read_bytes().startswith(b"\x89PNG")
            initial = reply["profile_report"]["conditions"][0]["msd_comparison"]
            assert initial["fit_lag_ps"] == [0, 1, 2, 3, 4]
            assert initial["msd_nm2"] == pytest.approx((0.0625 * np.arange(5)) ** 2)
            await call(
                request | dict(msd_comparison=selection | dict(layer_nm=[0, 0.25])),
                error="split layers",
            )

    asyncio.run(invoke())


def test_survivor_means_use_joint_not_changing_lag_support():
    from chem_compute_md.interface import analyze_frames
    from chem_compute_md.msd_comparison import compare_msd

    times = np.array([0, 2, 4, 7, 8, 9, 11, 12], dtype=float)
    coords = np.zeros((len(times), 3, 3))
    coords[:, 1, 0] = (1.875 + 0.0625 * times) % 2
    coords[:, 2, 2] = 0.25
    runs = []
    for seed, marker_z in enumerate(
        ([0.125, 0.125, 0.125, 0.75, 0.125, 0.75, 0.75, 0.75], [0.125] * 8), start=1
    ):
        coords[:, 1, 2] = marker_z
        result = analyze_frames(
            times_ps=times,
            xyz_nm=coords,
            boxes_nm=np.tile(np.eye(3) * 2, (len(times), 1, 1)),
            surface=[0],
            carbon=[1],
            nitrogen=[2],
            edges_nm=[0, 0.5],
            block_frames=2,
            sampling_tick_ps=1,
            max_interval_ps=3,
            transport_fit_ps=[0, 4],
        )
        runs.append(result | dict(seed=seed))
    compared = compare_msd(runs, marker="C", layer_nm=[0, 0.5], cohort="survivors")
    assert compared["msd_nm2"] == [0, None, 0.015625, None, 0.0625]
    assert compared["sem_nm2"] == [0, None, 0, None, 0]
    assert compared["fit_status"] == "different_lag_support"
    assert "fit_handoff" not in compared


def test_regional_occupancy_zero_support_and_legacy():
    from chem_compute_md.msd_region_profile import _occupancy

    layer = dict(initially_occupied_origins=[8, 0, 4], surviving_origins=[8, 0, 0])
    legacy = _occupancy(layer, 3)
    assert legacy["retained_origin_fraction"] == [1, None, 0]
    assert "endpoint_occupied_fraction" not in legacy
    measured = _occupancy(layer | dict(reentered_origins=[0, 0, 2]), 3)
    assert measured["endpoint_occupied_fraction"] == [1, None, 0.5]
    with pytest.raises(ValueError, match="reentry"):
        _occupancy(layer | dict(reentered_origins=[0, 1, 2]), 3)
