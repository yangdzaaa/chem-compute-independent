"""Crossings between retained frames must not be folded back into the central cell."""

import asyncio

import numpy as np
import pytest
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_md.tests.test_aimd_mcp import _router


def _segments(tmp_path, *, dx=0.625, prefix="a", varying=False, excursions=False):
    md = pytest.importorskip("mdtraj")
    top = tmp_path / "top.gro"
    top.write_text(
        "cell\n3\n    1ELE     AU    1   0.000   0.000   0.000\n    2MOL      C    2   0.100   0.100   0.100\n    2MOL      N    3   0.200   0.100   0.100\n 2 2 2\n"
    )
    steps = np.arange(30, dtype=np.int32)
    box = np.tile(np.eye(3) * 2, (len(steps), 1, 1))
    if varying:
        box[:, 0, 0] += steps / 128.0
        box[:, 1, 0] = 0.375
    frac = np.tile([[0.0, 0.0, 0.0], [0.125, 0.0, 0.125], [0.25, 0.0, 0.125]], (len(steps), 1, 1))
    frac[:, 1:, 0] += steps[:, None] * dx / 2
    if excursions:
        frac[[16, 17], 1, 2] = 0.375
        frac[29, 2, 2] = 0.375
    xyz = (frac % 1) @ box
    paths = []
    for i, ids in enumerate((steps[:18], steps[17:])):
        path = tmp_path / f"{prefix}-{i}.trr"
        with md.open(str(path), "w") as writer:
            writer.write(xyz[ids], time=ids * 0.25, step=ids, box=box[ids])
        paths.append(str(path))
    return paths, box, frac


def test_strided_msd_stdio(tmp_path):
    paths, _, _ = _segments(tmp_path)
    args = skill_example(
        "chem-md-real-compute-runbook", "md_analysis_interface", case="directional_msd"
    )
    args.update(
        topology=str(tmp_path / "top.gro"),
        paths=paths,
        stride=3,
        chunk_frames=2,
        msd_directional=dict(drift_atoms=[0], fit_ps=[0.75, 2.25]),
    )

    async def invoke():
        async with _router(tmp_path) as client:
            await client.call_tool("chem_compute_list_servers", {"compact": True})
            target = dict(server="md-analysis", tool="md_analysis_interface")
            schema = await client.call_tool("chem_compute_list_tools", dict(target, detail="full"))
            assert (
                "msd_directional"
                in schema.structuredContent["tools"][0]["inputSchema"]["properties"]
            )

            async def call(**options):
                reply = await client.call_tool(
                    "chem_compute_call_tool", dict(target, arguments=args | options)
                )
                value = reply.structuredContent
                assert value["status"] == "ok", str(value)
                return value["result"]

            prefix = await call(paths=paths[:1])
            rerun = await call(resume_state=prefix["resume_state"])
            fresh = await call(chunk_frames=17)
            assert fresh["block_msd"] == rerun["block_msd"]
            assert rerun["duplicates_removed"] == 1
            block = rerun["block_msd"]
            assert block["lag_ps"] == [0.75, 1.5, 2.25]
            expected = (np.arange(1, 4) * 3 * 0.625) ** 2
            np.testing.assert_allclose(block["nonaffine_msd_nm2"], expected)
            np.testing.assert_allclose(block["directional"]["lab"]["parallel"]["msd_nm2"], expected)
            assert block["image_sampling"][
                "max_displacement_over_half_min_height"
            ] == pytest.approx(0.625)

    asyncio.run(invoke())


def test_changing_box_strided_msd_replay(tmp_path):
    import hashlib
    import json

    from chem_compute_md.interface import analyze_segments
    from chem_compute_md.trajectory_state import json_state_numbers
    from chem_compute_md.trajectory_stream import _identity

    paths, box, frac = _segments(tmp_path, varying=True)
    args = skill_example(
        "chem-md-real-compute-runbook", "md_analysis_interface", case="directional_msd"
    )
    args.pop("paths")
    args.update(
        topology=str(tmp_path / "top.gro"),
        stride=3,
        chunk_frames=1,
        discard_ps=0.25,
        msd_directional=dict(drift_atoms=[0], fit_ps=[0.75, 2.25]),
    )
    part = analyze_segments(paths[:1], **args)
    state = json.loads(json.dumps(part["resume_state"]))
    result = analyze_segments(paths, resume_state=state, **args)
    assert result["recovery"]["reused_selected_frames"] == 6
    block = result["block_msd"]
    assert block == analyze_segments(paths, **dict(args, chunk_frames=42))["block_msd"]
    # Check each block's original image under deformation, and the arrival-cell integral.
    selected = np.arange(1, 30, 3).reshape(2, 5)
    lab = (frac[selected, 1:] - np.floor(frac[selected[:, :1], 1:])) @ box[selected]
    steps = np.diff(frac[:, 1:], axis=0) @ box[1:]
    nonaffine = steps.cumsum(axis=0)[selected - 1]
    for label, coords in (("lab", lab), ("nonaffine", nonaffine)):
        expected = [
            np.mean(np.sum((coords[:, lag:] - coords[:, :-lag]) ** 2, axis=-1))
            for lag in range(1, 4)
        ]
        np.testing.assert_allclose(block[label + "_msd_nm2"], expected, atol=1e-6)
    # Receipts made by the post-stride MIC estimator cannot be appended.
    options = {
        k: v
        for k, v in args.items()
        if k not in ("topology", "stride", "chunk_frames", "discard_ps", "detail")
    }
    settings = [_identity(args["topology"]), 0.25, 3, None, options]
    state["config"] = hashlib.sha256(
        b"reduced_mic_v4:" + json.dumps(json_state_numbers(settings), sort_keys=True).encode()
    ).hexdigest()
    state.pop("state_sha256")
    state["state_sha256"] = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
    replay = analyze_segments(paths, resume_state=state, **args)
    assert replay["recovery"]["reason"] == "msd_images_before_stride"
    assert replay["block_msd"] == block


def test_retained_origins_still_check_intermediate_frames(tmp_path, monkeypatch):
    from pathlib import Path

    paths, _, _ = _segments(tmp_path, varying=True, excursions=True)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    args = dict(
        topology=str(tmp_path / "top.gro"),
        paths=paths,
        stride=3,
        discard_ps=0,
        surface=[0],
        carbon=[1],
        nitrogen=[2],
        edges_nm=[0, 0.5],
        block_frames=5,
        max_lag_frames=9,
    )
    for opts in [args, args | dict(transport_fit_ps=[0, 0.75])]:
        reply = chem_compute_call_tool(
            dict(server="md-analysis", tool="md_analysis_interface", arguments=opts)
        )
        assert reply["status"] == "ok", str(reply)[:450]
        result = reply["result"]
        assert result["duplicates_removed"] == 1
        assert result["survival_sampling"]["maximum_observed_gap_ps"] == 0.25
        assert result["survival_sampling"]["observed_frames"] == 28
        assert result["origin_lags_ps"] == [i * 0.75 for i in range(10)]
        assert result["C"]["continuous_survival"] == [1] * 6 + [0] * 4
        assert result["N"]["continuous_survival"] == [1] * 10
        expected = []
        for k in range(10):
            observed = [
                not any(a <= frame <= a + k * 3 for frame in (16, 17))
                for a in range(0, 28 - k * 3, 3)
            ]
            expected.append(sum(observed) / len(observed))
        assert result["C"]["occupied_origins"] == list(range(10, 0, -1))
        assert result["C"]["survival_all_origins"] == pytest.approx(expected)
        assert result["C"]["intermittent_all_origins"] == [1] * 10


@pytest.mark.parametrize("stride, discard,block", [(1, 0, 5), (3, 0, 5), (2, 0.5, 2)])
def test_residence_lag_replay(tmp_path, stride, discard, block):
    from chem_compute_md.interface import analyze_segments

    paths, _, _ = _segments(tmp_path, varying=True, excursions=True)
    args = dict(
        topology=str(tmp_path / "top.gro"),
        stride=stride,
        discard_ps=discard,
        surface=[0],
        carbon=[1],
        nitrogen=[2],
        edges_nm=[0, 0.5],
        block_frames=block,
    )
    reference = analyze_segments(paths, **args, max_lag_frames=9)
    stream = args | dict(detail="density", residence_lag_frames=9)
    prefix = analyze_segments(paths[:1], **stream, chunk_frames=1)
    resumed = analyze_segments(paths, **stream, chunk_frames=2, resume_state=prefix["resume_state"])
    assert resumed["duplicates_removed"] == 1
    assert resumed["recovery"]["reused_closed_segments"] == 1
    lag = resumed["residence_lags"]
    assert lag == analyze_segments(paths, **stream, chunk_frames=22)["residence_lags"]
    again = analyze_segments(paths, **stream, resume_state=resumed["resume_state"])
    assert again["new_frames"] == 0 and again["residence_lags"] == lag
    assert lag["origin_lags_ps"] == reference["origin_lags_ps"]
    assert lag["observed_frames"] == reference["survival_sampling"]["observed_frames"]
    assert (
        lag["maximum_observed_gap_ps"] == reference["survival_sampling"]["maximum_observed_gap_ps"]
    )
    assert lag["time_range_ps"] == [reference["time_ps"][0], reference["time_ps"][-1]]
    for key in ("C", "N"):
        for field in ("occupied_origins", "survival_all_origins", "intermittent_all_origins"):
            assert lag[key][field] == reference[key][field]
        assert lag[key]["continuous_survival"] == reference[key]["continuous_survival"][:10]
    with pytest.raises(ValueError, match="use residence_lag_frames"):
        analyze_segments(paths, **args, detail="density", max_lag_frames=4)


def test_streamed_survival_stdio(tmp_path):
    paths, _, _ = _segments(tmp_path, excursions=True)
    tool = "md_analysis_interface"
    args = skill_example("chem-md-real-compute-runbook", tool, case="streamed_survival")
    args.update(
        topology=str(tmp_path / "top.gro"),
        paths=paths,
        chunk_frames=1,
        resume_encoding="gzip_base64",
    )

    async def invoke():
        async with _router(tmp_path) as client:
            await client.call_tool("chem_compute_list_servers", {"compact": True})

            async def call(**updates):
                reply = await client.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-analysis", tool=tool, arguments=args | updates),
                )
                result = reply.structuredContent
                assert result["status"] == "ok", str(result)[:450]
                return result["result"]

            first = await call(paths=paths[:1])
            resumed = await call(resume_state=first["resume_state"])
            assert resumed["recovery"]["reused_selected_frames"] == 6
            assert resumed["duplicates_removed"] == 1
            lag = resumed["residence_lags"]
            assert lag["C"]["continuous_pairs"][1] == 8
            assert lag["C"]["intermittent_pairs"][1] == 9
            assert lag["C"]["occupied_origins"][1] == 9
            assert lag["origin_lags_ps"] == [i * 0.75 for i in range(10)]
            assert (await call(edges_nm=[0, 0.125]))["residence_lags"]["N"][
                "survival_all_origins"
            ] == [None] * 10

    asyncio.run(invoke())


def test_saved_residence_comparison(tmp_path, monkeypatch):
    import csv
    import json
    from pathlib import Path

    paths, _, _ = _segments(tmp_path, excursions=True)
    tool = "md_analysis_interface"
    args = skill_example("chem-md-real-compute-runbook", tool, case="streamed_survival")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    def call(**options):
        reply = chem_compute_call_tool(
            dict(
                server="md-analysis",
                tool=tool,
                arguments=dict(project_root=str(tmp_path), **options),
            )
        )
        assert reply["status"] == "ok", str(reply)[:460]
        return reply["result"]["profile_report"]["conditions"]

    sources = []
    full = args.copy()
    del full["residence_lag_frames"]
    full.update(detail="full", stride=1, max_lag_frames=9)
    for name, opts in [("stream", args), ("complete", full)]:
        row = call(**opts, execute=True, profile_report=dict(destination=name, label=name))[0]
        sources.append(
            dict(path=f"{name}/profile-0.json", sha256=row["profile_sha256"], label=name)
        )
    for path in [*paths, tmp_path / "top.gro"]:
        Path(path).unlink()
    result = call(
        saved_profiles=sources,
        profile_residence_marker="C",
        execute=True,
        profile_report=dict(destination="again"),
    )
    assert [row["residence_lags"]["replicas"][0]["retained_stride"] for row in result] == [3, 1]
    dest = tmp_path / "again"
    with (dest / "residence.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 20
    assert [
        int(rows[1][k])
        for k in ("initially_occupied_origins", "surviving_origins", "reentered_origins")
    ] == [9, 8, 1]
    plot = json.loads((dest / "residence-retained.plot.json").read_text())
    assert [s["points"][1]["x"] for s in plot["datasets"]] == [0.75, 0.25]
    assert plot["datasets"][0]["points"][1]["y"] == pytest.approx(8 / 9)
    second = call(saved_profiles=sources, profile_residence_marker="N")
    assert second[0]["residence_lags"]["replicas"][0]["retained_origin_fraction"] == [1] * 10
