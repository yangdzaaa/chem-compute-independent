"""Crossings between retained frames must not be folded back into the central cell."""

import asyncio

import numpy as np
import pytest
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_md.tests.test_aimd_mcp import _router


def _segments(tmp_path, *, dx=0.625, prefix="a", varying=False):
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
