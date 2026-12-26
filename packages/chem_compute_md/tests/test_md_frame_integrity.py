"""End-to-end frame identity, restart boundaries and unit checks."""

import asyncio
from itertools import product

import numpy as np
import pytest
from chem_compute_md.interface import _vectors, analyze_segments
from chem_compute_md.trajectory_sources import colvar_data
from packages.chem_compute_core.tests._mcp_test_helpers import (
    router_stdio_parameters,
    skill_example,
)

SKILL = "chem-md-real-compute-runbook"


def test_skew_minimum_image_independent_of_chunking_and_lattice_basis():
    cell = np.array([[2.0, 0, 0], [1.8, 0.4, 0], [0, 0, 2.0]])
    direct = np.array([0.75, 0, 0])
    shifts = np.array(list(product(range(-4, 5), repeat=3))) @ cell
    candidates = direct + shifts
    expected = candidates[np.argmin(np.linalg.norm(candidates, axis=1))]
    assert expected == pytest.approx([0.55, 0.4, 0])
    assert _vectors(direct, cell) == pytest.approx(expected)
    # Another vector in the same frame previously changed the chosen image.
    assert _vectors(np.stack([direct, [0, 0, 1]]), cell)[0] == pytest.approx(expected)
    cells = np.stack([cell, cell, cell * 2])
    assert _vectors(np.stack([direct, direct, direct * 2]), cells) == pytest.approx(
        np.stack([expected, expected, expected * 2])
    )
    many = np.tile(direct, (9000, 1))
    assert _vectors(many, np.broadcast_to(cell, (len(many), 3, 3))) == pytest.approx(
        np.tile(expected, (len(many), 1))
    )


def _frames():
    from ase import Atoms

    return [
        Atoms(
            "AuCN",
            positions=[[0, 0, 0], [(7.5 * i) % 20, 0, 2], [(1 + 7.5 * i) % 20, 0, 3]],
            cell=[[20, 0, 0], [18, 4, 0], [0, 0, 20]],
            pbc=True,
            info={"aimd_step": 10 + 2 * i, "aimd_time_fs": 2 * i},
        )
        for i in range(4)
    ]


@pytest.mark.parametrize(
    "change",
    [
        {"aimd_step": 14},
        {"aimd_step": 12.5},
        {"aimd_time_fs": 0.002},
        {"aimd_time_fs": True},
        {},
        {"aimd_step": 12},
    ],
)
def test_embedded_clock_checked_before_discard_and_stride(tmp_path, change):
    from ase.io import write

    path = tmp_path / "CN@Au.extxyz"
    frames = _frames() + _frames()
    for i, frame in enumerate(frames):
        frame.info.update(aimd_step=10 + 2 * i, aimd_time_fs=2 * i)
    frames[1].info = change
    write(path, frames)
    args = skill_example(SKILL, "md_analysis_interface", case="aimd_literal")
    args.update(
        paths=[str(path)],
        topology=str(path),
        expected_last_step=24,
        discard_ps=0.004,
        stride=2,
        block_frames=1,
        joint_blocks=False,
    )
    with pytest.raises(ValueError, match="frame 1"):
        analyze_segments(**args)


@pytest.mark.parametrize(("unit", "step"), [("fs", "350"), ("ns", "0.00035")])
def test_decimal_colvar_time_limits(tmp_path, unit, step):
    from decimal import Decimal

    src = tmp_path / "COLVAR"
    src.write_text(
        "#! FIELDS time phi metad.rbias\n"
        + "".join(f"{Decimal(step) * i} {i} 0\n" for i in range(5))
    )
    spec = dict(path=str(src), cv="phi", bias="metad.rbias", time_unit=unit, energy_unit="kJ/mol")
    assert colvar_data(spec, [0.35, 1.05])[0]["samples"] == [1, 2, 3]
    assert colvar_data(spec, [0, 0.7])[0]["samples"] == [0, 1, 2]
    assert colvar_data(spec, [0.3500001, 1.05])[0]["samples"] == [2, 3]
    with pytest.raises(ValueError, match="requested time range"):
        colvar_data(spec, [0, 1.4000001])


def test_umbrella_sources_remain_bound_through_distance_analysis(tmp_path, monkeypatch):
    md = pytest.importorskip("mdtraj")
    from chem_compute_md.trajectory_sources import distance_windows

    from chem_compute_md import trajectory_stream

    top = tmp_path / "pair.gro"
    top.write_text(
        "pair\n2\n    1ARG     AR    1   0.100   0.100   0.100\n"
        "    2ARG     AR    2   1.700   0.100   0.100\n 2 2 2\n"
    )
    trr = tmp_path / "distance.trr"
    with md.open(str(trr), "w") as output:
        output.write(
            np.array([[[0, 0, 0], [1.6, 0, 0]]] * 4),
            box=np.tile(2 * np.eye(3), (4, 1, 1)),
            time=np.arange(4.0),
            step=np.arange(4, dtype=np.int32),
        )
    read = trajectory_stream.blocks

    def replace_after_read(*args, **kwargs):
        yield from read(*args, **kwargs)
        top.write_text(top.read_text().replace("pair", "changed"))

    monkeypatch.setattr(trajectory_stream, "blocks", replace_after_read)
    window = dict(path=str(trr), center=0.4, k=100)
    with pytest.raises(ValueError, match="umbrella source changed"):
        distance_windows([window], str(top), [0, 1], [0, 3])


def test_interface_and_metadynamics_frame_contract_stdio(tmp_path):
    from ase.io import write
    from mcp.client.stdio import stdio_client

    from mcp import ClientSession

    async def invoke():
        server = router_stdio_parameters(tmp_path)
        async with stdio_client(server) as streams, ClientSession(*streams) as session:
            await session.initialize()
            await session.call_tool("chem_compute_list_servers", {})

            async def call(name, args, error=None):
                response = await session.call_tool(
                    "chem_compute_call_tool", dict(server="md-analysis", tool=name, arguments=args)
                )
                body = response.structuredContent
                if error:
                    assert body["status"] == "error" and error in str(body["error"]), body
                    return
                assert body["result"] is not None, body
                assert body["stage_response"]["scientific_qualification_passed"] is False
                return body["result"]

            interface = "md_analysis_interface"
            bias = "md_analysis_bias"
            for name in (interface, bias):
                schema = await session.call_tool(
                    "chem_compute_list_tools", dict(server="md-analysis", tool=name, detail="input")
                )
                assert schema.structuredContent["tool_count"] == 1
            args = skill_example(SKILL, interface, case="aimd_literal")
            path = tmp_path / args["paths"][0]
            frames = _frames()
            frames[1].info["aimd_step"] = 14
            write(path, frames)
            await call(interface, args, "aimd_step")
            write(path, _frames())
            result = await call(interface, args)
            assert result["frame_clock_fields"] == ["aimd_step", "aimd_time_fs"]
            assert result["mobile_msd_nm2"] == pytest.approx([i**2 * 0.4625 for i in range(4)])
            assert result["snapshots"][0]["step"] == 14
            assert result["snapshots"][0]["time_ps"] == pytest.approx(0.004)
            assert result["snapshots"][0]["cell_nm"][1] == pytest.approx([1.8, 0.4, 0])
            req = skill_example(SKILL, bias, case="periodic_reweight_resume")
            req["time_range_ps"] = [0, 0.7]
            req["colvar"]["time_unit"] = "fs"
            header = "#! FIELDS time phi metad.rbias\n"
            (tmp_path / req["colvar"]["path"]).write_text(header + "0 -90 0\n350 90 0\n")
            next_file = tmp_path / "next.colvar"
            req["colvar"]["continuations"] = [str(next_file)]
            next_file.write_text(header + "1050 -90 0\n1400 90 0\n")
            await call(bias, req, "gap")
            next_file.write_text(header + "350 450 0\n700 -90 0\n1050 90 0\n")
            weights = await call(bias, req)
            assert weights["source"]["duplicates_removed"] == 1
            assert weights["source"]["samples"] == 3
            assert weights["probability_mass"] == pytest.approx([2 / 3, 1 / 3])
            req.update(
                colvar_segment_state=weights["colvar_segment_state"], time_range_ps=[0, 1.05]
            )
            refreshed = await call(bias, req)
            assert refreshed["source"]["reused_segments"] == 2
            assert refreshed["probability_mass"] == pytest.approx([0.5, 0.5])

    asyncio.run(invoke())
