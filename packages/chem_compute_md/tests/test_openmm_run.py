import asyncio
import csv
import os
import sys
from pathlib import Path

import pytest


def test_openmm_engine_stdio(tmp_path):
    pytest.importorskip("openmm")
    md = pytest.importorskip("mdtraj")
    import numpy as np
    from mcp.client.stdio import stdio_client

    from mcp import ClientSession, StdioServerParameters

    gro = tmp_path / "input.gro"
    gro.write_text(
        "test\n3\n    1ARG     AR    1   0.100   0.100   0.100\n    2ARG     AR    2   0.900   0.900   0.900\n    3ARG     AR    3   1.500   1.500   1.500\n 2 2 2\n"
    )
    top = tmp_path / "test.top"
    top.write_text(
        "[ defaults ]\n1 2 yes 0.5 0.5\n[ atomtypes ]\nAR 18 39.95 0.0 A 0.34 0.99\n[ moleculetype ]\nARG 1\n[ atoms ]\n1 AR 1 ARG AR 1 0 39.95\n[ system ]\nArgon test\n[ molecules ]\nARG 3\n"
    )
    run = tmp_path / "output"
    arguments = dict(
        coordinate=str(gro),
        topology=str(top),
        output_dir=str(run),
        seeds=[11, 19],
        protocol=dict(
            temperature_k=300.0,
            pressure_bar=1.0,
            dt_ps=0.001,
            friction_per_ps=1.0,
            cutoff_nm=0.8,
            max_force_kj_mol_nm=10.0,
            em_iterations=30,
            nvt_steps=4,
            npt_steps=4,
            barostat_interval=2,
            production_steps=16,
            segment_steps=8,
            output_stride=2,
        ),
    )
    root = Path(__file__).resolve().parents[3]

    async def invoke():
        server = StdioServerParameters(
            command=sys.executable,
            args=[str(root / "tools/mcp/chem_mcp_server.py")],
            env={
                "PYTHONPATH": os.pathsep.join(map(str, (root / "packages").glob("*/src"))),
                "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
                "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
            },
        )
        async with stdio_client(server) as streams, ClientSession(*streams) as session:
            await session.initialize()
            await session.call_tool("chem_compute_list_servers", {})
            schema = await session.call_tool(
                "chem_compute_list_tools",
                dict(server="md-engine", tool="md_engine_openmm_run", detail="full"),
            )
            assert schema.structuredContent["tool_count"] == 1

            async def engine(args):
                reply = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-engine", tool="md_engine_openmm_run", arguments=args),
                )
                assert reply.structuredContent["result"] is not None, str(reply.structuredContent)
                return reply.structuredContent["result"]

            preview = await engine(arguments)
            assert preview["status"] == "planned", str(preview)
            assert not run.exists()
            started = await engine(dict(arguments, execute=True))
            assert started["status"] == "partial", str(started)
            assert [r["last_step"] for r in started["replicas"]] == [16, 16]
            result = await engine(dict(arguments, execute=True))
            assert result["status"] == "ok", str(result)
            for row in result["replicas"]:
                assert row["last_step"] == 24
                assert row["new_segments"] == row["reused_segments"] == 1
                assert row["temperature"]["degrees_of_freedom"] == 6
                assert row["interface_inputs"]["expected_last_step"] == 24
            segments = [[s["path"] for s in row["segments"]] for row in result["replicas"]]
            whole = await engine(
                dict(arguments, execute=True, max_segments=2, output_dir=str(tmp_path / "whole"))
            )
            assert whole["status"] == "ok"
            for resumed, uninterrupted in zip(result["replicas"], whole["replicas"], strict=True):
                for a, b in zip(resumed["segments"], uninterrupted["segments"], strict=True):
                    with md.open(a["path"]) as reader:
                        xyz, times, steps, boxes = reader.read()[:4]
                    with md.open(b["path"]) as reader:
                        reference = reader.read()
                    for actual, expected in zip(
                        (xyz, times, steps, boxes), reference[:4], strict=True
                    ):
                        np.testing.assert_array_equal(actual, expected)
                    with Path(a["thermo_path"]).open() as thermo:
                        rows = list(csv.DictReader(thermo, delimiter="\t"))
                    assert [int(row["step"]) for row in rows] == steps.tolist()
                    assert [float(row["time_ps"]) for row in rows] == pytest.approx(times)
                    assert [float(row["volume_nm3"]) for row in rows] == pytest.approx(
                        np.linalg.det(boxes)
                    )
                    assert all(float(row["kinetic_kj_mol"]) > 0 for row in rows)
                    assert all(np.isfinite(float(row["pressure_bar"])) for row in rows)
                    assert Path(a["checkpoint_path"]).is_file()
            analysis = await session.call_tool(
                "chem_compute_call_tool",
                dict(
                    server="md-analysis",
                    tool="md_analysis_interface",
                    arguments=result["replicas"][0]["interface_inputs"]
                    | dict(
                        replicas=[dict(seed=19, paths=segments[1])],
                        carbon=[1],
                        nitrogen=[2],
                        surface=[0],
                        edges_nm=[-0.9, 0, 0.9],
                        block_frames=4,
                        joint_blocks=True,
                    ),
                ),
            )
            observed = analysis.structuredContent["result"]
            evidence = observed["replicas"][0]["joint_blocks"]
            assert evidence["seed"] == 11
            assert evidence["blocks"][1]["first_step"] == 18
            assert evidence["blocks"][1]["last_step"] == 24
            assert evidence["blocks"][1]["C_mean_mol_L"] == pytest.approx(
                observed["replicas"][0]["C"]["block_means_mol_L"][1]
            )
            assert len(evidence["segments"][0]["sha256"]) == 64
            assert observed is not None, str(analysis.structuredContent)
            assert observed["replicas"][0]["time_ps"] == pytest.approx(
                [0.010, 0.012, 0.014, 0.016, 0.018, 0.020, 0.022, 0.024]
            )
            Path(segments[0][-1]).write_bytes(b"truncated")
            retry = await engine(dict(arguments, execute=True))
            assert retry["status"] == "partial"
            assert "identity changed" in retry["replicas"][0]["error"]
            assert retry["replicas"][1]["new_segments"] == 0

    asyncio.run(invoke())
