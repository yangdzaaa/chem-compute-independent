"""Bulk oxygen tracers, periodic rotation, chunk replay and no artificial interface."""

import asyncio
import json
from itertools import product

import numpy as np
import pytest
from chem_compute_md.interface import analyze_segments
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_md.tests.test_aimd_mcp import _router

TOOL = "md_analysis_interface"


def _water(tmp_path, step, segments):
    md = pytest.importorskip("mdtraj")
    top = tmp_path / "water.gro"
    if not top.exists():
        top.write_text(
            "water\n3\n    1HOH      O    1   1.875   0.100   0.125\n    1HOH     H1    2   1.971   0.100   0.125\n    1HOH     H2    3   1.851   0.193   0.125\n 2 2 2\n"
        )
    increments = np.asarray(list(product((-step, step), repeat=4)))
    x = np.column_stack([np.zeros(16), increments.cumsum(axis=1)]).ravel()
    ids = np.arange(2 * len(x) - 1, dtype=np.int32)
    xyz = np.tile([[1.875, 0.125, 0.125]] * 3, (len(ids), 1, 1))
    xyz[:, :, 0] += np.interp(ids / 2, np.arange(len(x)), x)[:, None]
    # Flip the molecule between sampled frames without translating its oxygen.
    signs = (-1.0) ** (ids // 2)
    xyz[:, 1, 0] += 0.09375 * signs
    xyz[:, 2, 0] -= 0.0234375 * signs
    xyz[:, 2, 1] += 0.09375 * signs
    parts = [ids[:61], ids[60:]] if len(segments) == 2 else [ids]
    for name, part in zip(segments, parts, strict=True):
        with md.open(str(tmp_path / name), "w") as writer:
            writer.write(
                xyz[part] % 2,
                time=part * 0.125,
                step=part,
                box=np.tile(np.eye(3) * 2, (len(part), 1, 1)),
            )


def test_bulk_water_restarts_and_rotation(tmp_path):
    files = ["a-1.trr", "a-2.trr"]
    _water(tmp_path, 0.0, files)
    args = dict(
        paths=[str(tmp_path / name) for name in files],
        topology=str(tmp_path / "water.gro"),
        detail="msd",
        discard_ps=0,
        stride=2,
        block_frames=5,
        msd_block_max_lag_frames=3,
        msd_directional=dict(mobile_atoms=[0]),
        chunk_frames=7,
    )
    first = analyze_segments(**(args | dict(paths=args["paths"][:1])))
    joined = analyze_segments(**args, resume_state=first["resume_state"])
    assert joined["duplicates_removed"] == 1 and joined["recovery"]["reused_selected_frames"] == 31
    assert joined["block_msd"] == analyze_segments(**(args | dict(chunk_frames=30)))["block_msd"]
    assert joined["block_msd"]["lab_msd_nm2"] == [0, 0, 0]
    assert joined["block_msd"]["mobile_site_summary"][0]["element"] == "O"
    moving = dict(msd_directional=dict(mobile_atoms=[1]))
    hydrogen = analyze_segments(**(args | moving))["block_msd"]
    assert hydrogen["lab_msd_nm2"] == pytest.approx([0.1875**2, 0, 0.1875**2])
    assert "vibrations" in hydrogen["interpretation"]
    assert hydrogen["mobile_site_summary"][0]["element"] == "H"
    with pytest.raises(ValueError, match="does not match"):
        analyze_segments(**(args | moving), resume_state=joined["resume_state"])
    with pytest.raises(ValueError, match="does not use"):
        analyze_segments(**args, surface=[2])
    _water(tmp_path, 0.0, ["copy.trr"])
    with pytest.raises(ValueError, match="trajectory reused between replicas"):
        analyze_segments(
            **args, seed=11, replicas=[dict(seed=19, paths=[str(tmp_path / "copy.trr")])]
        )


def test_bulk_tracer_stdio(tmp_path):
    args = skill_example("chem-md-real-compute-runbook", TOOL, case="bulk_tracer_msd")
    args.update(project_root=str(tmp_path), resume_encoding="gzip_base64")
    _water(tmp_path, 0.125, args["paths"])
    _water(tmp_path, 0.25, args["replicas"][0]["paths"])

    async def run():
        async with _router(tmp_path) as session:
            await session.call_tool("chem_compute_list_servers", {"compact": True})
            target = dict(server="md-analysis", tool=TOOL)
            schema = await session.call_tool("chem_compute_list_tools", dict(target, detail="full"))
            assert (
                "msd"
                in schema.structuredContent["tools"][0]["inputSchema"]["properties"]["detail"][
                    "enum"
                ]
            )

            async def call(payload, tool=TOOL, error=False):
                reply = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-analysis", tool=tool, arguments=payload),
                )
                content = reply.structuredContent
                assert content["status"] == ("error" if error else "ok"), str(content)[:960]
                return content.get("result")

            result = await call(args)
            assert result["detail"] == "msd" and result["resume_state"]["encoding"] == "gzip_base64"
            for row in result["replicas"]:
                assert not {"C", "N", "edges_nm"}.intersection(row)
                assert row["block_msd"]["mobile_atom_indices"] == [0]
                assert row["block_msd"]["mobile_site_summary"][0]["element"] == "O"
            report = result["profile_report"]["conditions"][0]
            motion = report["msd_comparison"]
            assert motion["observable"] == "atom_self_msd"
            assert motion["component"] == "total" and motion["dimensions"] == 3
            expected = np.arange(1, 4) * (0.125**2 + 0.25**2) / 2
            assert motion["msd_nm2"] == pytest.approx(expected)
            direct = {
                k: v
                for k, v in args.items()
                if k not in ("project_root", "profile_report", "execute")
            }
            direct.update(
                topology=str(tmp_path / args["topology"]),
                paths=[str(tmp_path / name) for name in args["paths"]],
                replicas=[dict(seed=19, paths=[str(tmp_path / "b.trr")])],
                resume_state=result["resume_state"],
                resume_response="delta",
            )
            resumed = await call(direct)
            assert resumed["msd_comparison"] == motion
            assert resumed["resume_state_delta"] == dict(upsert={}, removed_seeds=[])
            assert all(r["new_frames"] == 0 for r in resumed["replicas"])
            await call(direct | dict(msd_directional=dict(fit_ps=[0.25, 0.75])), error=True)
            handoff = motion["fit_handoff"]
            fit = await call(handoff["arguments"], handoff["tool"])
            candidate = expected[0] / 0.25 * 0.01 / 6
            assert fit["msd_fit_diagnostics"]["candidate_diffusion_cm2_s"] == pytest.approx(
                candidate
            )
            bundle = tmp_path / "water-review"
            assert not (bundle / "density.csv").exists() and not (bundle / "C.png").exists()
            plot = json.loads((bundle / "msd-0.plot.json").read_text())
            assert [p["y"] for p in plot["datasets"][-1]["points"]] == pytest.approx(expected)
            frozen = dict(
                project_root=str(tmp_path),
                saved_profiles=[
                    dict(
                        label="Water",
                        path=str(bundle / report["profile_file"]),
                        sha256=report["profile_sha256"],
                    )
                ],
            )
            for f in [*tmp_path.glob("*.trr"), tmp_path / "water.gro"]:
                f.unlink()
            saved = await call(frozen)
            assert saved["profile_report"]["conditions"][0]["msd_comparison"] == motion
            normal = await call(frozen | dict(msd_comparison=dict(basis="lab", component="normal")))
            assert normal["profile_report"]["conditions"][0]["msd_comparison"]["msd_nm2"] == [
                0,
                0,
                0,
            ]
            await call(frozen | dict(profile_edges_nm=[0, 0.5]), error=True)

    asyncio.run(run())
