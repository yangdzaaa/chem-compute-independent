"""Tracer and center-of-mass displacement without artificial interfacial selections."""

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest
from chem_compute_md.interface import analyze_segments
from packages.chem_compute_md.tests.test_aimd_mcp import _router
from packages.chem_compute_md.tests.test_bulk_hydrogen import TOOL, _water
from packages.chem_compute_md.tests.test_lammps_images import _args, _tilted
from packages.chem_compute_md.tests.test_lammps_periodic_restart import dump
from packages.chem_compute_md.tests.test_native_rdf import CLOCK


def _bulk(tmp_path, frames):
    args = _args(tmp_path, frames)
    for key in ("carbon", "nitrogen", "surface", "edges_nm", "transport_fit_ps"):
        args.pop(key)
    return dict(
        **args, detail="msd", msd_directional=dict(mobile_atoms=[1]), msd_block_max_lag_frames=3
    )


@pytest.mark.parametrize("columns", ["xsu ysu zsu", "x y z ix iy iz"])
def test_native_drift_and_centers(tmp_path, columns):
    frames, cell, lab, frac = _tilted(columns)
    args = _bulk(tmp_path, frames)
    args.update(
        molecules=[dict(bonds=[[1, 2]], masses_da=[12, 14])],
        msd_directional=dict(drift_atoms=[0]),
        stride=2,
    )
    result = analyze_segments(**args)
    block = result["block_msd"]
    assert block["observable"] == "molecular_com_self_msd"
    assert block["lammps_ids"] == [2, 3]
    assert block["lag_ps"] == [0.02, 0.04, 0.06]
    assert block["image_sampling"]["before_stride"] == 2
    assert block["lab_block_sem_nm2"] is None
    assert block["directional"]["origin_molecule_pairs_per_block"] == [3, 2, 1]
    assert result["duplicates_removed"] == 1
    material = np.zeros_like(lab)
    material[1:] = np.cumsum(np.diff(frac, axis=0) @ cell[1:], axis=0)
    for key, data in (("lab", lab), ("nonaffine", material)):
        com = (12 * data[:, 1] + 14 * data[:, 2]) / 26
        relative = (com - data[:, 0])[::2]
        expected = [
            np.mean(np.sum((relative[lag:] - relative[:-lag]) ** 2, axis=-1)) for lag in range(1, 4)
        ]
        np.testing.assert_allclose(block["directional"][key]["total"]["msd_nm2"], expected)


def test_bulk_wrapped_and_limits(tmp_path):
    args = _bulk(tmp_path, [dump(i * 10, (2 + 7 * i) % 20) for i in range(8)])
    args.update(stride=2)
    row = analyze_segments(**args)
    native = args["native"] | dict(order_from_dump=True)
    tracked = args | dict(
        topology=None,
        native=native,
        msd_directional=dict(mobile_atoms={"element": "C", "expected_count": 1}),
    )
    embedded = analyze_segments(**tracked)
    assert embedded["block_msd"]["lab_msd_nm2"] == row["block_msd"]["lab_msd_nm2"]
    alternate = tmp_path / "another.dump"
    alternate.write_text(
        "".join(
            dump(i * 10, 3 + i).replace("\n2 2 ", "\n4 2 ").replace("\n3 3 ", "\n5 3 ")
            for i in range(8)
        )
    )
    with pytest.raises(ValueError, match="LAMMPS dump order"):
        analyze_segments(**tracked, seed=4, replicas=[dict(seed=9, paths=[str(alternate)])])
    with pytest.raises(ValueError, match="element only"):
        analyze_segments(**(tracked | dict(msd_directional=dict(mobile_atoms={"atom_name": "C"}))))
    assert row["lammps_coordinates"]["displacement"] == "minimum_image"
    assert row["block_msd"]["lab_msd_nm2"] == pytest.approx((1.4 * np.arange(1, 4)) ** 2)
    with pytest.raises(ValueError, match="complete block"):
        analyze_segments(**(args | dict(discard_ps=0.02)))
    with pytest.raises(ValueError, match="drift"):
        analyze_segments(**(args | dict(msd_directional=dict(mobile_atoms=[1], drift_atoms=[1]))))
    with pytest.raises(ValueError, match="extract"):
        analyze_segments(**args, extract=[0])


def test_native_msd_stdio(tmp_path):
    md = pytest.importorskip("mdtraj")
    pytest.importorskip("MDAnalysis")
    pytest.importorskip("openmm")
    from openmm import Vec3, app, unit

    ase = pytest.importorskip("ase")
    io = pytest.importorskip("ase.io")
    args = _bulk(tmp_path, [dump(i * 10, 2 + 19 * i, columns="xu yu zu") for i in range(8)])
    water = md.load(_water(tmp_path)["topology"])
    top = water.topology.to_openmm()
    top.setPeriodicBoxVectors(tuple(Vec3(*row) for row in 2 * np.eye(3)) * unit.nanometer)
    positions = np.repeat(water.xyz.astype(float), 19, axis=0)
    positions[:, :, 0] = (positions[:, :, 0] + 0.6 * np.arange(19)[:, None]) % 2
    with (tmp_path / "sample.dcd").open("wb") as f:
        writer = app.DCDFile(f, top, 0.0125 * unit.picoseconds, firstStep=0, interval=20)
        for x in positions:
            writer.writeModel(x * unit.nanometer)
    frames = [
        ase.Atoms(
            "OHHOHH",
            positions=x * 10,
            cell=20 * np.eye(3),
            pbc=True,
            info=dict(
                md_step=20 * i,
                time_fs=250 * i,
                trajectory_id="probe",
                parent_id="fixture",
                model_sha256="a" * 64,
                mlp_energy_ev=-1.0,
            ),
        )
        for i, x in enumerate(positions)
    ]
    io.write(tmp_path / "XDATCAR", frames, format="vasp-xdatcar")
    io.write(tmp_path / "first.extxyz", frames[:6])
    io.write(tmp_path / "last.extxyz", frames[6:])

    async def invoke():
        async with _router(tmp_path) as session:
            await session.call_tool("chem_compute_list_servers", {"compact": True})

            async def call(payload):
                reply = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(
                        server="md-analysis",
                        tool=TOOL,
                        arguments=dict(project_root=str(tmp_path), **payload),
                    ),
                )
                data = reply.structuredContent
                assert data["status"] == "ok", str(data)[:700]
                return data["result"]

            report = await call(
                args | dict(execute=True, profile_report=dict(destination="review", label="dump"))
            )
            cond = report["profile_report"]["conditions"][0]
            stored = json.loads((tmp_path / "review/profile-0.json").read_text())["replicas"][0]
            assert stored["lammps_coordinates"]["displacement"] == "explicit"
            assert stored["block_msd"]["lammps_ids"] == [2]
            assert cond["msd_comparison"]["msd_nm2"] == pytest.approx((1.9 * np.arange(1, 4)) ** 2)
            for path in args["paths"]:
                Path(path).unlink()
            saved = await call(
                dict(
                    saved_profiles=[
                        dict(
                            path="review/profile-0.json",
                            label="dump",
                            sha256=cond["profile_sha256"],
                        )
                    ]
                )
            )
            assert (
                saved["profile_report"]["conditions"][0]["msd_comparison"] == cond["msd_comparison"]
            )
            args.update(
                paths=["sample.dcd"],
                topology="water.gro",
                native=dict(
                    engine="openmm", dt=0.0125, step_interval=20, first_step=0, check_header=True
                ),
                expected_last_step=360,
                stride=2,
                discard_ps=0.25,
                msd_directional=dict(mobile_atoms=[0, 3]),
            )
            for fmt in ("DCD", "XDATCAR", "MLMD"):
                if fmt == "XDATCAR":
                    args.pop("topology")
                    args.pop("native")
                    args.update(aimd=CLOCK, paths=["XDATCAR"])
                elif fmt == "MLMD":
                    args.update(paths=["first.extxyz", "last.extxyz"])
                row = await call(
                    args
                    | dict(
                        execute=True, profile_report=dict(label=fmt, destination="review-" + fmt)
                    )
                )
                archived = json.loads(
                    (tmp_path / ("review-" + fmt) / "profile-0.json").read_text()
                )["replicas"][0]
                if fmt == "MLMD":
                    assert archived["mlmd"]["checkpoint_chain_verified"] is False
                elif fmt == "XDATCAR":
                    assert archived["xdatcar_markers"]["last"] == 19
                else:
                    assert archived["source_format"] == "openmm-dcd"
                assert (row["blocks"], row["pending_frames"]) == (2, 1)
                block = row["block_msd"]
                assert block["mobile_site_summary"][0]["element"] == "O"
                assert block["lag_ps"] == [0.5, 1, 1.5]
                assert block["lab_msd_nm2"] == pytest.approx((1.2 * np.arange(1, 4)) ** 2, rel=1e-5)
                assert "resume_state" not in row

    asyncio.run(invoke())


def test_joined_dump_replicas(tmp_path):
    from chem_compute_md.msd_comparison import compare_msd

    args = _bulk(tmp_path, [dump(i * 10, 2 + 19 * i, columns="xu yu zu") for i in range(8)])
    other = tmp_path / "other.dump"
    other.write_text("".join(dump(i * 10, 2 + 3 * i, columns="xu yu zu") for i in range(8)))
    args.update(seed=3, replicas=[dict(seed=4, paths=[str(other)])])
    replicas = analyze_segments(**args)["replicas"]
    result = compare_msd(replicas, basis="lab", component="total")
    squared = np.arange(1, 4) ** 2
    assert result["msd_nm2"] == pytest.approx((1.9**2 + 0.3**2) * squared / 2)
    assert result["sem_nm2"] == pytest.approx((1.9**2 - 0.3**2) * squared / 2)
    # Same coordinates, but restart overlap absent and file boundaries changed.
    other.write_text("".join(dump(i * 10, 2 + 19 * i, columns="xu yu zu") for i in range(8)))
    with pytest.raises(ValueError, match="reused"):
        analyze_segments(**args)


def test_explicit_path_across_internal_chunks():
    from chem_compute_md.bulk_msd import bounded_msd

    t = np.arange(4111)
    cell = np.broadcast_to(np.eye(3) * 2, (len(t), 3, 3))
    lab = np.zeros((len(t), 1, 3))
    lab[:, 0, 0] = 1.4 * t
    result = bounded_msd(
        times_ps=t * 0.01,
        xyz_nm=lab % 2,
        boxes_nm=cell,
        stride=3,
        _step_lags_ps=t * 0.01,
        block_frames=10,
        msd_block_max_lag_frames=3,
        msd_directional={},
        molecule_blocks=[dict(count=1, start_index=0, bonds=[], masses_da=[20])],
        _lammps_lab_nm=lab,
        _lammps_origins_nm=np.zeros((len(t), 3)),
    )
    assert result["blocks"] == 137
    assert result["pending_frames"] == 1
    expected = (np.arange(1, 4) * 4.2) ** 2
    for key in ("lab", "nonaffine"):
        np.testing.assert_allclose(result["block_msd"][key + "_msd_nm2"], expected)
