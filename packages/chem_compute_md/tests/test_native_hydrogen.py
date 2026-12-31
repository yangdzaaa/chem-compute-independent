"""Cross-check DCD, LAMMPS, XDATCAR and MLMD against periodic TRR observations."""

import asyncio
import csv
import json

import numpy as np
import pytest
from chem_compute_md.interface import analyze_segments
from packages.chem_compute_md.tests.test_aimd_mcp import _router
from packages.chem_compute_md.tests.test_bulk_hydrogen import OCCUPIED, TOOL, _water
from packages.chem_compute_md.tests.test_native_rdf import CLOCK


def _fixture(tmp_path):
    md = pytest.importorskip("mdtraj")
    args = _water(tmp_path)
    args.pop("sampling_tick_ps")
    args.pop("max_interval_ps")
    args.update(discard_ps=0.25, expected_last_step=140)
    top = md.load(args["topology"])
    positions = np.repeat(top.xyz, 8, axis=0)
    positions[~OCCUPIED, 3:, 0] += 0.3
    with md.open(str(tmp_path / "regular.trr"), "w") as writer:
        writer.write(
            positions,
            time=np.arange(8) * 0.25,
            step=np.arange(8, dtype="i") * 20,
            box=np.tile(2 * np.eye(3), (8, 1, 1)),
        )
    ref = analyze_segments(
        **(
            args
            | dict(
                paths=[str(tmp_path / "regular.trr")], sampling_tick_ps=0.25, max_interval_ps=0.25
            )
        )
    )
    return args, positions, ref


def _check(result, ref):
    assert result["frames"] == 7
    assert result["observed_time_range_ps"] == [0.25, 1.75]
    assert result["hydrogen_network"] == ref["hydrogen_network"]
    assert result["residence_event_page"] == ref["residence_event_page"]
    assert result["sampling_tick_ps"] == 0.25
    for actual, expected in zip(
        result["hydrogen_residence"], ref["hydrogen_residence"], strict=True
    ):
        assert all(actual[k] == v for k, v in expected.items())
    assert result["hydrogen_residence"][0]["time_occupancy"] == 0.5
    assert "resume_state" not in result


@pytest.mark.parametrize("engine,dt", [("lammps_real", 12.5), ("lammps_metal", 0.0125)])
def test_sorted_dump_ids_on_restart(tmp_path, engine, dt):
    args, positions, ref = _fixture(tmp_path)
    labels = list("OHHOHH")
    frames = [
        f"ITEM: TIMESTEP\n{i * 20}\nITEM: NUMBER OF ATOMS\n6\n"
        "ITEM: BOX BOUNDS pp pp pp\n0 20\n0 20\n0 20\nITEM: ATOMS id element x y z\n"
        + "".join(
            f"{10 * j + 3} {labels[j]} " + " ".join(map(str, x[j] * 10)) + "\n"
            for j in [5, 1, 0, 4, 3, 2]
        )
        for i, x in enumerate(positions)
    ]
    a, b = tmp_path / "first.dump", tmp_path / "second.dump"
    a.write_text("".join(frames[:4]))
    b.write_text("".join(frames[3:]))
    args.update(
        paths=[str(a), str(b)],
        native=dict(engine=engine, dt=dt, step_interval=20, first_step=0, topology_symbols=labels),
    )
    result = analyze_segments(**args)
    _check(result, ref)
    direct = args | dict(topology=None,native=args["native"] | dict(order_from_dump=True))
    _check(analyze_segments(**direct),ref)
    assert result["duplicates_removed"] == 1
    assert result["hydrogen_residence"][0]["lammps_ids"] == [3, 13, 33]
    with pytest.raises(ValueError, match="stride"):
        analyze_segments(**(args | dict(stride=2)))
    with pytest.raises(ValueError, match="sampling_tick_ps"):
        analyze_segments(**args, sampling_tick_ps=1.0)
    with pytest.raises(ValueError, match="atom indices"):
        analyze_segments(**(args | dict(hbonds=args["hbonds"] | dict(triples=[[0, 1, 6]]))))
    b.write_text("".join(frames[5:]))
    with pytest.raises(ValueError):
        analyze_segments(**args)


def test_clocked_hydrogen_stdio(tmp_path):
    md = pytest.importorskip("mdtraj")
    pytest.importorskip("MDAnalysis")
    pytest.importorskip("openmm")
    from openmm import Vec3, app, unit

    ase = pytest.importorskip("ase")
    io = pytest.importorskip("ase.io")
    args, positions, ref = _fixture(tmp_path)
    top = md.load_topology(args.pop("topology")).to_openmm()
    top.setPeriodicBoxVectors(tuple(Vec3(*row) for row in 2 * np.eye(3)) * unit.nanometer)
    with (tmp_path / "clock.dcd").open("wb") as f:
        writer = app.DCDFile(f, top, 0.0125 * unit.picoseconds, firstStep=0, interval=20)
        for x in positions:
            writer.writeModel(x * unit.nanometer)
    spec = dict(engine="openmm", dt=0.0125, step_interval=20, first_step=0, check_header=True)
    args.update(paths=["clock.dcd"], topology="water.gro", native=spec)
    frames = [
        ase.Atoms(
            "OHHOHH",
            positions=x * 10,
            cell=20 * np.eye(3),
            pbc=True,
            info=dict(
                md_step=i * 20,
                time_fs=i * 250,
                trajectory_id="probe",
                parent_id="fixture",
                model_sha256="a" * 64,
                mlp_energy_ev=-1.0,
            ),
        )
        for i, x in enumerate(positions)
    ]
    io.write(tmp_path / "XDATCAR", frames, format="vasp-xdatcar")
    io.write(tmp_path / "a.extxyz", frames[:5])
    io.write(tmp_path / "b.extxyz", frames[5:])

    async def invoke():
        async with _router(tmp_path) as session:
            await session.call_tool("chem_compute_list_servers", {"compact": True})
            for label in ("DCD", "AIMD", "MLMD"):
                if label == "AIMD":
                    args.pop("topology")
                    args.pop("native")
                    args.update(aimd=CLOCK, paths=["XDATCAR"])
                elif label == "MLMD":
                    args.update(paths=["a.extxyz", "b.extxyz"])
                reply = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(
                        server="md-analysis",
                        tool=TOOL,
                        arguments=dict(
                            project_root=str(tmp_path),
                            **args,
                            execute=True,
                            profile_hydrogen_triple=[0, 1, 3],
                            profile_report=dict(destination=label, label=label),
                        ),
                    ),
                )
                payload = reply.structuredContent
                assert payload["status"] == "ok", str(payload)[:700]
                result = payload["result"]
                _check(result, ref)
                dst = tmp_path / label
                with (dst / "hydrogen-lags.csv").open() as stream:
                    rows = list(csv.DictReader(stream))
                assert [float(row["lag_ps"]) for row in rows] == [0, 0.25, 0.5, 0.75]
                row = json.loads((dst / "profile-0.json").read_text())["replicas"][0]
                if label == "MLMD":
                    assert row["mlmd"]["checkpoint_chain_verified"] is False
                elif label == "AIMD":
                    assert row["xdatcar_markers"]["last"] == 8
                else:
                    assert row["source_format"] == "openmm-dcd"

    asyncio.run(invoke())
