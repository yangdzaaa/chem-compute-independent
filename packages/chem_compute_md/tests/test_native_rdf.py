"""One periodic shell calculation across four native trajectory readers."""

import asyncio
import json

import numpy as np
import pytest
from chem_compute_md.interface import analyze_segments
from packages.chem_compute_md.tests.test_aimd_mcp import _router
from packages.chem_compute_md.tests.test_bulk_rdf import TOOL, XYZ, _fixture

POINTS = XYZ % 2
ARGS = dict(
    detail="rdf",
    rdf_sites={"reference": [0], "neighbors": [1, 2, 3]},
    rdf_edges_nm=[0, 0.2, 0.47, 0.79],
    discard_ps=0.25,
    stride=2,
    expected_last_step=60,
)
CLOCK = dict(frame_interval_fs=250, step_interval=20, first_step=0, first_time_ps=0)


def _check(result):
    assert result["frames"] == 2
    assert result["time_range_ps"] == [0.25, 0.75]
    delta = POINTS[[1, 3], 1:] - POINTS[[1, 3], :1]
    d = np.linalg.norm(delta - 2 * np.rint(delta / 2), axis=2)
    edges = np.array(ARGS["rdf_edges_nm"])
    hist = np.histogram(d, edges)[0]
    ideal = 4 * np.pi / 3 * np.diff(edges**3) * 3 * 2 / 8
    np.testing.assert_array_equal(result["rdf"]["pair_counts"], hist)
    np.testing.assert_allclose(result["rdf"]["g_r"], hist / ideal)
    np.testing.assert_allclose(result["rdf"]["coordination"], hist.cumsum() / 2)


@pytest.mark.parametrize("engine,dt", [("lammps_real", 12.5), ("lammps_metal", 0.0125)])
def test_dump_overlap_sorted_ids(tmp_path, engine, dt):
    args = _fixture(tmp_path)
    labels = ["Na", "O", "O", "O"]
    ids = [10, 20, 80, 100]
    frames = []
    for i, positions in enumerate(POINTS):
        frames.append(
            f"ITEM: TIMESTEP\n{i * 20}\nITEM: NUMBER OF ATOMS\n4\n"
            "ITEM: BOX BOUNDS pp pp pp\n0 20\n0 20\n0 20\nITEM: ATOMS id element x y z\n"
            + "".join(
                f"{ids[j]} {labels[j]} " + " ".join(map(str, positions[j] * 10)) + "\n"
                for j in [3, 1, 2, 0]
            )
        )
    a, b = tmp_path / "a.dump", tmp_path / "b.dump"
    a.write_text("".join(frames[:3]))
    b.write_text("".join(frames[2:]))
    params = dict(
        paths=[str(a), str(b)],
        topology=args["topology"],
        native=dict(engine=engine, dt=dt, step_interval=20, first_step=0, topology_symbols=labels),
        **ARGS,
    )
    result = analyze_segments(**params)
    _check(result)
    assert result["duplicates_removed"] == 1
    assert result["rdf"]["lammps_ids"] == dict(reference=[10], neighbors=[20, 80, 100])
    spec=params["native"].copy()
    spec.pop("topology_symbols")
    probe = params | dict(
        topology=None,
        native=spec | dict(order_from_dump=True),
        rdf_sites=dict(reference=dict(element="Na"), neighbors=dict(element="O", expected_count=3)),
    )
    embedded = analyze_segments(**probe)
    _check(embedded)
    assert embedded["rdf"]["lammps_ids"] == result["rdf"]["lammps_ids"]
    b.write_text(frames[2] + frames[3].replace("100 O", "100 C"))
    with pytest.raises(ValueError, match="inconsistent LAMMPS elements"):
        analyze_segments(**probe)
    b.write_text(frames[2] + frames[3].replace("100 O", "101 O"))
    with pytest.raises(ValueError):
        analyze_segments(**params)


def test_openmm_dcd(tmp_path):
    md = pytest.importorskip("mdtraj")
    pytest.importorskip("MDAnalysis")
    pytest.importorskip("openmm")
    from openmm import Vec3, app, unit

    args = _fixture(tmp_path)
    top = md.load_topology(args["topology"]).to_openmm()
    top.setPeriodicBoxVectors(tuple(Vec3(*row) for row in 2 * np.eye(3)) * unit.nanometer)
    dcd = tmp_path / "trajectory.dcd"
    with dcd.open("wb") as f:
        writer = app.DCDFile(f, top, 0.0125 * unit.picoseconds, firstStep=0, interval=20)
        for positions in POINTS:
            writer.writeModel(positions * unit.nanometer)
    spec = dict(engine="openmm", dt=0.0125, step_interval=20, first_step=0, check_header=True)
    params = dict(paths=[str(dcd)], topology=args["topology"], native=spec, **ARGS)
    _check(analyze_segments(**params))
    with pytest.raises(ValueError, match="spacing"):
        analyze_segments(**(params | dict(native=spec | dict(dt=0.025))))


def _frames():
    ase = pytest.importorskip("ase")
    return [
        ase.Atoms(
            "NaOOO",
            positions=positions * 10,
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
        for i, positions in enumerate(POINTS)
    ]


def test_xdatcar(tmp_path):
    io = pytest.importorskip("ase.io")
    path = str(tmp_path / "XDATCAR")
    io.write(path, _frames(), format="vasp-xdatcar")
    result = analyze_segments(paths=[path], topology=path, aimd=CLOCK, **ARGS)
    _check(result)
    assert result["xdatcar_markers"] == dict(first=1, last=4, interval=1)


def test_mlmd_stdio(tmp_path):
    io = pytest.importorskip("ase.io")
    frames = _frames()
    names = ["a.extxyz", "b.extxyz"]
    for i, name in enumerate(names):
        io.write(tmp_path / name, frames[2 * i : 2 * i + 2])

    async def invoke():
        async with _router(tmp_path) as session:
            await session.call_tool("chem_compute_list_servers", {"compact": True})

            async def call(**kwargs):
                reply = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(
                        server="md-analysis",
                        tool=TOOL,
                        arguments=dict(project_root=str(tmp_path), **kwargs),
                    ),
                )
                payload = reply.structuredContent
                assert payload["status"] == "ok", str(payload)[:800]
                return payload["result"]

            result = await call(
                **ARGS,
                paths=names,
                aimd=CLOCK,
                extract=[1],
                execute=True,
                profile_report=dict(destination="review", label="MLMD", export_snapshots=True),
            )
            _check(result)
            assert result["mlmd"]["checkpoint_chain_verified"] is False
            row = result["profile_report"]["conditions"][0]
            (snap,) = row["snapshot_index"]
            assert [snap[k] for k in ("step", "source_frame", "joined_frame", "time_ps")] == [
                60,
                1,
                3,
                0.75,
            ]
            root = tmp_path / "review"
            atoms = io.read(root / snap["file"])
            np.testing.assert_allclose(atoms.positions, POINTS[3] * 10)
            np.testing.assert_allclose(atoms.cell.array, np.eye(3) * 20)
            assert atoms.pbc.all()
            profile = json.loads((root / "profile-0.json").read_text())
            assert profile["replicas"][0]["mlmd"] == result["mlmd"]
            for name in names:
                (tmp_path / name).unlink()
            replay = await call(
                saved_profiles=[
                    dict(label="MLMD", path="review/profile-0.json", sha256=row["profile_sha256"])
                ]
            )
            fresh = replay["profile_report"]["conditions"][0]
            np.testing.assert_allclose(fresh["g_r"]["mean"], result["rdf"]["g_r"])
            assert fresh["site_summary"] == result["rdf"]["site_summary"]

    asyncio.run(invoke())
