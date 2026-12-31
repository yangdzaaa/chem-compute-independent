"""Reopen periodic analysis frames without reading paths copied out of old receipts."""

import csv
import hashlib
from pathlib import Path

import numpy as np
import pytest
from packages.chem_compute_md.tests.test_bulk_rdf import CELLS, TOOL, XYZ, T, _fixture
from packages.chem_compute_md.tests.test_native_rdf import ARGS, POINTS

ELEMENTS = [
    dict(residue_name="NA", atom_name="NA", element="Na"),
    dict(residue_name="HOH", atom_name="O", element="O"),
]


@pytest.fixture
def router(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    def call(options, dest=None, *, mapping=None, error=False):
        args = options.copy()
        if dest:
            report = dict(destination=dest, label="Extract", export_snapshots=True)
            if mapping is not None:
                report["snapshot_elements"] = mapping
            args.update(project_root=str(tmp_path), execute=True, profile_report=report)
        response = chem_compute_call_tool(dict(server="md-analysis", tool=TOOL, arguments=args))
        if error:
            assert response["status"] == "error", str(response)[:640]
            assert not (tmp_path / dest).exists()
            return
        assert response["status"] == "ok", str(response)[:700]
        return response["result"]

    return call


def _read(folder, reply):
    io = pytest.importorskip("ase.io")
    rows = reply["profile_report"]["conditions"][0]["snapshot_index"]
    first = rows[0]
    frames = io.read(folder / first["file"], index=":")
    with (folder / first["atom_order_file"]).open() as handle:
        order = list(csv.DictReader(handle))
    assert [r["element"] for r in order] == ["Na", "O", "O", "O"]
    for frame in frames:
        assert frame.get_chemical_symbols() == ["Na", "O", "O", "O"]
        np.testing.assert_array_equal(frame.arrays["topology_index"], [0, 1, 2, 3])
        assert frame.pbc.all() and frame.calc is None
    return rows, frames, order


def test_indexed_trr_snapshots(tmp_path, router):
    args = _fixture(tmp_path)
    base = router(args)
    update = args | dict(resume_state=base["resume_state"], extract=[3, 2, 0])
    router(update, "missing", error=True)
    router(update, "partial", mapping=ELEMENTS[:1], error=True)
    router(update, "duplicate", mapping=[*ELEMENTS, ELEMENTS[0]], error=True)
    reply = router(update, "picked", mapping=ELEMENTS)
    assert reply["new_frames"] == 0
    rows, frames, order = _read(tmp_path / "picked", reply)
    assert [r["residue_name"] for r in order] == ["NA", "HOH", "HOH", "HOH"]
    assert [r["source_frame"] for r in rows] == [1, 2, 0]
    assert rows[0]["source_path"].endswith("second.trr")
    assert (
        rows[0]["topology_sha256"]
        == hashlib.sha256(Path(args["topology"]).read_bytes()).hexdigest()
    )
    for index, atoms, i in zip(rows, frames, [3, 2, 0], strict=True):
        assert index["step"] == 4 * T[i]
        assert atoms.info["md_time_ps"] == T[i]
        np.testing.assert_allclose(atoms.cell, CELLS[i] * 10, atol=1e-6)
        np.testing.assert_allclose(atoms.positions, XYZ[i] * 10)


def test_checked_lammps_ids(tmp_path, router):
    top = _fixture(tmp_path)["topology"]
    ids = [10, 20, 80, 100]
    labels = ["Na", "O", "O", "O"]
    path = tmp_path / "atoms.dump"
    path.write_text(
        "".join(
            f"ITEM: TIMESTEP\n{i * 20}\nITEM: NUMBER OF ATOMS\n4\nITEM: BOX BOUNDS pp pp pp\n0 20\n0 20\n0 20\nITEM: ATOMS id element x y z\n"
            + "".join(
                f"{ids[j]} {labels[j]} " + " ".join(map(str, pos[j] * 10)) + "\n"
                for j in (3, 1, 0, 2)
            )
            for i, pos in enumerate(POINTS)
        )
    )
    args = dict(
        **ARGS,
        paths=[str(path)],
        topology=top,
        extract=[1],
        native=dict(
            engine="lammps_metal",
            dt=0.0125,
            step_interval=20,
            first_step=0,
            topology_symbols=labels,
        ),
    )
    router(args, "conflict", mapping=[ELEMENTS[0] | dict(element="N"), ELEMENTS[1]], error=True)
    reply = router(args, "sorted")
    rows, frames, order = _read(tmp_path / "sorted", reply)
    assert rows[0]["source_frame"] == 3 and rows[0]["step"] == 60
    assert [int(r["lammps_id"]) for r in order] == ids
    np.testing.assert_array_equal(frames[0].arrays["lammps_id"], ids)
    np.testing.assert_allclose(frames[0].positions, POINTS[3] * 10)


def test_dcd_snapshot_without_full_coordinates_in_reply(tmp_path, router):
    md = pytest.importorskip("mdtraj")
    pytest.importorskip("MDAnalysis")
    pytest.importorskip("openmm")
    from openmm import Vec3, app, unit

    gro = _fixture(tmp_path)["topology"]
    top = md.load_topology(gro).to_openmm()
    top.setPeriodicBoxVectors(tuple(Vec3(*row) for row in np.eye(3) * 2) * unit.nanometer)
    dcd = tmp_path / "short.dcd"
    with dcd.open("wb") as f:
        writer = app.DCDFile(f, top, 0.0125 * unit.picoseconds, firstStep=0, interval=20)
        for positions in POINTS:
            writer.writeModel(positions * unit.nanometer)
    args = dict(
        **ARGS,
        paths=[str(dcd)],
        topology=gro,
        extract=[0],
        response_detail="compact",
        native=dict(engine="openmm", dt=0.0125, step_interval=20, first_step=0, check_header=True),
    )
    reply = router(args, "dcd", mapping=ELEMENTS)
    assert not reply.get("snapshots")
    assert reply["snapshots_in_report"] == 1
    rows, frames, _ = _read(tmp_path / "dcd", reply)
    assert rows[0]["source_frame"] == 1 and rows[0]["step"] == 20
    np.testing.assert_allclose(frames[0].positions, POINTS[1] * 10, atol=1e-6)


def test_aimd_order_still_embedded(tmp_path, router):
    from packages.chem_compute_md.tests.test_native_rdf import CLOCK, _frames

    io = pytest.importorskip("ase.io")
    path = tmp_path / "XDATCAR"
    io.write(path, _frames(), format="vasp-xdatcar")
    args = dict(**ARGS, paths=[str(path)], aimd=CLOCK, extract=[0, 1])
    reply = router(args, "aimd")
    assert len(reply["snapshots"]) == 2
    rows = reply["profile_report"]["conditions"][0]["snapshot_index"]
    frames = io.read(tmp_path / "aimd" / rows[0]["file"], index=":")
    np.testing.assert_allclose(frames[1].positions, POINTS[3] * 10)


def test_xtc_indexed_snapshot(tmp_path, router):
    md = pytest.importorskip("mdtraj")
    args = _fixture(tmp_path)
    path = tmp_path / "sites.xtc"
    with md.open(str(path), "w") as writer:
        writer.write(XYZ, time=T, step=(4 * T).astype(np.int32), box=CELLS)
    reply = router(
        args | dict(paths=[str(path)], extract=[2], response_detail="compact"),
        "xtc",
        mapping=ELEMENTS,
    )
    assert "indexed_snapshots" not in reply and reply["snapshots_in_report"] == 1
    rows, frames, _ = _read(tmp_path / "xtc", reply)
    assert rows[0]["source_frame"] == 2 and rows[0]["source_segment"] == 0
    np.testing.assert_allclose(frames[0].positions, XYZ[2] * 10, atol=0.006)
