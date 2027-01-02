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

    def call(options, dest=None, *, mapping=None, error=False, **static):
        args = options.copy()
        if dest:
            report = dict(destination=dest, label="Extract", export_snapshots=True, **static)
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
    assert reply["rdf"]["element_source"] == "caller_declared"
    assert reply["rdf"]["site_summary"]["reference"][0]["element"] == "Na"
    router(
        update | dict(topology_symbols=["N", "O", "O", "O"]), "wrong", mapping=ELEMENTS, error=True
    )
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


@pytest.mark.parametrize("embedded", [False, True])
def test_checked_lammps_ids(tmp_path, router, embedded):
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
        extract=[1],
        native=dict(
            engine="lammps_metal",
            dt=0.0125,
            step_interval=20,
            first_step=0,
            topology_symbols=labels,
        ),
    )
    if embedded:
        del args["native"]["topology_symbols"]
        args["native"]["order_from_dump"] = True
    else:
        args["topology"] = _fixture(tmp_path)["topology"]
    router(args, "conflict", mapping=[ELEMENTS[0] | dict(element="N"), ELEMENTS[1]], error=True)
    reply = router(args, "sorted", static_geometry_format="vasp", vasp_species_order=["O", "Na"])
    rows, frames, order = _read(tmp_path / "sorted", reply)
    assert rows[0]["source_frame"] == 3 and rows[0]["step"] == 60
    assert [int(r["lammps_id"]) for r in order] == ids
    if embedded:
        io = pytest.importorskip("ase.io")
        assert all(not r["residue_name"] for r in order)
        assert rows[0]["element_source"] == "checked_lammps_dump_order"
        handoff = rows[0]["static_geometry"]
        geometry = io.read(tmp_path / "sorted" / handoff["filename"], format="vasp")
        np.testing.assert_allclose(
            geometry.positions[handoff["source_to_label_atom_index"]], POINTS[3] * 10
        )
        assert np.array(ids)[handoff["label_to_source_atom_index"]].tolist() == [20, 80, 100, 10]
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


@pytest.mark.parametrize("engine", ["vasp", "cp2k", "qe"])
def test_single_point_geometry_on_resumed_extract(tmp_path, router, engine):
    io = pytest.importorskip("ase.io")
    args = _fixture(tmp_path)
    prior = router(args)
    update = args | dict(
        extract=[2, 1], resume_state=prior["resume_state"], response_detail="compact"
    )
    species = dict(vasp_species_order=["O", "Na"]) if engine == "vasp" else {}
    if engine == "vasp":
        for bad in [{}, dict(vasp_species_order=["O"])]:
            router(
                update,
                "invalid",
                mapping=ELEMENTS,
                error=True,
                static_geometry_format=engine,
                **bad,
            )
    reply = router(update, "geometry", mapping=ELEMENTS, static_geometry_format=engine, **species)
    assert reply["new_frames"] == 0
    dest = tmp_path / "geometry"
    rows, frames, _ = _read(dest, reply)
    for row, atoms, i in zip(rows, frames, [2, 1], strict=True):
        handoff = row["static_geometry"]
        assert handoff["engine"] == engine
        path = dest / handoff["filename"]
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest()
            == reply["profile_report"]["file_sha256"][path.name]
        )
        np.testing.assert_allclose(handoff["cell_angstrom"], CELLS[i] * 10, atol=1e-6)
        if engine == "vasp":
            loaded = io.read(path, format="vasp")
            assert loaded.get_chemical_symbols() == ["O", "O", "O", "Na"]
            np.testing.assert_allclose(loaded.cell, atoms.cell)
            assert handoff["label_to_source_atom_index"] == [1, 2, 3, 0]
            inverse = handoff["source_to_label_atom_index"]
            assert inverse == [3, 0, 1, 2]
            np.testing.assert_allclose(loaded.positions[inverse], atoms.positions)
        elif engine == "cp2k":
            loaded = io.read(path, format="xyz")
            assert loaded.get_chemical_symbols() == atoms.get_chemical_symbols()
            np.testing.assert_allclose(loaded.positions, atoms.positions)
        else:
            lines = path.read_text().splitlines()
            assert (
                lines[0] == "CELL_PARAMETERS angstrom" and lines[4] == "ATOMIC_POSITIONS angstrom"
            )
            np.testing.assert_allclose(np.loadtxt(lines[1:4]), atoms.cell)
            np.testing.assert_allclose(np.loadtxt(lines[5:], usecols=(1, 2, 3)), atoms.positions)
            assert [line.split()[0] for line in lines[5:]] == atoms.get_chemical_symbols()


def test_long_site_permutation_written_once_per_run():
    import json

    from chem_compute_md.interface_report import _snapshots

    names = ["H", "O"] * 65
    frames = [
        dict(
            atom_names=names,
            atom_indices=list(range(130)),
            nm_to_angstrom=10,
            seed=8,
            xyz_nm=np.arange(390).reshape(130, 3) / 100,
            cell_nm=5 * np.eye(3),
            step=i,
            time_ps=float(i),
            source_frame=i,
            source_path="window.extxyz",
            joined_frame=i,
            frame=i,
        )
        for i in (0, 1)
    ]
    run = dict(
        source_format="extxyz",
        ordered_symbols_sha256=hashlib.sha256(" ".join(names).encode()).hexdigest(),
        seed=8,
        snapshots=frames,
    )
    files, index = _snapshots(run, 0, None, "vasp", ["O", "H"])
    name = index[0]["static_geometry"]["permutation_file"]
    assert [filename for filename, _ in files].count(name) == 1
    assert name == index[1]["static_geometry"]["permutation_file"]
    table = json.loads(dict(files)[name])
    forward = np.asarray(table["source_to_label_atom_index"])
    reverse = np.asarray(table["label_to_source_atom_index"])
    np.testing.assert_array_equal(reverse[forward], np.arange(130))
    assert reverse[:65].tolist() == list(range(1, 130, 2))
    assert "source_to_label_atom_index" not in index[0]["static_geometry"]


def test_export_event_molecule(tmp_path, router):
    md = pytest.importorskip("mdtraj")
    io = pytest.importorskip("ase.io")
    _fixture(tmp_path)
    xyz = np.zeros((4, 4, 3))
    xyz[:, 1:, 0] = np.array([1.99, 0.02, 0.09, 0.18])[:, None]
    xyz[:, 2, 0] += 0.1
    xyz[:, 3, 1] += 0.1
    path = tmp_path / "slab.xtc"
    with md.open(str(path), "w") as f:
        f.write(
            xyz % 2,
            time=np.arange(4) * 0.25,
            step=np.arange(4),
            box=np.tile(np.eye(3) * 2, (4, 1, 1)),
        )
    args = dict(
        paths=[str(path)],
        topology=str(tmp_path / "sites.gro"),
        detail="msd",
        discard_ps=0,
        stride=1,
        block_frames=4,
        msd_block_max_lag_frames=2,
        molecules=[
            dict(bonds=[[1, 2], [1, 3]], masses_da=[16, 16, 16]),
            dict(atom_index=0, masses_da=[23]),
        ],
    )
    slab = dict(axis="x", bounds_nm=[0, 0.125], basis="molecule_marker", atom_indices=[1, 0])
    source = router(args | dict(slab_exchange=slab))
    event = source["slab_exchange"]["changes"][0]
    pick = args | dict(extract_turnover=event["turnover_frames"])
    ids = event["entered"][0]
    reply = router(pick, "event", mapping=ELEMENTS, snapshot_molecule_ids=ids)
    rows, box, _ = _read(tmp_path / "event", reply)
    isolated = rows[0]["isolated_molecule"]
    assert isolated["definition"] == args["molecules"][0]
    assert isolated["particle_ids"] == ids == [1, 2, 3]
    assert isolated["segment_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    fragments = io.read(tmp_path / "event" / isolated["file"], index=":")
    for frag, ref in zip(fragments, event["turnover_frames"], strict=True):
        assert not frag.pbc.any() and frag.arrays["topology_index"].tolist() == ids
        assert frag.info["md_time_ps"] == ref["time_ps"]
        assert frag.info["segment_sha256"] == ref["segment_sha256"]
        assert frag.info["source_frame"] == ref["source_frame"]
        assert frag.get_distance(0, 1) == pytest.approx(1, abs=1e-5)
    assert box[0].get_distance(1, 2) > 18
    assert isolated["selection_role"] == "entered" and isolated["checked_endpoints"] == 2
    assert fragments[0].info["selection_role"] == "entered"
    assert fragments[0].info["marker_id"] == 1
    router(pick, "unrelated", mapping=ELEMENTS, error=True, snapshot_molecule_ids=[0])
    control = router(
        pick,
        "reference",
        mapping=ELEMENTS,
        snapshot_molecule_ids=[0],
        snapshot_molecule_role="reference",
    )
    extra = _read(tmp_path / "reference", control)[0][0]["isolated_molecule"]
    assert extra["selection_role"] == "reference" and extra["particle_ids"] == [0]
    fake = [
        ref | dict(slab_event=ref["slab_event"] | dict(entered=[[0]]))
        for ref in event["turnover_frames"]
    ]
    router(
        args | dict(extract_turnover=fake),
        "fake",
        mapping=ELEMENTS,
        error=True,
        snapshot_molecule_ids=[0],
    )
    legacy = [
        {k: v for k, v in ref.items() if k != "slab_event"} for ref in event["turnover_frames"]
    ]
    old = router(
        args | dict(extract_turnover=legacy), "old", mapping=ELEMENTS, snapshot_molecule_ids=ids
    )
    assert (
        _read(tmp_path / "old", old)[0][0]["isolated_molecule"]["selection_role"]
        == "explicit_group_unverified_event"
    )
    com = router(
        args | dict(slab_exchange=dict(axis="x", bounds_nm=[0, 0.125], basis="molecular_com"))
    )
    leave = com["slab_exchange"]["changes"][0]
    one = router(
        args | dict(extract_turnover=leave["turnover_frames"][1:]),
        "one",
        mapping=ELEMENTS,
        snapshot_molecule_ids=ids,
    )
    record = _read(tmp_path / "one", one)[0][0]["isolated_molecule"]
    assert record["selection_role"] == "left" and record["checked_endpoints"] == 1
    router(pick, "partial", mapping=ELEMENTS, error=True, snapshot_molecule_ids=[1, 2])
    router(pick, "mixed", mapping=ELEMENTS, error=True, snapshot_molecule_ids=[0, 2, 3])
    router(
        args | dict(extract=[0]),
        "unpinned",
        mapping=ELEMENTS,
        error=True,
        snapshot_molecule_ids=ids,
    )


def test_find_event_export(router):
    from mcp_router_catalog import chem_compute_list_tools

    def found(query):
        rows = chem_compute_list_tools(dict(server="md-analysis", query=query))["tools"]
        return any(row["name"] == TOOL for row in rows)

    assert found("把进过这层的水拿出来做后续计算")
    assert found("提取进入选区的水分子结构")
    assert not found("把进过这层的访客列出来")
    assert not found("导出后续计算的能带")


def test_find_initial_water_return(router):
    from mcp_router_catalog import chem_compute_list_tools

    def names(query):
        return [row["name"] for row in chem_compute_list_tools(dict(query=query))["tools"]]

    for question in (
        "怎么知道原来最靠近阳离子的水离开后又回来了\uff1f",
        "水合层半径怎么选\uff1f",
        "从径向分布的第一极小值选配位半径",
        "第一层水分子停留多久",
        "钠离子周围的水跑出去又回来了吗\uff1f",
        "一开始在水合层的水分子什么时候首次离开\uff0c后来有没有返回\uff1f",
        "有这条轨迹\uff0c能取出离钠最近的完整水分子算相互作用能吗\uff1f",
    ):
        assert names(question)[0] == TOOL
    for unrelated in ("阳离子的氧化态怎么确定\uff1f", "访客离开后又回来了\uff1f", "离子离子"):
        assert TOOL not in names(unrelated)


def test_find_hydrogen_threshold_and_archived_pair(router):
    from mcp_router_catalog import chem_compute_list_tools

    def names(query):
        return [row["name"] for row in chem_compute_list_tools(dict(query=query))["tools"]]

    for query in (
        "这对水的氢键断了\uff0c是刚好过了几何阈值\uff0c还是相互作用能变了很多\uff1f",
        "水分子间的氢键变了\uff0c能对照前后两帧的单点能吗\uff1f",
        "从存档回看水对的相互作用能",
        "氢键驻留",
        "md_frozen_pair",
    ):
        assert names(query)[0] == TOOL
    for query in ("催化剂和表面的相互作用能怎么求\uff1f", "氢键氢键", "前后两个季度的用水量差多少\uff1f"):
        assert TOOL not in names(query)


def test_find_water_cluster_receipt_workflow(router):
    from mcp_router_catalog import chem_compute_list_tools

    for query in ("中心水与周围水相互作用多强", "水簇相互作用能", "冻结水簇"):
        first = chem_compute_list_tools(dict(query=query))["tools"][0]
        assert first["name"] == TOOL
        assert "frozen-water-environment.md" in first["description"]
    for query in ("中心原子磁矩", "晶簇形成能"):
        rows = chem_compute_list_tools(dict(query=query))["tools"]
        assert TOOL not in [row["name"] for row in rows]


def test_single_cluster_skill_replays_geometry_not_selection_or_energy(monkeypatch, capsys):
    import json
    import sys

    doc = (Path(__file__).resolve().parents[3] / ".codex/skills/chem-md-real-compute-runbook"
           / "references/frozen-water-environment.md").read_text()
    code = doc.split("## 只有整体水簇的一份关联回执")[1].split("```python\n")[1].split("```")[0]
    ids = [3, 4, 5, 9, 10, 11]
    symbols = ["O", "H", "H"] * 2
    positions = [[x, y, 0] for x in (-.25, 0) for y in (0, .1, -.1)]
    source = dict(source="sample", topology="water", center=9, neighbors=ids[:3],
                  length_unit="nm", pbc=[False]*3, charge=0, spin=0, equilibrated_after_ps=0)
    clock = dict(step=20, time_ps=.02, joined_frame=2, particle_ids=ids)
    atoms = [[s, [10*x for x in xyz]] for s, xyz in zip(symbols, positions, strict=True)]
    row = dict(**source, **clock, selection="exact_frame_time_ps", input_frame_count=1,
               cutoff_angstrom=3.5, observations={},
               fragments=dict(pyscf=dict(atom=atoms, unit="Angstrom", charge=0, spin=0)))
    frame = dict(**clock, positions=positions, symbols=symbols)
    cluster = dict(element_source="verified_openmm", handoff=dict(**source, frames=[frame]),
                   waters=[dict(particle_ids=ids[:3])])
    snap = dict(openmm_binding=dict(status="verified"),
                indexed_snapshots=[dict(shell=dict(water_cluster=cluster))])

    def run(*inputs):
        monkeypatch.setattr(sys, "argv", ["skill", *map(json.dumps, inputs)])
        exec(code, {})
        return json.loads(capsys.readouterr().out)

    first = run(row)
    assert first["replay"]["extract_times_ps"] == [.02]
    assert first["replay"]["shell"]["water_cluster"]["oxygen_ids"] == [3]
    assert first["scope"] == "geometry only" and "matched_geometry" not in first
    matched = run(row, snap)
    assert matched["matched_geometry"] and len(matched["center_water_triples"]) == 4
    assert matched["original_selection"] == matched["original_hbonds"] == "unknown"
    with pytest.raises(ValueError, match="source frame"):
        run(row | dict(step=21), snap)
    atoms[0][1][0] += 20
    with pytest.raises(ValueError, match="periodic image"):
        run(row, snap)
