"""LAMMPS 22 Jul 2025 update 4 can remap x at read_restart."""

import numpy as np
import pytest
from chem_compute_md.interface import analyze_segments


def dump(step, x, *, y=2, box=20, columns="x y z", atom_type=2):
    return f"""ITEM: TIMESTEP
{step}
ITEM: NUMBER OF ATOMS
3
ITEM: BOX BOUNDS pp pp pp
0 {box}
0 20
0 20
ITEM: ATOMS id type {columns}
1 1 1 2 9
2 {atom_type} {x} {y} 11
3 3 2.988 5 11
"""


@pytest.fixture
def join(tmp_path):
    pytest.importorskip("mdtraj")
    top = tmp_path / "top.gro"
    top.write_text(
        "test\n3\n    1MET     AU    1   0.100   0.200   0.900\n"
        "    2MOL      C    2   1.998   0.200   1.100\n"
        "    3MOL      N    3   0.300   0.500   1.100\n2 2 2\n"
    )
    first, last = tmp_path / "a.lammpstrj", tmp_path / "b.lammpstrj"

    def run(overlap, *, x="20.015", columns="x y z", tail=None):
        first.write_text(dump(0, 19.985) + dump(10, 19.995) + dump(20, x, columns=columns))
        last.write_text(overlap + (dump(30, 0.025) if tail is None else tail))
        return analyze_segments(
            [str(first), str(last)],
            str(top),
            0,
            1,
            block_frames=2,
            surface=[0],
            carbon=[1],
            nitrogen=[2],
            edges_nm=[0, 0.5],
            extract=list(range(4)),
            expected_last_step=30,
            native=dict(
                engine="lammps_real",
                first_step=0,
                step_interval=10,
                dt=1,
                type_symbols=["Au", "C", "N", "C"],
            ),
        )

    return run


def test_campaign_keeps_native_ids_and_step_grid(join):
    from chem_compute_campaign.md_profile import Analysis

    result = join(dump(20, 0.0150006))
    first, *_, last = result["snapshots"]
    source = dict(
        result=result | dict(status="ok"),
        paths=[first["source_path"], last["source_path"]],
        topology=first["topology"],
        symbols=["Au", "C", "N"],
        particle_ids=result["lammps_ids"],
        surface=[0],
        carbon=[1],
        nitrogen=[2],
        sampling_ref="LAMMPS",
        temperature_k=300,
    )
    Analysis.model_validate(source).checked()
    with pytest.raises(ValueError, match="LAMMPS_particle_id_mismatch"):
        Analysis.model_validate(source | dict(particle_ids=[1, 3, 2])).checked()
    grid = result["declared_time_grid"]
    for incomplete in (
        dict(lammps_ids=None),
        dict(declared_time_grid=None),
        dict(declared_time_grid=dict(grid, engine="openmm")),
        dict(declared_time_grid=dict(grid, engine="other")),
        dict(declared_time_grid={key: val for key, val in grid.items() if key != "dt"}),
        dict(declared_time_grid=dict(grid, dt=True)),
        dict(declared_time_grid=dict(grid, first_step=False)),
    ):
        with pytest.raises(ValueError, match="native_step_grid"):
            Analysis.model_validate(source | dict(result=source["result"] | incomplete)).checked()
    metal = dict(grid, engine="lammps_metal", dt=0.001)
    Analysis.model_validate(
        source | dict(result=source["result"] | dict(declared_time_grid=metal))
    ).checked()
    result["snapshots"][2]["step"] += 1
    with pytest.raises(ValueError, match="native_step_grid_mismatch"):
        Analysis.model_validate(source).checked()


def test_periodic_cartesian_overlap_from_native_restart(join):
    r = join(dump(20, 0.0150006))
    assert r["duplicates_removed"] == 1
    assert r["lammps_type_evidence"]["periodic_restart_frames"] == 1
    assert [f["step"] for f in r["snapshots"]] == [0, 10, 20, 30]
    np.testing.assert_allclose(r["time_ps"], [0, 0.01, 0.02, 0.03])
    for a, b in [(20.015, 0.015), (-0.015, 19.985), (0.0150006, 20.015)]:
        assert join(dump(20, b), x=a)["duplicates_removed"] == 1


@pytest.mark.parametrize(
    "overlap",
    [
        dump(20, 0.0151),
        dump(20, 0.0150006, y=2.000001),
        dump(20, 0.0150006, box=20.001),
        dump(20, 20.015001),
        dump(20, 0.015, columns="xu yu zu"),
    ],
)
def test_overlap_is_not_a_general_coordinate_tolerance(join, overlap):
    with pytest.raises(ValueError, match="conflicting LAMMPS restart"):
        join(overlap)


def test_lammps_type_or_frame_loss_cannot_be_masked_by_periodicity(join):
    # Under the absolute ceiling but inconsistent with six-digit rendering.
    with pytest.raises(ValueError, match="conflicting LAMMPS restart"):
        join(dump(20, 0.0150006), x=20.01501)
    with pytest.raises(ValueError, match="nonfinite LAMMPS geometry"):
        join(dump(20, 20.015), tail=dump(30, "nan"))
    with pytest.raises(ValueError, match="atom types changed"):
        join(dump(20, 0.0150006, atom_type=4))
    with pytest.raises(ValueError, match="inconsistent LAMMPS steps"):
        join(dump(20, 20.015), tail=dump(40, 0.09))
    with pytest.raises(ValueError, match="truncated LAMMPS frame"):
        join(dump(20, 20.015), tail=dump(30, 0.025) + "ITEM: TIMESTEP\n40\n")


def test_restarted_tilted_cell_requires_whole_lattice_vectors():
    from chem_compute_md.trajectory_sources import _same_lammps_image

    cell = np.array([[2.0, 0, 0], [0.41, 2.0, 0], [0.2, 0.3, 2.0]])
    x = np.array([[0.3, 0.2, 0.1]])
    assert _same_lammps_image(x, x + cell[1] - cell[0], cell)
    assert not _same_lammps_image(x, x + np.array([0, 2, 0]), cell)
    assert not _same_lammps_image(x, x + cell[1], np.zeros((3, 3)))


@pytest.mark.parametrize("style,dt", [("real",1.25),("metal",0.00125)])
def test_dump_q_shared_steps_and_order(tmp_path, monkeypatch, join, style, dt):
    import hashlib
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    def frame(i, *, bias=0.0, missing=False, offset=0.0, swap=False, invalid=False):
        q = 0.1 * i + bias
        x = 20.015 if i == 3 and not swap else 0.015
        lines = dump(i * 10, x).splitlines()
        if not missing:
            lines[-4] += " q"
        rows = []
        for r in [2, 1, 0] if swap or i % 2 == 0 else [1, 0, 2]:
            line = lines[-3 + r]
            value = [-q, q + 0.02, 0.0][r]
            if invalid and r == 2:
                value = float("nan")
            rows.append(str([17, 23, 89][r]) + line[1:] + ("" if missing else f" {value}"))
        return f"ITEM: TIME\n{i * 10 * dt + offset}\n" + "\n".join([*lines[:-3], *rows]) + "\n"

    head = tmp_path / "a.lammpstrj"
    tail = tmp_path / "b.lammpstrj"
    units = f"ITEM: UNITS\n{style}\n"
    head.write_text(units + "".join(frame(i) for i in range(4)))
    rows = [frame(i, swap=True) for i in range(3, 9)]
    tail.write_text(units + "".join(rows))
    args = dict(
        paths=[str(head), str(tail)],
        topology=str(tmp_path / "top.gro"),
        block_frames=2,
        discard_ps=0.0125,
        stride=2,
        surface=[0],
        carbon=[1],
        nitrogen=[2],
        edges_nm=[-0.1, 0.1, 0.4],
        native=dict(
            engine=f"lammps_{style}",
            first_step=0,
            step_interval=10,
            dt=dt,
            type_symbols=["Au", "C", "N"],
        ),
        charge_profile=dict(lammps_q=True, electrode_atoms=[0]),
        expected_last_step=80,
    )

    def call(error=None, **updates):
        result = chem_compute_call_tool(
            dict(server="md-analysis", tool="md_analysis_interface", arguments=args | updates)
        )
        if error:
            assert result["status"] == "error" and error in str(result), str(result.get("error"))[
                :550
            ]
            return
        assert result["status"] == "ok", str(result.get("error"))[:550]
        return result["result"]

    result = call()
    assert result["lammps_ids"] == [17, 23, 89] and result["duplicates_removed"] == 1
    assert result["lammps_type_evidence"]["periodic_restart_frames"] == 1
    assert result["time_ps"] == pytest.approx([0.0125, 0.0375, 0.0625, 0.0875])
    profile = result["charge_profile"]
    assert not profile["cell_neutral"]
    assert profile["net_cell_charge_e"] == pytest.approx(0.02)
    assert profile["cumulative_e_nm2"] == pytest.approx([0, -0.1, 0.005])
    expected = np.array([[-i * 0.1, i * 0.1 + 0.02, 0.0] for i in (1, 3, 5, 7)], dtype="<f8")
    source = profile["lammps_q_source"]
    assert (source["first_step"], source["step_interval"]) == (10, 20)
    assert source["ordered_charges_sha256"] == hashlib.sha256(expected).hexdigest()
    args["native"]["order_from_dump"] = True
    call("without a separate topology")
    Path(args.pop("topology")).unlink()
    same = call(extract=[1])
    assert same["charge_profile"] == profile
    assert same["snapshots"][0]["atom_serials"] == [17, 23, 89]
    assert same["snapshots"][0]["atom_names"] == ["Au", "C", "N"]
    assert same["lammps_dump_order"]["particles"]==3
    for bad, reason in [
        (dict(bias=0.1), "restart q"),
        (dict(missing=True), "q column"),
        (dict(offset=0.1), "native clock"),
        (dict(invalid=True), "nonfinite LAMMPS q"),
    ]:
        tail.write_text(units + frame(3, swap=True, **bad) + "".join(rows[1:]))
        call(reason)
    tail.write_text(units + "".join(rows[:2]) + frame(5, missing=True) + "".join(rows[3:]))
    call("q column")
    # A discarded frame before the retained start also needs recorded charges.
    tail.write_text(units + "".join(rows))
    head.write_text(units + frame(0, missing=True) + "".join(frame(i) for i in range(1, 4)))
    call("q column")
    head.write_text("ITEM: UNITS\nlj\n" + "".join(frame(i) for i in range(4)))
    call("unit style")


@pytest.mark.parametrize(("style", "dt"), [("real", 1), ("metal", 0.001)])
def test_non_charge_dump_clock(tmp_path, style, dt):

    paths = [tmp_path / "a.dump", tmp_path / "b.dump"]

    def segment(unit, start, offset=0):
        return f"ITEM: UNITS\n{unit}\n" + "".join(
            f"ITEM: TIME\n{i * 10 * dt + offset}\n" + dump(i * 10, 2 + i * 0.3)
            for i in range(start, start + 3)
        )

    paths[0].write_text(segment(style, 0))
    paths[1].write_text(segment(style, 2))
    args = dict(
        paths=[str(p) for p in paths],
        topology=None,
        discard_ps=0,
        stride=1,
        native=dict(
            order_from_dump=True,
            engine=f"lammps_{style}",
            first_step=0,
            step_interval=10,
            dt=dt,
            type_symbols=["Au", "C", "N"],
        ),
        surface=[0],
        carbon=[1],
        nitrogen=[2],
        edges_nm=[0, 0.5],
        block_frames=1,
    )
    result = analyze_segments(**args)
    assert result["time_ps"] == pytest.approx([0, 0.01, 0.02, 0.03, 0.04])
    assert result["duplicates_removed"] == 1
    paths[1].write_text(segment("metal" if style == "real" else "real", 2))
    with pytest.raises(ValueError, match="unit style"):
        analyze_segments(**args)
    paths[1].write_text(segment(style, 2, offset=0.5))
    with pytest.raises(ValueError, match="native clock"):
        analyze_segments(**args)
