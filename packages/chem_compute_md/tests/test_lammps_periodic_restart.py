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
