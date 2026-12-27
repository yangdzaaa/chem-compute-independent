import numpy as np
import pytest
from chem_compute_md.interface import analyze_frames


def frames():
    return dict(
        times_ps=[0, 1, 2, 3],
        boxes_nm=[[2, 2, 2]] * 4,
        xyz_nm=[[[0, 0, 1.9], [x, 0, 0.1], [x, 0, 0.3]] for x in [1.8, 1.9, 0, 0.1]],
        surface=[0],
        carbon=[1],
        nitrogen=[2],
        edges_nm=[0, 0.3, 0.6],
        block_frames=2,
        orientation=[[1, 2]],
        rdf_edges_nm=[0, 0.25, 0.5],
    )


def test_boundary():
    result = analyze_frames(**frames())
    assert result["C"]["mol_L"] == pytest.approx([1 / 1.2 / 0.602214076, 0])
    assert result["N"]["mol_L"][0] == 0
    assert result["C"]["block_sem_mol_L"] == [0, 0]
    assert result["orientation_cos_z"] == [1, None]
    assert result["CN"]["coordination"] == [1, 1]
    assert result["CN"]["coordination_block_sem"] == [0, 0]
    assert result["orientation_block_sem"] == [0, None]
    assert result["CN"]["rdf"][0] == pytest.approx(8 / (4 * np.pi * 0.25**3 / 3))
    assert result["mobile_msd_nm2"] == pytest.approx([0, 0.01, 0.04, 0.09])
    assert result["C"]["continuous_survival"] == [1] * 4


@pytest.mark.parametrize("tilt", [0.0, 0.4])
def test_profile_reaches_half_cell_height_including_terminal_bin(tilt):
    data = frames()
    data.update(
        boxes_nm=[[[2, 0, 0], [0, 2, 0], [tilt, 0, 2]]] * 4,
        edges_nm=[0, 0.5, 1.0],
        xyz_nm=[[[0, 0, 0], [0, 0, 1], [0, 0, 1.01]]] * 4,
    )
    result = analyze_frames(**data)
    assert result["C"]["number_nm3"] == [0, 0.5]
    assert result["N"]["number_nm3"] == [0, 0]
    with pytest.raises(ValueError, match="half the shortest"):
        analyze_frames(**(data | dict(edges_nm=[0, 1.000000001])))


def test_alignment_snapshots_and_network():
    data = frames()
    for frame in data["xyz_nm"]:
        frame.append([frame[1][0] + 0.1, 0, 0.3])
        frame.append([frame[1][0], 0, 0.2])
    result = analyze_frames(
        **data,
        alignment=[1, 2, 3],
        extract=[2],
        hbonds=dict(triples=[[1, 4, 2]], max_da_nm=0.25, min_angle_deg=160),
    )
    assert max(result["aligned"]["rmsf_nm"]) < 1e-10
    assert result["hydrogen_bonds"][0]["occupancy"] == 1
    assert result["hydrogen_network"]["largest_component"] == [2] * 4
    assert result["snapshots"][0]["time_ps"] == 2


@pytest.mark.parametrize(
    "edit",
    [
        dict(times_ps=[0, 1, 1, 2]),
        dict(edges_nm=[0, 1.1]),
        dict(nitrogen=[1]),
        dict(block_frames=3),
    ],
)
def test_invalid(edit):
    with pytest.raises(ValueError):
        analyze_frames(**(frames() | edit))


def test_segments(tmp_path):
    md = pytest.importorskip("mdtraj")
    from chem_compute_md.interface import analyze_segments

    top = md.Topology()
    res = top.add_residue("MOL", top.add_chain())
    for element in [md.element.gold, md.element.carbon, md.element.nitrogen]:
        top.add_atom(element.symbol, element, res)
    data = frames()
    traj = md.Trajectory(
        np.array(data.pop("xyz_nm")),
        top,
        time=data.pop("times_ps"),
        unitcell_lengths=np.array(data.pop("boxes_nm")),
        unitcell_angles=np.full((4, 3), 90),
    )
    traj[0].save(str(tmp_path / "top.gro"))
    paths = []
    for i, segment in enumerate([traj[:2], traj[1:]]):
        paths.append(str(tmp_path / f"{i}.xtc"))
        # Trajectory.save restarts the XTC step counter for each slice.
        # This fixture saves every step, once per ps, across the restart.
        with md.open(paths[-1], "w") as stream:
            stream.write(segment.xyz, time=segment.time, step=segment.time.astype(np.int32),
                         box=segment.unitcell_vectors)
    result = analyze_segments(paths, str(tmp_path / "top.gro"), discard_ps=0, stride=1, **data)
    assert result["frames"] == 4
    assert result["duplicates_removed"] == 1
    assert result["mobile_msd_nm2"][-1] == pytest.approx(0.09, abs=1e-5)
    traj[:3].save(paths[0])
    common = dict(topology=str(tmp_path / "top.gro"), discard_ps=0, stride=1, **data)
    assert analyze_segments(paths, **common)["duplicates_removed"] == 2
    with pytest.raises(ValueError, match="reused"):
        analyze_segments(paths, replicas=[dict(paths=paths, seed=2)], seed=1, **common)
    second = str(tmp_path / "second.xtc")
    traj.xyz[:, 1, 2] = 0.28
    traj.save(second)
    result = analyze_segments(paths, replicas=[dict(paths=[second], seed=2)], seed=1, **common)
    expected = 0.5 / 1.2 / 0.602214076
    assert result["ensemble"]["C"]["mol_L"] == pytest.approx([expected, expected])
    assert result["ensemble"]["C"]["replica_sem_mol_L"] == pytest.approx([expected, expected])
    with pytest.raises(ValueError, match="conflicting"):
        analyze_segments([paths[0], second], **common)


def test_multiple_origins():
    data = frames()
    data["xyz_nm"][-1][1][0] = 0.3
    data["xyz_nm"][1][1][2] = 0.8
    result = analyze_frames(**data, max_lag_frames=2)
    assert result["C"]["survival_all_origins"] == pytest.approx([1, 0.5, 0])
    assert result["C"]["lateral_msd_nm2"] == pytest.approx([0, 0.11 / 3, 0.1])
    assert result["C"]["block_sem_mol_L"][0] == pytest.approx(0.25 / 1.2 / 0.602214076)
