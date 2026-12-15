import pytest
from chem_compute_md.interface import analyze_frames


def opts():
    return dict(
        times_ps=list(range(8)),
        boxes_nm=[[2] * 3] * 8,
        xyz_nm=[
            [[0, 0, 0], [0.15 if v else 0.8, 0, 0.1], [1.95 if v else 0.6, 0, 0.1]]
            for v in (0, 1, 1, 0, 1, 1, 1, 0)
        ],
        surface=[0],
        carbon=[1],
        nitrogen=[2],
        edges_nm=[0, 0.3],
        block_frames=2,
        molecules=[dict(bonds=[[1, 2]], masses_da=[12, 14])],
        shell=dict(center=0, radius_nm=0.2),
    )


def test_shell_with_ion():
    args = opts()
    for frame in args["xyz_nm"]:
        frame.append([0, 0, 1.91])
    args["molecules"].append(dict(atom_index=3, masses_da=[23]))
    shell = analyze_frames(**args)["shell"]
    assert shell["representative"]["atom_indices"] == [0, 1, 2, 3]
    assert shell["coordination"] == [1, 2, 2, 1, 2, 2, 2, 1]


def test_shell():
    result = analyze_frames(**opts())
    shell = result["shell"]
    assert shell["coordination"] == [0, 1, 1, 0, 1, 1, 1, 0]
    assert shell["entries"] == 2 and shell["exits"] == 2
    assert shell["residence"][0]["mean_complete_residence_ps"] == 2.5
    assert shell["joint_counts"][1] == [1, 1]
    assert shell["representative"]["atom_indices"] == [0, 1, 2]
    assert shell["representative"]["xyz_nm"][2][0] == pytest.approx(-0.05)
    assert len(result["snapshots"]) == 8
    with pytest.raises(ValueError, match="partition"):
        analyze_frames(**(opts() | dict(molecules=None)))


def test_thermo():
    thermo = dict(
        time_ps=list(range(8)),
        temperature_k=[300] * 8,
        pressure_bar=[1] * 4 + [3] * 4,
        temperature_limits=[295, 305, 2],
        pressure_limits=[0, 4, 0.5],
    )
    result = analyze_frames(**opts(), thermo=thermo)
    assert not result["equilibration"]["within_limits"]
    assert result["equilibration"]["pressure_bar"]["half_drift"] == 2
    assert result["shell"]["representative"] is None
    thermo["time_ps"][-1] = 6
    with pytest.raises(ValueError, match="time"):
        analyze_frames(**opts(), thermo=thermo)
