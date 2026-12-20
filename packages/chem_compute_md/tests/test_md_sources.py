import pytest
from chem_compute_md.bias import profile
from chem_compute_md.interface import analyze_segments


def test_colvar(tmp_path):
    path = tmp_path / "COLVAR"
    path.write_text("#! FIELDS time d metad.rbias\n0 .5 1\n1 1.5 3\n2 .5 1\n3 1.5 3\n")
    opts = dict(
        edges=[0, 1, 2],
        temperature_k=300,
        blocks=2,
        reference_bin=0,
        colvar=dict(
            path=str(path),
            cv="d",
            cv_unit="nm",
            bias="metad.rbias",
            energy_unit="kJ/mol",
            time_unit="ps",
        ),
    )
    value = profile(**opts)
    assert value["pmf_kj_mol"] == pytest.approx([2, 0])
    assert value["relative_sem_kj_mol"] == [0, 0]
    path.write_text(path.read_text() + "0 .5 1\n")
    with pytest.raises(ValueError, match="time"):
        profile(**opts)


def test_aimd_decimal_grid_includes_exact_first_time(tmp_path):
    from ase import Atoms
    from ase.io import write

    path = tmp_path / "restart.extxyz"
    write(path, [Atoms("AuCN", positions=[[0, 0, 0], [2, 0, 1], [3, 0, 2]], cell=[20] * 3, pbc=True)] * 8)
    result = analyze_segments(
        [str(path)], str(path), 0.0012, 1, block_frames=2, surface=[0], carbon=[1],
        nitrogen=[2], edges_nm=[0, 0.5], extract=[0],
        aimd=dict(frame_interval_fs=0.3, first_step=4, step_interval=2, first_time_ps=0.0006),
    )
    assert result["frames"] == 6 and result["snapshots"][0]["step"] == 8


def test_aimd_joint_blocks_read_embedded_topology_once_without_mdtraj(tmp_path, monkeypatch):
    import hashlib
    import sys

    from ase import Atoms
    from ase.io import write

    path = tmp_path / "embedded.extxyz"
    write(path, [Atoms("AuCN", positions=[[0, 0, 0], [2, 0, 1], [3, 0, 2]], cell=[20] * 3, pbc=True)] * 4)
    calls = []
    original = hashlib.file_digest

    def observe(file, algorithm):
        calls.append(file.name)
        return original(file, algorithm)

    monkeypatch.setattr(hashlib, "file_digest", observe)
    monkeypatch.setitem(sys.modules, "mdtraj", None)
    result = analyze_segments(
        [str(path)], str(path), 0, 1, block_frames=2, surface=[0], carbon=[1],
        nitrogen=[2], edges_nm=[0, 0.5], joint_blocks=True,
        aimd=dict(frame_interval_fs=1, first_step=0, step_interval=1),
    )["joint_blocks"]
    assert result["topology"] == result["segments"][0]
    assert calls == [str(path)]
    assert result["blocks"][0]["joint_occupied_frames"] == [2]


@pytest.mark.parametrize("name", ["aimd.extxyz", "CO@Cu.extxyz"])
def test_aimd(tmp_path, name, monkeypatch):
    import ase.io
    from ase import Atoms
    from ase.io import write

    path = tmp_path / name
    frames = [
        Atoms("AuCN", positions=[[0, 0, 0], [19 + i, 0, 2], [1 + i, 0, 3]], cell=[20] * 3, pbc=True)
        for i in range(4)
    ]
    write(path, frames)
    options = dict(
        paths=[str(path)], topology=str(path), discard_ps=0, stride=1,
        aimd=dict(frame_interval_fs=2, first_step=10, step_interval=2),
        carbon=[1],
        nitrogen=[2],
        surface=[0],
        edges_nm=[0, 0.5],
        block_frames=2,
        extract=[2],
    )
    with pytest.raises(ValueError, match="declared final step"):
        analyze_segments(**options, expected_last_step=18)
    result = analyze_segments(**options, expected_last_step=16)
    assert result["snapshots"][0]["step"] == 14
    assert result["lag_ps"][-1] == pytest.approx(0.006)
    assert result["mobile_msd_nm2"][-1] == pytest.approx(0.09)
    original = ase.io.iread

    def changed(*args, **kwargs):
        yield from original(*args, **kwargs)
        write(path, frames[:2])

    monkeypatch.setattr(ase.io, "iread", changed)
    with pytest.raises(ValueError, match="source changed"):
        analyze_segments(**options)
