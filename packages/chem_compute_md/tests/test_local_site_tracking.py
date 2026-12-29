"""Interface displacements keep explicit identities across extraction and replicas."""

import numpy as np
import pytest
from ase import Atoms
from ase.io import write
from chem_compute_md.interface import analyze_segments


def trajectory(path, defect=None):
    frames = []
    for i in range(8):
        a = Atoms(
            "MgOMgOCHN",
            positions=[
                [9.5, 5, 5],
                [0.5, 5, 5],
                [9.5, 6, 5],
                [2, 5, 5],
                [(9.9 + i * 0.1) % 10, 5, 7],
                [0.0, 5, 8],
                [3, 5, 6],
            ],
            cell=[10, 12, 16],
            pbc=True,
            info={"aimd_step": 2 * i},
        )
        a.set_array("id", np.arange(11, 18))
        if i == 3:
            if defect == "swap":
                a = a[[0, 3, 2, 1, 4, 5, 6]]
            if defect == "duplicate":
                a.arrays["id"][2] = 11
            if defect == "lost":
                del a.arrays["id"]
            if defect == "step":
                a.info["aimd_step"] = 8
        frames.append(a)
    write(path, frames)
    return dict(
        paths=[str(path)],
        topology=str(path),
        discard_ps=0,
        stride=1,
        surface=[0, 1, 2, 3],
        carbon=[4],
        nitrogen=[6],
        edges_nm=[0, 0.5],
        block_frames=2,
        extract=[0, 7],
        aimd=dict(first_step=0, step_interval=2, frame_interval_fs=1),
    )


def request():
    return dict(
        binding_index=4,
        axis_index=5,
        expected_atom_names=list(Atoms("MgOMgOCHN").symbols),
        expected_ids=list(range(11, 18)),
        sites=[
            dict(
                site_id="bridge",
                binding_indices=[0, 1],
                frame_indices=[0, 1, 2],
                outward_hint=[0, 0, 1],
            ),
            dict(site_id="top", binding_indices=[1]),
        ],
    )


@pytest.mark.parametrize("defect", ["swap", "duplicate", "lost", "step"])
def test_unselected_corrupt_id_or_step_is_not_skipped(tmp_path, defect):
    args = trajectory(tmp_path / "bad.extxyz", defect)
    with pytest.raises(ValueError, match="frame 3"):
        analyze_segments(**args)


def test_tracking_crosses_seam_in_nm_and_records_partial_replica(tmp_path):
    args = trajectory(tmp_path / "intact.extxyz")
    bad = trajectory(tmp_path / "bad.extxyz", "swap")
    result = analyze_segments(
        **args,
        site_tracking=request(),
        seed=1,
        isolate_failures=True,
        replicas=[dict(paths=bad["paths"], seed=2)],
    )
    assert result["status"] == "partial"
    assert result["failed_replicas"][0]["seed"] == 2
    a, b = result["replicas"][0]["snapshots"]
    assert a["atom_serials"] == list(range(11, 18))
    assert [a["step"], b["step"]] == [0, 14]
    assert a["site_tracking"]["nearest_site"] == "bridge"
    assert b["site_tracking"]["nearest_site"] == "top"
    bridge = a["site_tracking"]["sites"][0]
    assert bridge["local_nm"] == pytest.approx([-0.01, 0, 0.2])
    assert bridge["axis_cosine"] == pytest.approx(1 / np.sqrt(1.01))
    assert b["site_tracking"]["sites"][0]["local_nm"] == pytest.approx([0.06, 0, 0.2])


@pytest.mark.parametrize(
    "change,error",
    [
        ({"binding_index": 0}, "surface"),
        ({"expected_ids": list(range(7))}, "identity"),
        ({"expected_atom_names": ["O"] * 7}, "identity"),
        ({"axis_index": 4}, "axis"),
    ],
)
def test_wrong_identity_and_impossible_roles(tmp_path, change, error):
    args = trajectory(tmp_path / "intact.extxyz")
    with pytest.raises(ValueError, match=error):
        analyze_segments(**args, site_tracking=request() | change)


def test_site_tie_keeps_both_labels_and_atom_id_survives(tmp_path):
    from ase.io import read

    path = tmp_path / "ids.extxyz"
    args = trajectory(path)
    frames = read(path, index=":")
    for frame in frames:
        frame.arrays["atom_id"] = frame.arrays.pop("id")
        frame.positions[4, 0] = 0
    write(path, frames)
    labels = [dict(site_id=str(i), binding_indices=[i]) for i in (0, 1)]
    result = analyze_segments(**args, site_tracking=request() | dict(sites=labels))
    s = result["snapshots"][0]["site_tracking"]
    assert s["nearest_site"] is None
    assert s["tied_sites"] == ["0", "1"]
    assert s["binding_id"] == 15
    assert s["axis_unit_vector"] == pytest.approx([0, 0, 1])
    frames[5] = frames[5][[0, 3, 2, 1, 4, 5, 6]]
    write(path, frames)
    with pytest.raises(ValueError, match="frame 5"):
        analyze_segments(**args)


def test_site_tracking_requires_explicit_selection_and_consistent_images(tmp_path):
    from ase.io import read

    path = tmp_path / "ids.extxyz"
    args = trajectory(path)
    frames = read(path, index=":")
    frames[-1].positions[1, 0] = 4.5
    write(path, frames)
    with pytest.raises(ValueError, match=r"site bridge at step 14.*ambiguous"):
        analyze_segments(**args, site_tracking=request())
    del args["extract"]
    with pytest.raises(ValueError, match="explicit extract"):
        analyze_segments(**args, site_tracking=request())


def test_restart_site_skill_uses_sorted_lammps_identity(tmp_path):
    pytest.importorskip("mdtraj")
    from packages.chem_compute_core.tests._mcp_test_helpers import skill_example

    args = skill_example(
        "chem-md-real-compute-runbook", "md_analysis_interface", case="restart_site"
    )
    top = tmp_path / args["topology"]
    top.write_text(
        "test\n4\n    1MET     AU    1   0.100   0.200   0.900\n"
        "    2MOL      C    2   1.998   0.200   1.100\n"
        "    3MOL      N    3   0.300   0.500   1.100\n"
        "    4MOL      C    4   0.700   0.600   0.950\n2 2 2\n"
    )
    args["topology"] = str(top)
    paths = [tmp_path / path for path in args["paths"]]
    for n, path in enumerate(paths):
        path.parent.mkdir()
        lines = []
        for i in range(4) if n == 0 else range(3, 8):
            x = 19.985 + i * 0.01 - n * 20
            lines.append(
                f"ITEM: TIMESTEP\n{i * 10}\nITEM: NUMBER OF ATOMS\n4\nITEM: BOX BOUNDS pp pp pp\n"
                "0 20\n0 20\n0 20\nITEM: ATOMS id type x y z\n"
                f"4 4 7 6 9.5\n2 2 {x:.3f} 2 11\n3 3 3 5 11\n1 1 1 2 9\n"
            )
        path.write_text("".join(lines))
    args["paths"] = [str(p) for p in paths]
    result = analyze_segments(**args)
    assert result["duplicates_removed"] == 1
    assert [f["step"] for f in result["snapshots"]] == [0, 30, 40, 70]
    first, _, after, last = result["snapshots"]
    assert after["source_frame"] == 1 and after["source_path"] == str(paths[1])
    assert first["site_tracking"]["binding_id"] == last["site_tracking"]["binding_id"] == 2
    assert last["site_tracking"]["sites"][0]["displacement_nm"] == pytest.approx([-0.0945, 0, 0.2])
    args["site_tracking"]["expected_ids"] = [1, 4, 3, 2]
    with pytest.raises(ValueError, match="identity mismatch"):
        analyze_segments(**args)
