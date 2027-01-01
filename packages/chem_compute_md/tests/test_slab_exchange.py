"""Time-bound fixed-slab membership and source-pinned structural retrieval."""

import numpy as np
import pytest
from chem_compute_md.interface import analyze_segments


@pytest.fixture
def trajectory(tmp_path):
    md = pytest.importorskip("mdtraj")
    gro = tmp_path / "water.gro"
    gro.write_text(
        "water\n3\n    1HOH      O    1   0.000   0.000   0.000\n"
        "    1HOH     H1    2   0.100   0.000   0.000\n"
        "    1HOH     H2    3   0.000   0.100   0.000\n 2 2 2\n"
    )
    path = tmp_path / "water.xtc"
    xyz = np.zeros((6, 3, 3))
    xyz[:, :, 0] = np.array([1.96, 1.998, 0, 0.125, 0.25, 0.32])[:, None]
    xyz[:, 1, 0] += 0.1
    xyz[:, 2, 1] = 0.1
    with md.open(str(path), "w") as f:
        f.write(
            xyz % 2,
            time=1 + np.arange(6) * 0.25,
            step=np.arange(6),
            box=np.tile(2 * np.eye(3), (6, 1, 1)),
        )
    return dict(
        paths=[str(path)],
        topology=str(gro),
        seed=17,
        discard_ps=0,
        stride=1,
        detail="msd",
        block_frames=3,
        msd_block_max_lag_frames=2,
        molecules=[dict(bonds=[[0, 1], [0, 2]], masses_da=[16, 1, 1])],
    )


def test_slab_exchange(trajectory):
    slab = dict(axis="x", bounds_nm=[0, 0.25], basis="molecule_marker", atom_indices=[0])
    first = analyze_segments(**trajectory, slab_exchange=slab)
    assert "indexed_snapshots" not in first
    summary = first["slab_exchange"]
    enter, leave = summary["changes"]
    assert enter["entered"] == leave["left"] == [[0, 1, 2]]
    assert [r["time_ps"] for r in enter["turnover_frames"]] == [1.25, 1.5]
    assert [r["time_ps"] for r in leave["turnover_frames"]] == [1.75, 2]
    frames = analyze_segments(**trajectory, extract_turnover=enter["turnover_frames"])[
        "indexed_snapshots"
    ]
    assert frames[0]["whole_molecules"][0]["positions_nm"][1][0] > 2
    state = first["resume_state"]

    def reuse(query):
        result = analyze_segments(**trajectory, resume_state=state, slab_exchange=query)
        assert result["new_frames"] == 0
        return result["slab_exchange"]

    atom = reuse(slab | dict(basis="atom", atom_indices=[0, 1, 2]))
    assert atom["initial"] == [[1]]
    com = reuse(dict(axis="x", bounds_nm=[0, 0.25], basis="molecular_com"))
    assert [r["time_ps"] for r in com["changes"][0]["turnover_frames"]] == [1, 1.25]
    coarse = trajectory | dict(stride=2)
    sparse = analyze_segments(**coarse, slab_exchange=slab)["slab_exchange"]
    assert sparse["skipped_saved_frames_per_interval"] == 1
    assert sparse["between_observations"] == "unknown"
    event = sparse["changes"][0]
    assert [r["time_ps"] for r in event["turnover_frames"]] == [1, 1.5]
    with pytest.raises(ValueError, match="not retained"):
        analyze_segments(**coarse, extract_turnover=enter["turnover_frames"])
    with pytest.raises(ValueError, match="one marker"):
        reuse(slab | dict(atom_indices=[0, 1]))
    with pytest.raises(ValueError, match="bounds_nm"):
        reuse(slab | dict(bounds_nm=[0, 2.5]))
    with pytest.raises(ValueError, match="replaces extract"):
        analyze_segments(**trajectory, slab_exchange=slab, extract=[0])
