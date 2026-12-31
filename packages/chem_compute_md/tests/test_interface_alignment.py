from pathlib import Path

import numpy as np
import pytest
from chem_compute_md.interface import analyze_frames
from packages.chem_compute_md.tests.test_interface import frames


def _rotating_chain():
    data = frames()
    chain = np.array([[0.14 * i, 0.04 * (i % 2), 0.0] for i in range(9)])
    for step, angle in enumerate(np.deg2rad([0, 20, 45, 65])):
        c, s = np.cos(angle), np.sin(angle)
        xyz = chain @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        wrapped = (xyz + np.array([1.75 + 0.1 * step, 1.7, 0.15])) % 2
        data["xyz_nm"][step] = [[0.0, 0.0, 1.9], *wrapped.tolist()]
    data.update(
        alignment=[9, 4, 1, 6],
        molecules=[dict(bonds=[[i, i + 1] for i in range(1, 9)], masses_da=[12.0] * 9)],
    )
    return data


def test_alignment_uses_bonds_through_unselected_atoms():
    data = _rotating_chain()
    aligned = analyze_frames(**data)["aligned"]
    assert max(aligned["rmsd_nm"]) < 1e-10
    assert max(aligned["rmsf_nm"]) < 1e-10
    assert aligned["indices"] == data["alignment"]
    assert aligned["image_policy"] == "bond_graph"
    data["xyz_nm"][-1][9][2] += 0.05
    deformed = analyze_frames(**data)["aligned"]
    assert deformed["rmsd_nm"][-1] > 0.001


def test_bonded_alignment_trr_via_router(tmp_path, monkeypatch):
    md = pytest.importorskip("mdtraj")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    args = _rotating_chain()
    topology = tmp_path / "chain.gro"
    topology.write_text(
        "chain\n10\n"
        + "".join(
            f"    1MOL  {name:>5}{i:5}   0.000   0.000   0.000\n"
            for i, name in enumerate(["S", "C", "N"] + ["C"] * 7, start=1)
        )
        + " 2 2 2\n"
    )
    xyz = np.asarray(args.pop("xyz_nm"))
    t = np.asarray(args.pop("times_ps"))
    cells = np.array([np.diag(box) for box in args.pop("boxes_nm")], dtype=float)
    cells[:, 1, 0] = 0.35
    # Input coordinates were wrapped in a rectangular cell. Rewrap the *same*
    # rigid chain into the sheared lattice instead, crossing both a and b.
    xyz[:, 1:, 0] -= 0.35 * (xyz[:, 1:, 1] < 1.5)
    paths = []
    for i, part in enumerate([slice(0, 3), slice(2, None)]):
        paths.append(str(tmp_path / f"part{i}.trr"))
        with md.open(paths[-1], "w") as writer:
            writer.write(xyz[part], time=t[part], step=t[part], box=cells[part])
    args.update(
        topology=str(topology),
        paths=paths,
        seed=23,
        discard_ps=0,
        stride=1,
        extract=[3],
    )

    def invoke():
        reply = chem_compute_call_tool(
            dict(server="md-analysis", tool="md_analysis_interface", arguments=args)
        )
        assert reply["status"] == "ok", str(reply)[:700]
        return reply["result"]

    result = invoke()
    assert result["duplicates_removed"] == 1
    assert result["snapshots"][0]["cell_nm"][1][0] == pytest.approx(0.35)
    whole = np.asarray(result["snapshots"][0]["whole_xyz_nm"])
    assert np.linalg.norm(whole[9] - whole[1]) == pytest.approx(1.12, abs=1e-6)
    assert np.linalg.norm(np.diff(whole[1:], axis=0), axis=1) == pytest.approx(
        np.full(8, np.hypot(0.14, 0.04)), abs=1e-6
    )
    assert result["frames"] == 4
    assert max(result["aligned"]["rmsd_nm"]) < 1e-6
    assert max(result["aligned"]["rmsf_nm"]) < 1e-6

    args.pop("molecules")
    unassigned = invoke()["aligned"]
    assert unassigned["image_policy"] == "first_atom_minimum_image"
    args["molecules"] = [
        dict(bonds=[[i, i + 1] for i in range(a, b)], masses_da=[12.0] * (b - a + 1))
        for a, b in [(1, 4), (5, 9)]
    ]
    assert invoke()["aligned"] == unassigned


def test_orientation_distinguishes_chain_endpoints_from_nearest_surface():
    data = _rotating_chain()
    for step, frame in enumerate(data["xyz_nm"]):
        for row in frame[1:]:
            row[2] = (row[0] - 1.75 - 0.1 * step + 0.1) % 2
            row[0] = 0.0
            row[1] = (row[1] - 1.7 + 0.2) % 2
    data.update(orientation=[[1, 9], [1, 0]], alignment=[0, 1, 4])
    result = analyze_frames(**data)
    end_to_end = np.cos(np.deg2rad([0, 20, 45, 65])).mean()
    to_surface = -0.2 / np.hypot(0.2, 0.2)
    assert result["orientation_cos_normal"][0] == pytest.approx((end_to_end + to_surface) / 2)
    assert result["orientation_vectors"] == dict(bond_graph_pairs=1, minimum_image_pairs=1)
    assert result["aligned"]["image_policy"] == "first_atom_minimum_image"
