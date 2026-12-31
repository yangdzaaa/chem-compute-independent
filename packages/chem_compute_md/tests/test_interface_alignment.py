import csv
import hashlib
import json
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


@pytest.fixture
def trr(tmp_path, monkeypatch):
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

    def invoke(options=args):
        reply = chem_compute_call_tool(
            dict(server="md-analysis", tool="md_analysis_interface", arguments=options)
        )
        assert reply["status"] == "ok", str(reply)[:850]
        return reply["result"]

    return args, invoke


def test_bonded_alignment_trr_via_router(trr):
    args, invoke = trr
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


def test_archived_fit_without_trajectory(tmp_path, trr):
    args, invoke = trr
    saved = []
    reports = dict(project_root=str(tmp_path), profile_alignment=True, execute=True)
    expected = []
    md = pytest.importorskip("mdtraj")
    for label in ["rigid", "bent"]:
        if label == "bent":
            second = Path(args["paths"][-1])
            with md.open(str(second)) as reader:
                xyz, times, steps, cells, _ = reader.read()
            xyz[-1, 9, 2] += 0.05
            with md.open(str(tmp_path / "bent.trr"), "w") as writer:
                writer.write(xyz, time=times, step=steps, box=cells)
            args["paths"][-1] = str(tmp_path / "bent.trr")
            args["seed"] = 47
        expected.append(invoke()["aligned"])
        compact = invoke(
            dict(
                args,
                **reports,
                response_detail="compact",
                profile_report=dict(label=label, destination=label),
            )
        )
        assert compact["aligned"] == dict(image_policy="bond_graph", atoms_in_report=4)
        row = compact["profile_report"]["conditions"][0]
        saved.append(
            dict(label=label, path=f"{label}/profile-0.json", sha256=row["profile_sha256"])
        )
    for path in [*tmp_path.glob("*.trr"), *tmp_path.glob("*.gro")]:
        path.unlink()
    result = invoke(
        dict(**reports, saved_profiles=saved, profile_report=dict(destination="overlay"))
    )
    rows = result["profile_report"]["conditions"]
    assert '"rmsd_nm"' not in json.dumps(rows)
    peak = rows[1]["runs"][0]["alignment"]
    assert peak["max_rmsd_frame"] == 3 and peak["max_rmsd_time_ps"] == 3
    assert peak["max_rmsd_nm"] > 0.001
    for slug in ["rmsd", "rmsf"]:
        base = tmp_path / "overlay"
        data = (base / f"{slug}.csv").read_bytes()
        plot = json.loads((base / f"{slug}.plot.json").read_text())
        assert (base / f"{slug}.png").read_bytes().startswith(b"\x89PNG")
        values = list(csv.DictReader(data.decode().splitlines()))
        for i, ds in enumerate(plot["datasets"]):
            assert ds["source"]["source_sha256"] == hashlib.sha256(data).hexdigest()
            key = f"{slug}_nm"
            assert [float(r[key]) for r in values[i * 4 : i * 4 + 4]] == expected[i][key]
            axis = list(range(4)) if slug == "rmsd" else args["alignment"]
            assert [point["x"] for point in ds["points"]] == sorted(axis)
            assert [point["y"] for point in ds["points"]] == [
                expected[i][key][axis.index(x)] for x in sorted(axis)
            ]


def test_alignment_replay_requires_paired_fit_sites_and_policy():
    from chem_compute_md.interface_report import compare_profiles

    data = _rotating_chain()
    run = analyze_frames(**data)
    pair = [dict(label="reference"), dict(label="other")]
    for edit in [dict(indices=[9, 4, 1, 7]), dict(image_policy="first_atom_minimum_image")]:
        other = dict(run, aligned=run["aligned"] | edit)
        with pytest.raises(ValueError, match="matching fit atoms"):
            compare_profiles([run, other], pair, None, profile_alignment=True)
    data.pop("molecules")
    a = analyze_frames(**data)
    b = analyze_frames(**(data | dict(alignment=[1, 4, 9, 6])))
    with pytest.raises(ValueError, match="matching fit atoms"):
        compare_profiles([a, b], pair, None, profile_alignment=True)
    for edit in [dict(rmsd_nm=[0, 0, 0]), dict(image_policy=None)]:
        other = dict(run, aligned=run["aligned"] | edit)
        with pytest.raises(ValueError, match="alignment"):
            compare_profiles([run, other], pair, None, profile_alignment=True)


def test_alignment_plots_preserve_native_time_of_short_transient():
    from chem_compute_md.alignment_report import artifacts, capture, describe

    # A deliberately nonuniform observed clock; a uniform frame axis would shift this peak.
    times = np.arange(4096) * 0.5
    times[2050:] += 1.25
    rmsd = np.zeros(len(times))
    rmsd[2053] = 0.17
    trace = capture(
        dict(
            frames=len(times),
            time_ps=times.tolist(),
            aligned=dict(
                indices=[9, 4, 1, 6],
                image_policy="bond_graph",
                rmsd_nm=rmsd.tolist(),
                rmsf_nm=[0.01, 0.02, 0.03, 0.04],
            ),
        )
    )
    assert describe(trace)["max_rmsd_time_ps"] == times[2053]
    files = artifacts([("long", trace)])
    csv_bytes = next(files)[1]
    assert len(csv_bytes.splitlines()) == 4097
    data = json.loads(next(files)[1])["datasets"][0]
    assert data["source"]["data_status"] == "sampled"
    assert len(data["points"]) <= 1024
    assert [(p["x"], p["y"]) for p in data["points"] if p["y"]] == [(times[2053], 0.17)]
