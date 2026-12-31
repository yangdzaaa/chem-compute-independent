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


def _stream(args):
    return dict(
        detail="alignment",
        chunk_frames=1,
        step_interval=1,
        **{
            key: args[key]
            for key in (
                "topology",
                "paths",
                "discard_ps",
                "stride",
                "seed",
                "alignment",
                "molecules",
            )
        },
    )


def test_alignment_resumes_both_replicas_from_trr_report(tmp_path, trr):
    args, invoke = trr
    md = pytest.importorskip("mdtraj")
    other = []
    for i, path in enumerate(args["paths"]):
        with md.open(path) as reader:
            xyz, times, steps, cells, _ = reader.read()
        xyz[:, 9, 2] += times * 0.02
        other.append(str(tmp_path / f"other{i}.trr"))
        with md.open(other[-1], "w") as writer:
            writer.write(xyz, time=times, step=steps, box=cells)
    replica = dict(seed=43, paths=other)
    full = invoke(dict(args, replicas=[replica]))["replicas"]
    stream = dict(_stream(args), replicas=[replica])
    options = dict(project_root=str(tmp_path), execute=True)
    prefix = invoke(
        dict(
            stream,
            **options,
            paths=args["paths"][:1],
            replicas=[dict(replica, paths=other[:1])],
            profile_report=dict(destination="prefix", label="paired", save_resume_state=True),
            response_detail="compact",
        )
    )
    assert "resume_state" not in prefix
    ref = prefix["profile_report"]["resume_file"]
    result = invoke(
        dict(
            stream,
            **options,
            resume_file=ref,
            profile_report=dict(destination="continued", label="paired", save_resume_state=True),
            extract=[3],
        )
    )
    assert "aligned" not in result
    assert "ensemble" not in result
    assert "resume_state" not in result
    base = tmp_path / "continued"
    assert not (base / "density.csv").exists()
    assert (base / "rmsf.csv").is_file()
    cold = invoke(dict(stream, chunk_frames=8))
    for a, b, c in zip(full, result["replicas"], cold["replicas"], strict=True):
        assert b["recovery"]["reused_selected_frames"] == 3
        assert b["new_frames"] == b["duplicates_removed"] == 1
        assert b["time_ps"] == a["time_ps"] == c["time_ps"]
        assert b["sampled_geometry_sha256"] == a["sampled_geometry_sha256"]
        assert b["indexed_snapshots"][0]["source_frame"] == 1
        for key in ["rmsd_nm", "rmsf_nm"]:
            assert b["aligned"][key] == pytest.approx(a["aligned"][key], abs=1e-12)
            assert c["aligned"][key] == pytest.approx(a["aligned"][key], abs=1e-12)
    receipt = result["profile_report"]["conditions"][0]
    saved = dict(path="continued/profile-0.json", label="paired", sha256=receipt["profile_sha256"])
    replay = invoke(dict(project_root=str(tmp_path), saved_profiles=[saved]))
    summaries = replay["profile_report"]["conditions"][0]["runs"]
    assert summaries[0]["alignment"]["max_rmsd_nm"] < 1e-6
    assert summaries[1]["alignment"]["max_rmsd_nm"] > 1e-3
    extract = [summaries[1]["alignment"]["max_rmsd_frame"]]
    reopened = invoke(
        dict(
            stream,
            project_root=str(tmp_path),
            resume_file=result["profile_report"]["resume_file"],
            replicas=[dict(replica, extract=extract)],
        )
    )
    assert reopened["checkpoint_status"] == "unchanged"
    assert "resume_state" not in reopened
    a, b = reopened["replicas"]
    assert not a["new_frames"] and not b["new_frames"]
    assert not b["recovery"]["decoded_frames"]
    assert b["recovery"]["indexed_frames_decoded"] == 1
    assert b["indexed_snapshots"][0]["source_path"] == other[-1]
    assert b["indexed_snapshots"][0]["source_frame"] == 1
    assert b["indexed_snapshots"][0]["time_ps"] == summaries[1]["alignment"]["max_rmsd_time_ps"]


def test_alignment_rejects_gap_and_reuses_unchanged_prefix(tmp_path, trr):
    from chem_compute_md.interface import analyze_segments

    args, _ = trr
    stream = _stream(args)
    first, second = args["paths"]
    prefix = analyze_segments(**(stream | dict(paths=[first])))["resume_state"]
    md = pytest.importorskip("mdtraj")
    with md.open(second) as reader:
        xyz, times, steps, cells, _ = reader.read()
    gap = str(tmp_path / "gap.trr")
    with md.open(gap, "w") as writer:
        writer.write(xyz[1:], time=times[1:] + 1, step=steps[1:] + 1, box=cells[1:])
    with pytest.raises(ValueError, match="missing saved frame"):
        analyze_segments(**(stream | dict(paths=[first, gap], resume_state=prefix)))
    with pytest.raises(ValueError, match="analysis settings"):
        analyze_segments(**(stream | dict(alignment=[1, 2, 3], resume_state=prefix)))
    result = analyze_segments(**stream, resume_state=prefix)
    assert result["recovery"]["reused_selected_frames"] == 3
    assert result["time_ps"] == [0, 1, 2, 3]
    assert result["aligned"]["image_policy"] == "bond_graph"
    pure = dict(stream, discard_ps=1, stride=2)
    pure.pop("molecules")
    bare = analyze_segments(**pure)
    assert bare["time_ps"] == [1, 3]
    assert bare["aligned"]["image_policy"] == "first_atom_minimum_image"
    assert bare["aligned"]["rmsd_nm"][-1] > 0.01


def test_alignment_skill_stdio(tmp_path, trr):
    import asyncio

    from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
    from packages.chem_compute_md.tests.test_aimd_mcp import _router

    tool = "md_analysis_interface"
    args = skill_example("chem-md-real-compute-runbook", tool, case="stream_alignment")
    args.update(project_root=str(tmp_path), chunk_frames=2)

    async def run():
        async with _router(tmp_path) as session:
            target = dict(server="md-analysis", tool=tool)
            await session.call_tool("chem_compute_list_servers", {"compact": True})
            schema = await session.call_tool("chem_compute_list_tools", dict(target, detail="full"))
            props = schema.structuredContent["tools"][0]["inputSchema"]["properties"]
            assert "alignment" in props["detail"]["enum"]
            reply = await session.call_tool("chem_compute_call_tool", dict(target, arguments=args))
            payload = reply.structuredContent
            assert payload["status"] == "ok", str(payload)[:900]
            result = payload["result"]
            assert "resume_state" not in result and result["checkpoint_status"] == "saved"
            assert result["aligned"] == dict(image_policy="bond_graph", atoms_in_report=4)
            fit = result["profile_report"]["conditions"][0]["runs"][0]["alignment"]
            assert fit["max_rmsd_nm"] < 1e-6
            assert fit["max_rmsf_nm"] < 1e-6

    asyncio.run(run())


def test_streamed_shell_retains_bonded_orientation(trr):
    md = pytest.importorskip("mdtraj")
    args, invoke = trr
    args.pop("alignment")
    args.pop("extract")
    args.update(
        orientation=[[1, 9]],
        shell=dict(center=0, radius_nm=0.35),
        sampling_tick_ps=1,
        max_interval_ps=1,
    )
    times = np.arange(4)
    x = np.zeros((4, 10, 3))
    x[:, 0, 2] = 1.9
    x[:, 1:, 2] = 0.1 + 0.14 * np.arange(9)
    box = np.tile(2 * np.eye(3), (4, 1, 1))
    box[:, 1, 0] = 0.35
    for path, sl in zip(args["paths"], [slice(None, 3), slice(2, None)], strict=True):
        with md.open(path, "w") as f:
            f.write(x[sl], time=times[sl], step=times[sl], box=box[sl])
    full = invoke()
    assert full["orientation_cos_normal"] == [1, None]
    streamed = invoke(dict(args, detail="density", chunk_frames=1))
    assert streamed["orientation_cos_normal"] == full["orientation_cos_normal"]
    assert streamed["orientation_time_cos_normal"] == [1, None]
    assert streamed["orientation_vectors"] == dict(bond_graph_pairs=1, minimum_image_pairs=0)
    assert (
        invoke(dict(args, detail="density", resume_state=streamed["resume_state"]))["new_frames"]
        == 0
    )
    args.pop("shell")
    plain = dict(args, detail="density")
    graph = plain.pop("molecules")
    aliased = invoke(plain)
    assert aliased["orientation_cos_normal"] == [-1, None]
    # The previous stream had no image graph. It cannot seed bonded sums.
    replay = invoke(dict(plain, molecules=graph, resume_state=aliased["resume_state"]))
    assert replay["recovery"]["reason"] == "orientation_images_changed"
    assert replay["orientation_cos_normal"] == [1, None]
    # Two separate graphs must still use their relative nearest image.
    fragments = [
        dict(bonds=[[i, i + 1] for i in range(a, b)], masses_da=[12.0] * (b - a + 1))
        for a, b in ((1, 4), (5, 9))
    ]
    split = invoke(dict(plain, molecules=fragments))
    assert split["orientation_cos_normal"] == [-1, None]
    mixed = invoke(dict(plain, molecules=graph, orientation=[[1, 9], [1, 0]]))
    assert mixed["orientation_vectors"] == dict(bond_graph_pairs=1, minimum_image_pairs=1)
    assert mixed["orientation_cos_normal"] == [0, None]
