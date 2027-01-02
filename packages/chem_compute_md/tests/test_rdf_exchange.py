"""Distinguish identity changes even with identical pair histograms at every tick."""

import csv
from pathlib import Path

import numpy as np
import pytest
from chem_compute_md.interface import analyze_segments
from packages.chem_compute_md.tests.test_bulk_rdf import TOOL, _fixture


@pytest.fixture
def exchange(tmp_path):
    md = pytest.importorskip("mdtraj")
    _fixture(tmp_path)
    for name, ticks, identities in [
        ("fixed", range(6), [1] * 6),
        ("prefix", [0, 1, 2], [1, 1, 2]),
        ("tail", [2, 3, 4, 5], [2, 2, 3, 3]),
        ("gap", [4, 5], [3, 3]),
    ]:
        points = np.zeros((len(ticks), 4, 3))
        points[:, 1:, 0] = 0.25
        points[np.arange(len(ticks)), identities, 0] = 1.875
        with md.open(str(tmp_path / (name + ".trr")), "w") as f:
            f.write(
                points,
                time=np.array(ticks) * 0.25,
                step=np.array(ticks),
                box=np.tile([[2, 0, 0], [0.25, 2, 0], [0, 0, 2]], (len(ticks), 1, 1)),
            )
    return dict(
        paths=[str(tmp_path / "prefix.trr"), str(tmp_path / "tail.trr")],
        topology=str(tmp_path / "sites.gro"),
        detail="rdf",
        discard_ps=0,
        stride=1,
        seed=5,
        rdf_sites=dict(
            reference=[0], neighbors=[3, 1, 2], coordination_cutoff_nm=0.25, neighbor_exchange=True
        ),
        rdf_edges_nm=[0, 0.25, 0.5],
        sampling_tick_ps=0.25,
        max_interval_ps=0.25,
    )


def test_same_rdf_different_exchange(tmp_path, exchange):
    switched = analyze_segments(**exchange)["rdf"]
    stable = analyze_segments(**(exchange | dict(paths=[str(tmp_path / "fixed.trr")])))["rdf"]
    assert switched["pair_counts"] == stable["pair_counts"] == [6, 12]
    assert switched["coordination_population"] == stable["coordination_population"]
    assert switched["elapsed"]["coordination"] == stable["elapsed"]["coordination"] == [1, 3]
    control = stable["neighbor_exchange"]
    assert control["entries"] == control["exits"] == control["complete_spells"] == 0
    assert control["left_censored"] == control["right_censored"] == 1
    assert control["mean_complete_residence_ps"] is None
    initial, = control["initial_neighbors"]["members"]
    assert initial["atom_index"] == 1 and initial["present_at_end"]
    assert initial["first_exit"] is initial["first_return"] is None
    observed = switched["neighbor_exchange"]
    assert observed["complete_spells"] == 1
    left, = observed["initial_neighbors"]["members"]
    assert left["first_exit"]["before_ps"] == 0.25 and not left["present_at_end"]
    assert left["exits"] == 1 and left["returns"] == 0 and left["first_return"] is None
    assert observed["entries"] == observed["exits"] == observed["turnover_intervals"] == 2
    assert observed["intervals"] == 5 and observed["site_time_ps"] == 1.25
    assert observed["mean_complete_residence_ps"] == 0.5
    assert observed["mean_complete_residence_bounds_ps"] == [0.25, 0.75]
    assert observed["left_censored"] == observed["right_censored"] == 1
    assert observed["first_turnover"] == dict(
        before_frame=1,
        after_frame=2,
        before_ps=0.25,
        after_ps=0.5,
        example_entering_atom=2,
        example_leaving_atom=1,
    )
    prefix = analyze_segments(**(exchange | dict(paths=exchange["paths"][:1], chunk_frames=1)))
    assert not prefix["rdf"]["neighbor_exchange"]["complete_spells"]
    replay = analyze_segments(**exchange, chunk_frames=1, resume_state=prefix["resume_state"])
    assert replay["rdf"]["neighbor_exchange"] == observed
    assert replay["duplicates_removed"] == 1 and replay["new_frames"] == 3
    with pytest.raises(ValueError, match="missing frame"):
        analyze_segments(
            **(
                exchange
                | dict(
                    paths=[exchange["paths"][0], str(tmp_path / "gap.trr")],
                    resume_state=prefix["resume_state"],
                )
            )
        )
    with pytest.raises(ValueError, match="one RDF reference"):
        analyze_segments(
            **(
                exchange
                | dict(rdf_sites=exchange["rdf_sites"] | dict(reference=[0, 1], neighbors=[2, 3]))
            )
        )
    with pytest.raises(ValueError, match="max_interval"):
        analyze_segments(**(exchange | dict(max_interval_ps=0.5)))


def test_pin_exchange_by_replica(tmp_path, exchange, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    def call(**args):
        reply = chem_compute_call_tool(
            dict(
                server="md-analysis", tool=TOOL, arguments=dict(project_root=str(tmp_path), **args)
            )
        )
        assert reply["status"] == "ok", str(reply)[:850]
        return reply["result"]

    extra = dict(seed=17, paths=[str(tmp_path / "fixed.trr")])
    result = call(
        **exchange,
        replicas=[extra],
        execute=True,
        profile_report=dict(label="shell", destination="pair"),
    )
    runs = result["replicas"]
    assert runs[0]["rdf"]["neighbor_exchange"]["turnover_intervals"] == 2
    assert runs[1]["rdf"]["neighbor_exchange"]["turnover_intervals"] == 0
    row = result["profile_report"]["conditions"][0]
    for file in [*tmp_path.glob("*.trr"), tmp_path / "sites.gro"]:
        file.unlink()
    again = call(
        saved_profiles=[
            dict(label="shell", path="pair/profile-0.json", sha256=row["profile_sha256"])
        ],
        execute=True,
        profile_report=dict(destination="replot"),
        profile_weighting="elapsed",
    )
    assert again["profile_report"]["conditions"][0]["runs"] == row["runs"]
    with (tmp_path / "replot/neighbor-exchange.csv").open() as source:
        a, b = csv.DictReader(source)
    assert a["after_frame"] == "2" and a["example_entering_atom"] == "2"
    assert a["mean_complete_residence_ps"] == "0.5"
    assert b["mean_complete_residence_ps"] == "" and b["turnover_intervals"] == "0"


def test_exchange_across_pair_tiles_and_closed_final_edge():
    from chem_compute_md.interface import _bins, _vectors
    from chem_compute_md.online import observe_rdf

    # The last neighbor starts a new pair tile, and the first is exactly on
    # the final inclusive RDF edge. Neither identity may be dropped.
    neighbors = list(range(1, 32770))
    xyz = np.zeros((2, 32770, 3))
    xyz[:, 1:, 0] = 0.5
    xyz[0, -1, 0] = xyz[1, 1, 0] = 0.25
    options = dict(
        rdf_edges_nm=[0, 0.25], rdf_sites=dict(coordination_cutoff_nm=0.25, neighbor_exchange=True)
    )
    stats = {}
    observe_rdf(
        stats,
        options,
        xyz,
        np.tile(np.eye(3) * 2, (2, 1, 1)),
        ([0], neighbors, False),
        _vectors,
        _bins,
        np.array([0.0, 1.0]),
    )
    assert stats["hist"] == [2]
    assert len(stats["neighbor_exchange"]["last"]["starts"]) == 1
    turnover = stats["neighbor_exchange"]["exchange"]["first_turnover"]
    assert turnover["example_leaving_atom"] == 32769 and turnover["example_entering_atom"] == 1


def test_initial_neighbor_can_leave_and_return_after_dry_tile():
    from chem_compute_md.stream_residence import observe_rdf_exchange, report_rdf_exchange

    state = {}
    # Same members at endpoints. Marker 8 is absent twice; marker 3 never leaves.
    for i, flags in enumerate([[1, 1], [0, 1], [0, 1], [1, 1], [0, 1], [1, 1]]):
        observe_rdf_exchange(
            state, np.asarray([flags], bool), np.array([1.0 + i * 0.25]), np.array([8, 3])
        )
    summary = report_rdf_exchange(state)
    assert summary["turnover_intervals"] == 0
    cohort = summary["initial_neighbors"]
    assert cohort["start_ps"] == 1 and cohort["end_ps"] == 2.25
    returned, stable = cohort["members"]
    assert returned["atom_index"] == 8 and returned["present_at_end"]
    assert returned["returns"] == returned["exits"] == 2
    assert returned["first_exit"] == dict(before_frame=0, after_frame=1, before_ps=1, after_ps=1.25)
    assert returned["first_return"] == dict(before_frame=2, after_frame=3, before_ps=1.5, after_ps=1.75)
    assert stable["atom_index"] == 3 and stable["exits"] == stable["returns"] == 0
    assert summary["left_censored"] == summary["right_censored"] == 2
    # Old state cannot recover first-frame identities from aggregate statistics.
    del state["initial_neighbors"]
    observe_rdf_exchange(state, np.ones((1, 2), bool), np.array([2.5]), np.array([8, 3]))
    assert report_rdf_exchange(state)["initial_neighbors"] is None


def test_empty_tiles_and_contact_carry():
    from chem_compute_md.stream_residence import observe_rdf_exchange, report_rdf_exchange

    # Two dry tiles, a two-frame visit, empty, then another final-frame visit.
    state = {}
    for i, flags in enumerate([[0, 0], [0, 0], [0, 1], [0, 1], [0, 0], [1, 0]]):
        observe_rdf_exchange(
            state, np.asarray([flags], bool), np.array([float(i)]), np.array([3, 8])
        )
    summary = report_rdf_exchange(state)
    assert summary["entries"] == 2 and summary["exits"] == 1
    assert summary["complete_spells"] == 1
    assert summary["mean_complete_residence_ps"] == 2
    assert summary["turnover_intervals"] == 0
    assert summary["right_censored"] == 1


@pytest.mark.parametrize(("engine", "dt"), [("lammps_real", 12.5), ("lammps_metal", 0.0125)])
def test_exchange_preserves_native_dump_ids(tmp_path, monkeypatch, exchange, engine, dt):
    pytest.importorskip("ase")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    symbols = ["Na", "O", "O", "O"]
    ids = [10, 22, 88, 141]

    def frame(i, shift=0):
        near = i // 2 + 1
        return (
            f"ITEM: TIMESTEP\n{i * 20}\nITEM: NUMBER OF ATOMS\n4\n"
            "ITEM: BOX BOUNDS pp pp pp\n0 20\n0 20\n0 20\nITEM: ATOMS id element x y z\n"
            + "".join(
                f"{ids[j]} {symbols[j]} {0 if j == 0 else 18.75 if j == near else 5} 0 0\n"
                for j in np.roll([3, 1, 2, 0], i + shift)
            )
        )

    primary = tmp_path / "primary.dump"
    restart = tmp_path / "restart.dump"
    primary.write_text(frame(0) + frame(1))
    restart.write_text("".join(frame(i, 1) for i in [1, 2, 3, 4, 5]))
    args = dict(
        paths=[str(primary), str(restart)],
        topology=exchange["topology"],
        detail="rdf",
        rdf_sites=exchange["rdf_sites"],
        rdf_edges_nm=exchange["rdf_edges_nm"],
        native=dict(engine=engine, dt=dt, first_step=0, step_interval=20, topology_symbols=symbols),
        discard_ps=0,
        stride=1,
        extract=[1, 2],
        expected_last_step=100,
    )

    def invoke(**updates):
        return chem_compute_call_tool(
            dict(server="md-analysis", tool=TOOL, arguments=args | updates)
        )

    reply = invoke()
    assert reply["status"] == "ok", str(reply)[:830]
    result = reply["result"]
    report = result["rdf"]["neighbor_exchange"]
    assert result["duplicates_removed"] == 1
    assert result["sampling_tick_ps"] == 0.25
    assert report["turnover_intervals"] == 2 and report["complete_spells"] == 1
    assert report["mean_complete_residence_ps"] == 0.5
    first = report["first_turnover"]
    assert first["example_entering_lammps_id"] == 88 and first["example_leaving_lammps_id"] == 22
    assert [first["before_step"], first["after_step"]] == [s["step"] for s in result["snapshots"]]
    assert [s["source_path"] for s in result["snapshots"]] == args["paths"]
    if engine == "lammps_real":
        saved = invoke(
            project_root=str(tmp_path),
            discard_ps=0.25,
            extract=[0, 1],
            execute=True,
            profile_report=dict(destination="native", label="salt"),
        )
        assert saved["status"] == "ok", str(saved)[:810]
        with (tmp_path / "native/neighbor-exchange.csv").open() as stream:
            row = next(csv.DictReader(stream))
        assert (row["before_frame"], row["after_frame"]) == ("0", "1")
        assert (row["before_step"], row["after_step"]) == ("20", "40")
        assert (row["example_leaving_lammps_id"], row["example_entering_lammps_id"]) == ("22", "88")
    assert invoke(stride=2)["status"] == "error"
    restart.write_text("".join(frame(i) for i in [2, 4, 5]))
    assert "inconsistent LAMMPS steps" in str(invoke()["error"])
    for change, message in [
        (frame(3).replace("88 O", "89 O"), "unstable LAMMPS atom IDs"),
        (frame(3).replace("88 O", "22 O"), "unstable LAMMPS atom IDs"),
        (frame(3).replace("ATOMS id ", "ATOMS ix "), "requires atom IDs"),
    ]:
        restart.write_text(frame(1, 1) + frame(2) + change + frame(4) + frame(5))
        assert message in str(invoke()["error"])
    restart.write_text(
        frame(1, 1).replace("18.75", "17.5") + frame(2) + frame(3) + frame(4) + frame(5)
    )
    assert "conflicting LAMMPS restart" in str(invoke()["error"])


def test_turnover_pair_uses_original_sources_after_window_change(exchange):
    # The first switch after discarding two frames is in segment 1. Its first
    # saved frame repeats the previous segment's endpoint and is not joined twice.
    rdf = analyze_segments(**(exchange | dict(discard_ps=0.5)))["rdf"]
    refs = rdf["turnover_frames"]
    assert [(x["source_segment"], x["source_frame"], x["joined_frame"]) for x in refs] == [
        (1, 1, 3), (1, 2, 4)
    ]
    motion = dict(
        paths=exchange["paths"], topology=exchange["topology"], seed=5,
        discard_ps=0, stride=1, detail="msd", msd_directional=dict(mobile_atoms=[0]),
        block_frames=5, msd_block_max_lag_frames=3,
    )
    pair = analyze_segments(**motion, extract_turnover=refs)["indexed_snapshots"]
    assert [(x["frame"], x["time_ps"]) for x in pair] == [(3, 0.75), (4, 1.0)]
    with pytest.raises(ValueError, match="restore original discard_ps and stride=1"):
        analyze_segments(**(motion | dict(stride=2)), extract_turnover=refs)
    for patch in (dict(time_ps=1.0), dict(source_frame=2), dict(segment_sha256="0" * 64),
                  dict(topology_sha256="0" * 64), dict(seed=7)):
        with pytest.raises(ValueError, match="source or time mismatch"):
            analyze_segments(**motion, extract_turnover=[refs[0] | patch])
    with pytest.raises(ValueError, match="replaces extract"):
        analyze_segments(**motion, extract=[0], extract_turnover=refs)
    assert analyze_segments(**motion, extract=[3, 3])["indexed_snapshots"] == [pair[0]] * 2


def test_turnover_resegmented_clock_is_not_archive_identity(exchange, tmp_path, monkeypatch):
    md = pytest.importorskip("mdtraj")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    # Same coordinates and clock, but tail frame 0 repeats the end of the prefix.
    prefix, tail = exchange["paths"]
    with md.open(prefix) as a, md.open(tail) as b:
        xyz, times, steps, cells = [
            np.concatenate([x, y[1:]]) for x, y in zip(a.read()[:4], b.read()[:4], strict=True)
        ]
    whole = str(tmp_path / "whole.trr")
    with md.open(whole, "w") as f:
        f.write(xyz, time=times, step=steps, box=cells)

    def events(paths):
        result = analyze_segments(**(exchange | dict(paths=paths, discard_ps=.5)))
        return result["rdf"]["turnover_frames"]

    def extract(refs):
        args = dict(
            paths=exchange["paths"], topology=exchange["topology"], seed=5,
            discard_ps=0, stride=1, detail="msd", msd_directional=dict(mobile_atoms=[0]),
            block_frames=5, msd_block_max_lag_frames=3, extract_turnover=refs, response_detail="full",
        )
        return chem_compute_call_tool(dict(server="md-analysis", tool=TOOL, arguments=args))

    original, current = events([whole]), events(exchange["paths"])
    assert [f["time_ps"] for f in original] == [f["time_ps"] for f in current]
    reply = extract(original)
    assert reply["status"] == "blocked", str(reply)[:500]
    result = reply["result"]
    assert result["blockers"] == ["md_turnover_source_mismatch"]
    assert "extract_turnover[0]" in result["reason"] and "segment_sha256" in result["reason"]
    assert "original ordered segments" in result["next_action"] and "turnover_frames" in result["next_action"]
    assert not result["retry_permitted"] and "indexed_snapshots" not in result
    assert str(tmp_path) not in str(result) and "tail.trr" not in str(result)
    pair = extract(current)["result"]["indexed_snapshots"]
    assert [(f["step"], f["source_segment"], f["source_frame"]) for f in pair] == [(3, 1, 1), (4, 1, 2)]


def test_last_observed_exit_pins_shared_prefix_to_selected_branch(exchange, tmp_path, monkeypatch):
    """Simultaneous departures near a box face, no concurrent entries."""
    import hashlib
    import json

    md = pytest.importorskip("mdtraj")
    io = pytest.importorskip("ase.io")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    def write(name, first, distances):
        xyz = np.zeros((len(distances), 4, 3))
        xyz[:, 1, 0] = 2 - np.array(distances)
        xyz[:, 2, 0] = distances
        xyz[:, 3, 1] = 0.1
        steps = np.arange(first, first + len(distances))
        path = str(tmp_path / name)
        with md.open(path, "w") as f:
            f.write(xyz, time=steps * 0.25, step=steps, box=np.tile(np.eye(3) * 2, (len(steps), 1, 1)))
        return path

    prefix = write("hot.trr", 0, [0.125, 0.3, 0.125, 0.3])
    returns = write("returns.trr", 4, [0.125, 0.125])
    stays = write("outside.trr", 4, [0.3, 0.3])
    args = exchange | dict(paths=[prefix, returns], chunk_frames=1)
    base = analyze_segments(**args)
    events = base["rdf"]["neighbor_exchange"]
    assert events["exits"] == 4 and events["turnover_intervals"] == 0
    assert events["last_exit"] == dict(
        before_frame=2, after_frame=3, before_ps=0.5, after_ps=0.75,
        leaving_atoms=[1, 2], omitted=0,
    )
    refs = base["rdf"]["last_exit_frames"]
    assert [ref["source_frame"] for ref in refs] == [2, 3]
    assert "last_exit_frames" not in analyze_segments(**(args | dict(discard_ps=1)))["rdf"]
    legacy = base["resume_state"]
    del legacy["observables"]["neighbor_exchange"]["exchange"]["last_exit"]
    del legacy["state_sha256"]
    legacy["state_sha256"] = hashlib.sha256(json.dumps(legacy, sort_keys=True).encode()).hexdigest()
    replay = analyze_segments(**args, resume_state=legacy)
    assert replay["recovery"]["reason"] == "last_exit_missing"
    assert replay["rdf"]["last_exit_frames"] == refs

    def export(dest, **overrides):
        report = dict(
            destination=dest, label="pair", export_snapshots=True,
            snapshot_elements=[
                dict(residue_name="NA", atom_name="NA", element="Na"),
                dict(residue_name="HOH", atom_name="O", element="O"),
            ],
        )
        request = dict(**args, project_root=str(tmp_path), execute=True,
                       extract_turnover=refs, profile_report=report)
        return chem_compute_call_tool(dict(server="md-analysis", tool=TOOL, arguments=request | overrides))

    reply = export("good")
    assert reply["status"] == "ok", reply.get("error")
    rows = reply["result"]["profile_report"]["conditions"][0]["snapshot_index"]
    assert [r["step"] for r in rows] == [2, 3]
    frames = io.read(tmp_path / "good" / rows[0]["file"], index=":")
    assert all(f.pbc.all() and list(f.arrays["topology_index"]) == [0, 1, 2, 3] for f in frames)
    np.testing.assert_allclose([f.get_distance(0, 1, mic=True) for f in frames], [1.25, 3], atol=1e-6)
    for bad in (dict(paths=[prefix, stays]), dict(discard_ps=0.25), dict(extract_turnover=refs[:1])):
        reply = export("wrong", **bad)
        assert "md_last_exit_mismatch" in reply["result"]["blockers"]
        assert not (tmp_path / "wrong").exists()


def test_last_exit_reopens_whole_fixed_water_cluster(tmp_path):
    md = pytest.importorskip("mdtraj")
    gro = tmp_path / "water.gro"
    names = ["O", "H1", "H2"] * 3
    gro.write_text("three waters\n9\n" + "".join(
        f"{1+i//3:5d}HOH  {name:>5}{i+1:5d}   0.000   0.000   0.000\n"
        for i, name in enumerate(names)
    ) + "2 2 2\n")
    # The first O-H wraps. The second water leaves the O-O sphere but
    # stays in the larger, independently selected finite-cluster window.
    offsets = np.array([[0, 0, 0], [.09572, 0, 0], [-.024, .09266, 0]])
    xyz = np.array([
        np.concatenate([offsets + np.array([x, 1, 1]) for x in (1.93, 1.93 + r, 1.)])
        for r in (.29, .28, .33, .34)
    ])
    paths = [str(tmp_path / name) for name in ("first.trr", "second.trr")]
    for path, ids in zip(paths, (np.arange(2), np.arange(1, 4)), strict=True):
        with md.open(path, "w") as f:
            f.write(xyz[ids] % 2, time=ids * .125, step=ids, box=np.tile(np.eye(3)*2, (len(ids), 1, 1)))
    args = dict(
        paths=paths, topology=str(gro), topology_symbols=["O", "H", "H"]*3,
        discard_ps=0, stride=1, detail="rdf", sampling_tick_ps=.125, max_interval_ps=.125,
        rdf_edges_nm=[0, .3, .5],
        rdf_sites=dict(reference=[0], neighbors=[3, 6], coordination_cutoff_nm=.3, neighbor_exchange=True),
    )
    prior = analyze_segments(**args)
    refs = prior["rdf"]["last_exit_frames"]
    ids = prior["rdf"]["neighbor_exchange"]["last_exit"]["leaving_atoms"]
    assert ids == [3]
    water = dict(oxygen_ids=ids, charge=0, spin=0, equilibrated_after_ps=0)
    block = dict(start_index=0, count=3, masses_da=[16, 1, 1], bonds=[[0, 1], [0, 2]])

    def reopen(radius, selection=water):
        return analyze_segments(
            **args, resume_state=prior["resume_state"], extract_turnover=refs,
            molecule_blocks=[block], shell=dict(center=0, radius_nm=radius, water_cluster=selection),
        )

    result = reopen(.36)
    assert result["new_frames"] == 0 and "block_msd" not in result
    assert result["rdf"]["last_exit_cluster"]["both_handoffs"]
    assert result["rdf"]["last_exit_frames"] == refs
    for i, snap in enumerate(result["indexed_snapshots"], 1):
        assert len(snap["xyz_nm"]) == 9 and snap["source_segment"] == i - 1
        handoff = snap["shell"]["water_cluster"]["handoff"]
        assert handoff["pbc"] == [False]*3 and handoff["length_unit"] == "nm"
        frame, = handoff["frames"]
        assert frame["step"] == i and frame["particle_ids"] == list(range(6))
        np.testing.assert_allclose(frame["positions"], xyz[i, :6], atol=1e-6)
    partial = reopen(.3)
    assert partial["rdf"]["last_exit_cluster"]["status"] == "incomplete_selection"
    after = partial["indexed_snapshots"][1]["shell"]["water_cluster"]
    assert after["unmatched"] == [3] and "handoff" not in after
    missing = reopen(.36, dict(oxygen_ids=ids))
    assert not missing["rdf"]["last_exit_cluster"]["both_handoffs"]
    with pytest.raises(ValueError, match="fixed water"):
        reopen(.36, dict(nearest_oxygen_count=1))
