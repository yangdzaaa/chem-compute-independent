import numpy as np
import pytest
from chem_compute_md.interface import analyze_segments


@pytest.fixture
def series(tmp_path):
    md = pytest.importorskip("mdtraj")
    top = tmp_path / "top.gro"
    top.write_text(
        "system\n4\n    1ELE     AU    1   0.000   0.000   0.000\n    2MOL      C    2   0.100   0.100   0.100\n    2MOL      N    3   0.200   0.100   0.100\n    3SOL      O    4   0.200   0.500   0.500\n 2 2 2\n"
    )

    def write(name, idx, bad=False, spacing=0.25, pair_dx=0.1):
        path = str(tmp_path / name)
        ids = np.array(idx)
        xyz = np.array(
            [
                [
                    [0, 0, 0],
                    [0.1 * i, 0, 0.2 if i % 4 else 0.55],
                    [0.1 * i + pair_dx, 0, 0.4],
                    [1, 1, 1],
                ]
                for i in idx
            ],
            np.float32,
        )
        steps = ids * 20
        if bad:
            steps[-1] += 20
        with md.open(path, "w") as stream:
            stream.write(
                xyz,
                time=ids * spacing,
                step=steps.astype(np.int32),
                box=np.tile(2 * np.eye(3), (len(ids), 1, 1)),
            )
        return path

    args = dict(
        topology=str(top),
        surface=[0],
        carbon=[1],
        nitrogen=[2],
        edges_nm=[0, 0.3, 0.6],
        discard_ps=0,
        stride=1,
        block_frames=2,
    )
    return args, write


@pytest.mark.parametrize("suffix", ["xtc", "trr"])
def test_discard_includes_saved_decimal_time_in_both_readers(series, suffix):
    import hashlib
    import json

    from chem_compute_md.trajectory_state import json_state_numbers
    from chem_compute_md.trajectory_stream import _identity

    args, write = series
    args.update(discard_ps=0.03, extract=[0], chunk_frames=2)
    path = write("step." + suffix, range(13), spacing=0.01)
    for detail in ("full", "density"):
        result = analyze_segments([path], detail=detail, **args)
        assert result["frames"] == 10
        key = "snapshots" if detail == "full" else "indexed_snapshots"
        assert result[key][0]["step"] == 60
    state = result["resume_state"]
    settings = {k: v for k, v in args.items() if k not in ("topology", "discard_ps", "stride", "extract", "chunk_frames")}
    old = [_identity(args["topology"]), 0.03, 1, None, settings]
    state["config"] = hashlib.sha256(
        b"direct_cell_projection_v2:" + json.dumps(json_state_numbers(old), sort_keys=True).encode()
    ).hexdigest()
    state.pop("state_sha256")
    state["state_sha256"] = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
    refreshed = analyze_segments([path], detail="density", resume_state=state, **args)
    assert refreshed["recovery"]["reason"] == "discard_precision_changed"
    assert refreshed["frames"] == 10
    warm = analyze_segments([path], detail="density", resume_state=refreshed["resume_state"], **args)
    assert warm["new_frames"] == 0
    later = analyze_segments([path], detail="density", **(args | {"discard_ps": 0.030001}))
    assert later["frames"] == 9


def test_layer_histograms_match_numpy_on_edges_and_across_chunks():
    from chem_compute_md.double_layer import _bins
    from chem_compute_md.layer_pairs import layer_populations

    z = np.random.default_rng(4812).uniform(-1, 1, (1051, 257))
    edges = np.array([-0.8, -0.5, -0.02, 0, 0.234, 0.85])
    z[:30] = 2
    z[30:35, :len(edges)] = edges
    z[-1] = edges[-1]
    expected = np.array([np.histogram(row, edges)[0] for row in z])
    np.testing.assert_array_equal(layer_populations(_bins(z, edges), len(edges) - 1), expected)


def test_density_rebuilds_old_cell_projection_once(series):
    import hashlib
    import json

    from chem_compute_md.trajectory_stream import _identity

    args, write = series
    paths = [write("before.trr", range(4)), write("after.trr", range(4, 8))]
    first = analyze_segments(paths, detail="density", **args)
    old = dict(first["resume_state"])
    settings = {k: v for k, v in args.items() if k not in ("topology", "discard_ps", "stride")}
    previous = [_identity(args["topology"]), 0, 1, None, settings]
    old["config"] = hashlib.sha256(json.dumps(previous, sort_keys=True).encode()).hexdigest()
    old.pop("state_sha256")
    old["state_sha256"] = hashlib.sha256(json.dumps(old, sort_keys=True).encode()).hexdigest()
    upgraded = analyze_segments(paths, detail="density", resume_state=old, **args)
    assert upgraded["recovery"]["reason"] == "cell_projection_changed"
    assert upgraded["new_frames"] == 8
    assert upgraded["C"] == first["C"]
    again = analyze_segments(paths, detail="density", resume_state=upgraded["resume_state"], **args)
    assert again["new_frames"] == 0
    with pytest.raises(ValueError, match="closed segments"):
        analyze_segments(paths[:1], detail="density", resume_state=old, **args)


@pytest.mark.parametrize("discard", [0, 0.03])
def test_density_replays_pre_reduction_displacements_only_once(series, discard):
    import hashlib
    import json

    from chem_compute_md.trajectory_state import json_state_numbers
    from chem_compute_md.trajectory_stream import _identity

    args, write = series
    paths = [write("before.trr", range(12), spacing=0.01)]
    args.update(discard_ps=discard, msd_block_max_lag_frames=1)
    fresh = analyze_segments(paths, detail="density", **args)
    old = dict(fresh["resume_state"])
    settings = {k: v for k, v in args.items() if k not in ("topology", "discard_ps", "stride")}
    previous = [_identity(args["topology"]), discard, 1, None, settings]
    prefix = b"xdr_discard_v3:" if discard else b"direct_cell_projection_v2:"
    encoded = json.dumps(json_state_numbers(previous), sort_keys=True).encode()
    old["config"] = hashlib.sha256(prefix + encoded).hexdigest()
    old.pop("state_sha256")
    old["state_sha256"] = hashlib.sha256(json.dumps(old, sort_keys=True).encode()).hexdigest()
    replay = analyze_segments(paths, detail="density", resume_state=old, **args)
    assert replay["recovery"]["reason"] == "minimum_image_changed"
    assert replay["block_msd"] == fresh["block_msd"]
    again = analyze_segments(paths, detail="density", resume_state=replay["resume_state"], **args)
    assert again["new_frames"] == 0


def test_mcp_stream_states_preserve_whole_numbers_through_json(series, tmp_path):
    import json

    from chem_compute_md.trajectory_sources import (
        colvar_data,
        colvar_segment_cache,
        export_colvar_segment_cache,
    )
    from chem_compute_md.transport_properties import green_kubo

    def roundtrip(state):
        # JavaScript JSON.stringify writes 1.0 as 1, including in nested arrays.
        def parse(value):
            x = float(value)
            return int(x) if x.is_integer() else x

        return json.loads(json.dumps(state), parse_float=parse)

    args, write = series
    args.update(paths=[write("whole.trr", range(8))], detail="density", discard_ps=0.0)
    prior = analyze_segments(**args)["resume_state"]
    warm = analyze_segments(**roundtrip(args | dict(resume_state=prior)))
    assert warm["new_frames"] == 0

    source = tmp_path / "COLVAR"
    source.write_text("#! FIELDS time phi metad.rbias\n0 -90 1\n1 90 2\n")
    colvar = dict(
        path=str(source), cv="phi", bias="metad.rbias", time_unit="ps", energy_unit="kJ/mol"
    )
    cache = colvar_segment_cache({})
    colvar_data(colvar, cache=cache)
    restored = colvar_segment_cache(roundtrip(export_colvar_segment_cache(cache)))
    _, info = colvar_data(colvar, cache=restored)
    assert info["reused_segments"] == 1

    settings = dict(
        property="viscosity", observable_unit="bar", temperature_k=300, volume_nm3=8, max_lag=1
    )
    state = green_kubo(
        dict(settings, time_ps=list(range(16)), observable=[-1, 1] * 8, gk_stream_state={})
    )["gk_stream_state"]
    result = green_kubo(
        dict(settings, time_ps=[15, 16], observable=[1, -1], gk_stream_state=roundtrip(state))
    )
    assert result["stream_samples"] == dict(total=17, appended=1, boundary_duplicates=1)


def test_closed_segment_replaced(series):
    import os
    from pathlib import Path

    args, write = series
    paths = [write("first.trr", range(6)), write("second.trr", range(6, 12))]
    state = analyze_segments(paths, detail="density", **args)["resume_state"]
    old = Path(paths[0]).stat()
    os.replace(write("replace.trr", range(1, 7)), paths[0])
    os.utime(paths[0], ns=(old.st_atime_ns, old.st_mtime_ns))
    with pytest.raises(ValueError, match="closed segments"):
        analyze_segments(paths, detail="density", resume_state=state, **args)


@pytest.mark.parametrize("detail", ["full", "density"])
def test_trajectory_analysis_rejects_topology_changed_during_read(series, monkeypatch, detail):
    from pathlib import Path

    import mdtraj as md

    args, write = series
    topology = Path(args["topology"])
    original = topology.read_text()
    path = write("same-time.xtc", range(8))
    loader = md.load_topology

    def load_then_change(name):
        parsed = loader(name)
        topology.write_text(original.replace("    2MOL      N", "    2MOL      O"))
        return parsed

    with monkeypatch.context() as patch:
        patch.setattr(md, "load_topology", load_then_change)
        with pytest.raises(ValueError, match="topology or trajectory source changed"):
            analyze_segments([path], **args, detail=detail)
    topology.write_text(original)
    assert analyze_segments([path], **args, detail=detail)["frames"] == 8


def test_full_analysis_rejects_same_time_trajectory_replaced_before_return(series, monkeypatch):
    from pathlib import Path

    from chem_compute_md import interface

    args, write = series
    path = Path(write("closed.xtc", range(8)))
    original = path.read_bytes()
    replacement = Path(write("replacement.xtc", range(8)))
    read = interface.analyze_frames

    def analyze_then_replace(*args, **kwargs):
        result = read(*args, **kwargs)
        replacement.replace(path)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(interface, "analyze_frames", analyze_then_replace)
        with pytest.raises(ValueError, match="topology or trajectory source changed"):
            analyze_segments([str(path)], **args)
    assert path.read_bytes() == original
    assert analyze_segments([str(path)], **args)["frames"] == 8


@pytest.mark.parametrize("suffix", ["xtc", "trr"])
def test_charge_resume_rejects_reverse_time_and_recovers(series, suffix):
    args, write = series
    first = write(f"charge-head.{suffix}", range(8))
    bad = write(f"charge-reverse.{suffix}", [6, 7, 8, 10, 9, 11])
    final = write(f"charge-valid.{suffix}", range(6, 12))
    options = args | dict(
        charge_profile=dict(charges_e=[0, 1, -1, 0], source_ref="analytical fixture"),
        sampling_tick_ps=0.25,
        max_interval_ps=0.5,
    )
    density = options | dict(detail="density", growing=True)
    previous = analyze_segments([first], **density)["resume_state"]
    with pytest.raises(ValueError, match="time"):
        analyze_segments([first, bad], resume_state=previous, **density)
    streamed = analyze_segments([first, final], resume_state=previous, **density)
    full = analyze_segments([first, final], **options)
    assert streamed["duplicates_removed"] == 2
    for key in ("density_e_nm3", "cumulative_e_nm2", "density_block_sem_e_nm3"):
        assert streamed["charge_profile"][key] == pytest.approx(full["charge_profile"][key])
    assert streamed["charge_profile"]["elapsed"]["cumulative_e_nm2"] == pytest.approx(
        full["charge_profile"]["elapsed"]["cumulative_e_nm2"]
    )


@pytest.mark.parametrize("growing", [False, True])
def test_joint_density_changed_middle_segment_reconciles_to_full(series, tmp_path, growing):
    import os

    import mdtraj as md

    args, write = series
    paths = [write(f"joint-{i}.xtc", range(i * 4, i * 4 + 4)) for i in range(3)]
    config = args | dict(sampling_tick_ps=0.25, max_interval_ps=0.25, joint_blocks=True)
    density = config | dict(detail="density", stream_joint_residence=True, growing=growing)
    before = analyze_segments(paths, **density)
    with md.open(paths[1]) as stream:
        xyz, times, steps, boxes = stream.read()
    xyz[:, 2, 2] = 0.9
    replacement = tmp_path / "replacement.xtc"
    with md.open(str(replacement), "w") as stream:
        stream.write(xyz, time=times, step=steps, box=boxes)
    os.replace(replacement, paths[1])
    with pytest.raises(ValueError, match="closed segments"):
        analyze_segments(paths, resume_state=before["resume_state"], **density)
    refreshed = analyze_segments(
        paths, resume_state=before["resume_state"], rebuild_changed=True, **density
    )
    full = analyze_segments(paths, **config)
    assert refreshed["rebuilt_changed_segments"]
    assert refreshed["new_frames"] == 8
    assert refreshed["recovery"]["reused_closed_segments"] == 1
    assert refreshed["recovery"]["first_changed_segment"] == 1
    assert refreshed["recovery"]["processed_segments"] == [1, 2]
    assert (
        refreshed["joint_elapsed"]["joint_occupied_time_fraction"]
        != (before["joint_elapsed"]["joint_occupied_time_fraction"])
    )
    for field in ("CN_mean_product_mol_L2", "joint_occupied_time_fraction", "CN_covariance_mol_L2"):
        assert refreshed["joint_elapsed"][field] == pytest.approx(
            full["joint_blocks"]["elapsed"][field], abs=1e-12
        )
    assert [row["residence_survival"] for row in refreshed["joint_elapsed"]["joint_residence"]] == [
        row["residence_survival"] for row in full["joint_blocks"]["elapsed"]["joint_residence"]
    ]
    truncated = analyze_segments(
        paths[:1], resume_state=refreshed["resume_state"], rebuild_changed=True, **density
    )
    assert truncated["recovery"]["decoded_frames"] == 0
    assert truncated["joint_elapsed"] == analyze_segments(paths[:1], **density)["joint_elapsed"]
    readded = analyze_segments(paths, resume_state=truncated["resume_state"], **density)
    assert readded["joint_elapsed"] == refreshed["joint_elapsed"]


def test_absent_prefix_checkpoint_replays_and_reports_scope(series, monkeypatch):
    import chem_compute_md.trajectory_stream as stream

    args, write = series
    paths = [write(f"limited-{i}.trr", range(i * 4, i * 4 + 4)) for i in range(3)]
    monkeypatch.setattr(stream, "CHECKPOINT_BYTES", 1)
    options = args | dict(
        detail="density",
        charge_profile=dict(charges_e=[0, 1, -1, 0], source_ref="analytic"),
        charge_segment_page=dict(offset=1, limit=2),
    )
    old = analyze_segments(paths, **options)
    assert old["recovery"]["checkpoint_bytes"] == 0
    assert [row["status"] for row in old["charge_segment_page"]["segments"]] == [
        "checkpoint_unavailable",
        "checkpoint_unavailable",
    ]
    write("limited-1.trr", range(4, 8))
    replay = analyze_segments(
        paths, **options, resume_state=old["resume_state"], rebuild_changed=True
    )
    assert replay["recovery"]["reason"] == "checkpoint_unavailable"
    assert replay["recovery"]["processed_segments"] == [0, 1, 2]
    assert replay["new_frames"] == 12


def test_insert_overlapping_segment_restores_nearest_available_checkpoint(series, monkeypatch):
    import json

    import chem_compute_md.trajectory_stream as stream

    args, write = series
    paths = [
        write("insert-prefix.xtc", range(4)),
        write("insert-left.trr", range(4, 8)),
        write("insert-right.xtc", range(10, 14)),
    ]
    full_options = args | dict(
        sampling_tick_ps=0.25,
        max_interval_ps=0.75,
        joint_blocks=True,
        charge_profile=dict(charges_e=[0, 1, -1, 0], source_ref="analytic"),
        hbonds=dict(triples=[[0, 1, 2]], min_angle_deg=0, max_da_nm=0.62),
    )
    density = full_options | dict(detail="density", stream_joint_residence=True)
    available = analyze_segments(paths, **density)["resume_state"]["checkpoints"]
    assert all("segments" not in json.loads(checkpoint) for checkpoint in available.values())
    monkeypatch.setattr(stream, "CHECKPOINT_BYTES", len(available["1"]))
    old = analyze_segments(paths, **density)
    inserted = write("insert-middle.trr", range(6, 11))
    new_paths = [*paths[:2], inserted, paths[-1]]
    run = analyze_segments(
        new_paths,
        resume_state=old["resume_state"],
        rebuild_changed=True,
        extract=[3, 7, 10],
        **density,
    )
    expected = analyze_segments(new_paths, extract=[3, 7, 10], **full_options)
    evidence = run["recovery"]
    assert evidence["reason"] == "checkpoint_unavailable"
    assert evidence["reused_closed_segments"] == 1
    assert evidence["first_changed_segment"] == 2
    assert evidence["invalidated_previous_time_ps"] == [2.5, 3.25]
    assert evidence["previous_dependency_time_ps"] == [1.75, 3.25]
    assert evidence["replayed_time_ps"] == [1, 3.25]
    assert [row["index"] for row in evidence["segment_reads"]] == [1, 2, 3]
    assert run["duplicates_removed"] == 3
    for a, b in zip(run["indexed_snapshots"], expected["snapshots"], strict=True):
        for key in ("xyz_nm", "source_frame", "step", "time_ps"):
            assert a[key] == b[key]
    assert run["charge_profile"]["elapsed"]["density_e_nm3"] == pytest.approx(
        expected["charge_profile"]["elapsed"]["density_e_nm3"]
    )
    for field in ("mean_edges", "mean_largest_component"):
        assert run["hydrogen_network"]["elapsed"][field] == pytest.approx(
            expected["hydrogen_network"]["elapsed"][field]
        )


def test_elapsed_window_reuses_middle_integral_and_clips_nonuniform_ends(series):
    args, write = series
    groups = [[0, 1, 3], [4, 6, 8], [9, 10, 11], [12, 13, 15]]
    paths = [write(f"window-{i}.trr", group) for i, group in enumerate(groups)]
    settings = args | dict(
        detail="density",
        sampling_tick_ps=0.25,
        max_interval_ps=0.5,
        joint_blocks=True,
        charge_profile=dict(charges_e=[0, 1, -1, 0], source_ref="signed fixture"),
    )
    baseline = analyze_segments(paths, **settings)
    low, high = 0.6, 3.12
    window = analyze_segments(
        paths, **settings, resume_state=baseline["resume_state"], elapsed_window_ps=[low, high]
    )["elapsed_window"]
    all_ids = np.concatenate(groups)
    times = all_ids * 0.25
    weights = np.maximum(0, np.minimum(high, times[1:]) - np.maximum(low, times[:-1]))
    fraction = float(weights @ (all_ids[:-1] % 4 != 0) / (high - low))
    assert window["replayed_segments"] == [0, 3]
    assert window["C_mean_mol_L"][0] == pytest.approx(fraction / (4 * 0.3 * 0.602214076))
    assert window["joint_occupied_time_fraction"] == pytest.approx([0, 1 - fraction])
    assert window["charge_profile"]["cumulative_e_nm2"] == pytest.approx([0, fraction / 4, 0])


def test_elapsed_window_in_one_segment_decodes_each_frame_once(series):
    args, write = series
    paths = [write("window-head.trr", range(8)), write("window-tail.trr", range(8, 24))]
    settings = args | dict(
        detail="density",
        sampling_tick_ps=0.25,
        max_interval_ps=0.25,
        joint_blocks=True,
    )
    cold = analyze_segments(paths, **settings)
    window = analyze_segments(
        paths, **settings, resume_state=cold["resume_state"], elapsed_window_ps=[2.6, 4.65]
    )["elapsed_window"]
    assert window["replayed_segments"] == [1]
    assert window["decoded_frames"] == 16
    spans = np.arange(24) * 0.25
    weights = np.maximum(0, np.minimum(4.65, spans[1:]) - np.maximum(2.6, spans[:-1]))
    same_layer = np.arange(23) % 4 == 0
    assert window["joint_occupied_time_fraction"] == pytest.approx(
        [0, weights @ same_layer / (4.65 - 2.6)]
    )


@pytest.mark.parametrize("suffix", ["xtc", "trr"])
@pytest.mark.parametrize("growing", [False, True])
def test_late_elapsed_windows_skip_weight_before_the_first_query(series, suffix, growing):
    args, write = series
    ids = np.delete(np.arange(1700), np.arange(4, 1700, 9))
    first = write(f"local-prefix.{suffix}", ids[:16])
    last = write(f"local-tail.{suffix}", ids[14:])
    settings = args | dict(
        detail="density",
        growing=growing,
        sampling_tick_ps=0.25,
        max_interval_ps=0.5,
        joint_blocks=True,
        discard_ps=4.25,
        rdf_edges_nm=[0, 0.2, 0.4],
        elapsed_rdf=True,
        charge_profile=dict(charges_e=[0, 1, -1, 0], source_ref="signed fixture"),
    )
    state = analyze_segments([first, last], **settings)["resume_state"]
    intervals = [[417.11, 420.62], [420.6, float(ids[-1]) * 0.25], [417.11, 420.62]]
    bounded = analyze_segments(
        [first, last],
        **settings,
        resume_state=state,
        elapsed_windows_ps=intervals,
    )["elapsed_windows"]
    assert bounded["decoded_frames"] < 100
    assert bounded["time_search_reads"] <= 11
    assert bounded["replayed_segments"] == [1]
    t = ids * 0.25
    for (low, high), row in zip(intervals, bounded["windows"], strict=True):
        weights = np.maximum(0, np.minimum(high, t[1:]) - np.maximum(low, t[:-1]))
        fraction = weights @ (ids[:-1] % 4 != 0) / (high - low)
        assert row["C_mean_mol_L"][0] == pytest.approx(fraction / (4 * 0.3 * 0.602214076))
        assert row["joint_occupied_time_fraction"] == pytest.approx([0, 1 - fraction])
        assert row["charge_profile"]["cumulative_e_nm2"] == pytest.approx([0, fraction / 4, 0])
        assert row["elapsed_rdf"]["coordination"] == pytest.approx([1 - fraction, 1])


@pytest.mark.parametrize("growing", [False, True])
def test_batch_windows_seek_to_each_local_segment(series, growing):
    args, write = series
    paths = [
        write("multi-window-a.xtc", range(4096)),
        write("multi-window-b.trr", range(4094, 8192)),
    ]
    settings = args | dict(
        detail="density",
        growing=growing,
        sampling_tick_ps=0.25,
        max_interval_ps=0.25,
        joint_blocks=True,
        step_interval=20,
        charge_profile=dict(charges_e=[0, 1, -1, 0], source_ref="signed fixture"),
    )
    cold = analyze_segments(paths, **settings)
    windows = [[1850.11, 1853.51], [900.23, 905.128], [1023.7, 1024.6], [1850.11, 1853.51]]
    query = analyze_segments(
        paths,
        **settings,
        resume_state=cold["resume_state"],
        elapsed_windows_ps=windows,
    )["elapsed_windows"]
    assert query["decoded_frames"] < 600
    assert query["replayed_segments"] == [0, 1]
    assert query["windows"][0] == query["windows"][-1]
    times = np.arange(8192) * 0.25
    for (low, high), result in zip(windows, query["windows"], strict=True):
        weights = np.maximum(0, np.minimum(high, times[1:]) - np.maximum(low, times[:-1]))
        fraction = weights @ (np.arange(8191) % 4 != 0) / (high - low)
        assert result["C_mean_mol_L"][0] == pytest.approx(fraction / (4 * 0.3 * 0.602214076))
        assert result["charge_profile"]["cumulative_e_nm2"] == pytest.approx([0, fraction / 4, 0])


def test_elapsed_rdf_uses_observed_time_and_instantaneous_volume(series, tmp_path):
    import mdtraj as md
    from MDAnalysis.lib.distances import calc_bonds

    args, _ = series
    times = np.array([0, 0.25, 0.75, 1, 1.5, 1.75, 2.25, 2.5])
    coords = np.zeros((len(times), 4, 3), dtype=np.float32)
    coords[:, 1, 2] = 0.2
    coords[:, 2, 2] = np.where(np.arange(len(times)) % 2, 0.6, 0.35)
    boxes = np.tile(np.array([[2, 0, 0], [0.2, 2, 0], [0.12, 0.25, 3]]), (len(times), 1, 1))
    boxes[:, 0, 0] += np.arange(len(times)) * 0.15
    paths = []
    for i, sl in enumerate((slice(0, 4), slice(3, None))):
        path = str(tmp_path / f"rdf-time-{i}.trr")
        with md.open(path, "w") as stream:
            stream.write(coords[sl], time=times[sl], step=np.arange(len(times))[sl], box=boxes[sl])
        paths.append(path)
    settings = args | dict(
        detail="density",
        sampling_tick_ps=0.25,
        max_interval_ps=0.5,
        rdf_edges_nm=[0, 0.25, 0.55],
        elapsed_rdf=True,
        joint_blocks=True,
        charge_profile=dict(charges_e=[0, 1, -1, 0], source_ref="signed analytic"),
    )
    initial = analyze_segments(paths[:1], **settings)
    low, high = 0.37, 2.4
    observed = analyze_segments(
        paths, **settings, resume_state=initial["resume_state"], elapsed_window_ps=[low, high]
    )
    distances = calc_bonds(10 * coords[:, 1], 10 * coords[:, 2]) / 10
    for a, b, radial in (
        (0, 2.5, observed["elapsed_rdf"]),
        (low, high, observed["elapsed_window"]["elapsed_rdf"]),
    ):
        weights = np.maximum(0, np.minimum(b, times[1:]) - np.maximum(a, times[:-1]))
        counts = np.histogram(distances[:-1], settings["rdf_edges_nm"], weights=weights)[0]
        expected = 4 * np.pi / 3 * np.diff(np.asarray(settings["rdf_edges_nm"]) ** 3)
        expected *= weights @ (1 / np.linalg.det(boxes[:-1]))
        np.testing.assert_allclose(radial["rdf"], counts / expected, rtol=1e-6)
        np.testing.assert_allclose(radial["coordination"], counts.cumsum() / (b - a))
    assert observed["elapsed_window"]["atom_indices"]["C"] == [1]


def test_stream_hydrogen_lags_with_missing_tick_and_rebinding(series):
    from chem_compute_md.hbond_dynamics import dynamics
    from chem_compute_md.stream_residence import _bond_lags, _observe_bond_lags

    time = np.array([0.0, 1.0, 3.0, 4.0, 7.0, 8.0, 10.0])
    mask = np.array([True, False, True, True, False, True, True])
    counts = {}
    for sl in (slice(0, 2), slice(2, 4), slice(4, None)):
        _observe_bond_lags(counts, mask[sl], time[sl], 1, 6)
    observed = _bond_lags(counts, 1)
    full = dynamics(mask, time, 6, 1)
    for key in ("occupied_origins", "continuous_survival", "intermittent_correlation"):
        assert observed[key] == full[key]
    assert observed["continuous_survival"][3] < observed["intermittent_correlation"][3]
    counts = {}
    _observe_bond_lags(counts, np.zeros(len(time), dtype=bool), time, 1, 6)
    assert _bond_lags(counts, 1)["continuous_survival"] == [None] * 7


def test_stream_residence_bounds_after_checkpoint_pending_spell():
    import json

    from chem_compute_md.hbond_dynamics import dynamics
    from chem_compute_md.stream_residence import _observe, _report

    times = np.array([0.0, 1.0, 3.0, 5.0, 8.0, 9.0, 13.0, 15.0])
    mask = np.array([True, False, True, True, False, False, True, True])
    labels = [["on" if value else None] for value in mask]
    trace = {}
    _observe(trace, labels[:4], times[:4], resolution=True)
    before = next(_report(trace))[2]
    assert before["mean_complete_residence_bounds_ps"] is None
    assert before["residence_survival"]["known_entry_right_censored"] == 1
    resumed = json.loads(json.dumps(trace))
    _observe(resumed, labels[4:], times[4:], resolution=True)
    row = next(_report(resumed))[2]
    full = dynamics(mask, times, limit=3, tick=1)
    for key in (
        "residence_survival",
        "mean_complete_residence_ps",
        "mean_complete_residence_bounds_ps",
    ):
        assert row[key] == full[key]
    assert row["mean_complete_residence_bounds_ps"] == [2, 7]


@pytest.mark.parametrize("random_walk", [False, True])
def test_block_msd_matches_independent_displacements(series, tmp_path, random_walk):
    md = pytest.importorskip("mdtraj")
    args, _ = series
    width, frames = 5, 60
    box = np.tile(np.eye(3) * 3, (frames, 1, 1))
    box[:, 0, 0] += np.linspace(0, 1, frames)
    frac = np.tile([[0, 0, 0], [0.7, 0, 0.08], [0.8, 0, 0.13], [0.1, 0.2, 0.25]], (frames, 1, 1))
    if random_walk:
        frac[:, 1:3] += np.random.default_rng(62).normal(0, 0.08, (frames, 2, 3)).cumsum(axis=0)
    coords = (frac % 1) @ box
    paths = []
    for i, sl in enumerate((slice(0, 7), slice(6, None))):
        path = str(tmp_path / f"block-msd-{i}.trr")
        ids = np.arange(frames, dtype=np.int32)[sl]
        with md.open(path, "w") as stream:
            stream.write(coords[sl], time=ids * 0.5, step=ids, box=box[sl])
        paths.append(path)
    settings = args | dict(detail="density", block_frames=width, msd_block_max_lag_frames=2)
    prefix = analyze_segments(paths[:1], **settings)
    online = analyze_segments(paths, resume_state=prefix["resume_state"], **settings)["block_msd"]
    np.testing.assert_allclose(online["lag_ps"], [0.5, 1])
    for name, values in (
        ("lab", frac[:, 1:3] @ box),
        (
            "nonaffine",
            np.concatenate(
                (np.zeros((1, 2, 3)), (np.diff(frac[:, 1:3], axis=0) @ box[1:]).cumsum(axis=0))
            ),
        ),
    ):
        blocks = values.reshape(-1, width, 2, 3)
        expected = np.asarray(
            [
                np.mean(np.sum((blocks[:, lag:] - blocks[:, :-lag]) ** 2, axis=-1), axis=(1, 2))
                for lag in range(1, 3)
            ]
        )
        assert online[f"{name}_msd_nm2"] == pytest.approx(expected.mean(axis=1), abs=1e-7)
        assert online[f"{name}_block_sem_nm2"] == pytest.approx(
            expected.std(axis=1, ddof=1) / np.sqrt(len(blocks)), abs=1e-7
        )
        if random_walk:
            assert online["adjacent_block_dependence"][name] == pytest.approx(
                np.corrcoef(expected[-1, :-1], expected[-1, 1:])[0, 1], abs=1e-5
            )
    assert online["adjacent_block_dependence"]["pairs"] == 11
    assert online["diffusion_status"] == "unassessed"


@pytest.mark.parametrize("stride", [1, 2])
def test_directional_msd_uses_validated_step_clock_on_resume(series, tmp_path, stride):
    md = pytest.importorskip("mdtraj")
    args, _ = series
    steps = np.arange(80, 400, 10, dtype=np.int32)
    paths = []
    for i, indices in enumerate((steps[: 8 * stride], steps[8 * stride :])):
        path = str(tmp_path / f"clock-{i}.xtc")
        with md.open(path, "w") as stream:
            stream.write(
                np.zeros((len(indices), 4, 3), np.float32),
                time=indices * 0.001,
                step=indices,
                box=np.tile(2 * np.eye(3), (len(indices), 1, 1)),
            )
        paths.append(path)
    settings = args | dict(
        stride=stride,
        step_interval=10,
        step_clock=dict(first_step=80, max_step_gap=10, dt_ps=0.001, origin_ps=0),
        detail="density",
        block_frames=8,
        msd_block_max_lag_frames=3,
        msd_directional=dict(fit_ps=[0.01 * stride, 0.03 * stride]),
    )
    prefix = analyze_segments(paths[:1], **settings)
    joined = analyze_segments(paths, **settings, resume_state=prefix["resume_state"])["block_msd"]
    assert joined["lag_ps"] == [0.01 * stride, 0.02 * stride, 0.03 * stride]
    assert joined == analyze_segments(paths, **settings)["block_msd"]


def test_directional_block_msd_resolves_rotated_plane_and_affine_motion(series, tmp_path):
    md = pytest.importorskip("mdtraj")
    args, _ = series
    radians = np.pi / 6
    cosine, sine = np.cos(radians), np.sin(radians)
    rotation = np.array([[1, 0, 0], [0, cosine, -sine], [0, sine, cosine]])
    box = np.tile([[3.0, 0, 0], [0.2, 3, 0], [0.1, 0.3, 3]], (24, 1, 1))
    box[:, 0, 0] += 0.04 * np.arange(len(box))
    box[:, 2, 2] += 0.05 * np.arange(len(box))
    box = box @ rotation.T
    fractional = np.array([[0.1, 0.1, 0.1], [0.5, 0.1, 0.2], [0.6, 0.2, 0.3], [0.1, 0.5, 0.5]])
    xyz = fractional @ box
    paths = []
    for i, sl in enumerate((slice(0, 9), slice(8, 18), slice(17, None))):
        path = str(tmp_path / f"rotated-{i}.trr")
        with md.open(path, "w") as stream:
            ids = np.arange(len(box), dtype=np.int32)[sl]
            stream.write(xyz[sl], box=box[sl], time=ids * 0.5, step=ids)
        paths.append(path)
    options = args | dict(
        detail="density",
        edges_nm=[-1.0, 1.0],
        block_frames=6,
        msd_block_max_lag_frames=3,
        msd_directional=dict(drift_atoms=[0], fit_ps=[0.5, 1.5]),
    )
    prefix = analyze_segments(paths[:2], **options)
    replay = analyze_segments(paths, **options, resume_state=prefix["resume_state"])["block_msd"]
    assert replay == analyze_segments(paths, **options)["block_msd"]
    lab, nonaffine = (replay["directional"][mode] for mode in ("lab", "nonaffine"))
    shifts = (fractional[1:3] - fractional[0]) @ np.diag([0.04, 0, 0.05])
    factor = np.arange(1, 4) ** 2
    assert lab["parallel"]["msd_nm2"] == pytest.approx(
        (shifts[:, 0] ** 2).mean() * factor, abs=1e-8
    )
    assert lab["normal"]["msd_nm2"] == pytest.approx((shifts[:, 2] ** 2).mean() * factor, abs=1e-8)
    assert nonaffine["total"]["msd_nm2"] == pytest.approx([0, 0, 0], abs=1e-12)
    assert replay["diffusion_status"] == "unassessed"


def test_triclinic_replica_residence_at_nonuniform_times(series, tmp_path):
    from pathlib import Path

    md = pytest.importorskip("mdtraj")
    mda = pytest.importorskip("MDAnalysis")
    args, _ = series
    options = args | dict(
        edges_nm=[-0.6, 0, 0.6],
        sampling_tick_ps=1,
        max_interval_ps=4,
        joint_blocks=True,
        charge_profile=dict(charges_e=[0, 1, -1, 0], source_ref="analytic neutral cell"),
        isolate_failures=True,
    )
    density = options | dict(
        detail="density",
        growing=True,
        stream_joint_residence=True,
        replica_workers=2,
        extract=[0, 1],
    )
    replicas = []
    for seed, times, active, side, ext in (
        (17, [0, 1, 3, 6, 7, 11], [1, 0, 1, 0, 1, 1], 1, "xtc"),
        (31, [0, 1, 2, 4, 5, 6, 8, 10], [0, 1, 1, 0, 0, 1, 0, 1], -1, "trr"),
    ):
        base = np.arange(len(times), dtype=np.float32)
        boxes = np.tile(np.array([[2, 0, 0], [0.3, 2, 0], [0.25, 0.21, 3]]), (len(times), 1, 1))
        boxes[:, 0, 0] += 0.15 * base
        boxes[:, 2, 2] += 0.1 * base
        coordinates = np.zeros((len(times), 4, 3), dtype=np.float32)
        coordinates[:, 1, 2] = side * 0.2
        coordinates[:, 2, 2] = side * np.where(active, 0.4, 0.85)
        coordinates[::2, 2] += boxes[::2, 2]
        paths = []
        for part, sl in enumerate((slice(0, 4), slice(2, None))):
            path = str(tmp_path / f"seed-{seed}-{part}.{ext}")
            with md.open(path, "w") as handle:
                handle.write(
                    coordinates[sl],
                    time=np.asarray(times, np.float32)[sl],
                    step=np.asarray(times, np.int32)[sl],
                    box=boxes[sl],
                )
            paths.append(path)
        replicas.append(dict(seed=seed, paths=paths))
        universe = mda.Universe(args["topology"], paths)
        for index, frame in enumerate(universe.trajectory):
            j = index if index < 4 else index - 2
            cell = frame.triclinic_dimensions
            signed_z = frame.positions[2, 2]
            signed_z -= cell[2, 2] * np.rint(signed_z / cell[2, 2])
            assert (abs(signed_z) < 6) == bool(active[j])

    a, b = replicas
    old = analyze_segments(
        **(a | dict(paths=a["paths"][:1])),
        replicas=[b | dict(paths=b["paths"][:1])],
        **density,
    )["resume_state"]
    tail = Path(b["paths"][-1])
    data = tail.read_bytes()
    tail.write_bytes(data[: len(data) // 6 + 7])
    partial = analyze_segments(**a, replicas=[b], resume_state=old, **density)
    assert partial["status"] == "partial"
    assert [failure["seed"] for failure in partial["failed_replicas"]] == [31]
    assert partial["replicas"][0]["observed_duration_ps"] == 11
    tail.write_bytes(data)
    restored = analyze_segments(
        **a, replicas=[b], resume_state=old | partial["resume_state"], **density
    )
    full = analyze_segments(**a, replicas=[b], **options)
    assert [row["new_frames"] for row in restored["replicas"]] == [0, 4]
    for online, reference, layer, occupied in zip(
        restored["replicas"], full["replicas"], (1, 0), (8 / 11, 0.5), strict=True
    ):
        elapsed = online["joint_elapsed"]
        assert elapsed["joint_occupied_time_fraction"][layer] == pytest.approx(occupied)
        assert elapsed["CN_covariance_mol_L2"] == pytest.approx(
            reference["joint_blocks"]["elapsed"]["CN_covariance_mol_L2"], abs=1e-12
        )
        assert (
            elapsed["joint_residence"][layer]["residence_survival"]
            == (
                reference["joint_blocks"]["elapsed"]["joint_residence"][layer]["residence_survival"]
            )
        )
    first = restored["replicas"][0]["joint_elapsed"]["joint_residence"][1]
    assert first["left_censored"] == first["right_censored"] == 1
    assert first["residence_survival"]["restricted_mean_ps"] == pytest.approx(3.5)
    blocks = full["replicas"][0]["joint_blocks"]["elapsed"]["blocks"]
    assert [row["joint_residence_completed_entries"][1] for row in blocks] == [1, 0, 0]
    assert [row["joint_residence_censored_entries"][1] for row in blocks] == [0, 1, 0]
    assert [row["joint_residence_completed_duration_ps"][1] for row in blocks] == [3, 0, 0]


def test_irregular_join(series):
    args, write = series
    paths = [write("a.trr", [0, 1, 3, 4]), write("b.xtc", [3, 4, 6, 7, 9, 10])]
    with pytest.raises(ValueError, match="missing"):
        analyze_segments(paths, **args)
    args.update(
        block_frames=4,
        sampling_tick_ps=0.25,
        max_interval_ps=0.5,
        transport_fit_ps=[0, 0.75],
        edges_nm=[0, 0.6],
        hbonds=dict(
            triples=[[0, 1, 2]], max_da_nm=0.75, min_angle_deg=0, dynamics_max_lag_frames=3
        ),
    )
    run = analyze_segments(paths, **args)
    assert run["duplicates_removed"] == 2
    assert run["transport"]["C"][0]["surviving_origins"] == [8, 4, 3, 6]
    assert run["transport"]["C"][0]["lateral_msd_nm2"] == pytest.approx(
        [0, 0.01, 0.04, 0.09], abs=1e-6
    )
    assert run["hydrogen_dynamics"]["lag_ps"] == [0, 0.25, 0.5, 0.75]
    assert run["C"]["time_mean_mol_L"] == pytest.approx(run["C"]["mol_L"])
    with pytest.raises(ValueError, match="missing"):
        analyze_segments(paths, **(args | dict(max_interval_ps=0.4)))


def test_transport_reports_reentry_but_excludes_it_from_survivors(series):
    args, write = series
    result = analyze_segments(
        [write("reentry.trr", range(16))],
        **(args | dict(edges_nm=[0, 0.3], block_frames=8, transport_fit_ps=[0, 0.5])),
    )
    carbon = result["transport"]["C"][0]
    assert carbon["reentered_origins"][2] > 0
    assert carbon["initially_occupied_origins"][2] > carbon["surviving_origins"][2]
    assert carbon["retained_origin_fraction"][2] < 1
    assert carbon["initial_cohort_lateral_msd_nm2"][2] == pytest.approx(0.04)


def test_transport_flags_displacement_near_half_height(series):
    import mdtraj as md

    args, write = series
    source = write("wrapped.trr", range(8))
    with md.open(source) as stream:
        xyz, times, steps, boxes = stream.read()[:4]
    xyz[4:, 1, 0] += 1.2
    with md.open(source, "w") as stream:
        stream.write(xyz, time=times, step=steps, box=boxes)
    result = analyze_segments(
        [source],
        **(
            args
            | dict(
                block_frames=4,
                transport_fit_ps=[0, 0.5],
            )
        ),
    )
    sampling = result["transport"]["image_sampling"]
    assert sampling["flagged_intervals"] == 0
    xyz[4:, 1, 0] -= 0.35
    with md.open(source, "w") as stream:
        stream.write(xyz, time=times, step=steps, box=boxes)
    result = analyze_segments(
        [source],
        **(
            args
            | dict(
                block_frames=4,
                transport_fit_ps=[0, 0.5],
            )
        ),
    )
    assert result["transport"]["image_sampling"]["first_flagged_destination_frame"] == 4


def test_transport_blocks_follow_elapsed_time(series):
    args, write = series
    path = write("dense-start.trr", [0, 1, 2, 3, 4, 8, 12, 16])
    result = analyze_segments(
        [path],
        **(
            args
            | dict(
                sampling_tick_ps=0.25,
                max_interval_ps=1.0,
                block_frames=4,
                transport_fit_ps=[0, 0.5],
            )
        ),
    )
    assert result["transport"]["block_basis"] == "observed_time_ps"
    assert result["transport"]["block_frame_counts"] == [5, 3]
    assert result["transport"]["C"][0]["residence_survival"]["entry_events"] > 0


@pytest.mark.parametrize("growing", [False, True])
def test_irregular_density_resume_uses_elapsed_intervals(series, growing):
    args, write = series
    paths = [write("a.trr", [0, 1, 3, 4]), write("b.xtc", [3, 4, 6, 7, 9, 10])]
    args |= dict(sampling_tick_ps=0.25, max_interval_ps=0.5)
    full = analyze_segments(paths, **args)
    options = args | dict(detail="density", growing=growing, chunk_frames=1)
    first = analyze_segments(paths[:1], **options)
    second = analyze_segments(paths, resume_state=first["resume_state"], **options)
    assert second["new_frames"] == 4 and second["duplicates_removed"] == 2
    for species in ("C", "N"):
        assert second[species]["time_mean_mol_L"] == pytest.approx(full[species]["time_mean_mol_L"])
        assert second[species]["mol_L"] == pytest.approx(full[species]["mol_L"])
    assert second["observed_duration_ps"] == 2.5
    with pytest.raises(ValueError, match="tick grid"):
        analyze_segments(paths, **(options | dict(sampling_tick_ps=0.2)))


@pytest.mark.parametrize("growing", [False, True])
@pytest.mark.parametrize("chunk_frames", [1, 2, 64])
def test_stream_cadence_starts_at_single_frame_boundary(series, growing, chunk_frames):
    args, write = series
    options = args | dict(detail="density", growing=growing, chunk_frames=chunk_frames)
    initial = write("initial.xtc", [0])
    skips = write("skips.trr", [1, 3, 5, 7, 9])
    with pytest.raises(ValueError, match="time"):
        analyze_segments([initial, skips], **options)
    regular = write("regular.trr", range(1, 6))
    assert analyze_segments([initial, regular], **options)["new_frames"] == 6
    irregular = analyze_segments(
        [initial, skips], sampling_tick_ps=0.25, max_interval_ps=0.5, **options
    )
    assert irregular["observed_duration_ps"] == 2.25


def test_stream_resume(series):
    args, write = series
    full = write("whole.trr", range(12))
    left = write("left.xtc", range(7))
    right = write("right.trr", range(5, 12))
    opts = dict(**args, detail="density", chunk_frames=2, step_interval=20)
    a = analyze_segments([full], **args)
    first = analyze_segments([left], **opts)
    assert first["pending_frames"] == 1 and "time_ps" not in first
    resumed = analyze_segments([left, right], resume_state=first["resume_state"], **opts)
    assert resumed["new_frames"] == 5
    check = analyze_segments(
        [full], **args, precision=dict(min_blocks=4, max_sem_mol_L=0.001, max_half_drift_mol_L=0.01)
    )
    assert check["precision"]["C"]["within_limits"] == [False, False]
    for k in ["C", "N"]:
        for field in ["mol_L", "block_sem_mol_L"]:
            assert resumed[k][field] == pytest.approx(a[k][field])
    with pytest.raises(ValueError, match="state"):
        analyze_segments(
            [left, right], resume_state=first["resume_state"], **(opts | dict(stride=2))
        )


def test_residence_diffusion(series):
    args, write = series
    first = write("one.xtc", range(24))
    second = write("two.trr", range(24), pair_dx=0.15)
    result = analyze_segments(
        [first],
        seed=1,
        replicas=[dict(seed=2, paths=[second])],
        transport_fit_ps=[0, 0.5],
        hbonds=dict(triples=[[0, 1, 2]], min_angle_deg=0, max_da_nm=0.8),
        **(args | dict(block_frames=8)),
    )
    c = result["replicas"][0]["transport"]["C"][0]
    assert c["complete_events"] == 5
    assert c["mean_complete_residence_ps"] == 0.75
    assert c["lateral_msd_nm2"] == pytest.approx([0, 0.01, 0.04], abs=1e-6)
    assert c["candidate_diffusion_cm2_s"] == pytest.approx(0.02e-2, rel=1e-5)
    assert result["transport"]["C"][0]["candidate_diffusion_cm2_s"]["sem"] < 1e-10
    assert "occupancy_block_sem" in result["replicas"][0]["hydrogen_bonds"][0]


@pytest.mark.parametrize("suffix", ["xtc", "trr"])
def test_growth(series, tmp_path, suffix):
    args, write = series
    path = tmp_path / ("grow." + suffix)
    data = tmp_path / ("source." + suffix)
    write(data.name, range(12))
    raw = data.read_bytes()
    path.write_bytes(raw[: len(raw) // 2 + 12])
    opts = args | dict(
        detail="density", growing=True, orientation=[[1, 2]], rdf_edges_nm=[0, 0.3, 0.6]
    )
    a = analyze_segments([str(path)], **opts)
    assert a["frames"] == 6 and a["pending_bytes"] == 12
    sampled = opts | dict(stride=2, discard_ps=0.25)
    page = analyze_segments([str(path)], extract=[2, 0], **sampled)
    assert [row["source_frame"] for row in page["indexed_snapshots"]] == [5, 1]
    assert page["recovery"]["indexed_frames_decoded"] == 6
    with pytest.raises(ValueError, match="invalid frame index"):
        analyze_segments([str(path)], extract=[3], resume_state=page["resume_state"], **sampled)
    with path.open("ab") as f:
        f.write(raw[path.stat().st_size :])
    b = analyze_segments([str(path)], resume_state=a["resume_state"], **opts)
    assert b["new_frames"] == 6
    expected = analyze_segments([str(data)], **(opts | dict(detail="full", growing=False)))
    assert b["CN"]["rdf"] == pytest.approx(expected["CN"]["rdf"])
    assert b["orientation_cos_normal"] == pytest.approx(expected["orientation_cos_normal"])
    path.write_bytes(b"oops" + raw[4:])
    with pytest.raises(ValueError, match="prefix"):
        analyze_segments([str(path)], resume_state=a["resume_state"], **opts)


@pytest.mark.parametrize("suffix", ["xtc", "trr"])
def test_open_tail_reads_from_nearest_byte_anchor(series, tmp_path, suffix):
    args, write = series
    source = write(f"complete.{suffix}", range(820))
    from pathlib import Path

    tail = tmp_path / f"open.{suffix}"
    tail.write_bytes(Path(source).read_bytes()[:-9])
    options = args | dict(detail="density", growing=True)
    before = analyze_segments([str(tail)], **options)
    restored = analyze_segments(
        [str(tail)], resume_state=before["resume_state"], extract=[812, 803, 812], **options
    )
    assert restored["recovery"]["indexed_frames_decoded"] <= 128
    assert [row["step"] for row in restored["indexed_snapshots"]] == [16240, 16060, 16240]


def test_growing_anchor_budget_preserves_coverage_after_many_frames(series, tmp_path, monkeypatch):
    from pathlib import Path

    from chem_compute_md import online

    monkeypatch.setattr(online, "MAX_FRAME_ANCHORS", 4)
    monkeypatch.setattr(online, "FRAME_ANCHOR_INTERVAL", 8)
    args, write = series
    data = Path(write("anchor-original.xtc", range(1024))).read_bytes()
    frame_bytes = len(data) // 1024
    staged = tmp_path / "anchor-growing.xtc"
    split = 182 * frame_bytes + 3
    staged.write_bytes(data[:split])
    opts = args | dict(detail="density", growing=True)
    first = analyze_segments([str(staged)], **opts)
    assert first["pending_bytes"] == 3
    with staged.open("ab") as stream:
        stream.write(data[split:])
    warm = analyze_segments(
        [str(staged)],
        **opts,
        resume_state=first["resume_state"],
        extract=[900, 1020, 900],
    )
    index = warm["recovery"]["open_frame_index"]
    assert index["retained_anchors"] <= 4
    assert index["nominal_spacing_frames"] == 256
    assert index["unindexed_tail_frames"] <= index["nominal_spacing_frames"]
    assert warm["recovery"]["indexed_frames_decoded"] <= 256
    assert [row["step"] for row in warm["indexed_snapshots"]] == [18000, 20400, 18000]
    cold = analyze_segments([str(staged)], **opts, extract=[1020])
    assert warm["indexed_snapshots"][1] == cold["indexed_snapshots"][0]


def test_growing_tail_repair_falls_back_when_same_inode_prefix_was_rewritten(series, tmp_path):
    from pathlib import Path

    args, write = series
    head = write("prefix.trr", range(6))
    tail = Path(write("open-tail.trr", range(6, 12)))
    options = args | dict(detail="density", growing=True)
    original = analyze_segments([head, str(tail)], **options)
    replacement = Path(write("replacement-tail.trr", range(6, 14)))
    import mdtraj as md

    with md.open(str(replacement)) as source:
        xyz, time, step, box = source.read()[:4]
    xyz[0, 1, 2] += 0.1
    with md.open(str(replacement), "w") as sink:
        sink.write(xyz, time=time, step=step, box=box)
    inode = tail.stat().st_ino
    tail.write_bytes(replacement.read_bytes())
    assert tail.stat().st_ino == inode
    with pytest.raises(ValueError, match="prefix changed"):
        analyze_segments([head, str(tail)], resume_state=original["resume_state"], **options)
    restored = analyze_segments(
        [head, str(tail)], resume_state=original["resume_state"], rebuild_changed=True, **options
    )
    expected = analyze_segments([head, str(replacement)], **options)
    assert restored["new_frames"] == 8
    assert restored["recovery"]["reason"] == "growing_prefix_changed"
    assert restored["recovery"]["reused_closed_segments"] == 1
    assert restored["recovery"]["hashed_prefix_bytes"] > 0
    assert restored["C"] == expected["C"]


@pytest.mark.parametrize("suffix", ["xtc", "trr"])
@pytest.mark.parametrize("changed", ["step", "coordinate", "cell"])
def test_fragmented_restart_overlap_checks_identity(series, tmp_path, suffix, changed):
    from pathlib import Path

    import mdtraj as md

    args, write = series
    head = write(f"head.{suffix}", range(8))
    correct = Path(write(f"correct.{suffix}", range(6, 14)))
    partial = tmp_path / f"restart.{suffix}"
    partial.write_bytes(correct.read_bytes()[:-9])
    opts = args | dict(detail="density", growing=True, step_interval=20)
    state = analyze_segments([head], **opts)["resume_state"]
    joined = analyze_segments([head, str(partial)], **opts, resume_state=state, extract=[12])
    assert joined["duplicates_removed"] == 2
    assert joined["recovery"]["overlap_fingerprint_frames"] == 2
    assert joined["recovery"]["overlap_reread_frames"] == 0
    assert joined["recovery"]["decoded_frames"] == 8  # first probe, overlap, five new frames
    assert joined["pending_bytes"] == len(correct.read_bytes()) // 8 - 9
    assert joined["indexed_snapshots"][0]["source_frame"] == 6
    with md.open(str(correct)) as source:
        xyz, time, step, box = source.read()[:4]
    if changed == "step":
        step[1] += 1
    elif changed == "coordinate":
        xyz[1, 1, 0] += 0.01
    else:
        box[1, 0, 0] += 0.01
    with md.open(str(partial), "w") as stream:
        stream.write(xyz, time=time, step=step, box=box)
    with pytest.raises(ValueError, match="conflicting overlap"):
        analyze_segments([head, str(partial)], **opts, resume_state=state)


@pytest.mark.parametrize("suffix", ["xtc", "trr"])
def test_restart_beyond_short_fingerprints_rereads_validated_previous_frames(series, suffix):
    args, write = series
    head = write(f"long-overlap-head.{suffix}", range(24))
    tail = write(f"long-overlap-tail.{suffix}", range(12, 32))
    options = args | dict(detail="density", growing=True, step_interval=20)
    first = analyze_segments([head], **options)
    joined = analyze_segments([head, tail], **options, resume_state=first["resume_state"])
    assert joined["new_frames"] == 8 and joined["duplicates_removed"] == 12
    assert joined["recovery"]["overlap_reread_frames"] == 12
    assert joined["recovery"]["overlap_fingerprint_frames"] == 0
    assert joined["recovery"]["overlap_headers_skipped"] == 12


def test_compressed_xtc_bad_length_is_not_a_pending_write(tmp_path):
    md = pytest.importorskip("mdtraj")
    from MDAnalysis.lib.formats.libmdaxdr import XTCFile

    path = tmp_path / "variable.xtc"
    top = tmp_path / "compressed.gro"
    top.write_text(
        "fixture\n12\n"
        + "".join(f"{i:5d}MOL      C{i:5d}   0.000   0.000   0.000\n" for i in range(1, 13))
        + " 3 3 3\n"
    )
    x = np.random.default_rng(42).uniform(0, 3, (20, 12, 3))
    with md.open(str(path), "w") as stream:
        stream.write(
            x,
            time=np.arange(20) * 0.25,
            step=np.arange(20, dtype=np.int32),
            box=np.tile(3 * np.eye(3), (20, 1, 1)),
        )
    with XTCFile(str(path)) as stream:
        pos = int(stream.offsets[12])
    raw = path.read_bytes()
    options = dict(
        topology=str(top),
        surface=[0],
        carbon=[1],
        nitrogen=[2],
        edges_nm=[-1.5, 1.5],
        block_frames=2,
        discard_ps=0,
        stride=1,
        detail="density",
        growing=True,
    )
    path.write_bytes(raw[: pos + 97])
    prefix = analyze_segments([str(path)], **options)
    assert prefix["frames"] == 12 and prefix["pending_bytes"] == 97
    with path.open("ab") as out:
        out.write(raw[pos + 97 :])
    recovered = analyze_segments([str(path)], **options, resume_state=prefix["resume_state"])
    assert recovered["frames"] == 20 and recovered["new_frames"] == 8
    path.write_bytes(raw[: pos + 88] + bytes(4) + raw[pos + 92 :])
    with pytest.raises(ValueError, match="invalid XTC compressed payload length"):
        analyze_segments([str(path)], **options, resume_state=prefix["resume_state"])


@pytest.mark.parametrize("ext", ["xtc", "trr"])
@pytest.mark.parametrize("encoding", ["json", "gzip_base64"])
def test_new_process_resume(series, tmp_path, ext, encoding):
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    args, write = series
    path = Path(write("live." + ext, range(512)))
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2 + 15])
    options = dict(
        **args,
        paths=[str(path)],
        growing=True,
        detail="density",
        chunk_frames=17,
        resume_encoding=encoding,
    )
    root = Path(__file__).resolve().parents[3]
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            [str(root / "tools/mcp"), *map(str, (root / "packages").glob("*/src"))]
        ),
        CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path),
    )

    def invoke(payload):
        script = "import json,sys; from servers.md_analysis import md_analysis_interface; print(json.dumps(md_analysis_interface(json.load(sys.stdin)),allow_nan=False))"
        return json.loads(
            subprocess.check_output(
                [sys.executable, "-c", script],
                input=json.dumps(payload),
                text=True,
                env=env,
                cwd=tmp_path,
            )
        )

    start = invoke(options)
    assert start["pending_bytes"] == 15
    with path.open("ab") as out:
        out.write(data[path.stat().st_size :])
    second = invoke(options | dict(resume_state=start["resume_state"]))
    assert second["new_frames"] == 256
    assert second["C"]["mol_L"] == pytest.approx(
        analyze_segments([str(path)], **args)["C"]["mol_L"]
    )


@pytest.mark.parametrize("suffix", ["xtc", "trr"])
def test_bad_frame_header(series, tmp_path, suffix):
    args, write = series
    path = tmp_path / ("corrupt." + suffix)
    write(path.name, range(16))
    raw = path.read_bytes()
    k = len(raw) // 2
    path.write_bytes(raw[:k] + b"fail" + raw[k + 4 :])
    with pytest.raises(ValueError, match="frame header"):
        analyze_segments([str(path)], detail="density", growing=True, **args)
    with pytest.raises((ValueError, RuntimeError)):
        analyze_segments([str(path)], **args)
    path.write_bytes(raw)
    assert analyze_segments([str(path)], detail="density", growing=True, **args)["frames"] == 16


def test_correlated_trace(series):
    args, write = series
    data = analyze_segments([write("trace.trr", range(128))], sampling_diagnostics=True, **args)
    assert data["C"]["sampling"]["series"][0]["effective_sample_count"] <= 128
    assert data["N"]["sampling"]["series"][0]["reason"] == "constant_series"


def test_rolling(series):
    args, write = series
    a, b = write("a.xtc", range(8)), write("b.trr", range(6, 16))
    c = write("c.trr", range(8), pair_dx=0.15)
    d = write("d.xtc", range(6, 16), pair_dx=0.15)
    opts = args | dict(detail="density", growing=True, seed=17, step_interval=20)
    start = analyze_segments([a], replicas=[dict(seed=19, paths=[c])], **opts)
    config = opts | dict(replicas=[dict(seed=19, paths=[c, d])])
    resumed = analyze_segments([a, b], resume_state=start["resume_state"], **config)
    rebuilt = analyze_segments([a, b], **config)
    assert resumed["ensemble"] == rebuilt["ensemble"]
    assert resumed["replicas"][1]["duplicates_removed"] == 2
    assert resumed["replicas"][0]["new_frames"] == 8
    assert (
        analyze_segments([a, b], resume_state=resumed["resume_state"], **config)["replicas"][0][
            "new_frames"
        ]
        == 0
    )


def test_unchanged_growing_segment_avoids_binary_reread(series, monkeypatch):
    from chem_compute_md import online

    args, write = series
    path = write("unchanged.xtc", range(8))
    limits = dict(detail="density", growing=True, step_interval=20)
    original = analyze_segments([path], **args, **limits)

    def unexpected_read(*args, **kwargs):
        pytest.fail("an unchanged growing source was reopened")

    monkeypatch.setattr(online, "growing_blocks", unexpected_read)
    warmed = analyze_segments(
        [path], **args, **limits, resume_state=original["resume_state"], expected_last_step=140
    )
    assert warmed["new_frames"] == 0
    assert warmed["C"] == original["C"]
    assert warmed["resume_state"] == original["resume_state"]
    with pytest.raises(ValueError, match="incomplete production"):
        analyze_segments(
            [path], **args, **limits, resume_state=warmed["resume_state"], expected_last_step=160
        )


def test_window_pairs(series):
    from chem_compute_md.bias import profile

    args, write = series
    windows = [
        dict(path=write("a.xtc", range(64)), center=0.1, k=10),
        dict(path=write("b.trr", range(64), pair_dx=0.12), center=0.3, k=10),
    ]
    data = dict(
        trajectory_windows=windows,
        topology=args["topology"],
        distance_pair=[1, 2],
        time_range_ps=[2, 15.75],
        min_overlap=0.5,
        temperature_k=300,
        edges=[0, 0.2, 0.4],
        blocks=2,
        reference_bin=0,
    )
    result = profile(**data)
    assert result["sources"][0]["samples"] == 56
    assert result["sources"][0]["sampling_time_basis"] == "stored_time"
    with pytest.raises(ValueError, match="requested time range"):
        profile(**(data | dict(time_range_ps=[2, 16.25])))
    assert sum(result["probability_mass"]) == pytest.approx(1)
    assert result["relative_ci95_kj_mol"][0] == [0, 0]
    split = windows[0] | dict(
        path=write("u1.xtc", range(36)), continuations=[write("u2.trr", range(32, 64))]
    )
    replay = profile(**(data | dict(trajectory_windows=[split, windows[1]])))
    assert replay["sources"][0]["duplicates_removed"] == 4
    assert replay["probability_mass"] == pytest.approx(result["probability_mass"])
    clock = dict(dt_ps=0.0125, origin_ps=0, max_step_gap=20, first_step=0)
    bound = [w | dict(step_clock=clock, distance_pair=[2, 1]) for w in (split, windows[1])]
    verified = profile(**(data | dict(trajectory_windows=bound)))
    assert verified["sources"][0]["sampling_time_basis"] == "validated_step_clock"
    assert verified["sources"][0]["duplicates_removed"] == 4
    assert verified["probability_mass"] == pytest.approx(result["probability_mass"])
    with pytest.raises(ValueError, match="differs from umbrella restraint"):
        profile(**(data | dict(trajectory_windows=bound, distance_pair=[0, 1])))
    with pytest.raises(ValueError, match="reused"):
        profile(
            **(
                data
                | dict(
                    trajectory_windows=[
                        split,
                        windows[1] | dict(continuations=split["continuations"]),
                    ]
                )
            )
        )
    with pytest.raises(ValueError, match="reused"):
        profile(**(data | dict(trajectory_windows=[windows[0], windows[0]])))
    duplicate = windows[1] | dict(path=write("duplicate.trr", range(64)))
    with pytest.raises(ValueError, match="reused umbrella trajectory"):
        profile(**(data | dict(trajectory_windows=[windows[0], duplicate])))


def test_engine_units(series, tmp_path):
    import mdtraj as md

    args, write = series
    path = write("test.xtc", range(8))
    tr = md.load(path, top=args["topology"])
    dcd = str(tmp_path / "openmm.dcd")
    tr.save(dcd)
    dump = tmp_path / "dump"
    with dump.open("w") as out:
        for i, positions in enumerate(tr.xyz):
            out.write(
                f"ITEM: TIMESTEP\n{i * 20}\nITEM: NUMBER OF ATOMS\n4\nITEM: BOX BOUNDS pp pp pp\n0 20\n0 20\n0 20\nITEM: ATOMS id element x y z\n"
            )
            for j in reversed(range(4)):
                out.write(
                    f"{j + 1} {['Au', 'C', 'N', 'O'][j]} "
                    + " ".join(map(str, 10 * positions[j]))
                    + "\n"
                )
    reference = analyze_segments([path], **args)
    for source, engine, dt in [
        (dcd, "openmm", 0.0125),
        (str(dump), "lammps_real", 12.5),
        (str(dump), "lammps_metal", 0.0125),
    ]:
        obs = analyze_segments(
            [source], native=dict(engine=engine, dt=dt, first_step=0, step_interval=20), **args
        )
        assert obs["time_ps"] == reference["time_ps"]
        assert obs["mobile_msd_nm2"] == pytest.approx(reference["mobile_msd_nm2"], abs=1e-6)
        assert obs["C"]["mol_L"] == pytest.approx(reference["C"]["mol_L"])
    dump.write_text(
        dump.read_text()
        .replace("id element", "id type")
        .replace(" Au ", " 1 ")
        .replace(" C ", " 2 ")
        .replace(" N ", " 3 ")
        .replace(" O ", " 4 ")
    )
    native = dict(
        engine="lammps_real",
        dt=12.5,
        step_interval=20,
        first_step=0,
        type_symbols=["Au", "C", "N", "O"],
    )
    typed = analyze_segments([str(dump)], native=native, **args)
    assert typed["time_ps"] == reference["time_ps"]
    for engine, dt in (("lammps_real", 0.3), ("lammps_metal", 0.0003)):
        sample = analyze_segments(
            [str(dump)], native=native | dict(engine=engine, dt=dt),
            extract=[0], **(args | dict(discard_ps=0.012)),
        )
        assert sample["frames"] == 6 and sample["snapshots"][0]["step"] == 40
    conflict = tmp_path / "typed-element.dump"
    conflict.write_text(
        dump.read_text().replace("id type", "id type element")
        .replace("1 1 ", "1 1 Au ").replace("2 2 ", "2 2 C ")
        .replace("3 3 ", "3 3 N ").replace("4 4 ", "4 4 O ")
    )
    with pytest.raises(ValueError, match="type_symbols"):
        analyze_segments([str(conflict)], native=native | dict(type_symbols=["Au", "O", "N", "C"]), **args)
    frames = ["ITEM: TIMESTEP" + block for block in dump.read_text().split("ITEM: TIMESTEP")[1:]]
    left, right = tmp_path / "left.dump", tmp_path / "right.dump"
    left.write_text("".join(frames[:5]))
    right.write_text("".join(frames[3:]))
    joined = analyze_segments(
        [str(left), str(right)], native=native, extract=[4, 5], expected_last_step=140, **args
    )
    assert joined["duplicates_removed"] == 2
    assert joined["time_ps"] == typed["time_ps"]
    assert joined["C"]["mol_L"] == typed["C"]["mol_L"]
    assert joined["snapshots"][0]["source_path"] == str(left)
    assert joined["snapshots"][1]["source_path"] == str(right)
    assert joined["snapshots"][1]["source_frame"] == 2
    for broken, reason in [
        ("".join(frames[6:]), "steps"),
        ("".join(frames[3:]) + "ITEM: TIMESTEP\n160\n", "truncated"),
        ("".join(frames[3:]).replace("0 20", "0 21", 1), "conflicting"),
    ]:
        right.write_text(broken)
        with pytest.raises(ValueError, match=reason):
            analyze_segments([str(left), str(right)], native=native, **args)
    dump.write_text(dump.read_text().replace("4 4 ", "9 4 ", 1))
    with pytest.raises(ValueError, match="atom ID"):
        analyze_segments([str(dump)], native=native, **args)


def test_linked_replica(series, tmp_path):
    args, write = series
    path = write("rep.xtc", range(8))
    alias = tmp_path / "linked.xtc"
    alias.hardlink_to(path)
    with pytest.raises(ValueError, match="reused"):
        analyze_segments([path], seed=11, replicas=[dict(paths=[str(alias)], seed=12)], **args)


def test_corrupt_and_partial(series, tmp_path):
    args, write = series
    path = write("a.xtc", range(8))
    other = write("b.trr", range(8), pair_dx=0.15)
    config = args | dict(detail="density", seed=3, replicas=[dict(seed=5, paths=[other])])
    initial = analyze_segments([path], **config)
    state = initial["resume_state"]
    state["3"]["mean"][0][0] += 1
    recovered = analyze_segments([path], resume_state=state, **config)
    assert recovered["ensemble"] == initial["ensemble"]
    assert [r["new_frames"] for r in recovered["replicas"]] == [8, 0]
    (tmp_path / "b.trr").unlink()
    partial = analyze_segments([path], isolate_failures=True, **config)
    assert partial["status"] == "partial" and "ensemble" not in partial
    assert partial["failed_replicas"][0]["seed"] == 5
    write("b.trr", range(10))
    retry = analyze_segments([path], resume_state=partial["resume_state"], **config)
    assert [r["new_frames"] for r in retry["replicas"]] == [0, 10]
    write("b.trr", range(12))
    changed = analyze_segments(
        [path], resume_state=retry["resume_state"], rebuild_changed=True, **config
    )
    assert [r["new_frames"] for r in changed["replicas"]] == [0, 12]
    assert changed["ensemble"] == analyze_segments([path], **config)["ensemble"]


def test_chunks(series):
    args, write = series
    full = write("whole.xtc", range(12))
    left = write("left.xtc", range(8))
    right = write("right.trr", range(5, 12))
    a = analyze_segments([full], **args)
    b = analyze_segments(
        [left, right], chunk_frames=2, step_interval=20, expected_last_step=220, **args
    )
    for key in ("C", "N", "time_ps", "mobile_msd_nm2"):
        assert a[key] == b[key]
    assert b["duplicates_removed"] == 3
    with pytest.raises(ValueError, match="step"):
        analyze_segments([left], expected_last_step=220, **args)
    with pytest.raises(ValueError, match="step"):
        analyze_segments([write("bad.trr", range(12), True)], step_interval=20, **args)
    with pytest.raises(ValueError, match="time"):
        analyze_segments([left, write("gap.xtc", range(9, 13))], **args)


def test_signed_orientation_reopen_after_gapped_restart(series, tmp_path, monkeypatch):
    import csv
    import json
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    def call(**params):
        reply = chem_compute_call_tool(
            dict(
                server="md-analysis",
                tool="md_analysis_interface",
                arguments=dict(project_root=str(tmp_path), **params),
            )
        )
        assert reply["status"] == "ok", str(reply)[:500]
        return reply["result"]

    args, write = series
    args.update(
        orientation=[[1, 2]],
        sampling_tick_ps=0.25,
        max_interval_ps=0.5,
        edges_nm=[0, 0.3, 0.45, 0.6],
    )
    ticks = [0, 1, 2, 4, 5, 7, 8, 10]
    files = [write("a.trr", ticks[:4]), write("b.trr", ticks[3:])]
    warm = analyze_segments(files[:1], detail="density", chunk_frames=1, **args)
    streamed = call(
        paths=files,
        detail="density",
        chunk_frames=2,
        resume_state=warm["resume_state"],
        execute=True,
        profile_report=dict(destination="obs", label="split"),
        **args,
    )
    full = analyze_segments(files, detail="full", **args)
    assert streamed["duplicates_removed"] == 1 and streamed["new_frames"] == 4
    up = 2 / np.sqrt(5)
    down = -1.5 / np.sqrt(3.25)
    for run in [streamed, full]:
        stats = run["orientation_observations"]
        assert stats["pair_frames"] == [5, 0, 3]
        assert stats["site_ps"] == [1.5, 0, 1]
        assert run["orientation_cos_normal"] == pytest.approx([up, None, down], abs=1e-6)
        assert run["orientation_time_cos_normal"] == pytest.approx([up, None, down], abs=1e-6)
    import hashlib

    legacy = warm["resume_state"]
    legacy["observables"].pop("orientation_elapsed")
    legacy.pop("state_sha256")
    legacy["state_sha256"] = hashlib.sha256(json.dumps(legacy, sort_keys=True).encode()).hexdigest()
    replay = analyze_segments(files, detail="density", resume_state=legacy, **args)
    assert replay["recovery"]["reason"] == "orientation_time_missing"
    assert replay["orientation_observations"]["site_ps"] == [1.5, 0, 1]
    profile = streamed["profile_report"]["conditions"][0]
    for name in [*files, args["topology"]]:
        Path(name).unlink()
    data = json.loads((tmp_path / "obs/orientation.plot.json").read_text())
    assert [p["x"] for p in data["datasets"][0]["points"]] == pytest.approx([0.15, 0.525])
    saved = [dict(path="obs/profile-0.json", sha256=profile["profile_sha256"], label="split")]
    report = call(
        saved_profiles=saved,
        profile_edges_nm=[0, 0.6],
        profile_weighting="elapsed",
        execute=True,
        profile_report=dict(destination="merged"),
    )["profile_report"]
    row = report["conditions"][0]
    assert row["orientation"]["pairs"] == [[1, 2]]
    assert row["runs"][0]["orientation"]["cos_normal"] == pytest.approx(
        [(1.5 * up + down) / 2.5], abs=1e-6
    )
    with (tmp_path / "merged/orientation.csv").open() as stream:
        table = list(csv.DictReader(stream))
    assert len(table) == 1 and float(table[0]["support"]) == 2.5
    frame = call(saved_profiles=saved, profile_edges_nm=[0, 0.6])["profile_report"]["conditions"][0]
    assert frame["runs"][0]["orientation"]["cos_normal"] == pytest.approx(
        [(5 * up + 3 * down) / 8], abs=1e-6
    )


def test_fixed_top_interface_charge(series, tmp_path, monkeypatch):
    import csv
    import hashlib
    import json
    from pathlib import Path

    pytest.importorskip("openmm")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    base, write = series
    gro = Path(base["topology"])
    top = tmp_path / "processed.top"
    top.write_text("""[ defaults ]
1 2 yes 0.5 0.5
[ atomtypes ]
AU 79 197 0.0 A 0.3 0.1
C 6 12 0.0 A 0.3 0.1
N 7 14 0.0 A 0.3 0.1
O 8 16 0.0 A 0.3 0.1
[ moleculetype ]
ALL 1
[ atoms ]
1 AU 1 ELE AU 1 -0.5 197
2 C 2 MOL C 2 0.8 12
3 N 2 MOL N 3 -0.3 14
4 O 3 SOL O 4 0 16
[ system ]
Layer
[ molecules ]
ALL 1
""")

    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    paths = [write("first.trr", range(5)), write("second.xtc", range(4, 8))]
    ref = dict(
        path=top.name,
        same_atom_order=True,
        topology_sha256=digest(top),
        coordinate_sha256=digest(gro),
    )
    params = base | dict(
        project_root=str(tmp_path),
        topology=gro.name,
        paths=paths,
        edges_nm=[-0.1, 0.1, 0.3, 0.6],
        sampling_tick_ps=0.25,
        max_interval_ps=0.5,
        charge_profile=dict(processed_top=ref, electrode_atoms=[0]),
    )

    def call(error=None, **updates):
        result = chem_compute_call_tool(
            dict(server="md-analysis", tool="md_analysis_interface", arguments=params | updates)
        )
        if error:
            assert result["status"] == "error" and error in str(result), str(result.get("error"))[
                :700
            ]
            return
        assert result["status"] == "ok", str(result.get("error"))[:700]
        return result["result"]

    full = call()
    first = call(detail="density", paths=paths[:1])
    resumed = call(
        detail="density",
        resume_state=first["resume_state"],
        execute=True,
        profile_report=dict(destination="fixed", label="surface"),
    )
    assert resumed["duplicates_removed"] == 1 and resumed["new_frames"] == 3
    # Three quarters of the C observations lie in the middle layer.
    for result in [full, resumed]:
        profile = result["charge_profile"]
        assert profile["density_e_nm3"] == pytest.approx(
            np.array([-0.5, 0.6, -0.1]) / 4 / [0.2, 0.2, 0.3]
        )
        assert profile["cumulative_e_nm2"] == pytest.approx([0, -0.125, 0.025, 0])
        evidence = profile["fixed_charge_source"]
        assert evidence["topology_sha256"] == digest(top)
        assert (
            evidence["ordered_charges_sha256"]
            == hashlib.sha256(np.array([-0.5, 0.8, -0.3, 0], dtype="<f8")).hexdigest()
        )
        assert "charges_e" not in profile
    call("SHA-256", charge_profile=dict(processed_top=ref | dict(topology_sha256="0" * 64)))
    call("SHA-256", charge_profile=dict(processed_top=ref | dict(coordinate_sha256="1" * 64)))
    call("same_atom_order", charge_profile=dict(processed_top=ref | dict(same_atom_order=False)))
    call(
        "charge_profile",
        charge_profile=dict(processed_top=ref, charges_e=[1, 0, 0, -1], source_ref="other"),
    )
    top.write_text(
        top.read_text().replace("2 C 2 MOL C", "2 N 2 MOL N").replace("3 N 2 MOL N", "3 C 2 MOL C")
    )
    call("names differ", charge_profile=dict(processed_top=ref | dict(topology_sha256=digest(top))))
    for path in (gro, top, *map(Path, paths)):
        path.unlink()
    row = resumed["profile_report"]["conditions"][0]
    assert row["runs"][0]["charge_profile"]["compensation"][
        "compensation_fraction"
    ] == pytest.approx(1)
    saved = dict(label="cell", path="fixed/profile-0.json", sha256=row["profile_sha256"])
    params = dict(
        project_root=str(tmp_path), saved_profiles=[saved], profile_edges_nm=[-0.1, 0.3, 0.6]
    )
    early = call()["profile_report"]["conditions"][0]["runs"][0]["charge_profile"]
    assert early["density_e_nm3"] == pytest.approx([0.025 / 0.4, -0.025 / 0.3])
    assert early["density_block_sem_e_nm3"] is None
    assert early["cumulative_block_sem_e_nm2"] == pytest.approx(
        np.array(full["charge_profile"]["cumulative_block_sem_e_nm2"])[[0, 2, 3]]
    )
    result = call(
        profile_weighting="elapsed", execute=True, profile_report=dict(destination="time")
    )
    profile = result["profile_report"]["conditions"][0]["runs"][0]["charge_profile"]
    q = (-0.5 + 0.8 * 5 / 7) / 4
    assert profile["fixed_charge_source"] == evidence
    assert profile["cumulative_e_nm2"] == pytest.approx([0, q, 0])
    assert profile["cumulative_block_sem_e_nm2"] is None
    with (tmp_path / "time/charge.csv").open() as handle:
        table = list(csv.DictReader(handle))
    assert [float(r["density_e_nm3"]) for r in table] == pytest.approx([q / 0.4, -q / 0.3])
    assert all(not r["density_block_sem_e_nm3"] for r in table)
    for slug, x, y in [
        ("density", [0.1, 0.45], [q / 0.4, -q / 0.3]),
        ("cumulative", [-0.1, 0.3, 0.6], [0, q, 0]),
    ]:
        plot = json.loads((tmp_path / f"time/charge-{slug}.plot.json").read_text())
        points = plot["datasets"][0]["points"]
        assert [pt["x"] for pt in points] == pytest.approx(x)
        assert [pt["y"] for pt in points] == pytest.approx(y)


@pytest.mark.parametrize("virtual", [True, False])
def test_fixed_charge_water_profile(series, tmp_path, monkeypatch, virtual):
    import hashlib
    from pathlib import Path

    pytest.importorskip("openmm")
    import mdtraj as md
    from chem_compute_md.trr_current import _charges

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    base, _ = series
    gro = Path(base["topology"])
    lines = gro.read_text().splitlines()
    lines[1] = "7" if virtual else "6"
    gro.write_text(
        "\n".join(lines[:5]) + "\n"
        "    3HOH      O    4   0.500   0.500   0.280\n"
        "    3HOH     H1    5   0.580   0.500   0.340\n"
        "    3HOH     H2    6   0.420   0.500   0.340\n"
        + ("    3HOH     MW    7   0.500   0.500   0.292\n" if virtual else "")
        + " 2 2 2\n"
    )
    top = tmp_path / "processed.top"
    site = "7 MW 3 HOH MW 4 -0.8476 0\n[ virtual_sites3 ]\n7 4 5 6 1 0.1 0.1\n" if virtual else ""
    top.write_text(f"""[ defaults ]
1 2 yes 0.5 0.5
[ atomtypes ]
AU 79 197 0.0 A 0.3 0.1
C 6 12 0.0 A 0.3 0.1
N 7 14 0.0 A 0.3 0.1
O 8 16 0.0 A 0.3 0.1
H 1 1 0.0 A 0 0
MW 0.00 0.00 A 0.00 0.00
[ moleculetype ]
ALL 1
[ atoms ]
1 AU 1 ELE AU 1 0 197
2 C 2 MOL C 2 0 12
3 N 2 MOL N 3 0 14
4 O 3 HOH O 4 {0 if virtual else -0.8476} 16
5 H 3 HOH H1 4 0.4238 1
6 H 3 HOH H2 4 0.4238 1
{site}[ system ]
Layer
[ molecules ]
ALL 1
""")
    if virtual:
        with pytest.raises(ValueError, match="without virtual sites"):
            _charges(gro, top)
    xyz = np.tile(md.load(str(gro)).xyz, (4, 1, 1))
    steps = np.arange(4, dtype=np.int32)
    with md.open(str(tmp_path / "water.trr"), "w") as stream:
        stream.write(xyz, time=steps * 0.25, step=steps, box=np.tile(2 * np.eye(3), (4, 1, 1)))

    ref = dict(
        path=top.name,
        same_atom_order=True,
        topology_sha256=hashlib.sha256(top.read_bytes()).hexdigest(),
        coordinate_sha256=hashlib.sha256(gro.read_bytes()).hexdigest(),
    )
    params = base | dict(
        project_root=str(tmp_path),
        topology=gro.name,
        paths=["water.trr"],
        detail="density",
        edges_nm=[-0.1, 0.29, 0.31, 0.5],
        charge_profile=dict(processed_top=ref),
    )

    def analyze(options):
        return chem_compute_call_tool(
            dict(server="md-analysis", tool="md_analysis_interface", arguments=options)
        )

    q = [0, 0, 0, 0, 0.4238, 0.4238, -0.8476] if virtual else [0, 0, 0, -0.8476, 0.4238, 0.4238]
    for detail in ("full", "density"):
        response = analyze(params | dict(detail=detail))
        assert response["status"] == "ok", str(response.get("error"))[:500]
        profile = response["result"]["charge_profile"]
        assert profile["fixed_charge_source"].get("virtual_sites", 0) == int(virtual)
        manual = analyze(
            base
            | dict(
                paths=[str(tmp_path / "water.trr")],
                detail=detail,
                edges_nm=params["edges_nm"],
                charge_profile=dict(charges_e=q, source_ref="control"),
            )
        )["result"]["charge_profile"]
        expected = np.array([0, -0.8476, 0.8476] if virtual else [-0.8476, 0, 0.8476])
        assert profile["density_e_nm3"] == pytest.approx(
            expected / (4 * np.diff(params["edges_nm"]))
        )
        for key in ("density_e_nm3", "cumulative_e_nm2"):
            assert profile[key] == pytest.approx(manual[key])

    if virtual:
        with md.open(str(tmp_path / "missing.trr"), "w") as stream:
            stream.write(
                xyz[:, :6], time=steps * 0.25, step=steps, box=np.tile(2 * np.eye(3), (4, 1, 1))
            )
        for detail in ("full", "density"):
            assert analyze(params | dict(detail=detail, paths=["missing.trr"]))["status"] == "error"
        top.write_text(top.read_text().replace("MW 4 -0.8476 0", "MW 4 -0.8476 0 MW 0 0"))
        ref["topology_sha256"] = hashlib.sha256(top.read_bytes()).hexdigest()
        assert "alchemical" in str(analyze(params))


@pytest.mark.parametrize("suffix", ["xtc", "trr"])
def test_unicode_project_xdr_uses_original_sources(series, tmp_path, suffix):
    import json
    from pathlib import Path

    base, write = series
    source = [
        Path(write("first." + suffix, range(5))),
        Path(write("second." + suffix, range(4, 8))),
    ]
    original = analyze_segments([str(p) for p in source], **base, detail="density")
    project = tmp_path / "03_计算"
    project.mkdir()
    paths = [str(path.rename(project / ("生产" + path.name))) for path in source]
    topology = Path(base["topology"]).rename(project / "输入.gro")
    base["topology"] = str(topology)
    before = {p: p.stat() for p in project.iterdir()}
    first = analyze_segments(paths[:1], **base, detail="density")
    resumed = analyze_segments(paths, **base, detail="density", resume_state=first["resume_state"])
    reopened = analyze_segments(paths, **base, detail="density")
    for result in (resumed, reopened):
        assert result["duplicates_removed"] == 1
        assert result["frames"] == original["frames"] == 8
        assert result["sampled_geometry_sha256"] == original["sampled_geometry_sha256"]
        assert result["C"] == original["C"] and result["N"] == original["N"]
        assert "/dev/fd/" not in json.dumps(result)
    assert resumed["new_frames"] == 3
    assert {p for p in project.iterdir()} == set(before)
    for p, previous in before.items():
        assert p.stat().st_mode == previous.st_mode
        assert p.stat().st_mtime_ns == previous.st_mtime_ns
