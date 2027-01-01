"""Saved-frame clocks must not become permissive when translated in time."""

import hashlib
import json

import numpy as np
import pytest
from chem_compute_md.interface import analyze_frames, analyze_segments

POSITIONS = dict(surface=[0], carbon=[1], nitrogen=[2], edges_nm=[0, 1, 2], block_frames=2)


def analyze(t, **extra):
    return analyze_frames(
        times_ps=t,
        boxes_nm=np.full((len(t), 3), 4.0),
        xyz_nm=np.zeros((len(t), 3, 3)),
        **POSITIONS,
        **extra,
    )


@pytest.mark.parametrize("origin", [0.0, 1e7, -1e7, 2**36])
def test_frame_origin_cannot_hide_gap(origin):
    with pytest.raises(ValueError, match="uniformly increasing"):
        analyze(np.array([0.0, 1, 3, 4]) + origin)
    good = analyze(np.arange(4) + origin)
    assert good["lag_ps"] == [0, 1, 2, 3]
    irregular = analyze(np.array([0.0, 1, 3, 4]) + origin, sampling_tick_ps=1, max_interval_ps=2)
    assert irregular["lag_ps"] == [0, 1, 3, 4]
    with pytest.raises(ValueError, match="tick grid"):
        analyze(np.array([0.0, 1, 3, 4]) + origin, sampling_tick_ps=1, max_interval_ps=1)


def test_distinguish_real_precision_from_promoted_single_precision():
    t = np.arange(4) + 1e7
    t[2] += 1e-8
    assert analyze(t)["frames"] == 4
    with pytest.raises(ValueError, match="precision"):
        analyze(t.astype(np.float32))
    with pytest.raises(ValueError, match="uniformly increasing"):
        analyze(np.array([0, 1, 3, 4]) * 1e-10)
    with pytest.raises(ValueError, match="precision"):
        analyze(2.0**52 + np.arange(4))


def topology(tmp_path):
    top = tmp_path / "cell.gro"
    if not top.exists():
        top.write_text(
            "test\n3\n    1MET     AU    1   0.100   0.200   0.900\n"
            "    2MOL      C    2   1.998   0.200   1.100\n"
            "    3MOL      N    3   0.300   0.500   1.100\n4 4 4\n"
        )
    return str(top)


def make(tmp_path, times, steps=None, name="part.trr"):
    md = pytest.importorskip("mdtraj")
    top = topology(tmp_path)
    path = tmp_path / name
    n = len(times)
    steps = np.asarray(steps if steps is not None else np.arange(n), np.int32)
    xyz = np.zeros((n, 3, 3), "f")
    xyz[:, 1:, 0] = steps[:, None] * 0.02
    xyz[:, 1, 2] = np.where(steps % 2, 0.3, 1.3)
    xyz[:, 2, 2] = 0.5
    with md.open(str(path), "w") as f:
        f.write(xyz, np.asarray(times, "f"), steps, np.tile(4 * np.eye(3), (n, 1, 1)))
    return dict(**POSITIONS, paths=[str(path)], topology=str(top), discard_ps=0, stride=1)


def mode(detail):
    return dict(detail="density", growing=detail == "growing") if detail != "full" else {}


@pytest.mark.parametrize("detail", ["full", "density", "growing"])
@pytest.mark.parametrize("chunk", [1, 64])
def test_xdr_precision_and_step_evidence(tmp_path, detail, chunk):
    origin = 1e7
    clock = dict(first_step=0, dt_ps=1.0, max_step_gap=1, origin_ps=origin)
    bad = make(tmp_path, origin + np.array([0, 1, 3, 4])) | mode(detail) | dict(chunk_frames=chunk)
    with pytest.raises(ValueError, match=r"precision|missing saved frame"):
        analyze_segments(**bad)
    with pytest.raises(ValueError, match="integrator step clock"):
        analyze_segments(**bad, step_clock=clock)
    exact = make(tmp_path, origin + np.arange(4), name="ok.xtc") | mode(detail)
    assert analyze_segments(**exact, step_clock=clock)["frames"] == 4
    with pytest.raises(ValueError, match="precision"):
        analyze_segments(**exact)
    shifted = clock | dict(origin_ps=origin + 1.0)
    with pytest.raises(ValueError, match="integrator step clock"):
        analyze_segments(**exact, step_clock=shifted)


@pytest.mark.parametrize("growing", [False, True])
def test_locate_restart_discontinuity_without_consuming_prefix(tmp_path, growing):
    head = make(tmp_path, [0.044, 0.046, 0.048], [44, 46, 48])
    gap = make(tmp_path, [0.052, 0.054], [52, 54], "gap.trr")
    retimed = make(tmp_path, [0.052, 0.056], [50, 52], "changed.trr")
    tail = make(tmp_path, [0.048, 0.050, 0.052], [48, 50, 52], "tail.trr")
    args = dict(
        head,
        detail="density",
        growing=growing,
        step_interval=2,
        step_clock=dict(dt_ps=0.001, origin_ps=0, first_step=44, max_step_gap=2),
    )
    state = analyze_segments(**args)["resume_state"]

    def resume(part):
        return analyze_segments(
            **dict(args, paths=[*head["paths"], *part["paths"]]), resume_state=state
        )

    with pytest.raises(ValueError, match=r"steps 48 -> 52.*clock 0\.048 -> 0\.052 ps.*expected next step 50"):
        resume(gap)
    with pytest.raises(ValueError, match=r"step 50: stored .* ps, expected 0\.05 ps"):
        resume(retimed)
    result = resume(tail)
    assert result["duplicates_removed"] == 1 and result["new_frames"] == 2
    assert result["recovery"]["reused_selected_frames"] == 3


@pytest.mark.parametrize("growing", [False, True])
def test_quantized_restart_fit_and_frame_time(tmp_path, growing):
    origin = 1e7
    t = origin + np.arange(16) * 1.25
    clock = dict(dt_ps=0.25, first_step=0, origin_ps=origin, max_step_gap=5)
    a = make(tmp_path, t[:8], 5 * np.arange(8))
    b = make(tmp_path, t[6:], 5 * np.arange(6, 16), "restart.xtc")
    paths = a["paths"] + b["paths"]
    base = a | dict(block_frames=8, step_clock=clock, step_interval=5, chunk_frames=1)
    opts = base | dict(
        detail="density",
        growing=growing,
        msd_block_max_lag_frames=4,
        msd_directional=dict(fit_ps=[1.25, 5]),
    )
    prefix = analyze_segments(**opts)
    receipt = json.dumps(prefix["resume_state"], sort_keys=True)
    invalid = make(tmp_path, t[8:-1], 5 * np.arange(8, 15), "gap.trr")
    with pytest.raises(ValueError, match=r"final step|incomplete production"):
        analyze_segments(
            **(
                opts
                | dict(
                    paths=a["paths"] + invalid["paths"],
                    expected_last_step=75,
                    resume_state=prefix["resume_state"],
                )
            )
        )
    assert json.dumps(prefix["resume_state"], sort_keys=True) == receipt
    joined = analyze_segments(
        **(opts | dict(paths=paths, extract=[9], resume_state=prefix["resume_state"]))
    )
    assert json.dumps(prefix["resume_state"], sort_keys=True) == receipt
    fresh = analyze_segments(**(opts | dict(paths=paths, extract=[9], chunk_frames=64)))
    full = analyze_segments(**(base | dict(paths=paths, extract=[9])))
    assert full["time_ps"] == t.tolist()
    assert joined["indexed_snapshots"][0]["time_ps"] == full["snapshots"][0]["time_ps"] == t[9]
    assert joined["block_msd"] == fresh["block_msd"]
    assert joined["block_msd"]["lag_ps"] == [1.25, 2.5, 3.75, 5]
    assert joined["duplicates_removed"] == 2 and joined["new_frames"] == 8
    assert joined["recovery"]["replayed_time_ps"] == [t[8], t[-1]]
    old = prefix["resume_state"].copy()
    old.pop("cadence")
    old.pop("state_sha256")
    old["state_sha256"] = hashlib.sha256(json.dumps(old, sort_keys=True).encode()).hexdigest()
    rebuilt = analyze_segments(**(opts | dict(paths=paths, resume_state=old)))
    assert rebuilt["recovery"]["reason"] == "cadence_unverified"
    assert rebuilt["block_msd"] == fresh["block_msd"]


@pytest.mark.parametrize("growing", [False, True])
def test_elapsed_replay_uses_verified_clock(tmp_path, growing):
    origin = 1e7
    steps = np.array([0, 5, 15, 20, 25, 35, 40, 45])
    t = origin + steps * 0.25
    a = make(tmp_path, t[:4], steps[:4])
    b = make(tmp_path, t[3:], steps[3:], "restart.xtc")
    base = a | dict(
        chunk_frames=1,
        detail="density",
        growing=growing,
        sampling_tick_ps=0.25,
        max_interval_ps=2.5,
        rdf_edges_nm=[0, 0.5, 1.5],
        elapsed_rdf=True,
        step_clock=dict(dt_ps=0.25, first_step=0, origin_ps=origin, max_step_gap=10),
    )
    prefix = analyze_segments(**base)
    receipt = json.dumps(prefix["resume_state"], sort_keys=True)
    bounds = [
        [origin + 0.5, origin + 8.5],
        [origin + 5.5, origin + 7.25],
        [origin + 9.5, origin + 11.25],
    ]
    joined = analyze_segments(
        **(
            base
            | dict(
                paths=a["paths"] + b["paths"],
                resume_state=prefix["resume_state"],
                elapsed_windows_ps=bounds,
            )
        )
    )
    assert json.dumps(prefix["resume_state"], sort_keys=True) == receipt
    for (left, right), r in zip(bounds, joined["elapsed_windows"]["windows"], strict=True):
        weights = np.maximum(0, np.minimum(right, t[1:]) - np.maximum(left, t[:-1]))
        fraction = weights @ (steps[:-1] % 2) / (right - left)
        assert r["C_mean_mol_L"] == pytest.approx(
            np.array([fraction, 1 - fraction]) / (16 * 0.602214076)
        )


@pytest.mark.parametrize("mode_name", ["full", "density", "growing"])
def test_irregular_pre_discard_gap(tmp_path, mode_name):
    params = (
        make(tmp_path, [0, 3, 4, 5, 6])
        | mode(mode_name)
        | dict(discard_ps=3, sampling_tick_ps=1, max_interval_ps=2)
    )
    with pytest.raises(ValueError, match="missing"):
        analyze_segments(**params)


def test_charge_alignment_uses_declared_precision():
    t = 1e7 + np.arange(4)
    spec = dict(
        charges_e=[0, 0, 0],
        source_ref="aligned trace",
        time_dependent=dict(time_ps=t, atom_indices=[0], charges_e=[[0]] * 4),
    )
    assert analyze(t, charge_profile=spec)["frames"] == 4
    spec["time_dependent"]["time_ps"] = t + 0.1
    with pytest.raises(ValueError, match="timestamps"):
        analyze(t, charge_profile=spec)
    # A double log can contain the original time rounded by the XDR writer.
    raw = 10000 + np.arange(4) * 0.1
    spec["time_dependent"]["time_ps"] = raw
    assert analyze(raw.astype("f"), charge_profile=spec)["frames"] == 4


def test_thermo_alignment_needs_distinct_frames():
    t = np.arange(4) * 1e-7
    spec = dict(
        time_ps=t,
        temperature_k=[300] * 4,
        temperature_limits=[295, 305, 1],
        pressure_bar=[1] * 4,
        pressure_limits=[0, 2, 1],
    )
    assert analyze(t, thermo=spec)["frames"] == 4
    for other in ([0] * 4, t + 1e-7):
        with pytest.raises(ValueError, match="time grid"):
            analyze(t, thermo=spec | dict(time_ps=other))


def test_saved_step_duration_matches_msd_and_transport(tmp_path):
    clock = dict(origin_ps=100000.0, dt_ps=0.002, first_step=160, max_step_gap=10)
    steps = np.arange(160, 320, 10)
    times = clock["origin_ps"] + steps * clock["dt_ps"]
    base = make(tmp_path, times, steps) | dict(step_clock=clock, block_frames=8)
    r = analyze_segments(**base, transport_fit_ps=[0.02, 0.08])
    m = analyze_segments(**base, detail="density", msd_block_max_lag_frames=4)
    assert r["lag_ps"][1:5] == m["block_msd"]["lag_ps"] == [0.02, 0.04, 0.06, 0.08]
    assert r["transport"]["fit_ps"] == [0.02, 0.08]


@pytest.mark.parametrize("detail", ["full", "density", "growing"])
def test_resume_cannot_absorb_nonuniform_local_jump(tmp_path, detail):
    # The second gap is twice the first. Both endpoint offsets can fit
    # within one ULP of the midpoint cadence, but adjacent periods cannot.
    t = 1e6 + np.array([0, 0.1875, 0.5625, 0.75])
    a = make(tmp_path, t[:2]) | mode(detail) | dict(chunk_frames=1)
    b = make(tmp_path, t[2:], [2, 3], "next.xtc")
    if detail != "full":
        a["resume_state"] = analyze_segments(**a)["resume_state"]
    with pytest.raises(ValueError, match="missing saved frame"):
        analyze_segments(**(a | dict(paths=a["paths"] + b["paths"])))


@pytest.mark.parametrize("growing", [False, True])
def test_indexed_window_seeks_by_step(tmp_path, growing):
    steps = np.arange(768) * 5
    origin = 1e7
    t = origin + steps * 0.25
    base = make(tmp_path, t, steps) | dict(
        detail="density",
        growing=growing,
        sampling_tick_ps=0.25,
        max_interval_ps=1.25,
        step_clock=dict(dt_ps=0.25, first_step=0, origin_ps=origin, max_step_gap=5),
    )
    state = analyze_segments(**base)["resume_state"]
    windows = [
        [t[505] - 0.125, t[505] + 0.125],
        [t[523] + 0.125, t[524] + 0.125],
        [t[766] + 0.5, t[767]],
    ]
    out = analyze_segments(**base, resume_state=state, elapsed_windows_ps=windows)[
        "elapsed_windows"
    ]
    assert out["decoded_frames"] < 400
    for (left, right), r in zip(windows, out["windows"], strict=True):
        dt = np.maximum(0, np.minimum(t[1:], right) - np.maximum(t[:-1], left))
        assert r["C_mean_mol_L"][0] == pytest.approx(
            (dt @ (steps[:-1] % 2)) / ((right - left) * 16 * 0.602214076)
        )


def test_unclocked_msd_uses_span_and_guards_fit_membership(tmp_path):
    times = 1e5 + 0.1 * np.arange(16)
    base = make(tmp_path, times) | dict(
        detail="density", block_frames=8, msd_block_max_lag_frames=4
    )
    r = analyze_segments(**base, msd_directional=dict(fit_ps=[0.09, 0.35]))["block_msd"]
    np.testing.assert_allclose(r["lag_ps"], [0.1, 0.2, 0.3, 0.4])
    direction = r["directional"]
    np.testing.assert_allclose(direction["fit_lag_ps"], [0.1, 0.2, 0.3])
    lab = direction["lab"]["parallel"]
    slope = np.polyfit([0.1, 0.2, 0.3], lab["msd_nm2"][:3], 1)[0]
    assert lab["fit"]["slope_nm2_ps"] == pytest.approx(slope)
    # The single-precision first gap (0.1015625) would omit lag four.
    with pytest.raises(ValueError, match="step_clock"):
        analyze_segments(**base, msd_directional=dict(fit_ps=[0.05, 0.4]))
    clock = dict(origin_ps=1e5, dt_ps=0.1, first_step=0, max_step_gap=1)
    result = analyze_segments(**base, step_clock=clock, msd_directional=dict(fit_ps=[0.05, 0.4]))
    np.testing.assert_allclose(
        result["block_msd"]["directional"]["fit_lag_ps"], [0.1, 0.2, 0.3, 0.4]
    )


@pytest.mark.parametrize("dt,origin", [(0.1, 0), (0.1, 0.1), (0.000123456789012345, 1e3)])
def test_decimal_snapshot_is_its_own_discard_endpoint(tmp_path, dt, origin):
    from fractions import Fraction

    from chem_compute_md.trajectory_stream import xdr_discard_step

    steps = np.arange(1, 13)
    times = [float(Fraction(str(origin)) + int(i) * Fraction(str(dt))) for i in steps]
    a = make(tmp_path, times, steps) | dict(
        step_clock=dict(origin_ps=origin, dt_ps=dt, first_step=1, max_step_gap=1),
        extract=list(range(12)),
    )
    full = analyze_segments(**a)
    indexed = analyze_segments(**a, detail="density", growing=True)
    for key, r in (("snapshots", full), ("indexed_snapshots", indexed)):
        for frame in r[key]:
            t = frame["time_ps"]
            assert xdr_discard_step(t, a["step_clock"]) == frame["step"]
            assert xdr_discard_step(np.nextafter(t, np.inf), a["step_clock"]) == frame["step"] + 1
        assert [f["time_ps"] for f in r[key]] == times
    assert full["time_ps"] == times
    again = analyze_segments(**(a | dict(discard_ps=full["time_ps"][2], extract=[0])))
    assert again["snapshots"][0]["step"] == 3


@pytest.mark.parametrize("stride", [1, 2])
def test_fit_and_block_lags_reuse_decimal_step_clock(tmp_path, stride):
    steps = np.arange(32)
    base = make(tmp_path, steps * 0.1, steps) | dict(
        step_clock=dict(first_step=0, dt_ps=0.1, origin_ps=0, max_step_gap=1),
        block_frames=8,
        stride=stride,
    )
    window = [0.1 * stride, 0.3 * stride]
    whole = analyze_segments(**base, transport_fit_ps=window)
    msd = analyze_segments(
        **base, detail="density", msd_directional=dict(fit_ps=window), msd_block_max_lag_frames=3
    )["block_msd"]
    lags = whole["lag_ps"][1:4]
    assert lags == [i * stride / 10 for i in range(1, 4)]
    assert msd["lag_ps"] == msd["directional"]["fit_lag_ps"] == lags
    assert whole["transport"]["fit_ps"] == window


@pytest.mark.parametrize("engine", ["lammps_real", "lammps_metal", "aimd"])
def test_native_grid_is_roundtrippable_across_restart(tmp_path, engine):
    params = POSITIONS | dict(discard_ps=0, stride=1, block_frames=1, extract=[3])
    if engine == "aimd":
        from ase import Atoms
        from ase.io import write

        path = tmp_path / "CN@Au.extxyz"
        write(
            path,
            [Atoms("AuCN", positions=[[0, 0, 0], [2, 0, 1], [3, 0, 2]], cell=[40] * 3, pbc=True)]
            * 8,
        )
        params.update(
            paths=[str(path)],
            topology=str(path),
            aimd=dict(first_step=0, step_interval=1, first_time_ps=0, frame_interval_fs=100),
        )
    else:
        paths = []
        for key, indices in enumerate([range(4), range(3, 8)]):
            path = tmp_path / f"{key}.lammpstrj"
            path.write_text(
                "".join(
                    f"ITEM: TIMESTEP\n{i}\nITEM: NUMBER OF ATOMS\n3\n"
                    "ITEM: BOX BOUNDS pp pp pp\n0 40\n0 40\n0 40\nITEM: ATOMS id element x y z\n"
                    "1 Au 0 0 0\n2 C 2 0 1\n3 N 3 0 2\n"
                    for i in indices
                )
            )
            paths.append(str(path))
        params.update(
            paths=paths,
            topology=topology(tmp_path),
            native=dict(
                engine=engine,
                dt=100 if engine == "lammps_real" else 0.1,
                first_step=0,
                step_interval=1,
                topology_symbols=["Au", "C", "N"],
            ),
        )
    original = analyze_segments(**params)
    t = original["snapshots"][0]["time_ps"]
    same = analyze_segments(**(params | dict(discard_ps=t, extract=[0])))
    assert t == 0.3 and same["snapshots"][0]["step"] == 3
    assert same["lag_ps"] == [0, 0.1, 0.2, 0.3, 0.4]
    later = analyze_segments(**(params | dict(discard_ps=np.nextafter(t, np.inf), extract=[0])))
    assert later["snapshots"][0]["step"] == 4


def test_growing_tail_reports_only_newly_decoded_physical_range(tmp_path):
    steps = np.arange(12) * 5
    times = 1e7 + steps * 0.25
    config = make(tmp_path, times[:8], steps[:8]) | dict(
        detail="density",
        growing=True,
        chunk_frames=2,
        step_clock=dict(first_step=0, dt_ps=0.25, origin_ps=1e7, max_step_gap=5),
    )
    make(tmp_path, times[8:], steps[8:], "more.trr")
    data = (tmp_path / "more.trr").read_bytes()
    prefix = analyze_segments(**config)

    def append(prior, content):
        with (tmp_path / "part.trr").open("ab") as f:
            f.write(content)
        return analyze_segments(**config, resume_state=prior["resume_state"])

    pending = append(prefix, data[:12])
    assert pending["new_frames"] == 0 and pending["recovery"]["replayed_time_ps"] is None
    growing = append(pending, data[12:-12])
    assert growing["new_frames"] == 3 and growing["recovery"]["replayed_time_ps"] == [
        times[8],
        times[10],
    ]
    final = append(growing, data[-12:])
    assert final["new_frames"] == 1 and final["recovery"]["replayed_time_ps"] == [times[11]] * 2
    assert final["resume_state"]["segment_times_ps"] == [[times[0], times[-1]]]
    assert final["resume_state"]["cadence"] == analyze_segments(**config)["resume_state"]["cadence"]
