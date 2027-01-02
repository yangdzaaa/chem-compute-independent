"""Balanced signed increments with known MSD, unequal block counts and wrapped motion."""

import asyncio
import csv
import hashlib
import json
from itertools import product

import numpy as np
import pytest
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_md.tests.test_aimd_mcp import _router


def _walk(path, step, spacing=0.25, *, copies=1, periodic=False, steps=4, save_every=1):
    md = pytest.importorskip("mdtraj")
    increments = np.tile(np.asarray(list(product((-step, step), repeat=steps))), (copies, 1))
    if periodic:
        increments[:] = [step, 0, -step, step]
    x = np.column_stack([np.zeros(len(increments)), increments.cumsum(axis=1)]).ravel()
    ids = np.arange(len(x), dtype=np.int32)
    xyz = np.tile([[0.0, 0.0, 0.0], [1.875, 0.0, 0.125], [0.125, 0.0, 0.125]], (len(ids), 1, 1))
    xyz[:, 1:, 0] += x[:, None]
    xyz[:, :, 0] += ids[:, None] / 16  # periodic common drift
    with md.open(str(path), "w") as writer:
        writer.write(
            xyz % 2,
            time=ids * spacing,
            step=ids * save_every,
            box=np.tile(2 * np.eye(3), (len(ids), 1, 1)),
        )


def _inputs(tmp_path):
    args = skill_example(
        "chem-md-real-compute-runbook", "md_analysis_interface", case="replica_msd"
    )
    (tmp_path / "top.gro").write_text(
        "cell\n3\n    1ELE     AU    1   0.000   0.000   0.000\n    2MOL      C    2   0.100   0.100   0.100\n    2MOL      N    3   0.200   0.100   0.100\n 2 2 2\n"
    )
    _walk(tmp_path / "walk-a.trr", 0.125)
    _walk(tmp_path / "walk-b.trr", 0.25, copies=2)
    return args | dict(project_root=str(tmp_path))


def test_directional_comparison_stdio(tmp_path):
    args = _inputs(tmp_path)
    expected = np.arange(1, 4) * (0.125**2 + 0.25**2) / 2
    sem = np.arange(1, 4) * (0.25**2 - 0.125**2) / 2

    async def invoke():
        async with _router(tmp_path) as client:
            await client.call_tool("chem_compute_list_servers", {"compact": True})
            server = "md-analysis"
            interface = "md_analysis_interface"
            diffusion = "md_analysis_diffusion_from_msd"
            schema = await client.call_tool(
                "chem_compute_list_tools",
                dict(detail="full", selections={server: [interface, diffusion]}),
            )
            assert schema.structuredContent["tool_count"] == 2

            async def call(tool, options):
                reply = await client.call_tool(
                    "chem_compute_call_tool", dict(server=server, tool=tool, arguments=options)
                )
                payload = reply.structuredContent
                assert payload["status"] == "ok", str(payload)
                return payload["result"]

            fresh = await call(interface, args)
            report = fresh["profile_report"]["conditions"][0]
            observed = report["msd_comparison"]
            assert observed["sem_kind"] == "replica"
            assert [m["completed_blocks"] for m in observed["replicas"]] == [16, 32]
            np.testing.assert_allclose(observed["msd_nm2"], expected)
            np.testing.assert_allclose(observed["sem_nm2"], sem)
            assert observed["slope_replica_sem_nm2_ps"] == pytest.approx(sem[0] / 0.25)
            assert observed["candidate_diffusion_cm2_s"] == pytest.approx(0.000390625)
            handoff = observed["fit_handoff"]
            assert handoff["tool"] == diffusion
            fit = await call(diffusion, handoff["arguments"])
            diagnostics = fit["msd_fit_diagnostics"]
            assert diagnostics["log_log_exponent"] == pytest.approx(1)
            assert diagnostics["candidate_diffusion_cm2_s"] == pytest.approx(0.000390625)
            bundle = tmp_path / "walk"
            plot = json.loads((bundle / "msd-0.plot.json").read_text())
            assert [g["value"] for g in plot["guides"]] == [0.25, 0.75]
            assert len(plot["datasets"]) == 3
            assert plot["datasets"][0]["points"][0]["error"] is None
            assert [p["error"] for p in plot["datasets"][-1]["points"]] == pytest.approx(sem)
            assert (bundle / "msd-0.png").read_bytes().startswith(b"\x89PNG")
            with (bundle / "msd.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            assert len(rows) == 9 and rows[-1]["sem_kind"] == "replica"
            assert all(row["drift_reference_count"] == "1" for row in rows)
            assert all(row["drift_reference_first_indices"] == "0" for row in rows)
            assert "relative to atom 0" in plot["title"]
            assert float(rows[-1]["msd_nm2"]) == pytest.approx(expected[-1])
            assert float(rows[-1]["log_log_exponent"]) == diagnostics["log_log_exponent"]
            assert all(row["log_log_point"] == "True" and not row["refit_status"] for row in rows)
            for path in tmp_path.glob("*.trr"):
                path.unlink()
            (tmp_path / "top.gro").unlink()
            profile = bundle / report["profile_file"]
            saved = dict(
                project_root=str(tmp_path),
                saved_profiles=[
                    dict(
                        label="Walk",
                        path=str(profile),
                        sha256=hashlib.sha256(profile.read_bytes()).hexdigest(),
                    )
                ],
                msd_comparison=args["msd_comparison"],
            )
            replay = await call(interface, saved)
            assert replay["profile_report"]["conditions"][0]["msd_comparison"] == observed
            scan = await call(interface, saved | dict(msd_comparison=args["msd_comparison"] | dict(
                fit_windows_ps=[[0, 0.75], [0.25, 0.75], [0.5, 0.75], [0.5, 1.0]],
            )))
            checked = scan["profile_report"]["conditions"][0]["msd_comparison"]
            result = checked.pop("window_sensitivity")
            assert checked == observed
            assert result["replica_count"] == 2 and result["distinct_fitted_supports"] == 1
            first, same, short, late = result["windows"]
            assert first["candidate_diffusion_cm2_s"] == pytest.approx(observed["candidate_diffusion_cm2_s"])
            assert same["same_support_as_index"] == 0 and same["change_vs_first_pct"] is None
            assert short["reason"] == "fewer_than_three_measured_lags"
            assert late["reason"] == "fit_window_exceeds_measured_lags"

    asyncio.run(invoke())


def test_keep_nonpositive_slopes_and_native_support(tmp_path):
    from chem_compute_md.interface import analyze_segments
    from chem_compute_md.msd_comparison import compare_msd
    from chem_compute_md.msd_report import msd_files

    args = _inputs(tmp_path)
    selection = args["msd_comparison"]
    options = {
        k: v
        for k, v in args.items()
        if k
        not in (
            "project_root",
            "execute",
            "profile_report",
            "msd_comparison",
            "paths",
            "replicas",
            "topology",
            "seed",
        )
    }

    def runs():
        return analyze_segments(
            [str(tmp_path / "walk-a.trr")],
            str(tmp_path / "top.gro"),
            seed=11,
            replicas=[dict(seed=19, paths=[str(tmp_path / "walk-b.trr")])],
            **options,
        )["replicas"]

    _walk(tmp_path / "walk-b.trr", 0.125, periodic=True)
    native = runs()
    result = compare_msd(native, **selection)
    inspected = compare_msd(native, **selection, fit_ps=[0, 0.75])
    assert inspected["nonpositive_slope_seeds"] == [19]
    assert inspected["slope_nm2_ps"] == pytest.approx(result["slope_nm2_ps"])
    assert inspected["replicas"][1]["fit"]["exponent_unavailable"] == "negative_msd_slope"
    assert result["nonpositive_slope_seeds"] == [19]
    condition = dict(
        label="Walk", msd_comparison=result, profile_file="walk.json", profile_sha256="a" * 64
    )
    files = dict(msd_files([condition]))
    rows = list(csv.DictReader(files["msd.csv"].decode().splitlines()))
    assert "msd-windows.csv" not in files
    negative = [row for row in rows if row["seed"] == "19"]
    assert negative and all(row["log_log_unavailable"] == "negative_msd_slope" for row in negative)
    assert all(not row["log_log_exponent"] and not row["log_log_point"] for row in negative)
    assert float(rows[-1]["log_log_exponent"]) == inspected["mean_fit"]["log_log_exponent"]
    assert result["slope_nm2_ps"] == pytest.approx((0.0625 - 0.75 * 0.125**2 / 0.5) / 2)
    options["msd_block_max_lag_frames"] = 4
    extended = runs()
    options["msd_block_max_lag_frames"] = 3
    windows = [[0, 0.75], [0.5, 1], [0.75, 1.5]]
    scan = compare_msd(extended, **selection, fit_ps=windows[0], fit_windows_ps=windows)
    files = dict(msd_files([dict(condition, msd_comparison=scan, shared_source_with=["Copy"])]))
    first, other, outside = csv.DictReader(files["msd-windows.csv"].decode().splitlines())
    assert json.loads(first["measured_lag_ps"]) == scan["fit_lag_ps"]
    assert float(first["slope_replica_sem_nm2_ps"]) == scan["slope_replica_sem_nm2_ps"]
    assert json.loads(first["shared_source_with"]) == ["Copy"]
    assert "shared samples" in json.loads(files["msd-0.plot.json"])["title"]
    assert other["slope_nm2_ps"] and not other["slope_replica_sem_nm2_ps"]
    assert outside["reason"] == "fit_window_exceeds_measured_lags"
    assert not outside["candidate_diffusion_cm2_s"] and not outside["slope_replica_sem_nm2_ps"]
    options["msd_directional"] = {"drift_atoms": [0]}
    _walk(tmp_path / "walk-b.trr", 0.25, spacing=0.5)
    native = runs()
    mismatch = compare_msd(native, **selection)
    inspected = compare_msd(native, **selection, fit_ps=[0, 1.5])
    assert inspected["status"] == "different_lag_grid" and "mean_fit" not in inspected
    assert inspected["replicas"][0]["fit"]["reason"] == "fit_window_exceeds_measured_lags"
    assert inspected["replicas"][1]["fit_lag_ps"] == [0.5, 1.0, 1.5]
    common = compare_msd(native, **selection, shared_lags_only=True, fit_ps=[0, 0.5])
    assert common["shared_lag_ps"] == [0.5]
    assert common["fit_status"] == "fewer_than_three_measured_lags"
    assert "slope_nm2_ps" not in common
    _walk(tmp_path / "walk-b.trr", 0.25, spacing=0.50001)
    empty = compare_msd(runs(), **selection, shared_lags_only=True, fit_ps=[0, 0.5])
    assert empty["status"] == "no_shared_lags" and "sem_nm2" not in empty
    assert mismatch["status"] == "different_lag_grid"
    assert "msd_nm2" not in mismatch and "fit_handoff" not in mismatch
    assert [r["lag_ps"][0] for r in mismatch["replicas"]] == [0.25, 0.5]


def test_tracers_are_independent_of_density_markers_stdio(tmp_path):
    """An extra Li ion diffuses while the C/N markers move only with the slab."""
    md = pytest.importorskip("mdtraj")
    from chem_compute_md.msd_comparison import compare_msd

    args = _inputs(tmp_path)
    top = tmp_path / "top.gro"
    top.write_text(
        top.read_text()
        .replace("cell\n3", "cell\n4")
        .replace(" 2 2 2\n", "    3LI      LI    4   1.875   0.100   0.125\n 2 2 2\n")
    )
    args["msd_directional"]["mobile_atoms"] = [3]
    args["stride"] = 2
    for name, step in (("walk-a.trr", 0.125), ("walk-b.trr", 0.25)):
        increments = np.asarray(list(product((-step, step), repeat=4)))
        x = np.column_stack([np.zeros(len(increments)), increments.cumsum(axis=1)]).ravel()
        ids = np.arange(2 * len(x) - 1, dtype=np.int32)
        xyz = np.zeros((len(ids), 4, 3))
        xyz[:, 1:, 2] = 0.125
        xyz[:, :, 0] = ids[:, None] / 32
        xyz[:, 3, 0] += 1.875 + np.interp(ids / 2, np.arange(len(x)), x)
        with md.open(str(tmp_path / name), "w") as writer:
            writer.write(
                xyz % 2, time=ids / 8, step=ids, box=np.tile(2 * np.eye(3), (len(ids), 1, 1))
            )

    async def invoke():
        async with _router(tmp_path) as client:
            await client.call_tool("chem_compute_list_servers", {"compact": True})
            target = dict(server="md-analysis", tool="md_analysis_interface")
            schema = await client.call_tool("chem_compute_list_tools", dict(target, detail="full"))
            assert "mobile_atoms" in str(schema.structuredContent["tools"][0]["inputSchema"])

            async def call(options, error=None):
                reply = await client.call_tool(
                    "chem_compute_call_tool", dict(target, arguments=options)
                )
                result = reply.structuredContent
                if error:
                    assert result["status"] == "error" and error in str(result["error"]), str(
                        result
                    )
                    return None
                assert result["status"] == "ok", str(result)
                return result["result"]

            result = await call(args)
            curve = result["profile_report"]["conditions"][0]["msd_comparison"]
            assert curve["mobile_atom_indices"] == [3]
            assert curve["candidate_diffusion_cm2_s"] == pytest.approx(0.000390625)
            with (tmp_path / "walk/msd.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            assert rows[-1]["mobile_selection"] == "explicit"
            assert rows[-1]["mobile_atom_count"] == "1"
            args.pop("profile_report")
            args.pop("execute")
            args.pop("project_root")
            args["topology"] = str(top)
            args["paths"] = [str(tmp_path / "walk-a.trr")]
            args["replicas"][0]["paths"] = [str(tmp_path / "walk-b.trr")]
            del args["msd_directional"]["mobile_atoms"]
            markers = await call(args)
            assert markers["msd_comparison"]["msd_nm2"] == [0, 0, 0]
            tracer = result["replicas"][0]
            marker = markers["replicas"][0]
            assert marker["C"] == tracer["C"]
            assert marker["N"] == tracer["N"]
            block = tracer["block_msd"]
            assert block["directional"]["origin_atom_pairs_per_block"] == [4, 3, 2]
            assert block["lab_msd_nm2"][0] == pytest.approx(0.125**2 + 0.0625**2)
            mismatch = compare_msd([tracer, markers["replicas"][1]], **args["msd_comparison"])
            assert mismatch["status"] == "different_mobile_atoms" and "msd_nm2" not in mismatch
            for invalid, reason in (([0], "drift reference"), ([4], "mobile_atoms")):
                args["msd_directional"]["mobile_atoms"] = invalid
                await call(args, reason)

    asyncio.run(invoke())


def test_mobile_group_binds_checkpoint(tmp_path):
    from chem_compute_md.interface import analyze_segments

    args = _inputs(tmp_path)
    opts = {
        k: args[k]
        for k in (
            "surface",
            "discard_ps",
            "stride",
            "carbon",
            "nitrogen",
            "edges_nm",
            "detail",
            "block_frames",
            "msd_block_max_lag_frames",
        )
    }
    opts.update(paths=[str(tmp_path / "walk-a.trr")], topology=str(tmp_path / "top.gro"))
    choices = dict(mobile_atoms=[1], drift_atoms=[2])
    run = analyze_segments(**opts, msd_directional=choices)
    assert run["block_msd"]["directional"]["lab"]["total"]["msd_nm2"] == [0, 0, 0]
    assert run["block_msd"]["lab_msd_nm2"][0] == pytest.approx(0.125**2 + 0.0625**2)
    with pytest.raises(ValueError, match="does not match analysis settings"):
        analyze_segments(
            **opts,
            msd_directional=dict(mobile_atoms=[2], drift_atoms=[1]),
            resume_state=run["resume_state"],
        )
    for atoms in ([], [1, 1], [-1]):
        with pytest.raises(ValueError, match="mobile_atoms"):
            analyze_segments(**opts, msd_directional=dict(mobile_atoms=atoms))


def test_shared_physical_lags_stdio(tmp_path):
    args = _inputs(tmp_path)
    _walk(tmp_path / "walk-a.trr", 0.125, steps=6)
    _walk(tmp_path / "walk-b.trr", 0.25, spacing=0.5, steps=6, save_every=2)
    args.update(
        block_frames=7,
        msd_block_max_lag_frames=6,
        msd_directional=dict(drift_atoms=[0]),
        step_clock=dict(dt_ps=0.25, origin_ps=0, first_step=0, max_step_gap=2),
    )

    async def invoke():
        async with _router(tmp_path) as client:
            await client.call_tool("chem_compute_list_servers", {"compact": True})

            async def call(payload):
                reply = await client.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-analysis", tool="md_analysis_interface", arguments=payload),
                )
                result = reply.structuredContent
                assert result["status"] == "ok", str(result)[:700]
                return result["result"]["profile_report"]["conditions"][0]

            original = await call(args)
            curves = original["msd_comparison"]
            assert curves["status"] == "different_lag_grid"
            for name in ("walk-a.trr", "walk-b.trr", "top.gro"):
                (tmp_path / name).unlink()
            replay = dict(
                project_root=str(tmp_path),
                saved_profiles=[
                    dict(
                        label="Walk", path="walk/profile-0.json", sha256=original["profile_sha256"]
                    )
                ],
                msd_comparison=args["msd_comparison"]
                | dict(shared_lags_only=True, fit_ps=[0.25, 1.5]),
                execute=True,
                profile_report=dict(destination="aligned"),
            )
            motion = (await call(replay))["msd_comparison"]
            lag = np.array([0.5, 1, 1.5])
            assert motion["shared_lag_ps"] == motion["fit_lag_ps"] == lag.tolist()
            assert motion["candidate_diffusion_cm2_s"] is None
            slopes = [0.125**2 / 0.25, 0.25**2 / 0.5]
            np.testing.assert_allclose(motion["msd_nm2"], lag * np.mean(slopes))
            np.testing.assert_allclose(motion["sem_nm2"], lag * (slopes[1] - slopes[0]) / 2)
            assert motion["slope_replica_sem_nm2_ps"] == pytest.approx((slopes[1] - slopes[0]) / 2)
            for i, row in enumerate(motion["replicas"]):
                assert row["lag_ps"] == curves["replicas"][i]["lag_ps"]
                assert row["msd_nm2"] == curves["replicas"][i]["msd_nm2"]
                assert row["fit"]["measured_lag_ps"] == lag.tolist()
                assert row["fit"]["slope_nm2_ps"] == pytest.approx(slopes[i])
            with (tmp_path / "aligned/msd.csv").open() as file:
                data = list(csv.DictReader(file))
            assert len(data) == 6 + 6 + 3
            assert sum(r["shared_lag"] == "True" for r in data) == 9
            plot = json.loads((tmp_path / "aligned/msd-0.plot.json").read_text())
            assert [p["x"] for p in plot["datasets"][-1]["points"]] == lag.tolist()
            assert [g["value"] for g in plot["guides"]] == [0.5, 1.5]

    asyncio.run(invoke())


def test_saved_conditions_keep_distinct_clocks_and_compare_only_physical_lags(tmp_path):
    from chem_compute_md.interface import analyze_segments
    from chem_compute_md.interface_report import compare_profiles

    _inputs(tmp_path)
    _walk(tmp_path / "walk-a.trr", 0.125, spacing=0.25, save_every=5)
    _walk(tmp_path / "walk-b.trr", 0.25, spacing=0.5, save_every=2)

    def run(path, dt, gap, stride):
        return analyze_segments(
            [str(tmp_path / path)],
            str(tmp_path / "top.gro"),
            detail="msd",
            seed=7,
            step_clock=dict(first_step=0, dt_ps=dt, origin_ps=0, max_step_gap=gap),
            discard_ps=0.5,
            stride=stride,
            block_frames=5,
            msd_block_max_lag_frames=4,
            msd_directional=dict(mobile_atoms=[1, 2]),
        )

    first = run("walk-a.trr", 0.05, 5, 3)
    second = run("walk-b.trr", 0.25, 2, 1)
    report = compare_profiles(
        [first, second],
        [dict(label="A"), dict(label="B")],
        tmp_path / "aligned",
        msd_comparison=dict(basis="lab", component="total", shared_lags_only=True),
    )
    a, b = report["conditions"]
    assert a["runs"][0]["msd_sampling"] == dict(
        saved_interval_steps=5,
        selected_interval_steps=15,
        selected_interval_ps=0.75,
        selected_step_range=[10, 385],
        selected_time_range_ps=[0.5, 19.25],
        complete_block_frames=25,
        complete_block_step_range=[10, 370],
        complete_block_time_range_ps=[0.5, 18.5],
    )
    assert b["runs"][0]["msd_sampling"]["selected_interval_ps"] == 0.5
    common = report["msd_common_lags"]
    assert common["lag_ps"] == [1.5]
    with (tmp_path / "aligned/msd.csv").open() as stream:
        table = list(csv.DictReader(stream))
    for path in (tmp_path / "aligned").glob("msd-*.plot.json"):
        assert "cross-condition lags: 1" in json.loads(path.read_text())["title"]
    assert len(table) == 8
    assert all(row["shared_lag"] == "True" for row in table)
    assert all(row["cross_condition_status"] == "common_lags" for row in table)
    assert [(row["condition"], float(row["lag_ps"])) for row in table
            if row["shared_across_conditions"] == "True"] == [("A", 1.5), ("B", 1.5)]
    for row, original, index in zip(common["conditions"], (a, b), (1, 2), strict=True):
        assert row["label"] == original["label"] and row["matches_reference_selection"]
        assert row["msd_nm2"] == [original["msd_comparison"]["msd_nm2"][index]]

    # Matching time alone is not proof that the tracer or drift reference agrees.
    from chem_compute_md.msd_comparison import condition_lags

    motion = b["msd_comparison"]
    motion["replicas"][0]["drift_reference_atom_indices"] = [0]
    assert not condition_lags([a, b])["conditions"][1]["matches_reference_selection"]
    motion["lag_ps"] = [t + 1e-10 for t in motion["lag_ps"]]
    assert condition_lags([a, b]) == dict(status="no_shared_lags", lag_ps=[])


@pytest.mark.parametrize("reimage", [False, True])
def test_truncated_copy_is_not_a_second_msd_replicate(tmp_path, reimage):
    from chem_compute_md.interface import analyze_segments
    from chem_compute_md.interface_report import compare_profiles
    from chem_compute_md.msd_comparison import compare_msd

    _inputs(tmp_path)
    source = tmp_path / "walk-a.trr"
    truncated = tmp_path / "prefix.trr"
    md = pytest.importorskip("mdtraj")
    with md.open(str(source)) as reader:
        if reimage:
            xyz, time, step, box = reader.read(n_frames=60)[:4]
            xyz[::2, 1, 0] -= box[::2, 0, 0]
            with md.open(str(truncated), "w") as writer:
                writer.write(xyz, time=time, step=step, box=box)
        else:
            truncated.write_bytes(source.read_bytes()[: reader.offsets[60]])
    options = dict(
        detail="msd",
        topology=str(tmp_path / "top.gro"),
        discard_ps=0,
        stride=1,
        block_frames=5,
        msd_block_max_lag_frames=4,
        msd_directional=dict(mobile_atoms=[1, 2], fit_ps=[0.25, 1]),
    )
    first = analyze_segments([str(source)], seed=11, chunk_frames=2, **options)
    second = analyze_segments([str(truncated)], seed=19, chunk_frames=20, **options)
    assert first["sampled_geometry_sha256"] != second["sampled_geometry_sha256"]
    if reimage:
        left, right = first["block_msd"], second["block_msd"]
        assert left["first_block_geometry_sha256"] != right["first_block_geometry_sha256"]
        assert left["first_block_wrapped_sha256"] == right["first_block_wrapped_sha256"]
    settings = dict(basis="lab", component="total")
    report = compare_profiles(
        [dict(detail="msd", replicas=[first, second])],
        [dict(label="Copied")],
        tmp_path / "report",
        msd_comparison=settings,
    )
    result = report["conditions"][0]["msd_comparison"]
    assert result["status"] == "shared_replica_samples"
    assert len(result["replicas"]) == 2 and len(result["shared_seed_pairs"]) == 1
    assert all("fit" in row for row in result["replicas"])
    assert not {"slope_replica_sem_nm2_ps", "sem_nm2", "fit_handoff", "msd_nm2"} & result.keys()
    plot = json.loads((tmp_path / "report/msd-0.plot.json").read_text())
    assert [row["label"] for row in plot["datasets"]] == ["Seed 11", "Seed 19"]
    with (tmp_path / "report/msd.csv").open() as stream:
        table = list(csv.DictReader(stream))
    assert {r["comparison_status"] for r in table} == {"shared_replica_samples"}
    assert {r["series"] for r in table} == {"run"}

    control = analyze_segments([str(tmp_path / "walk-b.trr")], seed=20, **options)
    assert compare_msd([first, control], **settings)["sem_kind"] == "replica"
    # Archived runs can share a verified file even with different retained geometry.
    for run in (first, control):
        run["verified_segments_sha256"] = ["f" * 64]
    assert compare_msd([first, control], **settings)["status"] == "shared_replica_samples"

@pytest.mark.parametrize("power, expected_pct", [(1, 0), (2, 50)])
def test_windows_share_one_curve_not_replicas(power, expected_pct):
    from chem_compute_md.msd_comparison import compare_msd

    t = np.arange(1, 5, dtype=float)
    trace = dict(msd_nm2=(t**power).tolist(), block_sem_nm2=None)
    run = dict(block_msd=dict(
        lag_ps=t.tolist(), completed_blocks=1, image_sampling={}, source_stride=1,
        directional=dict(lab=dict(total=trace), drift_reference_atom_indices=[]),
    ))
    motion = compare_msd([run], basis="lab", component="total", fit_windows_ps=[[1, 3], [2, 4]])
    scan = motion["window_sensitivity"]
    assert scan["replica_count"] == 1 and scan["distinct_fitted_supports"] == 2
    assert motion["sem_nm2"] is None and "candidate_diffusion_cm2_s" not in motion
    assert motion["sem_kind"] == "unavailable"
    from chem_compute_md.msd_report import _window_table

    table = _window_table([dict(label="one", msd_comparison=motion)])
    assert {r["msd_sem_kind"] for r in csv.DictReader(table.decode().splitlines())} == {"unavailable"}
    early, late = scan["windows"]
    assert early["log_log_exponent"] == pytest.approx(power)
    assert late["shared_lag_count_with_first"] == 2
    assert late["change_vs_first_pct"] == pytest.approx(expected_pct)
    assert late["candidate_diffusion_cm2_s"] == pytest.approx(late["slope_nm2_ps"] * 0.01 / 6)
    trace["msd_nm2"] = [4, 3, 2, 4]
    signed = compare_msd([run], basis="lab", component="total", fit_windows_ps=[[1, 3], [2, 4]])
    first, last = signed["window_sensitivity"]["windows"]
    assert first["slope_nm2_ps"] < 0 and first["candidate_diffusion_cm2_s"] is None
    assert last["change_vs_first_pct"] is None


@pytest.mark.parametrize(("offset", "spacing"), [(5, 1), (0, 2)])
def test_offset_or_decimated_msd_copy_keeps_curves_not_replica_sem(tmp_path, offset, spacing):
    from chem_compute_md.interface import analyze_segments
    from chem_compute_md.interface_report import compare_profiles
    from chem_compute_md.msd_comparison import compare_msd

    _inputs(tmp_path)
    source = tmp_path / "walk-a.trr"
    copy = tmp_path / "cut.trr"
    md = pytest.importorskip("mdtraj")
    with md.open(str(source)) as reader:
        offsets = reader.offsets
    data = source.read_bytes()
    copy.write_bytes(b"".join(
        data[offsets[i]:offsets[i+1]] for i in range(offset, 60, spacing)
    ))
    args = dict(
        topology=str(tmp_path / "top.gro"), detail="msd", discard_ps=0, stride=1,
        block_frames=5, msd_block_max_lag_frames=4, msd_directional=dict(mobile_atoms=[1, 2]),
    )
    full = analyze_segments([str(source)], seed=11, chunk_frames=3, **args)
    part = analyze_segments([str(copy)], seed=12, chunk_frames=20, **args)
    assert full["block_msd"]["first_block_geometry_sha256"] != part["block_msd"]["first_block_geometry_sha256"]
    settings = dict(basis="lab", component="total", shared_lags_only=True)
    result = compare_msd([full, part], **settings)
    assert result["status"] == "shared_replica_samples"
    assert len(result["replicas"]) == 2 and not {"sem_nm2", "msd_nm2"} & result.keys()
    report = compare_profiles(
        [full, part], [dict(label="Full"), dict(label="Cut")], tmp_path / "report",
        msd_comparison=settings,
    )
    assert report["conditions"][0]["shared_source_with"] == ["Cut"]


def test_clocked_support_separates_retained_frames_lag_limit_and_aliases(tmp_path):
    from chem_compute_md.interface import analyze_segments
    from chem_compute_md.interface_report import compare_profiles
    from chem_compute_md.msd_comparison import compare_msd

    _inputs(tmp_path)
    _walk(tmp_path / "sample.trr", 0.02, spacing=.002, steps=3, save_every=2)

    def run(stride, width, discard=0):
        return analyze_segments(
            [str(tmp_path / "sample.trr")], str(tmp_path / "top.gro"),
            detail="msd", seed=11, discard_ps=discard, stride=stride, block_frames=width,
            msd_block_max_lag_frames=width - 1, msd_directional=dict(mobile_atoms=[1]),
            step_clock=dict(first_step=0, dt_ps=.001, origin_ps=0, max_step_gap=2),
        )

    current, thin = run(1, 4), run(2, 2)
    assert current["frames"] == 32 and thin["frames"] == 16
    motion = dict(basis="lab", component="total", fit_ps=[.004, .008], shared_lags_only=True)
    remaining = compare_msd([run(1, 3, .056)], **motion)["sampling_support"]["runs"][0]
    assert remaining["retained_frames"] == 4
    assert remaining["additional_frames_for_two_current_blocks"] == 2
    assert remaining["additional_frames_for_one_minimum_block"] == 1
    unavailable = compare_msd([current], **motion)
    assert "slope_nm2_ps" not in unavailable
    support = unavailable["sampling_support"]
    assert support["missing_to_three_lags"] == 1
    one, = support["runs"]
    assert one["minimum_block_frames"] == 5
    assert one["additional_frames_for_one_minimum_block"] == 0
    assert "sampling_support" not in compare_msd([current | {"validated_step_clock": None}], **motion)
    duplicate = compare_msd([current, current | {"seed": 12}], **motion)
    assert duplicate["status"] == "shared_replica_samples" and "sampling_support" not in duplicate

    def compare(end):
        result = compare_profiles(
            [current, thin], [dict(label="native"), dict(label="thin")], None,
            msd_comparison=motion | dict(fit_ps=[.004, end]),
        )
        assert result["conditions"][0]["shared_source_with"] == ["thin"]
        return result["msd_common_lags"]["sampling_support"]

    narrow = compare(.008)
    assert narrow["status"] == "window_not_supported_on_grid"
    assert narrow["measured_common_lags_ps"] == [.004]
    assert all("minimum_block_frames" not in row for row in narrow["runs"])
    wider = compare(.036)
    assert [row["minimum_block_frames"] for row in wider["runs"]] == [19, 10]
    assert [row["additional_frames_for_two_minimum_blocks"] for row in wider["runs"]] == [6, 4]


def test_directional_saved_profiles_distinguish_cell_axes(tmp_path):
    from chem_compute_md.interface import analyze_segments
    from chem_compute_md.interface_report import compare_profiles

    _inputs(tmp_path)
    md = pytest.importorskip("mdtraj")
    with md.open(str(tmp_path / "walk-a.trr")) as reader:
        xyz, time, step = reader.read()[:3]
    ab = np.diag([2., 3., 4.])
    bc = ab[[1, 2, 0]]
    reverse = ab * np.array([[-1], [1], [-1]])
    profiles = []
    for label, cell in (("xy", ab), ("yz", bc), ("reverse", reverse), ("moving", ab), ("old", ab)):
        boxes = np.tile(cell, (len(time), 1, 1))
        if label == "moving":
            boxes[5:] = bc
        path = tmp_path / f"{label}.trr"
        with md.open(str(path), "w") as writer:
            writer.write(xyz, time=time, step=step, box=boxes)
        run = analyze_segments(
            [str(path)], str(tmp_path / "top.gro"), detail="msd", seed=7,
            discard_ps=0, stride=1, block_frames=5, msd_block_max_lag_frames=3,
            msd_directional=dict(mobile_atoms=[1, 2]),
        )
        if label == "old":
            del run["block_msd"]["directional"]["origin_plane"]
        profiles.append(run)
    for component in ("normal", "parallel"):
        report = compare_profiles(
            profiles, [dict(label=str(i)) for i in range(len(profiles))], tmp_path / component,
            msd_comparison=dict(basis="lab", component=component, shared_lags_only=True),
        )
        common = report["msd_common_lags"]["conditions"]
        assert all(row["matches_reference_selection"] for row in common)
        assert [row["axis_vs_reference"] for row in common] == [
            "same_axis", "different_axes", "same_axis", "varying_axis", "unknown"
        ]
        assert common[0]["msd_nm2"] == common[2]["msd_nm2"] != common[1]["msd_nm2"]
        planes = [row["msd_comparison"]["replicas"][0]["origin_plane"] for row in report["conditions"]]
        assert planes[0]["first_normal_xyz"] == [0, 0, 1]
        assert planes[1]["first_normal_xyz"] == [1, 0, 0]
        assert planes[3]["area_range_nm2"] == [6, 12]
        plot = json.loads((tmp_path / component / "msd-1.plot.json").read_text())
        assert "different axes" in plot["title"]
