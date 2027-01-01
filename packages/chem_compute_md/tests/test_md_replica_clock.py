"""Replica source and time-grid regression cases for MD analysis."""

import asyncio
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
from chem_compute_md.bias import profile
from chem_compute_md.free_energy import estimate, estimate_gromacs_dhdl
from chem_compute_md.interface import analyze_segments
from chem_compute_md.transport_properties import analyze_transport
from mcp.client.stdio import stdio_client
from packages.chem_compute_core.tests._mcp_test_helpers import (
    router_stdio_parameters,
    skill_example,
)
from packages.chem_compute_md.tests.test_gromacs_dhdl import _write
from packages.chem_compute_md.tests.test_long_interface import series as series
from packages.chem_compute_md.tests.test_md_chain_checks import _trr
from packages.chem_compute_md.tests.test_md_sampling_evidence import _pair, _window

from mcp import ClientSession

SKILL = "chem-md-real-compute-runbook"
TRANSPORT = "md_analysis_transport_properties"
BIAS = "md_analysis_bias"
FREE = "md_analysis_free_energy"


@pytest.mark.parametrize("growing", [False, True])
def test_same_coordinates_and_time_but_different_restart_step(tmp_path, growing):
    from chem_compute_md.trajectory_stream import _rolling, blocks

    first = _trr(tmp_path / "first.trr", [2, 3, 4])
    conflict = _trr(tmp_path / "conflict.trr", [4, 5, 6], wrong_step=True)
    fixed = _trr(tmp_path / "fixed.trr", [4, 5, 6])

    def decode(second):
        paths = [first, second]
        if growing:
            batches = _rolling(paths, 2, 2, None, None, {}, {}, [], False)
        else:
            batches = blocks(paths, 2, 2, None, None, [])
        return np.concatenate([row[2] for row in batches]).tolist()

    with pytest.raises(ValueError, match=r"conflicting overlap: prior step 4 .*restart step 5"):
        decode(conflict)
    assert decode(fixed) == [2, 3, 4, 5, 6]


def test_openmm_changed_append_cadence_through_stdio(tmp_path, series):
    """A matching file length and the initial header dt do not verify an append."""
    app = pytest.importorskip("openmm.app")
    pytest.importorskip("MDAnalysis")
    spec = skill_example(SKILL, "md_analysis_interface", case="openmm_dcd")
    spec.update(topology=series[0]["topology"], extract=[0, 5])
    topology = app.Topology()
    residue = topology.addResidue("MOL", topology.addChain())
    for atom in ("Au", "C", "N", "O"):
        topology.addAtom(atom, app.Element.getBySymbol(atom), residue)
    topology.setUnitCellDimensions((2.0, 2.0, 2.0))

    def append_dcd(name, interval):
        path = tmp_path / name
        with path.open("w+b") as stream:
            for offset, space in ((0, 2), (3, interval)):
                writer = app.DCDFile(
                    stream, topology, 0.001, firstStep=space, interval=space, append=bool(offset)
                )
                for i in range(offset, offset + 3):
                    writer.writeModel(
                        np.array([[0, 0, 0], [0.02 * i, 0, 0.2], [0.3, 0, 0.1], [1.0, 1.0, 1.0]])
                    )
        return str(path)

    good = append_dcd("uniform.dcd", 2)
    mixed = append_dcd("changed.dcd", 4)
    assert Path(good).stat().st_size == Path(mixed).stat().st_size

    async def run():
        params = router_stdio_parameters(tmp_path)
        async with stdio_client(params) as streams, ClientSession(*streams) as client:
            await client.initialize()
            await client.call_tool("chem_compute_list_servers", {})
            tool = "md_analysis_interface"
            options = dict(server="md-analysis", tool=tool)
            schema = await client.call_tool(
                "chem_compute_list_tools", options | dict(detail="full")
            )
            assert "native" in schema.structuredContent["tools"][0]["inputSchema"]["properties"]

            async def request(path):
                args = options | dict(arguments=spec | dict(paths=[path]))
                return (await client.call_tool("chem_compute_call_tool", args)).structuredContent

            positive = await request(good)
            result = positive["result"]
            assert result["frames"] == 6
            assert [s["step"] for s in result["snapshots"]] == [22, 32]
            assert result["time_ps"] == pytest.approx(np.arange(22, 33, 2) * 0.001)
            rejected = await request(mixed)
            assert rejected["status"] != "ok" and "inconsistent OpenMM DCD" in str(rejected)

    asyncio.run(run())


@pytest.mark.parametrize("detail", ["full", "density", "growing"])
def test_resegmented_copy_not_eligible_for_replica_statistics(series, detail):
    args, write = series
    primary = write("one.trr", range(8))
    left = write("left.xtc", range(5))
    right = write("right.trr", range(4, 8))
    config = args | dict(seed=17, chunk_frames=2, discard_ps=0.25, stride=2, block_frames=2)
    if detail != "full":
        config.update(detail="density", growing=detail == "growing")
        # Resume only the second seed from a prefix which contains two selected frames.
        prefix = analyze_segments([left], **(config | dict(seed=23)))
        config["resume_state"] = {"23": prefix["resume_state"]}

    copy = dict(seed=23, paths=[left, right])
    isolated = analyze_segments([primary], replicas=[copy], isolate_failures=True, **config)
    assert isolated["status"] == "partial" and "ensemble" not in isolated
    assert [r["seed"] for r in isolated["replicas"]] == [17]
    assert "trajectory reused" in isolated["failed_replicas"][0]["error"]
    with pytest.raises(ValueError, match="trajectory reused"):
        analyze_segments([primary], replicas=[copy], **config)
    # Same density profile, but a different C-N separation.
    other = write("different.xtc", range(8), pair_dx=.15)
    config.pop("resume_state", None)
    independent = analyze_segments([primary], replicas=[dict(seed=23, paths=[other])], **config)
    assert "ensemble" in independent


def test_sample_identity_survives_resume_and_legacy_receipt_upgrade(series):
    args, write = series
    paths = [write("head.trr", range(5)), write("tail.trr", range(4, 8))]
    whole = analyze_segments(paths, **args)
    old = analyze_segments(paths[:1], detail="density", **args)["resume_state"]
    old.pop("sampled_geometry_sha256")
    old.pop("state_sha256")
    old["state_sha256"] = hashlib.sha256(json.dumps(old, sort_keys=True).encode()).hexdigest()
    upgraded = analyze_segments(paths, detail="density", resume_state=old, **args)
    assert upgraded["recovery"]["reason"] == "sampled_geometry_unverified"
    assert upgraded["sampled_geometry_sha256"] == whole["sampled_geometry_sha256"]
    warm = analyze_segments(paths, detail="density", resume_state=upgraded["resume_state"], **args)
    assert warm["sampled_geometry_sha256"] == whole["sampled_geometry_sha256"]
    assert warm["recovery"]["decoded_frames"] == 0


def test_campaign_cannot_treat_signed_zero_reencoding_as_independent(series):
    from chem_compute_campaign.md_profile import checked_runs

    args, write = series
    # Resegment the same samples to exercise the campaign's coordinate
    # check independently of the upstream whole-file duplicate check.
    replica_paths = [
        [write("replica-17.trr", range(6))],
        [write("replica-23-a.trr", range(3)), write("replica-23-b.trr", range(3, 6))],
    ]
    # Build a legacy aggregate from separate reads to keep testing the
    # downstream campaign veto independently of the upstream replica guard.
    result = dict(
        status="ok",
        weighting="equal per replica; independent seeds declared, independence not verified",
        edges_nm=args["edges_nm"],
        replicas=[
            analyze_segments(paths, seed=seed, extract=list(range(6)), **args)
            for paths, seed in zip(replica_paths, (17, 23), strict=True)
        ],
    )
    data = dict(
        result=result,
        topology=args["topology"],
        replica_paths=replica_paths,
        symbols=["Au", "C", "N", "O"],
        particle_ids=[1, 2, 3, 4],
        surface=[0],
        carbon=[1],
        nitrogen=[2],
        temperature_k=300,
        sampling_ref="every frame",
        independent_replicas_ref="two seeds",
    )
    with pytest.raises(ValueError, match="duplicate_replica_coordinates"):
        checked_runs(data)
    result["replicas"][1]["snapshots"][0]["xyz_nm"][0][0] = -0.0
    with pytest.raises(ValueError, match="duplicate_replica_coordinates"):
        checked_runs(data)


@pytest.mark.parametrize("detail", ["full", "density", "growing"])
@pytest.mark.parametrize("suffix", ["xtc", "trr"])
def test_discard_on_declared_clock_has_the_same_precision_as_umbrella(series, detail, suffix):
    args, write = series
    clock = dict(first_step=0, dt_ps=0.0005, origin_ps=0, max_step_gap=20)
    args.update(
        step_clock=clock,
        discard_ps=0.03,
        extract=[0],
        chunk_frames=2,
        block_frames=1,
        detail="full" if detail == "full" else "density",
    )
    if detail == "growing":
        args["growing"] = True
    paths = [
        write("a." + suffix, range(8), spacing=0.01),
        write("b." + suffix, range(6, 14), spacing=0.01),
    ]
    key = "snapshots" if detail == "full" else "indexed_snapshots"
    exact = analyze_segments(paths, **args)
    assert exact[key][0]["step"] == 60
    assert exact["duplicates_removed"] == 2
    args["discard_ps"] = math.nextafter(0.03, math.inf)
    later = analyze_segments(paths, **args)
    assert later[key][0]["step"] == 80
    assert later["frames"] == 10
    if detail != "full":
        warm = analyze_segments(paths, resume_state=later["resume_state"], **args)
        assert warm["new_frames"] == 0
        assert warm[key][0]["source_frame"] == 4


@pytest.mark.parametrize("growing", [True, False])
@pytest.mark.parametrize("with_clock", [True, False])
def test_restart_upgrades_old_step_evidence_once(series, growing, with_clock):
    from chem_compute_md.trajectory_state import json_state_numbers
    from chem_compute_md.trajectory_stream import _identity

    args, write = series
    paths = [
        write("head.trr", range(8), spacing=0.01),
        write("tail.trr", range(6, 14), spacing=0.01),
    ]
    opts = args | dict(detail="density", growing=growing)
    if with_clock:
        opts.update(
            step_clock=dict(first_step=0, dt_ps=0.0005, origin_ps=0, max_step_gap=20),
            discard_ps=0.0300000001,
        )
    exact = analyze_segments(paths, **opts)
    legacy = dict(exact["resume_state"])
    legacy.pop("overlap_steps_checked")
    if with_clock:
        settings = {
            k: v for k, v in opts.items() if k not in {"topology", "discard_ps", "stride", "detail"}
        }
        data = [_identity(args["topology"]), opts["discard_ps"], 1, None, settings]
        legacy["config"] = hashlib.sha256(
            b"xdr_discard_v3:" + json.dumps(json_state_numbers(data), sort_keys=True).encode()
        ).hexdigest()
    legacy.pop("state_sha256")
    legacy["state_sha256"] = hashlib.sha256(json.dumps(legacy, sort_keys=True).encode()).hexdigest()
    replay = analyze_segments(paths, resume_state=legacy, **opts)
    reason = "discard_precision_changed" if with_clock else "overlap_steps_unverified"
    assert replay["recovery"]["reason"] == reason
    assert replay["new_frames"] == (10 if with_clock else 14)
    assert replay["C"] == exact["C"] and replay["duplicates_removed"] == 2
    warm = analyze_segments(paths, resume_state=replay["resume_state"], **opts)
    assert warm["new_frames"] == 0 and warm["recovery"]["reason"] == "unchanged"


def _replicas(method):
    spec = skill_example(SKILL, TRANSPORT, case="gk_replicas")
    spec.pop("method")
    if method == "einstein_helfand":
        spec.pop("max_lag")
        spec.update(flux_unit=spec.pop("observable_unit"), fit_start_ps=1, fit_end_ps=6)
        for row in spec["replicas"]:
            row["flux"] = row.pop("observable")
    return spec


@pytest.mark.parametrize("method", ["green_kubo", "einstein_helfand"])
def test_transport_duplicate_signal_with_shifted_origin(method):
    spec = _replicas(method)
    left, right = spec["replicas"]
    signal = "observable" if method == "green_kubo" else "flux"
    left[signal][0][0] = -0.0
    control = analyze_transport(method, spec)
    assert control["replica_summary_status"] == "descriptive_independent_replicas"
    right[signal] = [[0.0], *left[signal][1:]]
    result = analyze_transport(method, spec)
    assert result["replica_summary_status"] == "reused_signal"
    assert "replica_summary" not in result
    assert result["evaluated_replicas"] == 2
    assert all(row["status"] == "ok" for row in result["replicas"])


def test_shear_replica_identity_ignores_unused_diagonal_pressure():
    spec = _replicas("green_kubo")
    left, right = spec["replicas"]
    shear = [[v, 2 * v, -v] for (v,) in left["observable"]]
    left["observable"] = [[1, 2, 3, *row] for row in shear]
    right["observable"] = [[100, 200, 300, *row] for row in shear]
    result = analyze_transport("green_kubo", spec)
    assert result["replica_summary_status"] == "reused_signal"
    assert result["repeated_replica_ids"] == [["11", "19"]]


def _colvar_replicas(tmp_path):
    request = skill_example(SKILL, BIAS, case="periodic_colvar_cache")
    windows = request["colvar_windows"]
    for index, spec in enumerate(list(windows) * 2):
        trace = [-80, 65, -40, 85] if index % 2 == 0 else [110, 35, -60, 75]
        if index == 3:
            trace = trace[::-1]
        scale = 1000 if index >= 2 else 1
        names = []
        for part, times in enumerate([range(32)] if index < 2 else [range(19), range(16, 32)]):
            path = tmp_path / f"window-{index}-{part}"
            path.write_text(
                "#! FIELDS time phi\n"
                + "".join(
                    f"{i * scale} {trace[i % 4] + (360 if index == 2 else 0)}\n" for i in times
                )
            )
            names.append(str(path))
        row = dict(spec, path=names[0], time_unit="ps" if index < 2 else "fs")
        if index < 2:
            windows[index] = row
        else:
            windows.append(row | dict(continuations=names[1:]))
    return request | dict(reference_bin=1, blocks=2, replica_pmf_tolerance_kj_mol=0.1)


def test_resegmented_and_rewrapped_colvar_cannot_supply_replica_uncertainty(tmp_path):
    spec = _colvar_replicas(tmp_path)
    with pytest.raises(ValueError, match="reused COLVAR sample sequence"):
        profile(**spec)


def test_linear_colvar_restart_requires_both_cv_and_reweighting_bias(tmp_path):
    from chem_compute_md.trajectory_sources import colvar_data

    head, tail = tmp_path / "a.colvar", tmp_path / "b.colvar"
    header = "#! FIELDS time distance metad.rbias\n"
    head.write_text(header + "0 0.1 2\n5 0.2 3\n10 0.3 4\n")
    spec = dict(
        path=str(head),
        continuations=[str(tail)],
        cv="distance",
        bias="metad.rbias",
        time_unit="fs",
        energy_unit="kcal/mol",
    )
    for conflict in ("10 0.31 4", "10 0.3 5"):
        tail.write_text(header + conflict + "\n15 0.4 5\n")
        with pytest.raises(ValueError, match="conflicting"):
            colvar_data(spec)
    tail.write_text(header + "10 0.3 4\n15 0.4 5\n")
    data, source = colvar_data(spec)
    assert source["duplicates_removed"] == 1
    assert source["time_range_ps"] == pytest.approx([0, 0.015])
    assert data["samples"] == [0.1, 0.2, 0.3, 0.4]
    assert data["rbias_kj_mol"] == pytest.approx(4.184 * np.arange(2, 6))


def _dhdl(tmp_path, *, native=True, end=0.009):
    paths = []
    for index in range(2):
        path = tmp_path / f"window-{index}.xvg"
        settings = dict(path=str(path), time_unit="fs", time_range_ps=[0.006, end])
        if native:
            _write(path, index, [[0], [1]], np.tile([[0], [3]], (1, 5)), times=range(6, 11))
            path.write_text(path.read_text().replace("Time (ps)", "Time (fs)"))
            settings["state_index"] = index
        else:
            path.write_text("".join(f"{time} {1 + index}\n" for time in range(6, 11)))
            settings["lambda"] = index
        paths.append(settings)
    spec = dict(method="ti", gromacs_dhdl_windows=paths, temperature_k=300, blocks=2)
    if native:
        spec["gromacs_lambda_states"] = [[0], [1]]
    return spec


@pytest.mark.parametrize("native", [True, False])
def test_dhdl_fs_endpoints_include_exact_boundary_only(tmp_path, native):
    request = _dhdl(tmp_path, native=native)
    analyze = estimate_gromacs_dhdl if native else estimate
    result = analyze(request)
    assert result["delta_kj_mol"] == pytest.approx(1.5)
    with pytest.raises(ValueError, match="two recorded samples"):
        analyze(_dhdl(tmp_path, native=native, end=math.nextafter(0.009, 0.0)))


@pytest.mark.parametrize(
    "label, replacement",
    [("Time (fs)", "Time (fs) (ps)"), ("(kJ/mol)", "(kJ/mol/nm)")],
)
def test_native_dhdl_rejects_wrong_axis_dimension(tmp_path, label, replacement):
    args = _dhdl(tmp_path)
    path = Path(args["gromacs_dhdl_windows"][1]["path"])
    path.write_text(path.read_text().replace(label, replacement))
    with pytest.raises(ValueError, match="axis"):
        estimate_gromacs_dhdl(args)


def test_bad_xvg_fs_marker_keeps_the_error_at_the_original_line(tmp_path):
    args = _dhdl(tmp_path)
    path = Path(args["gromacs_dhdl_windows"][0]["path"])
    rows = path.read_text().splitlines(keepends=True)
    rows[-2] = "bad " + rows[-2].split(maxsplit=1)[1]
    path.write_text("".join(rows))
    with pytest.raises(ValueError, match=f"invalid XVG numeric row at line {len(rows) - 1}"):
        estimate_gromacs_dhdl(args)


def _mixed_windows(tmp_path):
    from chem_compute_md.trajectory_sources import umbrella_atom_order, umbrella_window_digest

    top = Path(_pair(tmp_path))
    spec = _window(tmp_path) | dict(temperature_k=300, distance_pair=[0, 1])
    hashes = [
        hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for path in [spec["path"], *spec["continuations"]]
    ]
    order, model = umbrella_atom_order(top), "a" * 64
    pin = dict(
        atom_order_sha256=order,
        ensemble_sha256=model,
        window_sha256=umbrella_window_digest(spec, hashes, order, model),
    )
    alternate = tmp_path / "alternate"
    alternate.mkdir()
    foreign = _window(alternate, skew=True) | dict(center=spec["center"] + 0.1)
    return dict(
        topology=str(top),
        temperature_k=300,
        edges=[0, 1, 2],
        distance_pair=[0, 1],
        time_range_ps=[0.3, 0.7],
        overlap_only=True,
        trajectory_windows=[spec | dict(openmm_source=pin), foreign],
    )


def test_no_mixed_window_source_verification(tmp_path):
    with pytest.raises(ValueError, match="every window"):
        profile(**_mixed_windows(tmp_path))


def test_replica_and_unit_recovery_through_stdio(tmp_path, series):
    args, write = series
    interface = "md_analysis_interface"
    files = [
        write("part0.trr", range(7), spacing=0.01),
        write("part1.trr", range(5, 14), spacing=0.01),
    ]

    async def run():
        params = router_stdio_parameters(tmp_path)
        async with stdio_client(params) as streams, ClientSession(*streams) as client:
            await client.initialize()
            await client.call_tool("chem_compute_list_servers", {})
            names = [BIAS, FREE, TRANSPORT, interface]
            schema = await client.call_tool(
                "chem_compute_list_tools", dict(server="md-analysis", tools=names, detail="full")
            )
            assert {item["name"] for item in schema.structuredContent["tools"]} == set(names)

            async def call(name, request, failure=None):
                result = (
                    await client.call_tool(
                        "chem_compute_call_tool",
                        dict(server="md-analysis", tool=name, arguments=request),
                    )
                ).structuredContent
                if failure:
                    assert failure in str(result)
                    assert result["status"] != "ok" and not result.get("result")
                else:
                    assert result["status"] == "ok", result.get("error")
                    return result["result"]

            values = skill_example(SKILL, TRANSPORT, case="gk_replicas")
            first, second = values["replicas"]
            repeated = second | dict(observable=first["observable"])
            bad = await call(TRANSPORT, values | dict(replicas=[first, repeated]))
            assert bad["repeated_replica_ids"] == [["11", "19"]]
            assert "replica_summary" not in bad
            assert (await call(TRANSPORT, values))["replica_summary"]["units"] == "mPa*s"
            await call(BIAS, _mixed_windows(tmp_path), "every window")
            colvar = _colvar_replicas(tmp_path)
            await call(BIAS, colvar, "reused COLVAR sample sequence")
            path = Path(colvar["colvar_windows"][2]["path"])
            path.write_text(path.read_text().replace("0 280", "0 282", 1))
            solved = await call(BIAS, colvar)
            assert [s["duplicates_removed"] for s in solved["sources"]] == [0, 0, 3, 3]
            assert solved["replica_uncertainty"]["contributing_replicas"] == [2, 2]
            assert not solved["scientific_qualification_passed"]
            cached = await call(
                BIAS, colvar | dict(colvar_segment_state=solved["colvar_segment_state"])
            )
            assert all(s["histograms_reused"] for s in cached["sources"])
            assert cached["probability_mass"] == solved["probability_mass"]
            for native in (True, False):
                ti = await call(FREE, _dhdl(tmp_path, native=native))
                assert ti["delta_kj_mol"] == pytest.approx(1.5)
                assert [s["sample_count"] for s in ti["uncertainty"]["windows"]] == [4, 4]
            trajectory = args | dict(
                paths=files,
                extract=[0],
                step_clock=dict(first_step=0, origin_ps=0, dt_ps=0.0005, max_step_gap=20),
                discard_ps=0.0300000001,
            )
            joined = await call(interface, trajectory)
            assert joined["snapshots"][0]["step"] == 80
            assert joined["frames"] == 10

    asyncio.run(run())
