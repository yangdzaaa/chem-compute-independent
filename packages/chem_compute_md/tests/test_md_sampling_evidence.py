"""Numerical boundaries of trajectory windows and independent umbrella repeats."""

import asyncio
import json

import numpy as np
import pytest
from chem_compute_md.bias import profile
from chem_compute_md.trajectory_sources import distance_windows
from mcp.client.stdio import stdio_client
from packages.chem_compute_core.tests._mcp_test_helpers import (
    router_stdio_parameters,
    skill_example,
)

from mcp import ClientSession


def _pair(project):
    top = project / "ideal.gro"
    top.write_text(
        "Argon\n2\n    1ARG     AR    1   0.100   0.100   0.100\n"
        "    2ARG     AR    2   3.700   0.100   0.100\n 4 4 4\n"
    )
    return str(top)


def _window(tmp_path, *, skew=False, dt=0.1):
    md = pytest.importorskip("mdtraj")
    box = np.array([[2, 0, 0], [2, 0.8, 0], [0, 0, 2]]) if skew else 2 * np.eye(3)
    for name, steps in [("a.trr", [2, 3, 4]), ("b.trr", [4, 5, 6])]:
        with md.open(str(tmp_path / name), "w") as stream:
            stream.write(
                np.array([[[0, 0, 0], [2 - s / 10, 0, 0]] for s in steps]),
                time=np.array(steps) * dt + 0.1,
                step=np.asarray(steps, dtype=np.int32),
                box=np.tile(box, (3, 1, 1)),
            )
    return dict(
        path=str(tmp_path / "a.trr"),
        continuations=[str(tmp_path / "b.trr")],
        step_clock=dict(dt_ps=dt, origin_ps=0.1, first_step=2, max_step_gap=1),
        step_interval=1,
        expected_last_step=6,
        center=0.4,
        k=100,
    )


def test_clock_boundaries_use_exact_decimal_grid_across_restart(tmp_path):
    top = _pair(tmp_path)
    spec = _window(tmp_path)
    for time_range, expected in [
        ([0.3, 0.7], [2, 6]),
        ([0.300000001, 0.699999999], [3, 5]),
        ([0.4, 0.6], [3, 5]),
    ]:
        rows, (source,) = distance_windows([spec], top, [0, 1], time_range)
        assert source["selected_step_range"] == expected
        assert source["duplicates_removed"] == 1
        assert rows[0]["samples"] == pytest.approx(np.arange(expected[0], expected[1] + 1) / 10)
        replay, (same,) = distance_windows([spec], top, [0, 1], source["time_range_ps"])
        assert same["selected_step_range"] == expected and replay == rows
    for bounds in [[0.299999999, 0.7], [0.3, 0.700000001]]:
        with pytest.raises(ValueError, match="outside requested time range"):
            distance_windows([spec], top, [0, 1], bounds)
    with pytest.raises(ValueError, match="insufficient equilibrated"):
        distance_windows([spec], top, [0, 1], [0.49, 0.51])
    spec.pop("step_clock")
    rows, (source,) = distance_windows([spec], top, [0, 1], [0.300000001, 0.699999999])
    assert source["selected_step_range"] == [2, 6]
    assert source["sampling_time_basis"] == "stored_time"


def test_step_clock_round_trips_json_endpoints_but_respects_the_next_float(tmp_path):
    top = _pair(tmp_path)
    spec = _window(tmp_path, dt=1 / 300)
    # The first step rounds up in JSON and the final step rounds down.
    start, end = 0.10666666666666667, 0.12
    rows, (source,) = distance_windows([spec], top, [0, 1], [start, end])
    assert source["selected_step_range"] == [2, 6]
    serialized = json.loads(json.dumps(source["time_range_ps"]))
    assert serialized == [start, end]
    replay, _ = distance_windows([spec], top, [0, 1], serialized)
    assert replay == rows
    inset = [float(np.nextafter(start, end)), float(np.nextafter(end, start))]
    _, (inner,) = distance_windows([spec], top, [0, 1], inset)
    assert inner["selected_step_range"] == [3, 5]


def test_radial_shell_limit_uses_shortest_translation_in_skew_cell(tmp_path):
    top = _pair(tmp_path)
    spec = _window(tmp_path, skew=True)
    # b-a is only 0.8 nm. All five minimum-image distances remain valid.
    rows, (source,) = distance_windows([spec], top, [0, 1], [0.3, 0.7])
    assert rows[0]["samples"] == pytest.approx(np.arange(2, 7) / 10)
    assert source["full_shell_radius_nm"] == pytest.approx(0.4)
    assert source["frames_outside_full_shell"] == 2
    other = _window(tmp_path)
    _, (source,) = distance_windows([other], top, [0, 1], [0.3, 0.7])
    assert source["full_shell_radius_nm"] == pytest.approx(1)
    assert source["frames_outside_full_shell"] == 0


@pytest.mark.parametrize("estimator", ["wham", "mbar"])
def test_replica_tolerance_does_not_certify_unobserved_or_intermittent_tails(estimator):
    left = dict(center=0.5, k=2, samples=[0.5, 1.5, 2.5, 0.5, 1.5, 0.5])
    right = dict(center=1.5, k=2, samples=[1.5, 0.5, 1.5] * 2)
    opts = dict(
        temperature_k=300,
        windows=[left, right, left, right],
        blocks=2,
        reference_bin=0,
        replica_pmf_tolerance_kj_mol=0.1,
        estimator=estimator,
    )
    result = profile(edges=[0, 1, 2, 3], **opts)
    uncertainty = result["replica_uncertainty"]
    assert uncertainty["consistency"]["status"] == "missing_block_support"
    assert uncertainty["consistency"]["missing_block_support_bins"] == [2]
    assert uncertainty["replicas"][0]["time_blocks"]["contributing_blocks"] == [2, 2, 1]
    assert uncertainty["replicas"][0]["time_blocks"]["relative_ci95_kj_mol"][2] is None
    absent = profile(edges=[0, 1, 2, 3, 4], **opts)
    assert absent["empty_bins"] == [3]
    assert absent["replica_uncertainty"]["consistency"]["status"] == "unobserved_bins"
    assert not absent["scientific_qualification_passed"]


def test_openmm_pressure_schedule_survives_reinspection(tmp_path):
    pytest.importorskip("openmm")
    pytest.importorskip("mdtraj")
    _pair(tmp_path)
    (tmp_path / "ideal.top").write_text(
        "[ defaults ]\n1 2 yes 0.5 0.5\n[ atomtypes ]\nAR 18 39.95 0.0 A 0.34 0\n"
        "[ moleculetype ]\nARG 1\n[ atoms ]\n1 AR 1 ARG AR 1 0 39.95\n"
        "[ system ]\nPair\n[ molecules ]\nARG 2\n"
    )
    tool = "md_engine_openmm_run"
    args = skill_example("chem-md-real-compute-runbook", tool, case="ideal_distance")
    args.update(seeds=[711], max_segments=1)
    args["protocol"].update(
        nvt_steps=10,
        npt_steps=20,
        barostat_interval=20,
        segment_steps=10,
        production_steps=20,
        output_stride=2,
    )

    async def invoke():
        server = router_stdio_parameters(tmp_path, OPENMM_CPU_THREADS="1")
        async with stdio_client(server) as streams, ClientSession(*streams) as s:
            await s.initialize()
            await s.call_tool("chem_compute_list_servers", {})
            schema = await s.call_tool(
                "chem_compute_list_tools", dict(server="md-engine", tool=tool, detail="input")
            )
            assert schema.structuredContent["tool_count"] == 1

            async def run(**options):
                answer = await s.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-engine", tool=tool, arguments=args | options),
                )
                return answer.structuredContent["result"]

            assert (await run(execute=False))["status"] == "planned"
            assert (await run())["status"] == "partial"
            last = await run()
            assert last["status"] == "ok"
            replay = await run()
            assert not replay["execution_performed"]
            chain = last["replicas"][0]["checkpoint_chain"]
            assert chain == replay["replicas"][0]["checkpoint_chain"]
            assert chain["status"] == "verified_parents"
            schedule = chain["barostat"]
            assert schedule["restarted_at_steps"] == [40]
            assert schedule["continuous_attempts"] == 1
            assert schedule["scheduled_attempts"] == 0
            assert schedule["status"] == "no_production_attempts"
            assert not chain["bitwise_continuation_verified"]
            continuous = await run(max_segments=2, output_dir="continuous")
            actual = continuous["replicas"][0]["checkpoint_chain"]["barostat"]
            assert actual["restarted_at_steps"] == []
            assert actual["scheduled_attempts"] == actual["continuous_attempts"] == 1
            shifted = args["protocol"] | dict(production_steps=30, segment_steps=10)
            assert (await run(protocol=shifted, output_dir="shifted"))["status"] == "partial"
            delayed = await run(protocol=shifted, output_dir="shifted", max_segments=2)
            moved = delayed["replicas"][0]["checkpoint_chain"]["barostat"]
            assert moved["scheduled_attempts"] == moved["continuous_attempts"] == 1
            assert moved["status"] == "shifted_schedule"
            assert moved["interrupted_intervals_at_steps"] == [40]
            receipt = tmp_path / "r35" / "seed-711" / "production-000000040" / "record.json"
            saved = receipt.read_bytes()
            legacy = json.loads(receipt.read_bytes())
            legacy.pop("context_restarted")
            legacy.pop("parent_checkpoint_sha256")
            receipt.write_text(json.dumps(legacy))
            chain = (await run())["replicas"][0]["checkpoint_chain"]
            assert chain["status"] == "unrecorded_parents"
            unknown = chain["barostat"]
            assert unknown["status"] == "unrecorded_boundaries"
            assert unknown["scheduled_attempts"] is None
            legacy["files"].pop("trajectory.trr")
            receipt.write_text(json.dumps(legacy))
            incomplete = await run()
            assert "missing output identity" in incomplete["replicas"][0]["error"]
            assert not incomplete["execution_performed"] and not incomplete["files_written"]
            receipt.write_bytes(saved)
            held = receipt.parent.with_name("held-segment")
            receipt.parent.rename(held)
            gap = await run()
            assert "contain a gap" in gap["replicas"][0]["error"]
            assert not gap["execution_performed"] and not gap["files_written"]
            held.rename(receipt.parent)
            recovered = await run()
            assert not recovered["execution_performed"] and not recovered["files_written"]
            assert recovered["replicas"][0]["checkpoint_chain"]["barostat"] == schedule

    asyncio.run(invoke())
