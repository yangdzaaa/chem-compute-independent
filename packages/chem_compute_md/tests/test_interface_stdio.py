"""Invoke the source router, including overlap removal and replica handoff."""

import asyncio
import csv
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example


def _check_surface_report(root, receipt, ratio):
    from matplotlib.image import imread

    assert receipt["shape"] == [2, 3]
    assert receipt["empty_cell_count"] == 4
    assert receipt["axes"][0]["period"] == 360
    assert receipt["reference_cell_for_differences"] == [1, 2]
    assert not (root / "pmf.plot.json").exists()
    archive = json.loads((root / "analysis.json").read_bytes())
    assert archive["result"]["sources"][0]["duplicates_removed"] == 1
    with (root / "pmf.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 6
    assert rows[0]["pmf_kj_mol"] == rows[0]["relative_block_ci95_high_kj_mol"] == ""
    assert rows[1]["x_left phi [deg]"] == "-180"
    assert float(rows[1]["y_center z [nm]"]) == pytest.approx(0.3)
    assert float(rows[1]["probability_mass"]) == pytest.approx(1 / (1 + ratio))
    delta = -300 * 0.00831446261815324 * np.log(ratio * 0.4 / 1.5)
    assert float(rows[5]["pmf_kj_mol"]) == pytest.approx(delta)
    assert float(rows[1]["relative_pmf_kj_mol"]) == pytest.approx(-delta)
    assert float(rows[1]["relative_block_ci95_low_kj_mol"]) == pytest.approx(-delta)
    assert float(rows[5]["relative_pmf_kj_mol"]) == 0
    # Recover the colored parts of the PNG independently of margins and DPI.
    pixels = imread(root / "pmf.png")[:, :, :3]
    colored = np.ptp(pixels,axis=2)>0.1
    ys, xs = np.nonzero(colored)
    left = xs.min() + (xs.max() - xs.min()) // 5
    right = xs.min() + 3 * (xs.max() - xs.min()) // 5
    assert colored[:, left].sum() / colored[:, right].sum() == pytest.approx(0.4 / 1.5, abs=0.01)
    # The color bar spans 0-2 nm, including the unsampled strip at the bottom.
    for z, mask in [(0.05, [False, False]), (0.3, [True, False]), (1.5, [False, True])]:
        y = round(ys.max() - z / 2 * (ys.max() - ys.min()))
        assert colored[y, [left, right]].tolist() == mask


def test_two_cv_surface_stdio(tmp_path):
    pytest.importorskip("pymbar")
    from mcp.client.stdio import stdio_client
    from scipy.optimize import brentq

    from mcp import ClientSession, StdioServerParameters

    request = skill_example(
        "chem-md-real-compute-runbook", "md_analysis_bias", case="two_cv_surface"
    )
    left, right = request["surface"]["windows"]
    for window in (left, right):
        window["colvar"]["path"] = str(tmp_path / window["colvar"]["path"])

    def write(spec, occupations, dt):
        rows = [
            coord
            for coord, count in zip(["-120 0.5", "120 1.5"], occupations, strict=True)
            for _ in range(count)
        ]
        Path(spec["colvar"]["path"]).write_text(
            "#! FIELDS time phi z\n" + "".join(f"{i * dt} {row}\n" for i, row in enumerate(rows))
        )

    write(left, [12, 1], 0.5)
    write(right, [3, 4], 1)

    async def invoke():
        root = Path(__file__).resolve().parents[3]
        server = StdioServerParameters(
            command=sys.executable,
            args=[str(root / "tools/mcp/chem_mcp_server.py")],
            cwd=str(tmp_path),
            env={
                "PYTHONPATH": os.pathsep.join(str(p) for p in (root / "packages").glob("*/src")),
                "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
            },
        )
        async with stdio_client(server) as streams, ClientSession(*streams) as session:
            await session.initialize()
            await session.call_tool("chem_compute_list_servers", {})
            schema = await session.call_tool(
                "chem_compute_list_tools",
                dict(server="md-analysis", tool="md_analysis_bias", detail="full"),
            )
            assert "surface" in schema.structuredContent["tools"][0]["inputSchema"]["properties"]

            async def call(args, status="ok"):
                response = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-analysis", tool="md_analysis_bias", arguments=args),
                )
                result = response.structuredContent
                assert result["status"] == status, result
                return result["result"] if status == "ok" else str(result["error"])

            first = await call(request)
            np.testing.assert_allclose(first["probability_mass"], [[0.75, 0], [0, 0.25]])
            assert first["pmf_kj_mol"][0][1] is None
            assert first["pmf_kj_mol"][1][1] == pytest.approx(300 * 0.00831446261815324 * np.log(3))
            assert not first["scientific_qualification_passed"]
            assert first["sources"][0]["cv"] == ["phi", "z"]
            replay = request | dict(colvar_segment_state=first["colvar_segment_state"])
            warm = await call(
                replay | dict(project_root=str(tmp_path), execute=True, report={"destination": "umbrella"})
            )
            archive = json.loads((tmp_path / "umbrella/analysis.json").read_bytes())
            assert warm["report"]["harmonic_k_unit"] == ["kJ/mol/(deg)^2", "kJ/mol/(nm)^2"]
            assert archive["result"]["pmf_kj_mol"] == first["pmf_kj_mol"]
            assert archive["result"]["state_overlap"] == warm["state_overlap"]
            assert archive["inputs"]["surface"]["windows"] == [left, right]
            assert [row["reused_segments"] for row in warm["sources"]] == [1, 1]
            packed = await call(replay | dict(colvar_state_encoding="gzip_base64"))
            receipt = packed["colvar_segment_state"]
            assert receipt["encoding"] == "gzip_base64"
            decoded = await call(replay | dict(colvar_segment_state=receipt))
            assert decoded["probability_mass"] == warm["probability_mass"]
            assert [row["reused_segments"] for row in decoded["sources"]] == [1, 1]
            damaged = receipt | dict(sha256="0" * 64)
            assert "damaged packed" in await call(
                replay | dict(colvar_segment_state=damaged), "error"
            )
            assert (await call(replay | dict(colvar_segment_state={})))[
                "probability_mass"
            ] == decoded["probability_mass"]
            write(right, [2, 5], 1)
            partial = await call(replay)
            assert [row["reused_segments"] for row in partial["sources"]] == [1, 0]
            write(right, [0, 7], 1)
            write(left, [13, 0], 0.5)
            assert "disconnected" in await call(replay, "error")
            write(left, [12, 1], 0.5)
            write(right, [2, 5], 1)
            recovered = await call(replay)
            assert recovered["probability_mass"] == partial["probability_mass"]
            assert recovered["probability_mass"] == (await call(request))["probability_mass"]
            # Independent likelihood score for two observable states. The applied
            # restraint reduces probability of the opposite state by a factor 4.
            p = brentq(
                lambda p: 13 * p / (p + (1 - p) / 4) + 7 * (p / 4) / (p / 4 + 1 - p) - 14,
                1e-8,
                1 - 1e-8,
            )
            assert recovered["probability_mass"][0][0] == pytest.approx(p)
            right["temperature_k"] = 310
            assert "temperature mismatch" in await call(request, "error")
            right.pop("temperature_k")

            series, rest = tmp_path / "cv.colvar", tmp_path / "rest.colvar"
            header = "#! FIELDS time phi z metad.rbias\n"
            # Both blocks contain identical data with different weight and cell area.
            series.write_text(header + "0 180 0.2 0\n1 120 1.5 0.4\n2 -180 0.2 0\n")
            rest.write_text(header + "2 180 0.2 0\n3 120 1.5 0.4\n")
            reweight_surface = dict(
                axes=[request["surface"]["axes"][0], dict(name="z", unit="nm", edges=[0, 0.5, 2])],
                reference_cell=[0, 0],
                reweight=dict(
                    colvar=dict(
                        path=str(series),
                        continuations=[str(rest)],
                        time_unit="ps",
                        bias="metad.rbias",
                        energy_unit="kcal/mol",
                    )
                ),
            )
            options = dict(
                temperature_k=300, surface=reweight_surface, time_range_ps=[0, 3], blocks=2
            )
            weights = await call(options)
            ratio = np.exp(0.4 * 4.184 / (300 * 0.00831446261815324))
            assert weights["probability_mass"][1][1] == pytest.approx(ratio / (1 + ratio))
            assert weights["weight_ess"] == pytest.approx(2 * (1 + ratio) ** 2 / (1 + ratio**2))
            delta = -300 * 0.00831446261815324 * np.log(ratio / 3)
            assert weights["block_uncertainty"]["relative_ci95_kj_mol"][1][1] == pytest.approx(
                [delta] * 2
            )
            assert weights["block_uncertainty"]["relative_ci95_kj_mol"][0][1] is None
            assert weights["sources"][0]["duplicates_removed"] == 1

            # Unequal widths, asymmetric shape and periodic seam. The higher PMF
            # cell is the reference for differences, not the zero of the map.
            regrid = reweight_surface | dict(
                axes=[reweight_surface["axes"][0], dict(name="z", unit="nm", edges=[0, 0.1, 0.5, 2])],
                reference_cell=[1, 2],
            )
            report = await call(
                options | dict(
                    surface=regrid,
                    project_root=str(tmp_path),
                    execute=True,
                    report={"destination": "surface", "compact": True},
                )
            )
            assert "pmf_kj_mol" not in report
            _check_surface_report(tmp_path / "surface", report["report"], ratio)
            escaped = regrid | dict(
                reweight=dict(colvar=regrid["reweight"]["colvar"] | dict(continuations=["../other"]))
            )
            assert "traversal" in await call(
                options | dict(
                    surface=escaped, project_root=str(tmp_path), execute=True,
                    report={"destination":"outside"},
                ), "error"
            )
            assert not (tmp_path / "outside").exists()
            rest.write_text(header + "2 180 0.3 0\n3 120 1.5 0.4\n")
            assert "conflicting" in await call(options, "error")
            rest.write_text(header + "2 180 0.2 0\n3 120 1.5 0.4\n")
            assert (await call(options))["probability_mass"] == weights["probability_mass"]

            plan_tool = "md_engine_plumed_plan"
            plan_schema = await session.call_tool(
                "chem_compute_list_tools", dict(server="md-engine", tool=plan_tool, detail="full")
            )
            assert (
                "PlumedSurfaceProtocol"
                in plan_schema.structuredContent["tools"][0]["inputSchema"]["$defs"]
            )
            skill_plan = skill_example(
                "chem-md-real-compute-runbook", plan_tool, case="two_cv_metadynamics"
            )
            protocol = skill_plan["protocol"]

            async def plan(params):
                response = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-engine", tool=plan_tool, arguments=dict(protocol=params)),
                )
                return response.structuredContent["result"]

            first = await plan(protocol)
            assert first["status"] == "planned" and not first["execution_performed"]
            text = first["plumed_dat"]
            assert "phi: TORSION ATOMS=1,2,3,4" in text
            assert "dist: DISTANCE ATOMS=1,5" in text
            assert "GRID_BIN=32,24 FILE=HILLS CALC_RCT" in text
            assert "RESTART" not in text
            hills = (
                "#! FIELDS time phi dist sigma_phi sigma_dist height biasf\n"
                "0.04 -1 0.1 0.2 0.05 1.2 8\n0.08 1 0.7 0.2 0.05 1.0 8\n"
                "0.12 -2 0.2 0.2 0.05 0.8 8\n"
            )

            def history(value):
                return dict(
                    protocol_sha256=first["protocol_sha256"],
                    hills_text=value,
                    hills_sha256=hashlib.sha256(value.encode()).hexdigest(),
                    checkpoint_step=70,
                    bias_start_step=0,
                    dt_ps=0.002,
                )

            bad = await plan(protocol | dict(restart=history(hills.replace("0.08", "0.1"))))
            assert bad["status"] == "BLOCK" and "cadence" in bad["diagnostic"]
            later = await plan(protocol | dict(restart=history(hills) | dict(checkpoint_step=50)))
            assert later["status"] == "BLOCK" and "final deposition" in later["diagnostic"]
            changed = await plan(protocol | dict(temperature_k=310, restart=history(hills)))
            assert changed["status"] == "BLOCK" and "same protocol" in changed["diagnostic"]
            resumed = await plan(protocol | dict(restart=history(hills)))
            assert resumed["status"] == "planned" and resumed["plumed_dat"].startswith("RESTART\n")
            assert resumed["bias_restart"]["checked_hills"] == 3
            assert resumed["bias_restart"]["last_deposition_step"] == 60
            follow = resumed["analysis_inputs"]
            trace = tmp_path / "plan.colvar"
            trace.write_text("#! FIELDS time phi dist metad.rbias\n0 -1 0.2 0\n1 1 0.7 0\n")
            follow["surface"]["reweight"]["colvar"]["path"] = str(trace)
            assert (await call(follow | dict(time_range_ps=[0, 1])))["probability_mass"] == [
                [0.5, 0],
                [0, 0.5],
            ]

    asyncio.run(invoke())


def test_router(tmp_path):
    md = pytest.importorskip("mdtraj")
    from mcp.client.stdio import stdio_client

    from mcp import ClientSession, StdioServerParameters

    root = Path(__file__).resolve().parents[3]
    top = tmp_path / "top.gro"
    top.write_text(
        "sample\n3\n    1ELE     AU    1   0.000   0.000   0.000\n    2MOL      C    2   0.100   0.100   0.100\n    2MOL      N    3   0.200   0.100   0.100\n 2 2 2\n"
    )
    t = np.arange(6, dtype=np.float32)
    xyz = np.array(
        [
            [[0, 0, 0], [(1.9 + 0.1 * i) % 2, -0.2, 0], [(0.1 + 0.1 * i) % 2, -0.2, 0]]
            for i in range(6)
        ],
        dtype=np.float32,
    )
    cells = np.array(
        [[[2, 0, 0], [0.4, 0, 2], [0.1, -2 - 0.1 * i, 0]] for i in range(6)], dtype=np.float32
    )
    paths = []
    for i, s in enumerate([slice(0, 4), slice(2, 6), slice(0, 6)]):
        ext = "trr" if i == 2 else "xtc"
        paths.append(str(tmp_path / f"run{i}.{ext}"))
        with md.open(paths[-1], "w") as f:
            f.write(
                xyz[s] + (0.02 if i == 2 else 0),
                time=t[s],
                step=(t[s] * 100).astype(np.int32),
                box=cells[s],
            )
    request = dict(
        paths=paths[:2],
        seed=23,
        replicas=[dict(seed=34, paths=paths[2:])],
        topology=str(top),
        surface=[0],
        carbon=[1],
        nitrogen=[2],
        discard_ps=1,
        stride=2,
        block_frames=1,
        edges_nm=[0, 0.5],
        extract=[0, 1, 2],
        hbonds=dict(
            triples=[[0, 1, 2]], max_da_nm=0.58, min_angle_deg=0, dynamics_max_lag_frames=3
        ),
        molecules=[dict(bonds=[[1, 2]], masses_da=[12, 14])],
    )

    async def invoke():
        server = StdioServerParameters(
            command=sys.executable,
            args=[str(root / "tools/mcp/chem_mcp_server.py")],
            env={
                "PYTHONPATH": os.pathsep.join(str(p) for p in (root / "packages").glob("*/src")),
                "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
            },
        )
        async with stdio_client(server) as streams, ClientSession(*streams) as session:
            await session.initialize()
            await session.call_tool("chem_compute_list_servers", {})
            schema = await session.call_tool(
                "chem_compute_list_tools",
                dict(server="md-analysis", detail="full", tool="md_analysis_interface"),
            )
            response = await session.call_tool(
                "chem_compute_call_tool",
                dict(server="md-analysis", tool="md_analysis_interface", arguments=request),
            )
            density = {
                k: v for k, v in request.items() if k not in ("hbonds", "extract", "molecules")
            }
            density.update(detail="density", chunk_frames=1, step_interval=100)

            async def stream(args, expected="ok"):
                answer = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-analysis", tool="md_analysis_interface", arguments=args),
                )
                assert answer.structuredContent["status"] == expected, str(
                    answer.structuredContent
                )[:900]
                return answer.structuredContent["result"]

            example = skill_example(
                "chem-md-real-compute-runbook", "md_analysis_interface", case="joined"
            )
            example["paths"] = [str(tmp_path / name) for name in example["paths"]]
            example["topology"] = str(tmp_path / example["topology"])
            documented = await stream(example)
            from ase import Atoms
            from ase.io import write

            aimd = skill_example(
                "chem-md-real-compute-runbook", "md_analysis_interface", case="aimd_literal"
            )
            source = tmp_path / aimd["paths"][0]
            write(source, [
                Atoms("AuCN", positions=frame * 10, cell=[20] * 3, pbc=True)
                for frame in xyz[:4]
            ])
            aimd.update(paths=[str(source)])
            await stream(aimd | dict(expected_last_step=18), expected="error")
            trajectory = await stream(aimd)
            assert trajectory["snapshots"][0]["step"] == 14
            assert trajectory["lag_ps"][-1] == pytest.approx(0.006)
            assert trajectory["mobile_msd_nm2"][-1] == pytest.approx(0.09)
            assert len(trajectory["ordered_symbols_sha256"]) == 64
            await stream(aimd | dict(step_interval=3), expected="error")
            await stream(aimd | dict(step_interval=2, topology=str(source)))
            reordered = tmp_path / "NC@Au.extxyz"
            write(reordered, [
                Atoms("AuNC", positions=frame[[0, 2, 1]] * 10, cell=[20] * 3, pbc=True)
                for frame in xyz[:4]
            ])
            paired = aimd | dict(seed=11, replicas=[dict(paths=[str(reordered)], seed=12)])
            await stream(paired, expected="error")
            isolated = await stream(paired | dict(isolate_failures=True), expected="partial")
            assert "ensemble" not in isolated
            assert isolated["failed_replicas"][0]["seed"] == 12
            assert isolated["replicas"][0]["seed"] == 11
            # Validate even when the first source has just one frame and
            # the first chunk of the next source already spans a cadence change.
            joined = []
            for name, indices in (("prefix", [0]), ("tail", [1, 3, 5])):
                path = str(tmp_path / f"{name}.xtc")
                with md.open(path, "w") as sink:
                    sink.write(
                        xyz[indices], time=t[indices], step=(t[indices] * 100).astype(np.int32),
                        box=cells[indices],
                    )
                joined.append(path)
            cadence = {key: example[key] for key in (
                "topology", "surface", "carbon", "nitrogen", "edges_nm", "discard_ps",
                "stride", "block_frames", "expected_last_step",
            )}
            cadence.update(paths=joined, detail="density", growing=True, chunk_frames=64)
            await stream(cadence, expected="error")
            recovered = await stream(cadence | dict(sampling_tick_ps=1, max_interval_ps=2))
            assert recovered["observed_duration_ps"] == 5
            assert documented["duplicates_removed"] == 2
            assert [snapshot["step"] for snapshot in documented["snapshots"]] == [0, 500]
            assert documented["joint_blocks"]["elapsed"]["joint_occupied_time_fraction"] == [1]
            assert documented["layer_CN"]["time_coordination"] == [[1]]
            assert documented["transport"]["block_frame_counts"] == [2, 2, 2]
            assert documented["transport"]["C"][0]["fit_support"]["same_lag_support"]
            assert documented["transport"]["C"][0]["diffusion_status"] == "unassessed"
            heights = np.array([2, 2.2, 2.3, 2.5, 2.7, 2.8])
            phases = np.array([0.8, 0.9, 0.03, 0.13, 0.23, 0.33])
            physical_times = np.array([0, 1, 3, 4, 6, 8])
            normals = np.tile([0, -1, 0], (len(heights), 1))
            moving_cells = cells.copy()
            moving_cells[:, 2, 1] = -heights
            xyz_moving = (heights[:, None] * phases[:, None] * normals)[:, None, :]
            xyz_moving = xyz_moving + np.array([[0, 0, 0], [0.07, -0.10, 0], [0.13, -0.29, 0]])
            parts = [str(tmp_path / name) for name in ("moving_head.xtc", "moving_tail.trr")]
            for path, part in zip(parts, (slice(0, 4), slice(3, None)), strict=True):
                with md.open(path, "w") as sink:
                    sink.write(
                        xyz_moving[part],
                        time=physical_times[part].astype(np.float32),
                        step=physical_times[part].astype(np.int32),
                        box=moving_cells[part],
                    )
            motion_args = {
                key: example[key]
                for key in (
                    "topology",
                    "surface",
                    "carbon",
                    "nitrogen",
                    "edges_nm",
                    "discard_ps",
                    "stride",
                    "block_frames",
                )
            }
            motion_args.update(
                paths=parts, sampling_tick_ps=1, max_interval_ps=2, surface_motion=True
            )
            moving = await stream(motion_args)
            tail = await stream(motion_args | dict(detail="density", paths=parts[:1], growing=True))
            joined = await stream(
                motion_args
                | dict(detail="density", resume_state=tail["resume_state"], growing=True)
            )
            actual = moving["surface_motion"]
            expected = np.r_[
                0, np.cumsum(np.diff(np.array([0.8, 0.9, 1.03, 1.13, 1.23, 1.33])) * heights[1:])
            ]
            assert actual["candidate_nonaffine_displacement_nm"] == pytest.approx(expected[-1])
            assert actual["time_mean_displacement_nm"] == pytest.approx(
                np.average(expected[:-1], weights=np.diff(physical_times))
            )
            assert joined["surface_motion"]["time_rms_displacement_nm"] == pytest.approx(
                actual["time_rms_displacement_nm"]
            )
            assert joined["surface_motion"]["near_half_period_intervals"] == 0
            assert joined["duplicates_removed"] == 1
            assert moving["C"]["time_mean_mol_L"] == pytest.approx(joined["C"]["time_mean_mol_L"])
            await stream(motion_args | dict(stride=2), expected="error")
            short = str(tmp_path / "short.trr")
            with md.open(short, "w") as sink:
                sink.write(
                    xyz[:4] + 0.02, time=t[:4], step=(t[:4] * 100).astype(np.int32), box=cells[:4]
                )
            different = density | dict(
                replicas=[dict(seed=34, paths=[short], extract=[1, 0])], extract=[2]
            )
            read = await stream(different)
            assert [r["frames"] for r in read["replicas"]] == [3, 2]
            assert [
                [(row["seed"], row["step"]) for row in r["indexed_snapshots"]]
                for r in read["replicas"]
            ] == [[(23, 500)], [(34, 300), (34, 100)]]
            sample = read["replicas"][1]["indexed_snapshots"][0]
            assert sample["atom_indices"] == [0, 1, 2] and sample["nm_to_angstrom"] == 10
            compact = await stream(
                ({k: v for k, v in different.items() if k not in {"detail", "extract"}})
                | dict(response_detail="compact")
            )
            assert "snapshots" not in compact["replicas"][0]
            assert [row["seed"] for row in compact["replicas"][1]["snapshots"]] == [34, 34]
            swapped = read["resume_state"]
            await stream(
                different | dict(resume_state={"23": swapped["34"], "34": swapped["23"]}),
                expected="error",
            )
            retained = await stream(different | dict(resume_state=swapped))
            assert [r["recovery"]["decoded_frames"] for r in retained["replicas"]] == [0, 0]
            diffusion_tool = "md_analysis_diffusion_from_msd"
            diffusion_schema = await session.call_tool(
                "chem_compute_list_tools",
                dict(server="md-analysis", tool=diffusion_tool, detail="full"),
            )
            assert (
                "finite_size"
                in diffusion_schema.structuredContent["tools"][0]["inputSchema"]["properties"]
            )
            fit_example = skill_example(
                "chem-md-real-compute-runbook", diffusion_tool, case="cubic_finite_size"
            )

            async def fit_size(fit_args, status="ok"):
                reply = (
                    await session.call_tool(
                        "chem_compute_call_tool",
                        dict(server="md-analysis", tool=diffusion_tool, arguments=fit_args),
                    )
                ).structuredContent
                assert reply["status"] == status, reply
                return (
                    reply["result"]["msd_fit_diagnostics"]
                    if status == "ok"
                    else str(reply["error"])
                )

            sensitivity = await fit_size(fit_example)
            expected_term = 2.837297 * 1.380649e-23 * 300 / (6 * np.pi * 0.001 * 12e-9) * 1e4
            diagnostic = sensitivity["finite_size_sensitivity"]
            assert sensitivity["candidate_diffusion_cm2_s"] == pytest.approx(1e-5)
            assert diagnostic["additive_term_cm2_s"] == pytest.approx(expected_term)
            assert diagnostic["term_over_candidate"] == pytest.approx(expected_term / 1e-5)
            assert sensitivity["qualification"] == "not_evaluated"
            rectangular = fit_example["finite_size"] | dict(
                cell_nm=[[12, 0, 0], [0, 12, 0], [0, 0, 16]]
            )
            assert "cubic" in await fit_size(fit_example | dict(finite_size=rectangular), "error")
            assert "fit_window_outside_data" in await fit_size(
                fit_example | dict(fit_end=50), "error"
            )
            assert "3D cubic bulk" in await fit_size(fit_example | dict(dimensions=2), "error")
            assert (await fit_size(fit_example))["finite_size_sensitivity"] == diagnostic
            dwell_paths = []
            for i, times in enumerate(([0, 1, 2, 3, 4, 7.5], [0, 0.5, 1.5, 2, 5, 8])):
                path = str(tmp_path / f"dwell-{i}.trr")
                coordinates = np.zeros((6, 3, 3))
                coordinates[:, 1, 2] = 0.1
                coordinates[:, 2, 0] = 0.1 * i  # Distinct paths at the same layer heights.
                coordinates[:, 2, 2] = [0.8, 0.2, 0.2, 0.8, 0.2, 0.2]
                varying_area_cells = np.tile(np.eye(3) * 2, (6, 1, 1))
                varying_area_cells[1::2, 0, 0] *= 2
                with md.open(path, "w") as sink:
                    sink.write(
                        coordinates,
                        time=np.array(times),
                        step=(np.array(times) * 4).astype(np.int32),
                        box=varying_area_cells,
                    )
                dwell_paths.append(path)
            dwell = motion_args | dict(
                paths=dwell_paths[:1],
                seed=16,
                replicas=[dict(paths=dwell_paths[1:], seed=21)],
                detail="density",
                surface_motion=False,
                stream_joint_residence=True,
                joint_blocks=True,
                sampling_tick_ps=0.25,
                max_interval_ps=3.5,
            )
            receipt = (await stream(dwell))["resume_state"]
            cached = dwell | dict(resume_state=receipt)
            shared = await stream(cached | dict(residence_horizon_ps=2.5))
            summary = shared["residence_at_horizon"]["joint"][0]
            assert [r["recovery"]["decoded_frames"] for r in shared["replicas"]] == [0, 0]
            assert summary["mean_ps"] == 2.125 and summary["survival_mean"] == 0.5
            assert summary["ci95_ps"] == pytest.approx([0.536724407946, 2.5])
            early = (await stream(cached | dict(residence_horizon_ps=1)))["residence_at_horizon"][
                "joint"
            ][0]
            assert early["mean_ps"] == 1 and early["ci95_ps"] is None
            unsupported = (await stream(cached | dict(residence_horizon_ps=3.25)))[
                "residence_at_horizon"
            ]["joint"][0]
            assert unsupported["insufficient_follow_up_seeds"] == [21]
            assert unsupported["ci95_ps"] is None and unsupported["mean_ps"] is None
            charge_spec = dict(
                charges_e=[2, -1, -1], source_ref="analytic slab", electrode_atoms=[0]
            )
            compensated = dwell | dict(charge_profile=charge_spec)
            single = {key: value for key, value in compensated.items() if key != "replicas"}
            full = await stream(
                {key: value for key, value in single.items() if key != "stream_joint_residence"}
                | dict(detail="full")
            )
            separately = await stream(single)
            expected_electrode = np.average([0.5, 0.25, 0.5, 0.25, 0.5], weights=[1, 1, 1, 1, 3.5])
            expected_other = np.average(
                [-0.25, -0.25, -0.5, -0.125, -0.5], weights=[1, 1, 1, 1, 3.5]
            )
            charge = full["charge_profile"]["elapsed"]["compensation"]
            assert charge["electrode_e_nm2"] == pytest.approx(expected_electrode)
            assert charge["other_e_nm2"] == pytest.approx(expected_other)
            assert charge["compensation_fraction"] == pytest.approx(
                -expected_other / expected_electrode
            )
            assert separately["charge_profile"]["elapsed"]["compensation"][
                "compensation_fraction"
            ] == pytest.approx(charge["compensation_fraction"])
            varying = skill_example(
                "chem-md-real-compute-runbook",
                "md_analysis_interface",
                case="time_dependent_electrode_charge",
            )
            varying.update(paths=dwell_paths[:1], topology=single["topology"])
            varying_spec = varying["charge_profile"]
            trace = varying_spec["time_dependent"]
            invalid = varying | dict(
                charge_profile=varying_spec
                | dict(time_dependent=trace | dict(time_ps=[0, 1, 2, 3, 4.25, 7.5]))
            )
            await stream(invalid, expected="error")
            await stream(varying | dict(detail="density"), expected="error")
            per_frame = (await stream(varying))["charge_profile"]
            elapsed = per_frame["elapsed"]
            expected = np.average(np.arange(1, 6) / [4, 8, 4, 8, 4], weights=[1, 1, 1, 1, 3.5])
            assert elapsed["compensation"]["electrode_e_nm2"] == pytest.approx(expected)
            assert elapsed["density_e_nm3"] == pytest.approx([0.2])
            assert per_frame["time_dependent_charge"]["net_cell_charge_range_e"] == [0, 0]
            assert per_frame["cell_neutral"] is True
            offset = [[0.2, 0], [-0.2, 0], *[[0, 0]] * 4]
            nonneutral_request = varying | dict(
                charge_profile=varying_spec
                | dict(
                    time_dependent=trace
                    | dict(charges_e=(np.asarray(trace["charges_e"]) + offset).tolist())
                )
            )
            nonneutral = (await stream(nonneutral_request))["charge_profile"]
            assert nonneutral["net_cell_charge_e"] == pytest.approx(0)
            assert nonneutral["cell_neutral"] is False
            assert nonneutral["time_dependent_charge"][
                "max_abs_net_cell_charge_e"
            ] == pytest.approx(0.2)
            assert all(
                row["charge_compensation"]["status"] == "descriptive"
                for row in full["joint_blocks"]["elapsed"]["blocks"]
            )
            restricted = await stream(
                single | dict(resume_state=separately["resume_state"], elapsed_window_ps=[1, 3])
            )
            subset = restricted["elapsed_window"]["charge_profile"]["compensation"]
            assert subset["compensation_fraction"] == pytest.approx(1.0)
            partial = await stream(
                single | dict(charge_profile=charge_spec | dict(electrode_atoms=[0, 2]))
            )
            assert (
                partial["charge_profile"]["elapsed"]["compensation"]["status"]
                == "electrode_crosses_integration_boundary"
            )
            await stream(
                single | dict(charge_profile=charge_spec | dict(electrode_atoms=[0, 0])),
                expected="error",
            )
            sparse_path = str(tmp_path / "sparse-transport.trr")
            sparse_time = np.array([0, 2, 4, 7, 8, 9, 11, 12], dtype=np.float32)
            sparse_xyz = np.zeros((len(sparse_time), 3, 3), np.float32)
            sparse_xyz[:, 1, 0] = 0.02 * sparse_time
            sparse_xyz[:, 1, 1] = [-0.1, -0.1, -0.1, -0.8, -0.1, -0.8, -0.8, -0.8]
            sparse_xyz[:, 2, 1] = -0.1
            with md.open(sparse_path, "w") as sink:
                sink.write(
                    sparse_xyz,
                    time=sparse_time,
                    step=sparse_time.astype(np.int32),
                    box=np.repeat(cells[:1], len(sparse_time), axis=0),
                )
            sparse = await stream(
                dict(
                    paths=[sparse_path],
                    topology=str(top),
                    surface=[0],
                    carbon=[1],
                    nitrogen=[2],
                    discard_ps=0,
                    stride=1,
                    edges_nm=[0, 0.5],
                    block_frames=2,
                    sampling_tick_ps=1,
                    max_interval_ps=3,
                    transport_fit_ps=[0, 4],
                )
            )
            fit = sparse["transport"]["C"][0]
            assert fit["surviving_origins"] == [4, 0, 2, 0, 1]
            assert fit["fit_support"]["survivor_lag_points"] == 3
            assert fit["fit_support"]["cohort_lag_points"] == 5
            assert fit["fit_support"]["paired_difference_status"] == "different_lag_support"
            assert fit["candidate_diffusion_cm2_s"] == pytest.approx(4e-6, rel=2e-6)
            assert fit["survivor_minus_cohort_cm2_s"] is None
            identical_endpoints = []
            for i, dt in enumerate((0.5, 0.25)):
                path = str(tmp_path / f"lags-{i}.trr")
                times = np.arange(12) * dt
                coordinates = np.zeros((12, 3, 3))
                coordinates[:, 1, 0] = 0.03 * times
                coordinates[:, 1:, 1] = -0.15
                with md.open(path, "w") as sink:
                    sink.write(
                        coordinates,
                        time=times,
                        step=np.arange(12, dtype=np.int32),
                        box=np.repeat(cells[:1], 12, axis=0),
                    )
                identical_endpoints.append(path)
            fit_args = dict(
                paths=identical_endpoints[:1],
                topology=str(top),
                seed=7,
                replicas=[
                    dict(
                        paths=identical_endpoints[1:],
                        seed=13,
                        time_grid=dict(sampling_tick_ps=0.25, max_interval_ps=0.5),
                    )
                ],
                surface=[0],
                carbon=[1],
                nitrogen=[2],
                discard_ps=0,
                stride=1,
                edges_nm=[0, 0.5],
                block_frames=2,
                sampling_tick_ps=0.5,
                max_interval_ps=0.5,
                transport_fit_ps=[0.0, 2.0],
            )
            compared = await stream(fit_args)
            assert [r["transport"]["fit_ps"] for r in compared["replicas"]] == [[0, 2], [0, 2]]
            assert all(
                r["transport"]["C"][0]["candidate_diffusion_cm2_s"] > 0
                for r in compared["replicas"]
            )
            combined = compared["transport"]["C"][0]["candidate_diffusion_cm2_s"]
            assert combined["status"] == "different_lag_support" and combined["mean"] is None
            assert (
                documented["joint_blocks"]["elapsed"]["joint_residence"][0]["residence_survival"][
                    "entry_events"
                ]
                == 0
            )
            assert (
                documented["joint_blocks"]["elapsed"]["joint_residence"][0]["residence_survival"][
                    "survival_at_horizon_ci95"
                ]
                is None
            )
            assert documented["scientific_qualification_passed"] is False
            assert documented["charge_profile"]["cell_neutral"]
            assert documented["charge_profile"]["cumulative_e_nm2"] == [0, 0]
            assert documented["joint_blocks"]["elapsed"]["blocks"][0]["C_mean_count"] == [1]
            states = documented["species"][0]["conditioned"]["layers"][0]
            assert [item["coordination"] for item in states] == [1, 1]
            assert [item["site_time_ps"] for item in states] == [1, 4]
            assert states[0]["right_censored"] == 1
            assert states[1]["left_censored"] == 1
            await stream(example | dict(hbonds=None), expected="error")
            await stream(
                example | dict(charge_profile=dict(charges_e=[1], source_ref="wrong order")),
                expected="error",
            )
            await stream(example | dict(expected_last_step=600), expected="error")
            await stream(example | dict(stream_joint_residence=True), expected="error")
            online_example = skill_example(
                "chem-md-real-compute-runbook", "md_analysis_interface", case="joint_density"
            )
            online_example["paths"] = [str(tmp_path / name) for name in online_example["paths"]]
            online_example["topology"] = str(tmp_path / online_example["topology"])
            full_shell = await stream(
                example
                | dict(
                    shell=online_example["shell"],
                    molecules=online_example["molecules"],
                )
            )
            prefix = await stream(online_example | dict(paths=online_example["paths"][:1]))
            continued = await stream(online_example | dict(resume_state=prefix["resume_state"]))
            assert continued["new_frames"] == continued["duplicates_removed"] == 2
            packed = await stream(online_example | dict(resume_encoding="gzip_base64"))
            receipt = packed["resume_state"]
            assert receipt["encoding"] == "gzip_base64"
            assert len(receipt["payload"]) < len(json.dumps(continued["resume_state"])) / 2
            replay = await stream(online_example | dict(resume_state=receipt))
            assert replay["recovery"]["decoded_frames"] == 0
            assert replay["joint_elapsed"] == packed["joint_elapsed"]
            damaged = receipt | dict(sha256="0" * 64)
            await stream(online_example | dict(resume_state=damaged), expected="error")
            await stream(
                online_example | dict(resume_state=receipt | dict(bytes_uncompressed=1)),
                expected="error",
            )
            retry = await stream(online_example | dict(resume_state=receipt))
            assert retry["joint_elapsed"] == replay["joint_elapsed"]
            assert [row["step"] for row in continued["indexed_snapshots"]] == [0, 300]
            assert continued["charge_segment_page"]["next_offset"] == 1
            assert continued["charge_segment_page"]["segments"][0]["frames"] == 4
            charge_page = await stream(
                online_example
                | dict(
                    resume_state=continued["resume_state"],
                    charge_segment_page=dict(offset=1, limit=1),
                    extract=[5, 0, 4, 0],
                )
            )
            assert charge_page["recovery"]["decoded_frames"] == 0
            assert charge_page["recovery"]["indexed_frames_decoded"] == 3
            assert [row["source_frame"] for row in charge_page["indexed_snapshots"]] == [3, 0, 2, 0]
            assert [row["step"] for row in charge_page["indexed_snapshots"]] == [500, 0, 400, 0]
            assert charge_page["indexed_snapshots"][1] == charge_page["indexed_snapshots"][3]
            await stream(
                online_example
                | dict(resume_state=continued["resume_state"], elapsed_window_ps=[-1, 5]),
                expected="error",
            )
            subwindow = await stream(
                online_example
                | dict(resume_state=continued["resume_state"], elapsed_window_ps=[3, 5])
            )
            elapsed = subwindow["elapsed_window"]
            assert elapsed["decoded_frames"] == 0 and elapsed["replayed_segments"] == []
            assert elapsed["joint_occupied_time_fraction"] == [1]
            assert elapsed["charge_profile"]["cumulative_e_nm2"] == [0, 0]
            batch_window = online_example | dict(
                resume_state=continued["resume_state"],
                elapsed_windows_ps=[[3.3, 4.9], [3, 5], [3.3, 4.9]],
            )
            window_batch = (await stream(batch_window))["elapsed_windows"]
            assert window_batch["replayed_segments"] == [1]
            assert window_batch["decoded_frames"] == 2
            assert window_batch["native_batch_reads"] == 1
            assert window_batch["windows"][0] == window_batch["windows"][2]
            assert window_batch["windows"][1]["joint_occupied_time_fraction"] == [1]
            selected = (
                await session.call_tool(
                    "chem_compute_call_tool",
                    dict(
                        server="md-analysis",
                        tool="md_analysis_interface",
                        arguments=batch_window,
                        fields=["elapsed_windows.windows", "elapsed_windows.decoded_frames"],
                    ),
                )
            ).structuredContent
            assert selected["result"]["elapsed_windows"]["windows"] == window_batch["windows"]
            assert "resume_state" not in selected["result"]
            assert selected["selection"]["missing"] == []
            await stream(batch_window | dict(elapsed_windows_ps=[[0, 6]]), expected="error")
            radial_windows = await stream(
                online_example
                | dict(
                    elapsed_rdf=True,
                    rdf_edges_nm=[0, 0.15, 0.35],
                    elapsed_windows_ps=[[0, 5]],
                )
            )
            radial = radial_windows["elapsed_windows"]["windows"][0]["elapsed_rdf"]
            assert radial == radial_windows["elapsed_rdf"]
            assert radial["coordination"][1] == pytest.approx(1)
            contact_example = skill_example(
                "chem-md-real-compute-runbook", "md_analysis_interface", case="joint_contact"
            )
            contact_example["topology"] = str(top)
            contact_example["paths"] = [str(tmp_path / name) for name in contact_example["paths"]]
            contact_times = np.array([0, 1, 3, 4, 6, 7, 9, 10], dtype=np.float32)
            boxes = np.tile([[2, 0, 0], [0.2, 2, 0], [0.1, 0.2, 2]], (8, 1, 1))
            boxes[4:, 0, 0] = 2.4
            contact_xyz = np.zeros((8, 3, 3))
            contact_xyz[:, 1, 0] = boxes[:, 0, 0] - 0.1
            contact_xyz[:, 2, 0] = [0.02, 0.04, 0.16, 0.03, 0.35, 0.08, 0.14, 0.12]
            contact_xyz[:, 1:, 2] = np.array([-0.2, -0.2, 0.2, 0.2, -0.2, 0.2, 0.2, -0.2])[:, None]
            for path, part in zip(
                contact_example["paths"], [slice(0, 4), slice(3, None)], strict=True
            ):
                with md.open(path, "w") as sink:
                    sink.write(
                        contact_xyz[part],
                        time=contact_times[part],
                        step=contact_times[part].astype(np.int32),
                        box=boxes[part],
                    )
            observed_contact = (await stream(contact_example))["joint_blocks"]["elapsed"]
            thermo = dict(
                time_ps=contact_times.tolist(),
                temperature_k=[300, 310, 300, 300, 300, 300, 300, 600],
                pressure_bar=[1] * 8,
                temperature_limits=[295, 310, 5],
                pressure_limits=[0, 2, 1],
            )
            frame_check = (await stream(contact_example | dict(thermo=thermo)))["equilibration"]
            assert not frame_check["within_limits"]
            elapsed_thermo = thermo | dict(weighting="elapsed_time", elapsed_blocks=4)
            time_check = (await stream(contact_example | dict(thermo=elapsed_thermo)))[
                "equilibration"
            ]
            assert time_check["within_limits"] and not time_check["sufficient_samples"]
            assert time_check["temperature_k"]["mean"] == pytest.approx(302)
            assert time_check["temperature_k"]["half_drift"] == pytest.approx(-4)
            assert time_check["temperature_k"]["block_sem"] == pytest.approx(np.sqrt(2))
            await stream(
                contact_example | dict(thermo=elapsed_thermo | dict(time_ps=list(range(8)))),
                expected="error",
            )
            detail_contact = observed_contact["contact"]
            assert detail_contact["contact_time_ps"] == [3, 0, 4]
            assert detail_contact["coexposure_time_ps"] == [4, 0, 6]
            assert detail_contact["coordination_during_contact"] == [1, None, 1]
            assert detail_contact["contact_given_coexposure"] == pytest.approx([0.75, None, 2 / 3])
            assert (
                sum(row["contact"]["contact_time_ps"][2] for row in observed_contact["blocks"]) == 4
            )
            assert detail_contact["charge_density_during_contact_e_nm3"] == pytest.approx(
                [0.5 / (4 * 0.45), None, 0.5 * (2 / 4 + 2 / 4.8) / (4 * 0.45)]
            )
            streamed_contact = contact_example | dict(detail="density", chunk_frames=2)
            contact_prefix = await stream(
                streamed_contact | dict(paths=contact_example["paths"][:1])
            )
            contact_result = await stream(
                streamed_contact
                | dict(
                    resume_state=contact_prefix["resume_state"],
                    elapsed_window_ps=[2.5, 7.5],
                )
            )
            for key, value in contact_result["joint_elapsed"]["contact"].items():
                if isinstance(value, list):
                    assert value == pytest.approx(detail_contact[key])
                else:
                    assert value == detail_contact[key]
            window_contact = contact_result["elapsed_window"]["contact"]
            assert window_contact["contact_time_ps"] == pytest.approx([0.5, 0, 2.5])
            await stream(contact_example | dict(joint_contact_nm=1.1), expected="error")
            lammps = skill_example(
                "chem-md-real-compute-runbook", "md_analysis_interface", case="lammps_atom_types"
            )
            path = tmp_path / lammps["paths"][0]
            lammps.update(paths=[str(path)], topology=str(top))
            dump = "".join(
                f"ITEM: TIMESTEP\n{step}\nITEM: NUMBER OF ATOMS\n3\n"
                "ITEM: BOX BOUNDS pp pp pp\n0 20\n0 20\n0 20\n"
                "ITEM: ATOMS id type x y z\n3 3 2 0 0\n2 2 1 0 0\n1 1 0 0 0\n"
                for step in (0, 10, 20, 30)
            )
            path.write_text(dump)
            blocked = await stream(lammps | dict(detail="density"), expected="blocked")
            assert blocked["blockers"] == ["md_native_full_analysis_required"]
            lammps["edges_nm"] = [0, 0.5, 1]
            lmp = await stream(lammps)
            assert lmp["lammps_ids"] == [1, 2, 3]
            assert lmp["lammps_type_evidence"]["status"] == "validated_constant"
            assert lmp["lammps_type_evidence"]["typed_frames"] == 4
            assert lmp["time_ps"] == [0, 0.01, 0.02, 0.03]
            head, last_frame = dump.rsplit("ITEM: TIMESTEP", 1)
            path.write_text(head + "ITEM: TIMESTEP" + last_frame.replace("2 2 1", "2 4 1"))
            await stream(lammps, expected="error")
            path.write_text(dump)
            assert (await stream(lammps))["lammps_type_evidence"] == lmp["lammps_type_evidence"]
            other = tmp_path / "other-types.lammpstrj"
            other.write_text(dump.replace("2 2 1", "2 4 1"))
            typed_pair = lammps | dict(seed=21, replicas=[dict(paths=[str(other)], seed=22)])
            await stream(typed_pair, expected="error")
            isolated = await stream(typed_pair | dict(isolate_failures=True), expected="partial")
            assert "ensemble" not in isolated
            assert "atom types" in isolated["failed_replicas"][0]["error"]
            await stream(lammps | dict(aimd=aimd["aimd"]), expected="error")
            event_args = online_example | dict(
                residence_events={"kind": "hydrogen", "index": 0},
                residence_event_page={"offset": 0, "limit": 1},
            )
            await stream(
                event_args | dict(resume_state=continued["resume_state"]), expected="error"
            )
            events = await stream(event_args)
            assert events["residence_event_page"]["events"][0]["observed_span_ps"] > 0
            assert events["residence_event_page"]["next_offset"] is None
            assert events["residence_event_page"]["omitted_closed_events"] == 0
            event_retry = await stream(event_args | dict(resume_state=events["resume_state"]))
            assert event_retry["residence_event_page"] == events["residence_event_page"]
            assert event_retry["recovery"]["decoded_frames"] == 0
            lag_args = online_example | dict(
                hbonds=dict(online_example["hbonds"], dynamics_max_lag_frames=3)
            )
            lag_prefix = await stream(lag_args | dict(paths=lag_args["paths"][:1]))
            lag_tail = await stream(lag_args | dict(resume_state=lag_prefix["resume_state"]))
            lag_full = await stream(example | dict(hbonds=lag_args["hbonds"]))
            for key in ("occupied_origins", "continuous_survival", "intermittent_correlation"):
                assert (
                    lag_tail["hydrogen_residence"][0]["lag_correlations"][key]
                    == (lag_full["hydrogen_bonds"][0]["dynamics"][key])
                )
            for key in ("mean_complete_residence_ps", "mean_complete_residence_bounds_ps"):
                assert (
                    lag_tail["hydrogen_residence"][0][key]
                    == lag_full["hydrogen_bonds"][0]["dynamics"][key]
                )
            hb_example = skill_example(
                "chem-md-real-compute-runbook", "md_analysis_interface", case="hydrogen_acceptor"
            )
            hb_example["topology"] = str(top)
            hb_example["paths"] = [str(tmp_path / name) for name in hb_example["paths"]]
            hb_t = np.array([0, 1, 3, 4, 6, 7, 9, 10], dtype=np.float32)
            hb_x = np.zeros((len(hb_t), 3, 3), dtype=np.float32)
            hb_x[:, 0, 0] = 1.9
            hb_x[:, 2, 0] = [0.12, 0.12, 0.18, 0.12, 0.32, 0.18, 0.12, 0.12]
            for path, part in zip(hb_example["paths"], [slice(0, 4), slice(3, None)], strict=True):
                with md.open(path, "w") as sink:
                    sink.write(
                        hb_x[part],
                        time=hb_t[part],
                        step=hb_t[part].astype(np.int32),
                        box=np.tile(2 * np.eye(3), (len(hb_t[part]), 1, 1)),
                    )
            hb_head = await stream(hb_example | dict(paths=hb_example["paths"][:1]))
            hb_tail = await stream(hb_example | dict(resume_state=hb_head["resume_state"]))
            hb_spec = hb_example["hbonds"]
            original = hb_spec.copy()
            original.pop("max_ha_nm")
            original["max_da_nm"] = 0.32
            hb_da = await stream(hb_example | dict(hbonds=original))
            from MDAnalysis.lib.distances import calc_angles, calc_bonds

            pbc = np.array([20, 20, 20, 90, 90, 90], dtype=np.float32)
            d, h, a = (position * 10 for position in hb_x.transpose(1, 0, 2))
            angle = np.rad2deg(calc_angles(d, h, a, box=pbc))
            assert np.all(angle > 150)
            weights = np.diff(hb_t) / (hb_t[-1] - hb_t[0])
            for output, left, cutoff in ((hb_tail, h, 0.15), (hb_da, d, 0.32)):
                active = calc_bonds(left, a, box=pbc) < 10 * cutoff
                assert output["hydrogen_residence"][0]["time_occupancy"] == pytest.approx(
                    weights @ active[:-1]
                )
                assert output["hydrogen_network"]["elapsed"]["mean_edges"] == pytest.approx(
                    weights @ active[:-1]
                )
            assert (
                hb_tail["hydrogen_residence"][0]["time_occupancy"]
                < hb_da["hydrogen_residence"][0]["time_occupancy"]
            )
            actual_lags = hb_tail["hydrogen_residence"][0]["lag_correlations"]
            assert (
                actual_lags["continuous_survival"][4] < actual_lags["intermittent_correlation"][4]
            )
            await stream(
                hb_example | dict(hbonds=dict(triples=[[0, 1, 2]], min_angle_deg=150)),
                expected="error",
            )
            species_events = event_args | dict(
                residence_events={"kind": "species", "index": 0, "site_index": 0}
            )
            early_events = await stream(species_events | dict(paths=species_events["paths"][:1]))
            assert early_events["residence_event_page"]["events"][0]["right_censored"]
            late_events = await stream(
                species_events | dict(resume_state=early_events["resume_state"])
            )
            first = late_events["residence_event_page"]["events"][0]
            assert first["left_censored"] and not first["right_censored"]
            assert first["layer"] == 0 and first["coordination"] == 1
            page2 = await stream(
                species_events
                | dict(
                    resume_state=late_events["resume_state"],
                    residence_event_page={
                        "offset": late_events["residence_event_page"]["next_offset"],
                        "limit": 1,
                    },
                )
            )
            assert page2["residence_event_page"]["events"][0]["right_censored"]
            assert page2["recovery"]["decoded_frames"] == 0
            msd_args = {
                key: value
                for key, value in online_example.items()
                if key
                not in (
                    "sampling_tick_ps",
                    "max_interval_ps",
                    "joint_blocks",
                    "stream_joint_residence",
                    "hbonds",
                    "species",
                    "shell",
                    "molecules",
                )
            } | dict(msd_block_max_lag_frames=1, block_frames=3)
            prefix_msd = await stream(msd_args | dict(paths=msd_args["paths"][:1]))
            tail_msd = await stream(msd_args | dict(resume_state=prefix_msd["resume_state"]))
            assert tail_msd["block_msd"] == (await stream(msd_args))["block_msd"]
            assert tail_msd["block_msd"]["completed_blocks"] == 2
            assert tail_msd["block_msd"]["diffusion_status"] == "unassessed"
            directional = skill_example(
                "chem-md-real-compute-runbook", "md_analysis_interface", case="directional_msd"
            )
            directional["topology"] = str(top)
            path = tmp_path / directional["paths"][0]
            directional["paths"] = [str(path)]
            motion_times = np.arange(20, dtype=np.float32) * 0.5
            motion = motion_times[:, None, None] * np.array(
                [[[0.13, 0, 0], [0.23, 0, 0.04], [0.23, 0, -0.04]]]
            )
            motion += np.array([[[1.7, 0, 0], [1.8, 0, 0.1], [1.6, 0, 0.1]]])
            with md.open(str(path), "w") as sink:
                sink.write(
                    motion % 2,
                    time=motion_times,
                    step=np.arange(20, dtype=np.int32),
                    box=np.tile(2 * np.eye(3), (20, 1, 1)),
                )
            directional_answer = await stream(directional)
            curve = directional_answer["block_msd"]["directional"]
            lags_ps = np.array([0.5, 1, 1.5])
            assert curve["origin_atom_pairs_per_block"] == [8, 6, 4]
            for mode in ("lab", "nonaffine"):
                assert curve[mode]["parallel"]["msd_nm2"] == pytest.approx((0.1 * lags_ps) ** 2)
                assert curve[mode]["normal"]["msd_nm2"] == pytest.approx((0.04 * lags_ps) ** 2)
                assert curve[mode]["parallel"]["fit"]["slope_nm2_ps"] == pytest.approx(0.02)
                assert curve[mode]["parallel"]["fit"]["slope_ci95_nm2_ps"] == pytest.approx(
                    [0.02, 0.02]
                )
            rerun = await stream(
                directional | dict(resume_state=directional_answer["resume_state"])
            )
            assert rerun["block_msd"]["directional"] == curve
            assert rerun["recovery"]["decoded_frames"] == 0
            await stream(directional | dict(msd_directional={"drift_atoms": [1]}), expected="error")
            await stream(directional | dict(msd_directional={"fit_ps": [1, 1.5]}), expected="error")
            radial = msd_args | dict(
                rdf_edges_nm=[0, 0.35],
                orientation=[[1, 2]],
                observable_segment_page={"offset": 0, "limit": 1},
            )
            radial_result = await stream(radial)
            page = await stream(
                radial
                | dict(
                    resume_state=radial_result["resume_state"],
                    observable_segment_page={"offset": 1, "limit": 1},
                )
            )
            assert page["recovery"]["decoded_frames"] == 0
            first_segment = radial_result["observable_segment_page"]["segments"][0]
            assert (
                first_segment["CN"]
                == (await stream(radial | dict(paths=radial["paths"][:1])))["CN"]
            )
            assert page["observable_segment_page"]["segments"][0]["frames"] == 2
            live_path = tmp_path / "open.xtc"
            live_path.write_bytes(Path(online_example["paths"][1]).read_bytes()[:-8])
            live_args = online_example | dict(
                paths=[online_example["paths"][0], str(live_path)],
                growing=True,
                step_interval=100,
                extract=[4],
            )
            opened = await stream(live_args)
            assert opened["pending_bytes"] > 0
            assert opened["recovery"]["overlap_fingerprint_frames"] == 2
            assert opened["recovery"]["overlap_reread_frames"] == 0
            assert opened["recovery"]["open_frame_index"]["nominal_spacing_frames"] == 128
            await stream(live_args | dict(extract=[5]), expected="error")
            reread = await stream(live_args | dict(resume_state=opened["resume_state"]))
            assert reread["recovery"]["decoded_frames"] == 0
            assert reread["recovery"]["indexed_anchor_seeks"] == 1
            assert reread["indexed_snapshots"][0]["step"] == 400
            with md.open(online_example["paths"][1]) as source:
                live_xyz, live_t, live_step, live_box = source.read()[:4]
            live_xyz[2, 1, 0] += 0.02
            live_rewrite = tmp_path / "live-rewrite.xtc"
            with md.open(str(live_rewrite), "w") as sink:
                sink.write(live_xyz, time=live_t, step=live_step, box=live_box)
            live_path.write_bytes(live_rewrite.read_bytes())
            grow_recovery = live_args | dict(resume_state=opened["resume_state"])
            await stream(grow_recovery, expected="error")
            recovered_live = await stream(grow_recovery | dict(rebuild_changed=True))
            assert recovered_live["recovery"]["reason"] == "growing_prefix_changed"
            assert recovered_live["frames"] == 6 and recovered_live["pending_bytes"] == 0
            assert recovered_live["duplicates_removed"] == 2
            assert charge_page["charge_segment_page"]["next_offset"] is None
            assert charge_page["charge_segment_page"]["segments"][0]["frames"] == 2
            replacement = str(tmp_path / "repaired.xtc")
            changed_xyz = xyz[2:].copy()
            changed_xyz[-1, 2, 1] = -0.8
            with md.open(replacement, "w") as sink:
                sink.write(
                    changed_xyz, time=t[2:], step=(100 * t[2:]).astype(np.int32), box=cells[2:]
                )
            changed = online_example | dict(
                paths=[online_example["paths"][0], replacement],
                charge_segment_page=dict(offset=1, limit=1),
            )
            recovery = changed | dict(resume_state=continued["resume_state"])
            await stream(recovery, expected="error")
            repaired = await stream(recovery | dict(rebuild_changed=True))
            assert repaired["recovery"]["processed_segments"] == [1]
            assert repaired["recovery"]["reused_closed_segments"] == 1
            assert repaired["recovery"]["invalidated_previous_time_ps"] == [4, 5]
            assert repaired["recovery"]["replayed_time_ps"] == [4, 5]
            assert (
                sum(row["decoded_frames"] for row in repaired["recovery"]["segment_reads"])
                == repaired["recovery"]["decoded_frames"]
            )
            rebuilt = await stream(changed)
            for key in (
                "charge_profile",
                "charge_segment_page",
                "conditioned_species",
                "shell_residence",
                "hydrogen_residence",
            ):
                assert repaired[key] == rebuilt[key]
            assert (
                repaired["charge_segment_page"]["segments"][0]["profile"]["cumulative_e_nm2"][-1]
                > 0
            )
            assert (
                continued["conditioned_species"][0]["layers"]
                == (documented["species"][0]["conditioned"]["layers"])
            )
            assert (
                continued["joint_elapsed"]["joint_residence"][0]["residence_survival"]
                == (
                    documented["joint_blocks"]["elapsed"]["joint_residence"][0][
                        "residence_survival"
                    ]
                )
            )
            assert continued["hydrogen_residence"][0]["time_occupancy"] == pytest.approx(0.8)
            assert continued["hydrogen_network"]["elapsed"]["mean_edges"] == pytest.approx(
                documented["hydrogen_network"]["elapsed"]["mean_edges"]
            )
            assert continued["shell_residence"]["elapsed_mean_coordination"] == pytest.approx(
                full_shell["shell"]["elapsed_mean_coordination"]
            )
            exchange = continued["shell_residence"]["observed_exchange"]
            assert [exchange["entries"], exchange["exits"]] == [
                full_shell["shell"]["entries"],
                full_shell["shell"]["exits"],
            ]
            assert exchange["mean_CN_atom_counts"] == pytest.approx(
                np.average(full_shell["shell"]["joint_counts"][:-1], weights=np.diff(t), axis=0)
            )
            assert exchange["intervals"] == 5
            assert exchange["joint_CN_time_fraction"] == pytest.approx(0.4)
            exchange_paths = [str(tmp_path / name) for name in ("shell.xtc", "shell.trr")]
            shell_xyz = xyz.copy()
            shell_xyz[:, 1:, 1:] = 0
            shell_xyz[:, 1, 0] = [1.9, 1.9, 1.9, 0.5, 0.5, 0.5]
            shell_xyz[:, 2, 0] = [0.5, 0.1, 0.5, 0.1, 0.5, 0.1]
            shell_times = np.array([0, 1, 3, 4, 7, 8])
            for path, part in zip(exchange_paths, [slice(0, 3), slice(2, 6)], strict=True):
                with md.open(path, "w") as sink:
                    sink.write(
                        shell_xyz[part],
                        time=shell_times[part].astype(np.float32),
                        step=(100 * shell_times[part]).astype(np.int32),
                        box=cells[part],
                    )
            shell_args = {
                k: v
                for k, v in online_example.items()
                if k not in ("species", "hbonds", "extract", "step_interval")
            } | dict(paths=exchange_paths, max_interval_ps=3, chunk_frames=2)
            shell_prefix = await stream(shell_args | dict(paths=exchange_paths[:1]))
            shell_tail = await stream(shell_args | dict(resume_state=shell_prefix["resume_state"]))
            shell = shell_tail["shell_residence"]
            assert shell == (await stream(shell_args))["shell_residence"]
            assert shell["observed_exchange"] | {"definition": None} == dict(
                intervals=5,
                entries=3,
                exits=3,
                turnover_intervals=1,
                CN_atom_time_ps=[4, 5],
                joint_CN_time_ps=2,
                mean_CN_atom_counts=[0.5, 0.625],
                joint_CN_time_fraction=0.25,
                definition=None,
            )
            assert [r["left_censored"] for r in shell["residence"]] == [1, 0]
            assert [r["right_censored"] for r in shell["residence"]] == [0, 1]
            assert shell["residence"][0]["mean_complete_residence_bounds_ps"] is None
            assert shell["residence"][1]["mean_complete_residence_bounds_ps"] == [0, 3.5]
            assert shell["residence"][1]["mean_complete_residence_ps"] == 2.5
            shared_horizon = await stream(
                shell_args
                | dict(
                    resume_state=shell_tail["resume_state"],
                    residence_horizon_ps=2.5,
                )
            )
            assert shared_horizon["recovery"]["decoded_frames"] == 0
            truncated = shared_horizon["shell_residence"]["residence"][1]["residence_at_horizon"]
            assert truncated["horizon_ps"] == 2.5
            assert truncated["survival_at_horizon"] == 0.5
            assert truncated["restricted_mean_ps"] == 2.25
            assert truncated["administratively_censored"] == 1
            no_entry = shared_horizon["shell_residence"]["residence"][0]["residence_at_horizon"]
            assert no_entry["status"] == "insufficient_follow_up"
            assert no_entry["restricted_mean_ps"] is None
            assert [
                row["residence_survival"] for row in continued["shell_residence"]["residence"]
            ] == [row["residence_survival"] for row in full_shell["shell"]["residence"]]
            assert documented["joint_blocks"]["elapsed"]["blocks"][0]["charge_density_e_nm3"] == [0]
            restored = await stream(online_example | dict(resume_state={"sha256": "corrupt"}))
            assert restored["rebuilt_corrupt_state"]
            assert restored["conditioned_species"] == continued["conditioned_species"]
            assert (
                continued["charge_profile"]["elapsed"]["density_e_nm3"]
                == (documented["charge_profile"]["elapsed"]["density_e_nm3"])
            )
            for field in (
                "CN_mean_product_mol_L2",
                "CN_covariance_mol_L2",
                "joint_occupied_time_fraction",
            ):
                assert continued["joint_elapsed"][field] == pytest.approx(
                    documented["joint_blocks"]["elapsed"][field], abs=1e-12
                )

            bias_schema = await session.call_tool(
                "chem_compute_list_tools",
                dict(server="md-analysis", detail="full", tool="md_analysis_bias"),
            )
            assert "inputSchema" in bias_schema.structuredContent["tools"][0]
            wham_example = skill_example(
                "chem-md-real-compute-runbook", "md_analysis_bias", case="replica_counts"
            )
            documented_bias = await session.call_tool(
                "chem_compute_call_tool",
                dict(server="md-analysis", tool="md_analysis_bias", arguments=wham_example),
            )
            pmf = documented_bias.structuredContent["result"]
            assert pmf["probability_mass"] == pytest.approx([0.5, 0.5])
            assert pmf["replica_uncertainty"]["contributing_replicas"] == [2, 2]
            assert pmf["replica_uncertainty"]["relative_sem_kj_mol"] == [0, 0]
            assert pmf["replica_uncertainty"]["replicas"][0]["time_blocks"]["count"] == 2
            assert pmf["scientific_qualification_passed"] is False
            cached_example = skill_example(
                "chem-md-real-compute-runbook", "md_analysis_bias", case="periodic_colvar_cache"
            )

            async def run_cached(arguments, expected="ok"):
                answer = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-analysis", tool="md_analysis_bias", arguments=arguments),
                )
                assert answer.structuredContent["status"] == expected, answer.structuredContent
                return answer.structuredContent

            agreement = (await run_cached(wham_example | dict(replica_pmf_tolerance_kj_mol=0.1)))[
                "result"
            ]
            consistent = agreement["replica_uncertainty"]["consistency"]
            assert consistent["status"] == "within_tolerance" and consistent["span_kj_mol"] == [
                0,
                0,
            ]
            varied = wham_example["windows"][:2] + [
                row | dict(samples=[0.5, 0.5, 1.5] * 2) for row in wham_example["windows"][2:]
            ]
            divergence = (
                await run_cached(
                    wham_example
                    | dict(
                        windows=varied,
                        replica_pmf_tolerance_kj_mol=0.1,
                    )
                )
            )["result"]["replica_uncertainty"]["consistency"]
            assert divergence["status"] == "outside_tolerance" and divergence[
                "outside_tolerance_bins"
            ] == [1]
            invalid = await run_cached(
                wham_example
                | dict(
                    windows=varied[:2],
                    replica_pmf_tolerance_kj_mol=0.1,
                ),
                expected="error",
            )
            assert "complete replica grids" in str(invalid["error"])

            if importlib.util.find_spec("pymbar") is not None:
                mbar_example = skill_example(
                    "chem-md-real-compute-runbook", "md_analysis_bias", case="periodic_mbar"
                )
                mbar_rows = mbar_example["windows"]
                edge_gap = mbar_example | dict(
                    windows=[
                        mbar_rows[0] | dict(samples=[240] * 7),
                        mbar_rows[1] | dict(samples=[120] * 5),
                    ]
                )
                assert "disconnected" in str(
                    (await run_cached(edge_gap, expected="error"))["error"]
                )
                pooled_bin = mbar_example | dict(
                    windows=[
                        dict(center=-170, k=20, samples=[-170] * 8),
                        dict(center=-100, k=20, samples=[-100] * 8),
                    ]
                )
                assert "numerically disconnected" in str(
                    (await run_cached(pooled_bin, expected="error"))["error"]
                )
                inferred = (await run_cached(mbar_example))["result"]
                assert inferred["method"] == "unbinned_mbar"
                assert 0 < inferred["state_overlap"]["spectral_gap"] <= 1
                assert len(inferred["state_overlap"]["neighbor_overlap"]) == 2
                assert inferred["probability_mass"] == pytest.approx([0.75, 0, 0, 0.25])
                assert inferred["path_contrast"]["barrier_kj_mol"] == pytest.approx(
                    300 * 0.00831446261815324 * np.log(3)
                )
                midpoint = (await run_cached(mbar_example | dict(estimator="wham")))["result"]
                assert abs(midpoint["probability_mass"][0] - 0.75) > 0.001
                replicated_mbar = (
                    await run_cached(
                        mbar_example
                        | dict(
                            windows=[w | dict(samples=w["samples"] * 2) for w in mbar_rows * 2],
                            reference_bin=0,
                            blocks=2,
                        )
                    )
                )["result"]
                assert replicated_mbar["replica_uncertainty"]["relative_ci95_kj_mol"][
                    3
                ] == pytest.approx([inferred["pmf_kj_mol"][3]] * 2)

            header = "#! FIELDS time phi\n"
            for i, row in enumerate(cached_example["colvar_windows"]):
                path = tmp_path / row["path"]
                values = [-90] * (10 + i) + [90] * (16 - 10 - i)
                path.write_text(header + "".join(f"{t} {values[t % 16]}\n" for t in range(32)))
                row["path"] = str(path)
                continuation = path.with_suffix(".next")
                continuation.write_text(
                    header
                    + "".join(
                        f"{t} {values[t % 16] + (360 if t == 31 else 0)}\n" for t in range(31, 64)
                    )
                )
            first_pmf = (await run_cached(cached_example))["result"]
            invalid_temperatures = cached_example | dict(
                colvar_windows=[
                    cached_example["colvar_windows"][0] | dict(temperature_k=315),
                    cached_example["colvar_windows"][1],
                ]
            )
            mismatch = await run_cached(invalid_temperatures, expected="error")
            assert "temperature mismatch" in str(mismatch["error"])
            warmed = cached_example | dict(
                time_range_ps=[0, 63],
                colvar_segment_state=first_pmf["colvar_segment_state"],
                blocks=2,
                reference_bin=0,
                contrast_path_bins=[0, 1],
            )
            incomplete = await run_cached(warmed, expected="error")
            assert "outside requested time range" in str(incomplete["error"])
            warmed["colvar_windows"] = [
                row | dict(continuations=[str(Path(row["path"]).with_suffix(".next"))])
                for row in warmed["colvar_windows"]
            ]
            added = (await run_cached(warmed))["result"]
            rebuilt = (await run_cached(warmed | dict(colvar_segment_state={"sha256": "damaged"})))[
                "result"
            ]
            assert [s["reused_segments"] for s in added["sources"]] == [1, 1]
            assert [s["reused_segments"] for s in rebuilt["sources"]] == [0, 0]
            assert [s["duplicates_removed"] for s in added["sources"]] == [1, 1]
            assert all(0 < s["effective_samples"] < 64 for s in added["sources"])
            assert added["probability_mass"] == rebuilt["probability_mass"]
            assert added["path_contrast"] == rebuilt["path_contrast"]
            modified = Path(warmed["colvar_windows"][0]["continuations"][0])
            modified.write_text(modified.read_text().replace("54 -90", "54 90"))
            updated_window = warmed | dict(colvar_segment_state=added["colvar_segment_state"])
            changed_pmf = (await run_cached(updated_window))["result"]
            assert [s["reused_segments"] for s in changed_pmf["sources"]] == [1, 2]
            assert [s["histograms_reused"] for s in changed_pmf["sources"]] == [0, 1]
            assert [s["sampling_reused"] for s in changed_pmf["sources"]] == [False, True]
            assert changed_pmf["probability_mass"] != added["probability_mass"]
            uncached = (
                await run_cached({k: v for k, v in warmed.items() if k != "colvar_segment_state"})
            )["result"]
            assert changed_pmf["probability_mass"] == uncached["probability_mass"]
            assert changed_pmf["path_contrast"] == uncached["path_contrast"]
            center = tmp_path / "center.colvar"
            center.write_text(header + "".join(f"{t} {90 if t % 2 else -90}\n" for t in range(64)))
            window_added = warmed | dict(
                colvar_segment_state=changed_pmf["colvar_segment_state"],
                colvar_windows=[
                    warmed["colvar_windows"][0],
                    dict(warmed["colvar_windows"][0], path=str(center), center=0, continuations=[]),
                    warmed["colvar_windows"][1],
                ],
            )
            expanded = (await run_cached(window_added))["result"]
            assert [s["reused_segments"] for s in expanded["sources"]] == [2, 0, 2]
            assert [s["histograms_reused"] for s in expanded["sources"]] == [1, 0, 1]
            strict_overlap = await run_cached(
                window_added
                | dict(colvar_segment_state=expanded["colvar_segment_state"], min_overlap=1),
                expected="error",
            )
            assert "overlap" in str(strict_overlap["error"])
            assert "centers" in str(strict_overlap["error"])
            preview = (
                await run_cached(
                    window_added
                    | dict(
                        colvar_segment_state=expanded["colvar_segment_state"],
                        min_overlap=1,
                        overlap_only=True,
                    )
                )
            )["result"]
            assert preview["pmf_computed"] is False
            assert "pmf_kj_mol" not in preview
            overlap = preview["overlap_diagnostics"][0]
            assert overlap["status"] == "weak_neighbor_support"
            assert any(
                row["seam"] and row["candidate_center"] == -180 for row in overlap["weak_pairs"]
            )
            disconnected = (
                await run_cached(
                    dict(
                        edges=[-180, 0, 180],
                        period=360,
                        cv_unit="deg",
                        temperature_k=300,
                        overlap_only=True,
                        windows=[
                            dict(center=-90, k=1, samples=[-90] * 3),
                            dict(center=90, k=1, samples=[90] * 3),
                        ],
                    )
                )
            )["result"]
            assert disconnected["overlap_diagnostics"][0]["connected_center_groups"] == [
                [-90.0],
                [90.0],
            ]
            rows = wham_example["windows"]
            bad_replica = wham_example | dict(
                windows=rows[:2] + [row | dict(samples=[row["center"]] * 6) for row in rows[2:]],
                overlap_only=True,
            )
            replicas = (await run_cached(bad_replica))["result"]["overlap_diagnostics"]
            assert [row["status"] for row in replicas] == ["connected", "disconnected"]
            assert [row["window_indices"] for row in replicas] == [[0, 1], [2, 3]]
            block_error = wham_example | dict(
                windows=[
                    rows[0] | dict(samples=[0.5] * 3 + [1.5] * 3),
                    rows[1] | dict(samples=[1.5] * 6),
                ]
            )
            failed_block = await run_cached(block_error, expected="error")
            assert "free energy block 1: disconnected" in str(failed_block["error"])
            assert (await run_cached(wham_example | dict(windows=rows[:2])))["result"][
                "blocks"
            ] == 2
            full_windows = (await run_cached(window_added | dict(colvar_segment_state={})))[
                "result"
            ]
            assert expanded["path_contrast"] == full_windows["path_contrast"]
            assert expanded["probability_mass"] == full_windows["probability_mass"]
            bootstrap = window_added | dict(blocks=4, contrast_bootstrap={"draws": 32, "seed": 17})
            repicked = (await run_cached(bootstrap))["result"]
            resampled = repicked["path_contrast"]["bootstrap"]
            assert resampled["failed_draws"] == 0
            assert resampled["difference"]["contributing_draws"] == 32
            assert len(resampled["difference"]["ci95_kj_mol"]) == 2
            repicked_warm = (
                await run_cached(
                    bootstrap | dict(colvar_segment_state=repicked["colvar_segment_state"])
                )
            )["result"]
            assert resampled == repicked_warm["path_contrast"]["bootstrap"]
            damaged_histograms = expanded["colvar_segment_state"] | dict(
                histograms_sha256="corrupt"
            )
            rebuilt_histograms = (
                await run_cached(window_added | dict(colvar_segment_state=damaged_histograms))
            )["result"]
            assert [s["reused_segments"] for s in rebuilt_histograms["sources"]] == [2, 1, 2]
            assert [s["histograms_reused"] for s in rebuilt_histograms["sources"]] == [0, 0, 0]
            assert rebuilt_histograms["path_contrast"] == full_windows["path_contrast"]
            rebound = (
                await run_cached(
                    window_added
                    | dict(
                        colvar_segment_state=expanded["colvar_segment_state"],
                        edges=[-180, -45, 180],
                    )
                )
            )["result"]
            assert [s["histograms_reused"] for s in rebound["sources"]] == [0, 0, 0]
            assert all(s["sampling_reused"] for s in rebound["sources"])
            assert pmf["path_contrast"]["barrier_kj_mol"] == pytest.approx(0)
            assert pmf["replica_uncertainty"]["path_contrast"]["difference"]["ci95_kj_mol"] == (
                pytest.approx([0, 0])
            )
            meta = skill_example(
                "chem-md-real-compute-runbook", "md_analysis_bias", case="periodic_reweight_resume"
            )
            initial_meta = tmp_path / meta["colvar"]["path"]
            continued_meta = tmp_path / "next-meta.colvar"
            header = "#! FIELDS time phi metad.rbias\n"
            rbias = float(300 * 0.00831446261815324 * np.log(3))
            initial_meta.write_text(f"{header}0 -90 0\n1 90 {rbias}\n")
            continued_meta.write_text(f"{header}1 450 {rbias}\n2 -90 0\n3 90 {rbias}\n")
            meta["colvar"]["path"] = str(initial_meta)
            warm_meta = (await run_cached(meta))["result"]
            longer = meta | dict(
                time_range_ps=[0, 3],
                colvar_segment_state=warm_meta["colvar_segment_state"],
                colvar=dict(meta["colvar"], continuations=[str(continued_meta)]),
            )
            refreshed = (await run_cached(longer))["result"]
            assert refreshed["source"]["duplicates_removed"] == 1
            assert refreshed["source"]["reused_segments"] == 1
            assert refreshed["probability_mass"] == pytest.approx([0.25, 0.75])
            assert refreshed["weight_ess"] == pytest.approx(3.2)
            continued_meta.write_text(
                continued_meta.read_text().replace(f"1 450 {rbias}", "1 450 0")
            )
            assert "conflicting" in str((await run_cached(longer, expected="error"))["error"])

            thermo = dict(
                time_ps=[1, 2, 3, 4, 5],
                temperature_k=[300] * 5,
                pressure_bar=[1] * 5,
                temperature_limits=[290, 310, 5],
                pressure_limits=[0, 2, 1],
            )
            layered = await stream(
                request
                | dict(
                    stride=1,
                    extract=list(range(5)),
                    layer_rdf_edges_nm=[0, 0.35, 0.5],
                    layer_geometry="slab",
                    species=[dict(name="tracer", sites=[1])],
                    rdf_edges_nm=[0, 0.35, 0.5],
                    alignment=[0, 1, 2],
                    orientation=[[1, 2]],
                    shell=dict(center=0, radius_nm=0.65),
                    thermo=thermo,
                    replicas=[dict(seed=34, paths=paths[2:], thermo=thermo)],
                )
            )
            assert layered["layer_CN"]["coordination"]["mean"] == [[1, 1]]
            assert layered["joint_exposure"]["mean"] == [1]
            assert layered["species"][0]["mol_L"]["mean"] == layered["ensemble"]["C"]["mol_L"]
            assert layered["CN"]["coordination"]["mean"] == [1, 1]
            assert len(layered["replicas"][0]["aligned"]["rmsf_nm"]) == 3
            assert layered["orientation_cos_normal"]["replica_sem"] == [0]
            ticks = await stream(request | dict(stride=1, sampling_tick_ps=0.5, max_interval_ps=1))
            assert ticks["replicas"][0]["hydrogen_bonds"][0]["dynamics"]["occupied_origins"] == [
                4,
                0,
                4,
                0,
            ]
            irregular = []
            for i, time in enumerate(([0, 1, 3, 4, 5, 7], [0, 2, 3, 4])):
                path = str(tmp_path / f"irregular{i}.trr")
                positions = xyz[: len(time)].copy()
                positions[1:, 1, 1] = -0.7
                with md.open(path, "w") as trajectory:
                    trajectory.write(
                        positions,
                        time=np.array(time),
                        step=np.array(time) * 100,
                        box=cells[: len(time)],
                    )
                irregular.append(path)
            timed = request | dict(
                paths=irregular[:1],
                replicas=[dict(seed=34, paths=irregular[1:])],
                stride=1,
                discard_ps=0,
                block_frames=2,
                response_detail="compact",
                orientation=[[1, 2]],
                sampling_tick_ps=1,
                max_interval_ps=2,
                joint_blocks=True,
            )
            timed.pop("extract")
            timed_result = await stream(timed)
            c = 1 / (4 * 0.5 * 0.602214076)
            assert timed_result["ensemble"]["C"]["mol_L"] == pytest.approx(
                [c * (1 / 6 + 1 / 4) / 2]
            )
            assert timed_result["ensemble"]["C"]["time_mean_mol_L"] == pytest.approx(
                [c * (1 / 7 + 2 / 4) / 2]
            )
            assert timed_result["ensemble"]["C"]["time_replica_sem_mol_L"] == pytest.approx(
                [c * (2 / 4 - 1 / 7) / 2]
            )
            assert timed_result["orientation_time_cos_normal"]["replica_sem"] == [0]
            assert timed_result["joint_elapsed"]["joint_occupied_time_fraction"]["mean"] == (
                pytest.approx([(1 / 7 + 0.5) / 2])
            )
            for run in timed_result["replicas"]:
                network = run["hydrogen_network"]["elapsed"]
                assert 0 <= network["mean_edges"] <= 1
                assert network["mean_largest_component"] == pytest.approx(2 * network["mean_edges"])
            rejected = await stream(timed | dict(max_interval_ps=1), expected="error")
            assert rejected is None
            streamed_timing = {
                key: value
                for key, value in timed.items()
                if key not in {"hbonds", "molecules", "joint_blocks"}
            } | dict(detail="density", growing=True, chunk_frames=1)
            streamed = await stream(streamed_timing)
            mixed_grids = await stream(
                streamed_timing
                | dict(
                    hbonds=dict(request["hbonds"]),
                    replicas=[
                        dict(
                            seed=34,
                            paths=irregular[1:],
                            time_grid=dict(sampling_tick_ps=0.5, max_interval_ps=2),
                        )
                    ],
                )
            )
            assert mixed_grids["common_observed_time_range_ps"] == [0, 4]
            assert [
                row["hydrogen_residence"][0]["lag_correlations"]["lag_ps"][-1]
                for row in mixed_grids["replicas"]
            ] == [3, 1.5]
            for key, expected in timed_result["ensemble"]["C"].items():
                assert streamed["ensemble"]["C"][key] == pytest.approx(expected, rel=1e-12)
            unchanged = await stream(streamed_timing | dict(resume_state=streamed["resume_state"]))
            assert [replica["new_frames"] for replica in unchanged["replicas"]] == [0, 0]
            delta = await stream(
                streamed_timing
                | dict(resume_state=unchanged["resume_state"], resume_response="delta")
            )
            assert delta["resume_state_delta"] == {"upsert": {}, "removed_seeds": []}
            assert "resume_state" not in delta
            for run in layered["replicas"]:
                assert run["shell"]["representative"]["atom_indices"] == [0, 1, 2]
            partial = await stream(
                expected="partial",
                args=request
                | dict(
                    isolate_failures=True,
                    replicas=[dict(seed=34, paths=[str(tmp_path / "absent.xtc")])],
                ),
            )
            assert partial["failed_replicas"][0]["seed"] == 34 and "ensemble" not in partial
            recoverable = streamed_timing | dict(
                isolate_failures=True,
                resume_state=unchanged["resume_state"],
                replicas=[dict(seed=34, paths=irregular[1:], expected_last_step=999)],
            )
            previous = await stream(recoverable, expected="partial")
            assert previous["carried_prior_state_seeds"] == [34]
            assert previous["resume_state"]["34"] == unchanged["resume_state"]["34"]
            fixed = await stream(streamed_timing | dict(resume_state=previous["resume_state"]))
            assert [r["recovery"]["decoded_frames"] for r in fixed["replicas"]] == [0, 0]
            initial = await stream(density | {"paths": paths[:1]})
            compact = await stream(request | dict(response_detail="compact"))
            assert compact["ensemble"] == response.structuredContent["result"]["ensemble"]
            assert "time_ps" not in compact["replicas"][0]
            assert compact["replicas"][0]["snapshots"][2]["step"] == 500
            for page in ([0, 1], [2]):
                chunk = await stream(request | dict(response_detail="compact", extract=page))
                for a, b in zip(chunk["replicas"], compact["replicas"], strict=True):
                    assert a["snapshots"] == [b["snapshots"][i] for i in page]
            resumed = await stream(
                density | {"resume_state": initial["resume_state"], "expected_last_step": 500}
            )
            assert resumed["replicas"][0]["new_frames"] == 1
            assert resumed["replicas"][1]["new_frames"] == 0
            assert resumed["ensemble"] == response.structuredContent["result"]["ensemble"]
            resume_args = skill_example(
                "chem-md-real-compute-runbook", "md_analysis_interface", case="replica_state_delta"
            )
            resume_args.update(paths=paths[:2], topology=str(top), replicas=density["replicas"])
            initial_delta = await stream(resume_args | dict(paths=paths[:1]))
            previous_state = initial_delta["resume_state"]
            append = await stream(resume_args | dict(resume_state=previous_state))
            changes = append["resume_state_delta"]
            assert set(changes["upsert"]) == {"23"}
            assert changes["removed_seeds"] == []
            merged = previous_state | changes["upsert"]
            whole = await stream(resume_args | dict(resume_response="full"))
            assert merged == whole["resume_state"]
            assert append["ensemble"] == whole["ensemble"]
            assert len(json.dumps(changes)) < len(json.dumps(whole["resume_state"]))
            from chem_compute_md.trajectory_state import unpack_state

            packed_append = await stream(
                resume_args | dict(resume_state=previous_state, resume_encoding="gzip_base64")
            )
            assert unpack_state(packed_append["resume_state_delta"]["upsert"]) == changes["upsert"]
            corrupted = json.loads(json.dumps(merged))
            corrupted["23"]["mean"][0][0] += 1
            corrupted["99"] = corrupted["34"]
            repaired = await stream(resume_args | dict(resume_state=corrupted))
            repair = repaired["resume_state_delta"]
            assert repair["removed_seeds"] == ["99"]
            assert repair["upsert"] == {"23": whole["resume_state"]["23"]}
            assert repaired["replicas"][0]["rebuilt_corrupt_state"] is True
            assert repaired["replicas"][1]["recovery"]["decoded_frames"] == 0
            single = {k: v for k, v in density.items() if k != "replicas"}
            online = await stream(
                single
                | dict(
                    paths=paths[2:], growing=True, rdf_edges_nm=[0, 0.3, 0.5], orientation=[[1, 2]]
                )
            )
            assert online["pending_bytes"] == 0
            assert online["CN"]["coordination"] == [1, 1]
            rolling = await stream(density | dict(growing=True))
            assert rolling["ensemble"] == resumed["ensemble"]
            paired = dict(
                temperature_k=300,
                topology=str(top),
                distance_pair=[1, 2],
                time_range_ps=[0, 3],
                edges=[0, 0.3, 0.6],
                trajectory_windows=[
                    dict(
                        path=paths[0],
                        continuations=[paths[1]],
                        step_interval=100,
                        expected_last_step=500,
                        center=0.2,
                        k=10,
                    ),
                    dict(path=paths[2], center=0.3, k=10),
                ],
            )
            for duplicate in [False, True]:
                if duplicate:
                    paired["trajectory_windows"][1]["path"] = paths[0]
                wham = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-analysis", tool="md_analysis_bias", arguments=paired),
                )
                if duplicate:
                    assert "reused umbrella trajectory" in str(wham.structuredContent)
                else:
                    assert wham.structuredContent["result"]["probability_mass"] == [1.0, 0.0]
                    assert wham.structuredContent["result"]["sources"][0]["duplicates_removed"] == 2
            colvar = tmp_path / "COLVAR"
            colvar.write_text("#! FIELDS time d metad.rbias\n0 .5 1\n1 1.5 3\n")
            restart = tmp_path / "restart"
            restart.write_text("#! FIELDS time d metad.rbias\n1 1.5 3\n2 2.5 1\n3 1.5 3\n")
            bias = await session.call_tool(
                "chem_compute_call_tool",
                dict(
                    server="md-analysis",
                    tool="md_analysis_bias",
                    arguments=dict(
                        edges=[0, 1, 2],
                        blocks=2,
                        reference_bin=0,
                        period=2,
                        temperature_k=300,
                        colvar=dict(
                            path=str(colvar),
                            continuations=[str(restart)],
                            cv="d",
                            cv_unit="nm",
                            time_unit="ps",
                            energy_unit="kJ/mol",
                            bias="metad.rbias",
                        ),
                    ),
                ),
            )
            assert bias.structuredContent["result"]["pmf_kj_mol"] == pytest.approx([2, 0])
            assert bias.structuredContent["result"]["source"]["duplicates_removed"] == 1
            assert bias.structuredContent["result"]["relative_ci95_kj_mol"][1] == pytest.approx(
                [-2, -2]
            )
            failed_fit = await session.call_tool(
                "chem_compute_call_tool",
                dict(
                    server="md-analysis",
                    tool="md_analysis_bias",
                    arguments=dict(
                        edges=[0, 1, 2],
                        temperature_k=300,
                        windows=[
                            dict(center=0.5, k=300, samples=[0.5] * 999 + [1.5]),
                            dict(center=1.5, k=300, samples=[1.5] * 1000),
                        ],
                    ),
                ),
            )
            assert failed_fit.structuredContent["result"] is None
            assert "WHAM did not converge" in str(failed_fit.structuredContent["error"])
            protocol = dict(
                cv="distance",
                atoms=[1, 2],
                edges=[0, 0.5, 1.0],
                temperature_k=300.0,
                print_stride=10,
                windows=[dict(center=0.25, k=8.0), dict(center=0.75, k=8.0)],
            )
            rendered = await session.call_tool(
                "chem_compute_call_tool",
                dict(
                    server="md-engine",
                    tool="md_engine_plumed_plan",
                    arguments=dict(protocol=protocol),
                ),
            )
            plumed = rendered.structuredContent["result"]
            assert plumed is not None, str(rendered.structuredContent.get("error"))
            assert "ATOMS=2,3" in plumed["windows"][0]["plumed_dat"]
            for row in plumed["analysis_inputs"]["colvar_windows"]:
                window = tmp_path / row["path"]
                window.parent.mkdir()
                samples = (
                    [0.25, 0.25, 0.75, 0.75] if row["center"] < 0.5 else [0.75, 0.75, 0.25, 0.25]
                )
                window.write_text(
                    "#! FIELDS time cv rest.bias\n"
                    + "".join(f"{i} {x} 0.0\n" for i, x in enumerate(samples))
                )
                row["path"] = str(window)
            result = await session.call_tool(
                "chem_compute_call_tool",
                dict(
                    server="md-analysis",
                    tool="md_analysis_bias",
                    arguments=dict(plumed["analysis_inputs"], time_range_ps=[0, 3]),
                ),
            )
            assert result.structuredContent["result"]["probability_mass"] == pytest.approx(
                [0.5, 0.5]
            )
            log = tmp_path / "log.lammps"
            head = "Per MPI rank memory allocation (min/avg/max) = 1 | 1 | 1\nStep Press Temp\n"
            end = "Loop time of 1 on 1 procs for 10 steps with 2 atoms\n"
            log.write_text(
                "units real\n"
                + head
                + "0 1 300\n10 2 300\n"
                + end
                + head
                + "10 2 300\n20 1 300\n"
                + end
            )
            for style in ("real", "metal"):
                energy = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(
                        server="md-analysis",
                        tool="md_analysis_energy_table",
                        arguments=dict(
                            path=str(log),
                            column="Press",
                            lammps_final_step=20,
                            lammps_units=style,
                            continuous_restart=True,
                        ),
                    ),
                )
                if style == "real":
                    runs = energy.structuredContent["result"]["runs"]
                    assert runs[1]["converted"]["last"] == pytest.approx(1.01325)
                else:
                    assert "unit declaration conflicts" in str(energy.structuredContent)
            saved_receipt = tmp_path / "resume-receipt.json"
            saved_receipt.write_text(json.dumps(receipt))

        async with stdio_client(server) as streams, ClientSession(*streams) as session:
            await session.initialize()
            await session.call_tool("chem_compute_list_servers", {})
            discovered = await session.call_tool(
                "chem_compute_list_tools",
                dict(server="md-analysis", detail="full", tool="md_analysis_interface"),
            )
            assert "inputSchema" in discovered.structuredContent["tools"][0]
            reloaded = json.loads(saved_receipt.read_text())
            cross_process = await stream(online_example | dict(resume_state=reloaded))
            assert cross_process["recovery"]["decoded_frames"] == 0
            assert cross_process["joint_elapsed"] == packed["joint_elapsed"]
            assert cross_process["indexed_snapshots"] == packed["indexed_snapshots"]
            rebuilt = await stream(online_example)
            assert rebuilt["recovery"]["decoded_frames"] > 0
            assert rebuilt["joint_elapsed"] == cross_process["joint_elapsed"]
            assert rebuilt["indexed_snapshots"] == cross_process["indexed_snapshots"]
        return schema.structuredContent, response.structuredContent

    schema, reply = asyncio.run(invoke())
    assert schema["tool_count"] == 1
    assert reply["status"] == "ok", str(reply)[:1600]
    result = reply["result"]
    assert result["ensemble"]["C"]["replica_sem_mol_L"] == [0]
    first = result["replicas"][0]
    assert first["hydrogen_dynamics"]["lag_ps"] == [0, 1, 2, 3]
    assert first["hydrogen_bonds"][0]["dynamics"]["events"] == 1
    assert first["hydrogen_bonds"][0]["dynamics"]["left_censored"]
    assert first["hydrogen_bonds"][0]["dynamics"]["longest_observed_span_ps"] == 3
    assert first["hydrogen_bonds"][0]["dynamics"]["occupied_origins"] == [4, 4, 3, 2]
    assert (
        result["hydrogen_dynamics"]["triples"][0]["continuous_survival"][0]["contributing_replicas"]
        == 2
    )
    assert first["duplicates_removed"] == 2
    assert first["C"]["mol_L"] == pytest.approx([0.5 / 0.602214076])
    initial, snap, resumed = first["snapshots"]
    assert resumed["source_frame"] == 3 and resumed["source_path"] == paths[1]
    assert resumed["joined_frame"] == 5 and resumed["step"] == 500
    assert initial["concentration_replica_sem_mol_L"]["C"] == [0]
    assert snap["source_frame"] == 3 and snap["step"] == 300
    assert snap["atom_indices"] == [0, 1, 2]
    assert snap["cell_nm"][2] == pytest.approx([0.1, -2.3, 0])
    assert snap["whole_xyz_nm"][2][0] - snap["whole_xyz_nm"][1][0] == pytest.approx(0.2)
    assert snap["nm_to_angstrom"] == 10
    assert first["molecules"][0]["lab_msd_nm2"] == pytest.approx([0, 0.04, 0.16], abs=1e-6)
