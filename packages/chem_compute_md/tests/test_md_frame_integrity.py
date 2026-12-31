"""End-to-end frame identity, restart boundaries and unit checks."""

import asyncio
from itertools import product

import numpy as np
import pytest
from chem_compute_md.interface import _vectors, analyze_segments
from chem_compute_md.trajectory_sources import colvar_data
from packages.chem_compute_core.tests._mcp_test_helpers import (
    router_stdio_parameters,
    skill_example,
)

SKILL = "chem-md-real-compute-runbook"


def test_skew_minimum_image_independent_of_chunking_and_lattice_basis():
    cell = np.array([[2.0, 0, 0], [1.8, 0.4, 0], [0, 0, 2.0]])
    direct = np.array([0.75, 0, 0])
    shifts = np.array(list(product(range(-4, 5), repeat=3))) @ cell
    candidates = direct + shifts
    expected = candidates[np.argmin(np.linalg.norm(candidates, axis=1))]
    assert expected == pytest.approx([0.55, 0.4, 0])
    assert _vectors(direct, cell) == pytest.approx(expected)
    # Another vector in the same frame previously changed the chosen image.
    assert _vectors(np.stack([direct, [0, 0, 1]]), cell)[0] == pytest.approx(expected)
    cells = np.stack([cell, cell, cell * 2])
    assert _vectors(np.stack([direct, direct, direct * 2]), cells) == pytest.approx(
        np.stack([expected, expected, expected * 2])
    )
    many = np.tile(direct, (9000, 1))
    assert _vectors(many, np.broadcast_to(cell, (len(many), 3, 3))) == pytest.approx(
        np.tile(expected, (len(many), 1))
    )


def test_skew_aimd_contact_distance_respects_nonperiodic_axes():
    from chem_compute_md.aimd_sampling_interface import _distances

    cell = np.array([[10, 0, 0], [9, 2, 0], [0, 0, 15]])
    positions = np.array([[0, 0, 0], [3.75, 0, 0]])
    for pbc, expected in (
        ((True, True, True), np.hypot(2.75, 2)),
        ((True, True, False), np.hypot(2.75, 2)),
        ((True, False, False), 3.75),
    ):
        distances = dict(_distances(positions, cell, pbc, np.array([0]), np.array([1])))
        assert distances[0][0] == pytest.approx(expected)


@pytest.mark.parametrize(
    "case", ["persistent-contact-change", "interfacial-displacement", "ipi-centroid"]
)
def test_skew_aimd_observations_stdio(tmp_path, case):
    from ase.cell import Cell
    from ase.io import read
    from packages.chem_compute_md.tests.test_aimd_ipi_mcp import _bead
    from packages.chem_compute_md.tests.test_aimd_mcp import TOOL, _call, _ok, _router
    from packages.chem_compute_md.tests.test_aimd_pwscf_mcp import _discover, _example

    project = tmp_path.resolve()
    cell = [[10, 0, 0], [9, 2, 0], [0, 0, 15]]
    payload = skill_example(SKILL, TOOL, case=case)
    payload["project_root"] = str(project)
    request = payload["request"]
    options = request["options"]

    async def invoke():
        async with _router(project) as client:
            assert TOOL in await _discover(client)
            if case == "ipi-centroid":
                for i, (x, y) in enumerate(((0, 0), (9.9, 1.1))):
                    (project / request["bead_paths"][i]).write_text(
                        _bead(1, i, x, y=y, cellpar=Cell(cell).cellpar())
                    )
                options.update(last_step=1, max_link_distance_angstrom=1.11)
                payload["execute"] = True
                request["destination"] = "centroids"
                result = _ok(await _example(client, payload))
                assert result["frame_count"] == 1, result
                center = read(project / "centroids/centroids.extxyz")
                assert center.positions[0] == pytest.approx([-0.05, 0.55, 0], abs=1e-5)
                return
            if case == "persistent-contact-change":
                options["pair_event"].update(enter_angstrom=3.5, leave_angstrom=5.5)
                frames = ["O 0 0 6\nH 0 0 7"] + ["O 3.75 0 0\nH 3.75 0 1"] * 2
            else:
                options.update(last_step=1, max_displacement_angstrom=1.11)
                frames = ["O 0 0 3\nH 0 0 4", "O 9.9 1.1 3\nH 9.9 1.1 4"]
            path = project / "observations.xyz"
            path.write_text(
                "".join(
                    f"3\ni={i}, time={i}\nPt 0 0 0\n{frame}\n" for i, frame in enumerate(frames)
                )
            )
            segment = dict(
                format="cp2k_xyz",
                path=path.name,
                expected_last_step=len(frames) - 1,
                fixed_cell_angstrom=cell,
                source_kind="synthetic",
            )
            _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    execute=True,
                    store_path=request["store_path"],
                    segments=[segment],
                )
            )
            observed = _ok(await _example(client, payload))
            if case == "persistent-contact-change":
                assert observed["event_page"]["count"] == 1
                event = observed["event_page"]["items"][0]
                assert event["distance_angstrom"] == pytest.approx(np.hypot(2.75, 2))
                assert event["second_atom_image_shift"] == [-1, 1, 0]
            else:
                assert observed["contiguous_intervals"] == 1, observed
                molecule = observed["blocks"][0]["molecules"]["water-fragment"]
                assert molecule["center_of_mass_vector_angstrom"] == pytest.approx([-0.1, 1.1, 0])

    asyncio.run(invoke())


def _frames():
    from ase import Atoms

    return [
        Atoms(
            "AuCN",
            positions=[[0, 0, 0], [(7.5 * i) % 20, 0, 2], [(1 + 7.5 * i) % 20, 0, 3]],
            cell=[[20, 0, 0], [18, 4, 0], [0, 0, 20]],
            pbc=True,
            info={"aimd_step": 10 + 2 * i, "aimd_time_fs": 2 * i},
        )
        for i in range(4)
    ]


@pytest.mark.parametrize(
    "change",
    [
        {"aimd_step": 14},
        {"aimd_step": 12.5},
        {"aimd_time_fs": 0.002},
        {"aimd_time_fs": True},
        {},
        {"aimd_step": 12},
    ],
)
def test_embedded_clock_checked_before_discard_and_stride(tmp_path, change):
    from ase.io import write

    path = tmp_path / "CN@Au.extxyz"
    frames = _frames() + _frames()
    for i, frame in enumerate(frames):
        frame.info.update(aimd_step=10 + 2 * i, aimd_time_fs=2 * i)
    frames[1].info = change
    write(path, frames)
    args = skill_example(SKILL, "md_analysis_interface", case="aimd_literal")
    args.update(
        paths=[str(path)],
        topology=str(path),
        expected_last_step=24,
        discard_ps=0.004,
        stride=2,
        block_frames=1,
        joint_blocks=False,
    )
    with pytest.raises(ValueError, match="frame 1"):
        analyze_segments(**args)


@pytest.mark.parametrize(("unit", "step"), [("fs", "350"), ("ns", "0.00035")])
def test_decimal_colvar_time_limits(tmp_path, unit, step):
    from decimal import Decimal

    src = tmp_path / "COLVAR"
    src.write_text(
        "#! FIELDS time phi metad.rbias\n"
        + "".join(f"{Decimal(step) * i} {i} 0\n" for i in range(5))
    )
    spec = dict(path=str(src), cv="phi", bias="metad.rbias", time_unit=unit, energy_unit="kJ/mol")
    assert colvar_data(spec, [0.35, 1.05])[0]["samples"] == [1, 2, 3]
    assert colvar_data(spec, [0, 0.7])[0]["samples"] == [0, 1, 2]
    assert colvar_data(spec, [0.3500001, 1.05])[0]["samples"] == [2, 3]
    with pytest.raises(ValueError, match="requested time range"):
        colvar_data(spec, [0, 1.4000001])


def test_umbrella_sources_remain_bound_through_distance_analysis(tmp_path, monkeypatch):
    md = pytest.importorskip("mdtraj")
    from chem_compute_md.trajectory_sources import distance_windows

    from chem_compute_md import trajectory_stream

    top = tmp_path / "pair.gro"
    top.write_text(
        "pair\n2\n    1ARG     AR    1   0.100   0.100   0.100\n"
        "    2ARG     AR    2   1.700   0.100   0.100\n 2 2 2\n"
    )
    trr = tmp_path / "distance.trr"
    with md.open(str(trr), "w") as output:
        output.write(
            np.array([[[0, 0, 0], [1.6, 0, 0]]] * 4),
            box=np.tile(2 * np.eye(3), (4, 1, 1)),
            time=np.arange(4.0),
            step=np.arange(4, dtype=np.int32),
        )
    read = trajectory_stream.blocks

    def replace_after_read(*args, **kwargs):
        yield from read(*args, **kwargs)
        top.write_text(top.read_text().replace("pair", "changed"))

    monkeypatch.setattr(trajectory_stream, "blocks", replace_after_read)
    window = dict(path=str(trr), center=0.4, k=100)
    with pytest.raises(ValueError, match="umbrella source changed"):
        distance_windows([window], str(top), [0, 1], [0, 3])


def test_openmm_dcd_partial_frame_stdio(tmp_path):
    app = pytest.importorskip("openmm.app")
    pytest.importorskip("MDAnalysis")
    from mcp.client.stdio import stdio_client

    from mcp import ClientSession

    async def invoke():
        server = router_stdio_parameters(tmp_path)
        tool = "md_analysis_interface"
        async with stdio_client(server) as streams, ClientSession(*streams) as session:
            await session.initialize()
            await session.call_tool("chem_compute_list_servers", {})
            schema = await session.call_tool(
                "chem_compute_list_tools", dict(server="md-analysis", tool=tool, detail="input")
            )
            assert schema.structuredContent["tool_count"] == 1
            req = skill_example(SKILL, tool, case="openmm_dcd")

            async def call():
                response = await session.call_tool(
                    "chem_compute_call_tool", dict(server="md-analysis", tool=tool, arguments=req)
                )
                return response.structuredContent

            gro = tmp_path / req["topology"]
            gro.write_text(
                "AuCN\n3\n    1AU      AU    1   0.100   0.100   0.100\n"
                "    2C        C    2   1.700   0.100   0.200\n"
                "    3N        N    3   1.700   0.100   0.300\n 2 2 2\n"
            )
            top = app.Topology()
            residue = top.addResidue("FIX", top.addChain())
            for symbol in ("Au", "C", "N"):
                top.addAtom(symbol, app.Element.getBySymbol(symbol), residue)
            top.setPeriodicBoxVectors(2 * np.eye(3))
            path = tmp_path / req["paths"][0]
            with path.open("wb") as stream:
                dcd = app.DCDFile(stream, top, 0.001, firstStep=2, interval=2)
                for i in range(6):
                    dcd.writeModel([[0.1, 0.1, 0.1], [1.7 + i * 0.1, 0.1, 0.2], [1.7, 0.1, 0.3]])
            result = (await call())["result"]
            assert result["time_ps"] == pytest.approx(np.arange(22, 33, 2) * 0.001)
            full = path.read_bytes()
            del req["expected_last_step"]
            req["block_frames"] = 1
            for damaged in (full[:-8], full[:-116], full + b"x"):
                path.write_bytes(damaged)
                failure = await call()
                assert failure["status"] == "error" and "DCD" in str(failure["error"])
            path.write_bytes(full)
            assert (await call())["result"]["frames"] == 6

    asyncio.run(invoke())


def test_interface_and_metadynamics_frame_contract_stdio(tmp_path):
    import gzip

    from ase.io import write
    from mcp.client.stdio import stdio_client

    from mcp import ClientSession

    async def invoke():
        server = router_stdio_parameters(tmp_path)
        async with stdio_client(server) as streams, ClientSession(*streams) as session:
            await session.initialize()
            await session.call_tool("chem_compute_list_servers", {})

            async def call(name, args, error=None):
                response = await session.call_tool(
                    "chem_compute_call_tool", dict(server="md-analysis", tool=name, arguments=args)
                )
                body = response.structuredContent
                if error:
                    assert body["status"] == "error" and error in str(body["error"]), body
                    return
                assert body["result"] is not None, body
                assert body["stage_response"]["scientific_qualification_passed"] is False
                return body["result"]

            interface = "md_analysis_interface"
            bias = "md_analysis_bias"
            for name in (interface, bias):
                schema = await session.call_tool(
                    "chem_compute_list_tools", dict(server="md-analysis", tool=name, detail="input")
                )
                assert schema.structuredContent["tool_count"] == 1
            args = skill_example(SKILL, interface, case="aimd_literal")
            path = tmp_path / args["paths"][0]
            frames = _frames()
            frames[1].info["aimd_step"] = 14
            write(path, frames)
            await call(interface, args, "aimd_step")
            write(path, _frames())
            result = await call(interface, args)
            assert result["frame_clock_fields"] == ["aimd_step", "aimd_time_fs"]
            assert result["mobile_msd_nm2"] == pytest.approx([i**2 * 0.4625 for i in range(4)])
            assert result["snapshots"][0]["step"] == 14
            assert result["snapshots"][0]["time_ps"] == pytest.approx(0.004)
            assert result["snapshots"][0]["cell_nm"][1] == pytest.approx([1.8, 0.4, 0])
            # Preserve OpenMM terminal-export labels through ExtXYZ joins.
            # Four unrelated terminal frames must not acquire a new clock.
            exported = _frames()
            for i, frame in enumerate(exported):
                frame.info = dict(md_step=10, md_time_ps=0.0, seed=11 if i % 2 == 0 else 19)
            write(path, exported)
            await call(interface, args, "md_step at frame 1")
            for i, frame in enumerate(exported):
                frame.info.update(md_step=10 + 2 * i, md_time_ps=0.002 * i)
            write(path, exported)
            await call(interface, args, "MD seed at frame 1")
            for frame in exported:
                frame.info["seed"] = 11
            exported[1].info["md_time_ps"] = 2
            write(path, exported)
            await call(interface, args, "md_time_ps at frame 1")
            exported[1].info["md_time_ps"] = 0.002
            write(path, exported)
            await call(interface, args | dict(seed=19), "MD seed at frame 0")
            checked = await call(interface, args)
            assert checked["frame_clock_fields"] == ["md_step", "md_time_ps", "seed"]
            assert checked["seed"] == checked["snapshots"][0]["seed"] == 11
            assert checked["mobile_msd_nm2"] == result["mobile_msd_nm2"]
            xdatcar = tmp_path / "XDATCAR.CN@Au"
            args["paths"] = [xdatcar.name]
            write(xdatcar, _frames(), format="vasp-xdatcar")
            original = xdatcar.read_text()
            marker = "Direct configuration="
            lines = original.splitlines(keepends=True)

            def renumber(numbers):
                seq = iter(numbers)
                xdatcar.write_text(
                    "".join(
                        f"{marker}{next(seq):6d}\n" if marker in line else line for line in lines
                    )
                )

            for broken in ([1, 3, 3, 4], [1, 2, 4, 5], [1, 2, 1, 2]):
                renumber(broken)
                await call(interface, args, "XDATCAR")
            for numbers in ([1, 2, 3, 4], [10, 12, 14, 16]):
                renumber(numbers)
                verified = await call(interface, args)
                assert verified["xdatcar_markers"] == dict(
                    first=numbers[0], last=numbers[-1], interval=numbers[1] - numbers[0]
                )
                assert verified["snapshots"][0]["step"] == 14
                assert verified["mobile_msd_nm2"] == pytest.approx(result["mobile_msd_nm2"])
            compressed = tmp_path / "XDATCAR.gz"
            compressed.write_bytes(gzip.compress(xdatcar.read_bytes()))
            packed = await call(interface, args | dict(paths=[compressed.name]))
            assert packed["xdatcar_markers"] == verified["xdatcar_markers"]
            xdatcar.write_text(original + "Direct configuration=5\n")
            await call(interface, args, "XDATCAR")
            req = skill_example(SKILL, bias, case="periodic_reweight_resume")
            req["time_range_ps"] = [0, 0.7]
            req["colvar"]["time_unit"] = "fs"
            header = "#! FIELDS time phi metad.rbias\n"
            (tmp_path / req["colvar"]["path"]).write_text(header + "0 -90 0\n350 90 0\n")
            next_file = tmp_path / "next.colvar"
            req["colvar"]["continuations"] = [str(next_file)]
            next_file.write_text(header + "1050 -90 0\n1400 90 0\n")
            await call(bias, req, "gap")
            next_file.write_text(header + "350 450 0\n700 -90 0\n1050 90 0\n")
            weights = await call(bias, req)
            assert weights["source"]["duplicates_removed"] == 1
            assert weights["source"]["samples"] == 3
            assert weights["probability_mass"] == pytest.approx([2 / 3, 1 / 3])
            req.update(
                colvar_segment_state=weights["colvar_segment_state"], time_range_ps=[0, 1.05]
            )
            refreshed = await call(bias, req)
            assert refreshed["source"]["reused_segments"] == 2
            assert refreshed["probability_mass"] == pytest.approx([0.5, 0.5])

    asyncio.run(invoke())


def test_mlmd_producer_checkpoint_to_interface_segments(tmp_path):
    from ase.calculators.lj import LennardJones
    from chem_compute_ml.mlp_dynamics import (
        DynamicsRequest,
        _run_segment,
        trajectory_segment_extxyz,
    )
    from mcp.client.stdio import stdio_client

    from mcp import ClientSession

    name = "md_analysis_interface"
    args = skill_example(SKILL, name, case="mlmd_continuation")
    paths = [tmp_path / path for path in args["paths"]]
    # Use the production integrator and exporter, with a tiny synthetic
    # calculator instead of model weights. The checkpoint is off the save grid.
    request = DynamicsRequest(
        trajectory_id="surface-md", parent_id="surface", ensemble="nve",
        geometry=dict(
            species=["Au", "C", "N"],
            positions_angstrom=[[0, 0, 0], [0, 0, 2], [1.5, 0, 2]],
            cell_angstrom=np.diag([10, 10, 10]).tolist(), pbc=[True] * 3,
        ),
        timestep_fs=0.25, seed=17, fixed_indices=[0], initial_temperature_k=30,
        sample_stride=2, max_active_force_ev_per_angstrom=10,
        max_step_displacement_angstrom=0.2, max_temperature_k=4000,
        max_nve_drift_ev_per_mobile_atom=0.01,
    )

    def integrate(steps, previous):
        result = _run_segment(
            request, LennardJones(epsilon=0.005), "a" * 64, {"ase": "fixture"},
            ("synthetic",), steps, previous.get("checkpoint"), previous.get("checkpoint_sha256"), 0,
        )
        assert result["status"] == "ok"
        return result

    first = integrate(7, {})
    second = integrate(7, first)
    paths[0].write_text(trajectory_segment_extxyz(first))
    paths[1].write_text(trajectory_segment_extxyz(second))
    single = tmp_path / "complete.extxyz"
    single.write_text(trajectory_segment_extxyz(integrate(14, {})))

    async def invoke():
        server = router_stdio_parameters(tmp_path)
        async with stdio_client(server) as streams, ClientSession(*streams) as session:
            await session.initialize()
            await session.call_tool("chem_compute_list_servers", {"compact": True})
            schema = await session.call_tool(
                "chem_compute_list_tools", dict(server="md-analysis", tool=name, detail="input")
            )
            assert "time_fs" in str(schema.structuredContent)

            async def run(error=None, **changes):
                response = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-analysis", tool=name, arguments=args | changes),
                )
                body = response.structuredContent
                if error:
                    assert body["status"] == "error" and error in str(body["error"]), body
                    return
                assert body["status"] == "ok", body
                return body["result"]

            await run(
                "time_fs at frame 1", paths=[single.name],
                aimd=args["aimd"] | {"frame_interval_fs": 500},
            )
            joined = await run()
            whole = await run(paths=[single.name])
            assert joined["sampled_geometry_sha256"] == whole["sampled_geometry_sha256"]
            assert joined["time_ps"] == pytest.approx(np.arange(2, 8) * 0.0005)
            assert joined["frame_clock_fields"] == ["md_step", "time_fs"]
            assert joined["mlmd"]["segment_start_frames"] == [0, 4]
            assert joined["mlmd"]["checkpoint_chain_verified"] is False
            assert len(joined["joint_blocks"]["segments"]) == 2
            assert len(joined["joint_blocks"]["blocks"]) == 3
            for snap, local in zip(joined["snapshots"], (0, 3), strict=True):
                assert snap["source_path"].endswith(paths[1].name)
                assert snap["source_frame"] == local
                assert snap["joined_frame"] == local + 4
                assert snap["step"] == (local + 4) * 2

            await run("md_step at frame 4", paths=[paths[0].name] * 2)
            original = paths[1].read_text()
            for before, after, error in (
                ("a" * 64, "b" * 64, "inconsistent MLMD"),
                ("trajectory_id=surface-md", "trajectory_id=other", "inconsistent MLMD"),
                ("parent_id=surface", "parent_id=other", "inconsistent MLMD"),
                ("time_fs=2.0", "time_fs=0.0", "time_fs at frame 4"),
                ("md_step=8", "md_step=10", "md_step at frame 4"),
                ("mlp_energy_ev=", "other_energy=", "labeled MLMD"),
            ):
                assert before in original
                paths[1].write_text(original.replace(before, after))
                await run(error)

    asyncio.run(invoke())
