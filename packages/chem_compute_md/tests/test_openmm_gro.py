"""Round trip a triclinic OpenMM checkpoint into a new, not restarted, GRO/TOP run."""

import asyncio
import hashlib
from pathlib import Path

import numpy as np
import pytest
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_md.tests.test_aimd_mcp import _router


def test_final_gro_stdio(tmp_path):
    mm = pytest.importorskip("openmm")
    md = pytest.importorskip("mdtraj")
    ase = pytest.importorskip("ase")
    from ase.io import read
    from openmm import app, unit

    args = skill_example("chem-md-real-compute-runbook", "md_engine_openmm_run", case="final_gro")
    for key in ("coordinate", "topology", "output_dir"):
        args[key] = str(tmp_path / args[key])
    gro = Path(args["coordinate"])
    top = Path(args["topology"])
    gro.write_text(
        "test\n3\n"
        "    1ARG     AR   29   0.100   0.100   0.100  1.2345  0.0000  0.0000\n"
        "    2ARG     AR   30   0.900   0.900   0.900  0.0000  0.0000  0.0000\n"
        "    3ARG     AR   31   1.500   1.500   1.500  0.0000  0.0000  0.0000\n"
        " 2.3 2.4 2.5 0 0 0.21 0 -0.27 0.33\n"
    )
    top.write_text(
        "[ defaults ]\n1 2 yes 0.5 0.5\n[ atomtypes ]\nAR 39.95 0.0 A 0.34 0.99\n"
        "[ moleculetype ]\nARG 1\n[ atoms ]\n1 AR 1 ARG AR 1 0 39.95\n"
        "[ system ]\nArgon test\n[ molecules ]\nARG 3\n"
    )

    async def invoke():
        async with _router(tmp_path) as client:
            await client.call_tool("chem_compute_list_servers", {"compact": True})
            target = dict(server="md-engine", tool="md_engine_openmm_run")
            schema = await client.call_tool("chem_compute_list_tools", dict(target, detail="full"))
            fields = schema.structuredContent["tools"][0]["inputSchema"]["properties"]
            assert fields["export_final_gro"]["default"] is False

            async def engine(**updates):
                reply = await client.call_tool(
                    "chem_compute_call_tool", dict(target, arguments=args | updates)
                )
                payload = reply.structuredContent
                assert payload.get("result"), payload
                return payload["result"]

            planned = await engine(execute=False)
            assert "not used" in planned["initial_velocities"]
            assert not Path(args["output_dir"]).exists()
            started = await engine(max_segments=1)
            assert started["status"] == "partial"
            assert "final_gro" not in started["replicas"][0]
            done = await engine()
            assert done["status"] == "ok", done
            run = done["replicas"][0]
            assert "final_frame" not in run and run["reused_segments"] == 1
            export = run["final_gro"]
            path = Path(export["path"])
            assert export["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
            assert export["step"] == 24 and export["time_ps"] == pytest.approx(0.024)
            assert export["velocity_unit"] == "nm/ps"
            assert "half-step" in export["velocity_convention"]
            assert export["source_checkpoint_sha256"] == run["segments"][-1]["files"]["state.chk"]
            assert [x[:20] for x in gro.read_text().splitlines()[2:-1]] == [
                x[:20] for x in path.read_text().splitlines()[2:-1]
            ]
            preview = await engine(
                execute=False, output_dir=str(tmp_path / "new"), **export["structure_inputs"]
            )
            assert preview["topology"]["coordinate_sha256"] == export["sha256"]
            assert preview["topology"]["topology_sources"] == done["topology_sources"]
            assert not preview["execution_performed"]
            replay = await engine()
            assert replay["replicas"][0]["final_gro"]["reused"]
            assert not replay["files_written"] and not replay["execution_performed"]
            # A derived-file conflict must not rewrite the file or restart production.
            original = path.read_bytes()
            path.write_bytes(b"unrelated")
            blocked = await engine()
            assert blocked["status"] == "partial"
            assert blocked["execution_completed"] and not blocked["execution_performed"]
            assert blocked["replicas"][0]["final_gro"]["status"] == "blocked"
            assert path.read_bytes() == b"unrelated"
            path.write_bytes(original)
            return run, preview["topology"]["cell_nm"]

    run, cell = asyncio.run(invoke())
    path = run["final_gro"]["path"]
    # Load the committed checkpoint independently, not the in-memory exporter state.
    vectors = app.GromacsGroFile(str(gro)).getPeriodicBoxVectors()
    parsed = app.GromacsTopFile(str(top), periodicBoxVectors=vectors)
    system = parsed.createSystem(
        rigidWater=False, nonbondedMethod=app.CutoffPeriodic, nonbondedCutoff=0.8
    )
    system.addForce(mm.MonteCarloBarostat(1, 300, 2))
    sim = app.Simulation(
        parsed.topology,
        system,
        mm.LangevinMiddleIntegrator(300, 1, 0.001),
        mm.Platform.getPlatformByName("Reference"),
    )
    sim.loadCheckpoint(run["segments"][-1]["checkpoint_path"])
    state = sim.context.getState(positions=True, velocities=True)
    xyz = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    v = state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond)
    box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
    assert np.linalg.norm(v) > 0.01
    atoms = read(path, format="gromacs")
    np.testing.assert_allclose(atoms.positions / 10, xyz, atol=0.000501, rtol=0)
    np.testing.assert_allclose(
        atoms.get_velocities() * ase.units.fs * 100, v, atol=0.000051, rtol=0
    )
    np.testing.assert_allclose(cell, box, atol=1e-12, rtol=0)
    frame = md.load(path)
    np.testing.assert_allclose(frame.unitcell_vectors[0], box, atol=1e-6)
    np.testing.assert_allclose(frame.xyz[0], xyz, atol=0.000501)


def test_multiframe_gro_never_starts_and_old_checkpoints_are_read_only(tmp_path, monkeypatch):
    pytest.importorskip("openmm")
    md = pytest.importorskip("mdtraj")
    from openmm import app, unit
    from packages.chem_compute_md.tests.test_openmm_msd import ENGINE, _inputs

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    monkeypatch.setenv("OPENMM_CPU_THREADS", "1")
    from mcp_router_call import chem_compute_call_tool

    args = _inputs(tmp_path) | dict(seeds=[11], max_segments=2)
    source = Path(args["coordinate"])
    output = Path(args["output_dir"])
    first = source.read_text()
    source.write_text(first + first.replace("   0.500", "   0.600").replace(" 2 2 2", " 3 3 3"))

    def engine(**updates):
        reply = chem_compute_call_tool(
            dict(server="md-engine", tool=ENGINE, arguments=args | updates)
        )
        return reply["result"]

    for params in (dict(execute=False), dict(execute=True), dict(export_final_gro=True)):
        reply = engine(**params)
        assert reply["status"] == "BLOCK" and "found 2 frames" in reply["diagnostic"]
        assert not output.exists()
    selected = tmp_path / "second.gro"
    md.load(str(source))[1].save_gro(str(selected))
    preview = engine(execute=False, coordinate=str(selected))
    assert preview["status"] == "planned"
    np.testing.assert_allclose(preview["topology"]["cell_nm"], 3 * np.eye(3))
    parsed = app.GromacsGroFile(str(selected))
    assert parsed.getPositions()[0][2].value_in_unit(unit.nanometer) == pytest.approx(0.6)

    # Recreate the historical behavior: the GRO loader still has both
    # frames, but the preparer did not inspect their count.
    with monkeypatch.context() as legacy:
        legacy.setattr(app.GromacsGroFile, "getNumFrames", lambda self: 1)
        old = engine()
    assert old["status"] == "ok", str(old)[:350]

    def snapshot():
        return {p: p.stat().st_mtime_ns for p in output.rglob("*")}

    before = snapshot()
    replay = engine(max_segments=0)
    assert replay["status"] == "ok" and replay["verification_only"]
    assert not replay["execution_performed"] and not replay["files_written"]
    assert replay["legacy_gro_input"]["frame_count"] == 2
    assert replay["legacy_gro_input"]["coordinate_frame_zero_based"] == 0
    assert replay["legacy_gro_input"]["cell_frame_zero_based"] == 0
    assert replay["thermo_inputs"] == old["thermo_inputs"]
    assert engine()["status"] == "BLOCK"
    assert snapshot() == before


def test_unicode_trr_matches_ascii_coordinate_records(tmp_path):
    md = pytest.importorskip("mdtraj")
    pytest.importorskip("MDAnalysis")
    from chem_compute_md.openmm_run import _trr_writer

    xyz = np.random.default_rng(23).random((5, 6, 3)).astype("f")
    steps = np.arange(5, dtype=np.int32) * 3 + 21
    times = (steps * 0.001).astype("f")
    cells = np.tile(
        np.array([[2.3, 0, 0], [0.21, 2.4, 0], [-0.27, 0.33, 2.5]], dtype="f"), (5, 1, 1)
    )
    cells[:, 2, 2] += times
    ascii_path, localized = tmp_path / "plain.trr", tmp_path / "轨迹.trr"
    for path in (ascii_path, localized):
        with _trr_writer(md, path) as write:
            for batch in (slice(0, 3), slice(3, None)):
                write(xyz[batch], time=times[batch], step=steps[batch], box=cells[batch])
    assert localized.read_bytes() == ascii_path.read_bytes()
