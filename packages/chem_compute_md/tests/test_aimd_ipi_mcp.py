"""Native-layout bead replay through the source MCP and ASE readback."""

import asyncio

import numpy as np
import pytest
from ase import units
from ase.cell import Cell
from ase.io import read
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_md.tests.test_aimd_mcp import TOOL, _call, _ok, _router
from packages.chem_compute_md.tests.test_aimd_pwscf_mcp import _discover, _example


def _bead(
    step,
    bead,
    x,
    *,
    y=0,
    cellpar=(10, 10, 10, 90, 90, 90),
    unit="angstrom",
    symbol="H",
):
    factor = units.Bohr if unit == "atomic_unit" else 1
    return (
        f"1\n# CELL(abcABC): "
        f"{' '.join(f'{value / factor:10.5f}' for value in cellpar[:3])} "
        f"{' '.join(f'{value:10.5f}' for value in cellpar[3:])} "
        f"Step: {step:10d} Bead: {bead:5d} positions{{{unit}}}  cell{{{unit}}}\n"
        f"{symbol:>8} {x / factor:12.5e} {y / factor:12.5e} 0\n"
    )


def test_ipi_centroid_mixed_units_truncated_tail_and_complete_readback(tmp_path):
    project = tmp_path.resolve()
    bead0 = project / "positions_0.xyz"
    bead1 = project / "positions_1.xyz"
    initial = _bead(1, 1, 0.5, unit="atomic_unit")
    end = _bead(7, 1, 2.5)
    bead0.write_text(_bead(1, 0, 9.5) + _bead(3, 0, 1) + _bead(7, 0, 1.5))
    bead1.write_text(initial + end.rsplit("\n", 2)[0] + "\n")
    payload = skill_example("chem-md-real-compute-runbook", TOOL, case="ipi-centroid")
    payload["project_root"] = str(project)
    request = payload["request"]

    async def run():
        async with _router(project) as client:
            schemas = await _discover(client)
            assert schemas[TOOL]["$defs"]["RingPolymer"]["properties"]["bead_paths"]["minItems"] == 2
            partial = (await _example(client, payload))["result"]
            assert partial["status"] == "partial" and partial["frame_count"] == 1
            assert partial["rejected_steps"] == {"all_beads_missing": 1, "missing_beads": 2}
            assert partial["truncated_bead_tails"] == [1]
            assert partial["missing_examples"][0] == {"step": 3, "bead_indices": [1]}
            assert not partial["files_written"]

            bead1.write_text(initial + _bead(3, 0, 2) + _bead(5, 1, 2) + end)
            blocked = (await _example(client, payload))["result"]
            assert blocked["error"]["code"] == "ipi_invalid_bead_frame"
            bead1.write_text(initial + _bead(1, 1, 2) + end)
            blocked = (await _example(client, payload))["result"]
            assert blocked["error"]["code"] == "ipi_invalid_bead_frame"

            bead1.write_text(initial + _bead(3, 1, 2) + _bead(5, 1, 2) + end)
            bead0.write_text(_bead(1, 0, 9.5) + _bead(3, 0, 1) + _bead(5, 0, 1) + _bead(7, 0, 1.5))
            request["destination"] = "centroids"
            denied = (await _example(client, payload))["result"]
            assert "execute_true" in denied["message"]
            payload["execute"] = True
            result = (await _example(client, payload))["result"]
            assert result["status"] == "ok" and result["files_written"]
            assert result["frame_count"] == 4 and result["manifest_sha256"]
            frames = read(project / "centroids/centroids.extxyz", index=":")
            assert [frame.info["aimd_time_fs"] for frame in frames] == [0, 1, 2, 3]
            assert [frame.positions[0, 0] for frame in frames] == pytest.approx([10, 1.5, 1.5, 2], abs=2e-5)
            request["destination"] = None
            request["options"]["first_step"] = 3
            request["options"]["last_step"] = 3
            payload["execute"] = False
            windowed = _ok(await _example(client, payload))
            assert windowed["frame_count"] == 1
            assert windowed["first"]["step"] == 3
            assert windowed["decoded_bead_frames"] == [1, 1]
            assert windowed["source_artifacts"] == result["source_artifacts"]
            assert all(frame.calc is None for frame in frames)
            request["destination"] = "centroids"
            payload["execute"] = True
            assert (await _example(client, payload))["result"]["blockers"] == ["destination_already_exists"]

    asyncio.run(run())


def test_ipi_winding_cell_mismatch_and_atom_identity_are_isolated(tmp_path):
    project = tmp_path.resolve()
    names = [f"bead-{bead}.xyz" for bead in range(5)]
    for bead, name in enumerate(names):
        mismatch = _bead(2, bead, 0).replace("10.00000", "11.00000", 1) if bead == 0 else _bead(2, bead, 0)
        (project / name).write_text(
            _bead(1, bead, 2 * bead)
            + mismatch
            + _bead(3, bead, 0, symbol="O" if bead == 0 else "H")
            + _bead(4, bead, (9 + bead / 2) % 10)
            + _bead(5, bead, 0, symbol="O")
        )
    options = dict(first_saved_step=1, first_time_fs=0, timestep_fs=0.5, max_link_distance_angstrom=2.2)

    async def run():
        async with _router(project) as client:
            await _discover(client)
            reply = await _call(
                client, project, "ipi_centroid", execute=True,
                bead_paths=names, options=options, destination="centroids",
            )
            result = reply["result"]
            assert result["rejected_steps"] == {
                "periodic_ring_does_not_close": 1,
                "bead_geometry_mismatch": 2,
                "trajectory_atom_order_changed": 1,
            }
            frame = read(project / "centroids/centroids.extxyz")
            assert frame.info["aimd_step"] == 4
            assert frame.positions[0, 0] == pytest.approx(10)

    asyncio.run(run())


def test_ipi_centroid_uses_ase_minimum_image_for_triclinic_boundary(tmp_path):
    project = tmp_path.resolve()
    cellpar = (9, 10, 11, 83, 77, 68)
    cell = np.asarray(Cell.fromcellpar(cellpar).array)
    fractions = (0.95, 0, 0.05, 0.98)
    for bead, fraction in enumerate(fractions):
        position = fraction * cell[1]
        (project / f"bead-{bead}.xyz").write_text(
            _bead(
                2,
                bead,
                position[0],
                y=position[1],
                cellpar=cellpar,
            )
        )

    async def run():
        async with _router(project) as client:
            await _discover(client)
            result = _ok(
                await _call(
                    client,
                    project,
                    "ipi_centroid",
                    execute=True,
                    bead_paths=[f"bead-{bead}.xyz" for bead in range(4)],
                    options=dict(
                        first_saved_step=2,
                        first_time_fs=0,
                        timestep_fs=0.5,
                        max_link_distance_angstrom=1,
                    ),
                    destination="triclinic-centroid",
                )
            )
            assert result["status"] == "ok"
            centroid = read(project / "triclinic-centroid/centroids.extxyz")
            # Four consecutive images are 0.95, 1.00, 1.05 and 0.98 times b.
            assert centroid.positions[0] == pytest.approx(0.995 * cell[1], abs=2e-5)

    asyncio.run(run())


def test_ipi_long_stream_decodes_only_the_requested_centroid_window(tmp_path):
    project = tmp_path.resolve()
    bead_paths = [project / f"long-{bead}.xyz" for bead in range(2)]
    frame_count = 2000
    for bead, path in enumerate(bead_paths):
        path.write_text("".join(_bead(step, bead, 1 + bead) for step in range(frame_count)))
    payload = skill_example("chem-md-real-compute-runbook", TOOL, case="ipi-centroid")
    payload["project_root"] = str(project)
    payload["request"]["bead_paths"] = [path.name for path in bead_paths]
    payload["request"]["options"].update(
        first_saved_step=0, first_time_fs=0, timestep_fs=0.5, first_step=1998, last_step=1998,
        save_stride=1, max_link_distance_angstrom=2,
    )

    async def run():
        async with _router(project) as client:
            await _discover(client)
            reply = await _example(client, payload)
            assert reply["status"] == "ok", reply["result"]["error"]["message"]
            result = _ok(reply)
            assert result["frame_count"] == 1
            assert result["first"]["step"] == 1998
            assert result["decoded_bead_frames"] == [1, 1]
            assert result["units"] == {"positions": "angstrom", "cell": "angstrom", "time": "fs"}

    asyncio.run(run())


def test_slab_bead_links_do_not_wrap_across_a_tilted_open_axis():
    from chem_compute_md.aimd_ipi import BeadFrame, _centroid
    from chem_compute_md.aimd_mcp import RingPolymerOptions

    cell = np.array([[6, 0, 0], [0, 6, 0], [30, 0, 8]], dtype=float)
    options = RingPolymerOptions(
        first_saved_step=0, first_time_fs=0, timestep_fs=1,
        pbc=(True, True, False), max_link_distance_angstrom=2.2,
    )
    beads = [BeadFrame(0, ("H",), cell, np.array([[x, 0, z]])) for x, z in ((0.1, 2), (6, 4))]
    center, error = _centroid(beads, options)
    assert error is None
    assert center[0] == pytest.approx([0.05, 0, 3])
