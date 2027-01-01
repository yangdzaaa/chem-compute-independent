"""Ordered CP2K lattice vectors for static selection, including resumed .cell files."""

import asyncio
import json
import sqlite3

import numpy as np
import pytest
from ase import units
from ase.io import read
from chem_compute_md.aimd_trajectory import ingest_aimd_trajectory
from packages.chem_compute_md.tests.test_aimd_mcp import _call, _ok, _router

_COMPACT = "# Step Time [fs] Ax [angstrom] Ay Az Bx By Bz Cx Cy Cz Volume\n"
_TRANSPOSED = (
    "# Step Nr. Time [fs] "
    + " ".join(f"{key} [angstrom]" for key in ["Ax", "Bx", "Cx", "Ay", "By", "Cy", "Az", "Bz", "Cz"])
    + " Volume [angstrom^3]\n"
)
_ROW0 = "0 0 5 0 0 0 5 0 0 0 4 100\n"
_ROW1 = "1 1 6 2 1 0 5 0.5 0 0 4 120\n"
_ROW2 = "2 2 7 2 1 0 5 0.5 0 0 4 140\n"


def _source(root, count):
    (root / "pos.xyz").write_text("".join(
        f"2\ni={i}, time={i}, E={-3-i}\nO 2 1 1\nH 4 1 1\n" for i in range(count)
    ))
    return dict(format="cp2k_xyz", path="pos.xyz", cp2k_position_unit="bohr", cell_path="md.cell",
                source_kind="synthetic", expected_last_step=count - 1, method_ref="cp2k-pbe")


def test_restarted_cell_header_binds_selected_static_geometry(tmp_path):
    spec = _source(tmp_path, 3)
    cell = tmp_path / "md.cell"
    cell.write_text(_COMPACT + _ROW0 + _TRANSPOSED + _ROW1 + _ROW2[:-4])

    async def run():
        async with _router(tmp_path) as client:
            async def query(op, **args):
                return _ok(await _call(
                    client, tmp_path, op, store_path="cp.db", execute=op != "frame", **args
                ))

            opened = await _call(
                client, tmp_path, "ingest", execute=True, store_path="cp.db",
                segments=[dict(spec, allow_partial_tail=True)],
            )
            assert opened["status"] == "partial" and opened["result"]["frame_count"] == 2
            with cell.open("a") as stream:
                stream.write(_ROW2[-4:])
            sealed = await query("ingest", segments=[spec])
            assert sealed["normalized_source_frames_read"] == 1 and sealed["variable_cell"]
            expected = np.array([[7, 0, 0], [2, 5, 0], [1, 0.5, 4]])
            frame = await query("frame", step=2)
            assert frame["cell_angstrom"] == pytest.approx(expected)
            assert frame["thermo"]["potential_ev"] == pytest.approx(-5 * units.Hartree)
            assert frame["positions_angstrom"][0] == pytest.approx(np.array([2, 1, 1]) * units.Bohr)

            with sqlite3.connect(tmp_path / "cp.db") as db:
                db.execute("UPDATE segments SET audit=json_set(audit, '$.parser_version', ?)",
                           ("chem.compute.md.native-evidence.v3",))
            db.close()
            assert (await query("ingest", segments=[spec]))["parser_refresh_from_segment"] == 0
            refreshed = await query("ingest", segments=[spec], replace_changed_suffix=True)
            assert refreshed["normalized_source_frames_read"] == 3
            selected = await query("select", destination="selected", options=dict(
                first_step=2, last_step=2, minimum_spacing_fs=1, converged_only=False,
                static_geometry_format="cp2k",
            ))
            [item] = json.loads((tmp_path / selected["manifest_path"]).read_text())["frames"]
            geometry = item["static_geometry"]
            assert geometry["cell_angstrom"] == pytest.approx(expected)
            assert item["source"]["native_step"] == 2
            assert geometry["required_run_type"] == "ENERGY_FORCE"
            atoms = read(tmp_path / "selected" / geometry["filename"], format="xyz")
            assert atoms.get_chemical_symbols() == ["O", "H"]
            atoms.set_cell(geometry["cell_angstrom"])
            c = units.Bohr / 4
            b = (units.Bohr - 0.5 * c) / 5
            a = (2 * units.Bohr - 2 * b - c) / 7
            assert atoms.get_scaled_positions(wrap=False)[0] == pytest.approx([a, b, c])

    asyncio.run(run())


@pytest.mark.parametrize("original,wrong", [
    ("By [angstrom]", "By [bohr]"), ("Volume [angstrom^3]", "Volume [bohr^3]"), ("Ay", "By"),
])
@pytest.mark.parametrize("restart", [False, True])
def test_cp2k_conflicting_cell_units_or_duplicate_components(tmp_path, original, wrong, restart):
    spec = _source(tmp_path, 2)
    invalid = _TRANSPOSED.replace(original, wrong)
    cell = tmp_path / "md.cell"
    cell.write_text((_COMPACT + _ROW0 + invalid if restart else invalid + _ROW0) + _ROW1)
    spec.update(cell_path=str(cell), path=str(tmp_path / spec["path"]))
    result = ingest_aimd_trajectory(tmp_path / "cp.db", [spec])
    assert result["frame_count"] == 0 and result["status"] == "failed"
    assert "CP2K cell" in result["error"]["message"]


def test_single_point_xyz_must_agree_with_literal_input(tmp_path):
    from chem_compute_md.aimd_local_input import Protocol, render
    from packages.chem_compute_core.tests._mcp_test_helpers import skill_example

    payload = skill_example("chem-md-real-compute-runbook", "md_engine_aimd_run",
                            case="local-aimd-prepare", reference="cases.md")
    cell = [[6, 0, 0], [2, 5, 0], [0, 0, 4]]
    payload["protocol"]["geometry"]["cell_angstrom"] = cell
    # Render only; no potential, executable or execution receipt.
    text, _ = render(Protocol.model_validate(payload["protocol"]))
    source = tmp_path / "cp.inp"
    (tmp_path / "pos.xyz").write_text("2\ni=0, time=0, E=-2\nH 2 5 0\nH 0.74 0 0\n")
    (tmp_path / "cp.out").write_text(
        " GLOBAL| Run type ENERGY_FORCE\n *** SCF run converged in 8 steps ***\n"
        " ENERGY| Total FORCE_EVAL ( QS ) energy [hartree] -2\n"
        " ATOMIC FORCES in [a.u.]\n 1 1 H 0.01 0 0\n 2 1 H -0.01 0 0\n SUM OF ATOMIC FORCES\n"
    )
    spec = dict(format="cp2k_xyz", path="pos.xyz", fixed_cell_angstrom=cell,
                log_path="cp.out", input_path="cp.inp", expected_last_step=0, source_kind="synthetic")

    async def run():
        async with _router(tmp_path) as client:
            async def ingest(store, **extras):
                return (await _call(client, tmp_path, "ingest", store_path=store, execute=True,
                                    segments=[spec], **extras))["result"]

            async def review(store):
                data = _ok(await _call(client, tmp_path, "inspect", store_path=store))
                return data["segments"]["items"][0]["companions"]["cp2k_input"]["static_geometry_review"]

            source.write_text(text)
            assert (await ingest("ok.db"))["frame_count"] == 1
            assert (await review("ok.db"))["status"] == "matched"
            frame = _ok(await _call(client, tmp_path, "frame", store_path="ok.db", step=0))
            assert frame["thermo"]["potential_ev"] == pytest.approx(-2 * units.Hartree)
            assert frame["forces_ev_per_angstrom"][0][0] == pytest.approx(0.01 * units.Hartree / units.Bohr)
            with sqlite3.connect(tmp_path / "ok.db") as db:
                db.execute("UPDATE segments SET audit=json_remove(audit, '$.companions.cp2k_input.static_geometry_review')")
            db.close()
            assert (await ingest("ok.db"))["parser_refresh_from_segment"] == 0
            assert (await ingest("ok.db", replace_changed_suffix=True))["normalized_source_frames_read"] == 1
            for i, (before, after, reason) in enumerate([
                ("B 2 5 0", "B 3 5 0", "cell vectors"),
                ("PERIODIC XYZ", "PERIODIC XZ", "periodicity"),
                ("H 0 0 0", "H 0 0 1", "positions"),
                ("H 0 0 0", "O 0 0 0", "atom order"),
            ]):
                source.write_text(text.replace(before, after))
                bad = await ingest(f"bad{i}.db")
                assert bad["frame_count"] == 0 and bad["error"]["code"] == "cp2k_input_geometry_conflict"
                assert reason in bad["error"]["message"]
            source.write_text("&EXT_RESTART\n RESTART_FILE_NAME older.restart\n&END EXT_RESTART\n"
                              + text.replace("H 0 0 0", "H 0 0 1"))
            assert (await ingest("indirect.db"))["frame_count"] == 1
            assert (await review("indirect.db"))["status"] == "unverified"
            source.write_text(text.replace("A 6 0 0", f"A [bohr] {6 / units.Bohr} 0 0"))
            assert (await ingest("bohr.db"))["frame_count"] == 1
            assert (await review("bohr.db"))["status"] == "matched"

    asyncio.run(run())
