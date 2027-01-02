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


def test_stale_suffix_cannot_publish_static_files_until_explicit_refresh(tmp_path):
    first = _source(tmp_path, 1)
    (tmp_path / "md.cell").write_text(_COMPACT + _ROW0)
    (tmp_path / "late.xyz").write_text("2\ni=0, time=0, E=-4\nO 2 1 1\nH 4 1 1\n")
    (tmp_path / "late.cell").write_text(_TRANSPOSED + _ROW1.replace("1 1 6", "0 0 6"))
    late = dict(first, path="late.xyz", cell_path="late.cell", step_offset=1, time_offset_fs=1)

    async def run():
        async with _router(tmp_path) as client:
            async def query(op, **args):
                return await _call(
                    client, tmp_path, op, store_path="cp.db", execute=op not in {"frame", "inspect"}, **args
                )

            assert _ok(await query("ingest", segments=[first, late]))["frame_count"] == 2
            with sqlite3.connect(tmp_path / "cp.db") as db:
                db.execute("UPDATE segments SET audit=json_set(audit, '$.parser_version', ?) WHERE idx=1",
                           ("chem.compute.md.native-evidence.v3",))
            db.close()
            assert _ok(await query("inspect"))["parser_refresh_from_segment"] == 1
            assert _ok(await query("frame", step=1))["parser_refresh_from_segment"] == 1
            before = (tmp_path / "cp.db").read_bytes()
            options = dict(static_geometry_format="vasp", vasp_species_order=["H", "O"])
            denied = await query("select", destination="mixed", options=dict(options, static_steps=[0, 1]))
            assert "start_segment=1" in denied["result"]["message"]
            assert "replace_changed_suffix=true" in denied["result"]["message"]
            assert not (tmp_path / "mixed").exists()
            assert (tmp_path / "cp.db").read_bytes() == before
            _ok(await query("select", destination="early", options=dict(options, static_steps=[0])))
            refreshed = _ok(await query("ingest", start_segment=1, replace_changed_suffix=True, segments=[late]))
            assert refreshed["normalized_source_frames_read"] == 1
            restored = _ok(await query("select", destination="mixed", options=dict(options, static_steps=[0, 1])))
            latest = next(frame for frame in restored["frames"] if frame["step"] == 1)
            atoms = read(tmp_path / "mixed" / latest["static_geometry"]["filename"], format="vasp")
            assert atoms.get_chemical_symbols() == ["H", "O"]
            assert atoms.cell.array == pytest.approx(np.array([[6, 0, 0], [2, 5, 0], [1, .5, 4]]))
            assert atoms.positions == pytest.approx(np.array([[4, 1, 1], [2, 1, 1]]) * units.Bohr)

    asyncio.run(run())


def test_geo_opt_fixed_atoms_require_ordered_initial_geometry_and_literal_groups(tmp_path):
    import hashlib

    text = """&GLOBAL
 RUN_TYPE GEO_OPT
&END
&FORCE_EVAL
 &SUBSYS
  &CELL
   PERIODIC XYZ
   A 8 0 0
   B 0 8 0
   C 0 0 8
  &END
  &COORD
   H 0 0 0
   O 1 0 0
   H 1 1 0
  &END
 &END
&END
&MOTION
 &CONSTRAINT
  &FIXED_ATOMS
   LIST 2
   COMPONENTS_TO_FIX XYZ
  &END
  &FIXED_ATOMS
   LIST 3
   COMPONENTS_TO_FIX XY
  &END
 &END
&END
"""
    xyz = tmp_path / "pos.xyz"
    xyz.write_text("3\ni=0, E=-2\nH 0 0 0\nO 1 0 0\nH 1 1 0\n"
                   "3\ni=1, E=-3\nH 0 0 0\nO 9 0 0\nH 1 1 0.1\n")
    log = tmp_path / "cp.out"
    log.write_text(" GLOBAL| Run type GEO_OPT\n" + "".join(
        f" OPTIMIZATION STEP: {i}\n *** SCF run converged ***\n"
        f" ENERGY| Total FORCE_EVAL ( QS ) energy [hartree] -{i+2}\n"
        for i in (0, 1)
    ) + " *** GEOMETRY OPTIMIZATION NOT COMPLETED ***\n")

    async def run():
        async with _router(tmp_path) as client:
            async def ingest(name, deck):
                (tmp_path / name).write_text(deck)
                source = dict(format="cp2k_xyz", path=xyz.name, input_path=name, log_path=log.name,
                              source_kind="synthetic", fixed_cell_angstrom=(8*np.eye(3)).tolist())
                return (await _call(client, tmp_path, "ingest", execute=True, store_path=name+".db",
                                    segments=[source]))["result"]

            async def read_frame(name):
                return _ok(await _call(client, tmp_path, "frame", store_path=name+".db", step=1))

            assert (await ingest("ok", text))["frame_count"] == 2
            frame = await read_frame("ok")
            proof = frame["cp2k_fixed_atoms"]
            assert proof["input_sha256"] == hashlib.sha256(text.encode()).hexdigest()
            assert proof["log_sha256"] == hashlib.sha256(log.read_bytes()).hexdigest()
            assert proof["active_mask"] == [[True]*3, [False]*3, [False, False, True]]
            assert proof["mask_basis"] == "direct"
            assert [(s["atom_1based"], s["atom_index"], s["symbol"], s["components_to_fix"])
                    for s in proof["sites"]] == [(2, 1, "O", "XYZ"), (3, 2, "H", "XY")]
            assert frame["source_optimization_termination"] == "not_completed"
            swapped = text.replace("H 0 0 0", "H 1 1 0")
            assert (await ingest("wrong", swapped))["error"]["code"] == "cp2k_input_geometry_conflict"
            for key, deck in [
                ("outside", text.replace("LIST 2", "LIST 4")),
                ("missing", text.replace("COMPONENTS_TO_FIX XYZ", "")),
                ("moved", text.replace("COMPONENTS_TO_FIX XY\n", "COMPONENTS_TO_FIX XYZ\n")),
                ("indirect", text.replace("LIST 3", "LIST 1..3")),
            ]:
                assert (await ingest(key, deck))["frame_count"] == 2
                review = (await read_frame(key))["cp2k_fixed_atoms"]
                assert review["status"] == "unverified" and "active_mask" not in review
            (tmp_path / "ok").write_text(text.replace("LIST 2", "LIST 1"))
            stale = await _call(client, tmp_path, "frame", store_path="ok.db", step=1)
            assert stale["status"] != "ok" and "cp2k_fixed_atoms" not in stale["result"]

    asyncio.run(run())


def test_geo_opt_restart_uses_last_geometry_and_checks_boundary(tmp_path):
    def segment(name, offset, frozen, steps, stop):
        pos, deck, log = (tmp_path / f"{name}.{ext}" for ext in ("xyz", "inp", "out"))
        deck.write_text(f"""&GLOBAL
 RUN_TYPE GEO_OPT
&END
&FORCE_EVAL
 &SUBSYS
  &CELL
   PERIODIC XYZ
   A 8 0 0
   B 0 8 0
   C 0 0 8
  &END
  &COORD
   H 0 0 0
   O 1 0 0
   H 1 1 {offset/10}
  &END
 &END
&END
&MOTION
 &CONSTRAINT
  &FIXED_ATOMS
   LIST {frozen}
   COMPONENTS_TO_FIX XYZ
  &END
 &END
&END
""")
        xyz, stdout = "", " GLOBAL| Run type GEO_OPT\n"
        for i in steps:
            energy = (-2, -3, -2.9, -2.95)[offset+i]
            xyz += f"3\ni={i}, E={energy}\nH 0 0 0\nO 1 0 0\nH 1 1 {(offset+i)/10}\n"
            stdout += (f" OPTIMIZATION STEP: {i}\n *** SCF run converged ***\n"
                       f" ENERGY| Total FORCE_EVAL ( QS ) energy [hartree] {energy}\n")
        pos.write_text(xyz)
        log.write_text(stdout + stop + " PROGRAM ENDED AT 00:00\n")
        return dict(format="cp2k_xyz", path=pos.name, input_path=deck.name, log_path=log.name,
                    fixed_cell_angstrom=(8*np.eye(3)).tolist(), task_ref=name, method_ref="cp",
                    trajectory_id="example", source_kind="synthetic", step_offset=offset)

    first = segment("first", 0, 2, [0, 1], " *** MAXIMUM NUMBER OF OPTIMIZATION STEPS REACHED ***\n")

    async def run():
        async with _router(tmp_path) as client:
            for name, frozen, steps, expected in [
                ("same", 2, [0, 1, 2], "overlap_and_fixed_atoms_matched"),
                ("changed", 1, [0, 1, 2], "fixed_atoms_changed"),
                ("missing", 2, [1, 2], "missing_initial_overlap"),
            ]:
                async def call(op, store=name+".db", **args):
                    return _ok(await _call(client, tmp_path, op, store_path=store, **args))

                old = await call("ingest", execute=True, segments=[first])
                prior = await call("frame", step=old["last_step"])
                assert prior["source_optimization_termination"] == "step_limit"
                assert prior["cp2k_optimization_frame"]["role"] == "step_limit_numbered_step"
                second = segment(name, 1, frozen, steps,
                                 " *** GEOMETRY OPTIMIZATION COMPLETED ***\n"
                                 " *** SCF run converged ***\n"
                                 " ENERGY| Total FORCE_EVAL ( QS ) energy (a.u.): -2.9500000000001\n")
                await call("ingest", execute=True, start_segment=1, segments=[second])
                reopened = await call("inspect")
                assert reopened["frame_count"] == 4 and reopened["last_step"] == 3
                assert reopened["discontinuities"] == (name != "same")
                middle = await call("frame", step=2)
                assert middle["gap_before"] == (name != "same")
                assert middle["source_optimization_termination"] == "converged"
                assert middle["cp2k_optimization_frame"]["role"] == "intermediate"
                end = await call("frame", step=reopened["last_step"])
                assert end["thermo"]["potential_ev"] > prior["thermo"]["potential_ev"]
                assert end["source_optimization_termination"] == "converged"
                assert end["source_optimization_boundary"]["check"] == expected
                assert end["cp2k_optimization_frame"] == dict(
                    role="converged_numbered_step", last_numbered_step=2, program_ended=True,
                    post_optimization_evaluations=1, post_optimization_energy_hartree=-2.9500000000001,
                    post_optimization_scf="converged",
                )
                assert end["thermo"]["potential_ev"] == -2.95 * units.Hartree
                assert end["source"]["task_ref"] == name and end["native_step"] == 2
                chosen = await call("select", execute=True, destination=name+"-selected", options=dict(
                    static_geometry_format="cp2k", static_steps=[end["step"]]
                ))
                assert [row["step"] for row in chosen["frames"]] == [3]
                [row] = chosen["frames"]
                [saved] = json.loads((tmp_path / chosen["manifest_path"]).read_text())["frames"]
                for key in ("source_optimization_boundary", "source_optimization_termination",
                            "cp2k_optimization_frame"):
                    assert row[key] == saved[key] == end[key]
                assert row["source_scf"] == "converged"
                assert "no constraints" in row["cp2k_optimization_scope"]
                assert saved["import_status"] == "needs_dft_label"
                if name == "same":
                    other = await call("select", execute=True, destination="qe", options=dict(
                        static_geometry_format="qe", static_steps=[1, 2, 3]
                    ))
                    assert [item["cp2k_optimization_frame"]["role"] for item in other["frames"]] == [
                        "step_limit_numbered_step", "intermediate", "converged_numbered_step",
                    ]
                    assert other["frames"][-1]["frame_id"] == row["frame_id"]
                    # Simulate a pre-role audit with a segment-level success marker.
                    with sqlite3.connect(tmp_path / "same.db") as db:
                        db.execute("UPDATE segments SET audit=json_remove(audit, "
                                   "'$.companions.cp2k_optimization_endpoint', "
                                   "'$.companions.cp2k_optimization_boundary') WHERE idx=1")
                    legacy = await call("select", execute=True, destination="legacy", options=dict(
                        static_geometry_format="qe", static_steps=[3]
                    ))
                    [old_row] = legacy["frames"]
                    assert old_row["frame_id"] == row["frame_id"]
                    assert old_row["source_optimization_termination"] == "converged"
                    assert old_row["cp2k_optimization_frame"]["role"] == "unverified"
                    assert old_row["source_optimization_boundary"]["check"] == "unverified"

            for case in ("truncated", "unknown_scf", "unpaired_xyz"):
                source = segment(case, 0, 2, [0, 1], " *** GEOMETRY OPTIMIZATION COMPLETED ***\n")
                log = tmp_path / source["log_path"]
                if case == "truncated":
                    log.write_text(log.read_text().split(" PROGRAM ENDED")[0])
                elif case == "unknown_scf":
                    log.write_text(log.read_text().replace(" *** SCF run converged ***", ""))
                else:
                    pos = tmp_path / source["path"]
                    pos.write_text(pos.read_text().split("3\ni=1")[0])
                store = case + ".db"
                data = _ok(await _call(client, tmp_path, "ingest", store_path=store,
                                       execute=True, segments=[source]))
                result = _ok(await _call(client, tmp_path, "frame", store_path=store, step=data["last_step"]))
                evidence = result["cp2k_optimization_frame"]
                assert evidence["role"] == ("intermediate" if case == "unpaired_xyz" else "unverified")

    asyncio.run(run())


def test_geo_opt_first_saved_step_one_checks_quickstep_startup_without_inventing_a_frame(tmp_path):
    # Literal CP2K-like output, with no XYZ corresponding to the startup SCF.
    coords = "".join(f" H {i} 0 0\n" for i in range(9))
    deck = """&GLOBAL
 RUN_TYPE GEO_OPT
&END
&FORCE_EVAL
 &SUBSYS
  &CELL
   PERIODIC XYZ
   A 12 0 0
   B 0 12 0
   C 0 0 12
  &END
  &COORD
""" + coords + """  &END
 &END
&END
&MOTION
 &CONSTRAINT
  &FIXED_ATOMS
   COMPONENTS_TO_FIX XYZ
   LIST 1..6
  &END
 &END
&END
"""
    table = "".join(f" {i+1} 1 H 1 {i:.6f} 0.000000 0.000000 1.0000 1.0080\n" for i in range(9))
    log = (
        " GLOBAL| Run type GEO_OPT\n MODULE QUICKSTEP:  ATOMIC COORDINATES IN angstrom\n\n"
        " Atom  Kind  Element    X   Y   Z   Z(eff)   Mass\n\n" + table +
        "\n 1 2 3 4 5\n *** STARTING GEOMETRY OPTIMIZATION ***\n *** SCF run converged ***\n"
        " ENERGY| Total FORCE_EVAL ( QS ) energy (a.u.): -2\n"
        " --------  Informations at step =     0 ------------\n"
    )
    xyz = ""
    for i in (1, 2):
        log += (f" OPTIMIZATION STEP: {i}\n *** SCF run converged ***\n"
                f" ENERGY| Total FORCE_EVAL ( QS ) energy (a.u.): -{2+i}\n")
        xyz += f"9\ni={i}, E=-{2+i}\n" + coords.replace(" H 8 0 0", f" H 8 0 0.{i}")
    log += (" *** GEOMETRY OPTIMIZATION COMPLETED ***\n *** SCF run converged ***\n"
            " ENERGY| Total FORCE_EVAL ( QS ) energy (a.u.): -4.0000000000001\n PROGRAM ENDED AT 00:00\n")

    async def run():
        async with _router(tmp_path) as client:
            async def ingest(name, inp=deck, out=log, trajectory=xyz):
                for suffix, data in [(".xyz", trajectory), (".inp", inp), (".out", out)]:
                    (tmp_path / (name+suffix)).write_text(data)
                segment = dict(format="cp2k_xyz", path=name+".xyz", input_path=name+".inp",
                               log_path=name+".out", source_kind="synthetic",
                               fixed_cell_angstrom=(12*np.eye(3)).tolist(),
                               expected_last_step=3 if name == "mixed" else None)
                return await _call(client, tmp_path, "ingest", execute=True,
                                   store_path=name+".db", segments=[segment])

            async def frame(name, step=2):
                return _ok(await _call(client, tmp_path, "frame", store_path=name+".db", step=step))

            for count in (6, 8):
                name = f"literal{count}"
                report = _ok(await ingest(name, inp=deck.replace("1..6", f"1..{count}")))
                assert report["frame_count"] == 2 and report["last_step"] == 2
                first = await frame(name, 1)
                assert first["native_step"] == 1 and first["thermo"]["potential_ev"] == -3 * units.Hartree
                end = await frame(name)
                assert end["cp2k_optimization_frame"]["role"] == "converged_numbered_step"
                proof = end["cp2k_fixed_atoms"]
                assert proof["anchor_source"] == "quickstep_startup_coordinates_angstrom"
                assert "initial_native_step" not in proof and proof["first_saved_native_step"] == 1
                assert proof["active_mask"] == [[False]*3]*count + [[True]*3]*(9-count)
                assert proof["log_sha256"] == end["artifacts"]["log_path"]["sha256"]

            tail = "9\ni=3, E=-4.0000000000001\n" + coords.replace(" H 8 0 0", " H 8 0 0.2")
            _ok(await ingest("mixed", trajectory=xyz+tail))
            numbered = await frame("mixed")
            assert numbered["source_calculation_mode"] == "mixed"
            assert numbered["cp2k_fixed_atoms"]["status"] == "input_geometry_matched"
            assert numbered["cp2k_fixed_atoms"]["unpaired_tail_native_step"] == 3
            assert numbered["cp2k_optimization_frame"]["role"] == "converged_numbered_step"
            extra = await frame("mixed", 3)
            assert extra["scf"] == "unknown" and extra["cp2k_optimization_frame"]["role"] == "unverified"
            # Legacy readers never looked for initial coordinates before step 1.
            with sqlite3.connect(tmp_path / "mixed.db") as db:
                db.execute("""UPDATE segments SET audit=json_set(
                    json_remove(audit, '$.companions.cp2k_input.fixed_atoms_review_version'),
                    '$.companions.cp2k_input.fixed_atoms_review',
                    json('{"status":"unverified","reason":"initial_geo_opt_evaluation_required"}')
                )""")
            db.close()
            old = await frame("mixed")
            assert old["cp2k_fixed_atoms"]["status"] == "unverified"
            hint = old["cp2k_fixed_atoms_refresh"]
            report = _ok(await _call(client, tmp_path, hint["operation"], store_path="mixed.db",
                                     report_stale_segments=hint["report_stale_segments"]))
            assert not report["stale_segment_indices"]
            [stored] = report["segments"]["items"]
            original = stored["source"]
            assert original["expected_last_step"] == 3
            cached = _ok(await _call(client, tmp_path, "ingest", store_path="mixed.db",
                                     segments=[original], execute=True))
            assert cached["normalized_source_frames_read"] == 0 and "cp2k_fixed_atoms_refresh" in cached
            replay = report["cp2k_fixed_atoms_refresh"]["optional_suffix_replay"]
            assert replay["start_segment"] == 0 and replay["replace_changed_suffix"]
            (tmp_path / "mixed.out").write_text(log+"changed")
            stale = (await _call(client, tmp_path, "inspect", store_path="mixed.db",
                                 report_stale_segments=True))["result"]
            assert stale["stale_segment_indices"] == [0]
            assert "optional_suffix_replay" not in stale["cp2k_fixed_atoms_refresh"]
            (tmp_path / "mixed.out").write_text(log)
            args = dict(execute=True, store_path="mixed.db", segments=[original],
                        start_segment=replay["start_segment"], replace_changed_suffix=True)
            restored = _ok(await _call(client, tmp_path, "ingest", **args))
            assert restored["normalized_source_frames_read"] == 3
            assert "cp2k_fixed_atoms_refresh" not in restored
            current = await frame("mixed")
            assert current["artifacts"] == old["artifacts"]
            assert current["cp2k_fixed_atoms"] == numbered["cp2k_fixed_atoms"]
            assert _ok(await _call(client, tmp_path, "ingest", **args))["normalized_source_frames_read"] == 0
            wrong = await ingest("wrong", inp=deck.replace("H 8 0 0", "H 8 0 1"))
            assert wrong["result"]["error"]["code"] == "cp2k_input_geometry_conflict"
            cases = [
                dict(trajectory=xyz+tail.replace(" H 5 0 0", " H 5 0 0.1")),
                dict(trajectory=xyz+tail, out=log.rsplit(" *** SCF run", 1)[0]+" PROGRAM ENDED AT 00:00\n"),
                dict(out=log.replace("IN angstrom", "IN bohr")),
                dict(out=log.replace("step =     0", "step =     1")),
                dict(out=log.replace(" 2 1 H 1 ", " 1 1 H 1 ")),
                dict(out=log.replace(" 1 H 1 ", " 1 H 8 ")),
                dict(out=log.replace(" *** SCF run converged ***", "", 1)),
                dict(out=log.replace(table, table+table)),
                dict(trajectory=xyz.replace(" H 0 0 0", " H 0 0 0.1", 1)),
                dict(trajectory=xyz.replace(" H 5 0 0\n H 6 0 0\n H 7 0 0\n H 8 0 0.2", " H 5 0 0.1\n H 6 0 0\n H 7 0 0\n H 8 0 0.2")),
                *(dict(inp=deck.replace("1..6", value)) for value in
                  ("6..1", "1..10", "0..2", "1..9999999999", "1..2..3", "1..2 2..4")),
            ]
            for i, changes in enumerate(cases):
                name = f"unchecked{i}"
                _ok(await ingest(name, **changes))
                proof = (await frame(name))["cp2k_fixed_atoms"]
                assert proof["status"] == "unverified" and "active_mask" not in proof, i

    asyncio.run(run())
