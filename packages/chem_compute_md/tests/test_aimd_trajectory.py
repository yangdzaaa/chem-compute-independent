import json
import os
import subprocess
import sys
from pathlib import Path

import ase
import numpy as np
import pytest
from ase import units
from ase.io import read
from chem_compute_md.aimd_trajectory import (
    decode_frame,
    get_aimd_frame,
    ingest_aimd_trajectory,
    trajectory_snapshot,
)

from chem_compute_md import aimd_trajectory

CELL = [[5.0, 0, 0], [2.4, 3, 0], [0.1, 0.3, 9]]


def _positions(path, rows):
    with path.open("w") as handle:
        for step, time, energy, positions in rows:
            handle.write(f"{len(positions)}\n i = {step}, time = {time}, E = {energy}\n")
            for symbol, xyz in positions:
                handle.write(f"{symbol} {' '.join(map(str, xyz))}\n")


def _cp2k(path, *, last=None, **updates):
    return dict(
        path=str(path),
        format="cp2k_xyz",
        expected_last_step=last,
        source_kind="synthetic",
        fixed_cell_angstrom=CELL,
        **updates,
    )


def test_cp2k_stream_aligned_thermo_geometry_and_forces(tmp_path):
    xyz, forces, thermo, cell = (tmp_path / name for name in ("a.xyz", "f.xyz", "a.ener", "a.cell"))
    _positions(xyz, [(0, 0, -2, [("H", [1, 2, 3])]), (2, 1, -3, [("H", [1, 2, 4])])])
    _positions(forces, [(2, 1, -3, [("H", [0.01, -0.02, 0])])])
    thermo.write_text(
        "# Step Nr. Time[fs] Kin.[a.u.] Temp[K] Pot.[a.u.] Cons Qty[a.u.] UsedTime[s]\n"
        "0 0 0.1 300 -2 -1.9 0.1\n1 0.5 0.1 300 -2.5 -2.4 0.1\n2 1 0.2 301 -3 -2.8 0.1\n"
    )
    cell.write_text(
        "# Step Time [fs] Ax [angstrom] Ay Az Bx By Bz Cx Cy Cz Volume\n"
        "0 0 5 0 0 2.4 3 0 0.1 0.3 9 135\n2 1 6 0 0 2.4 3 0 0.1 0.3 9 162\n"
    )
    store = tmp_path / "aimd.db"
    spec = dict(
        format="cp2k_xyz",
        path=str(xyz),
        force_path=str(forces),
        thermo_path=str(thermo),
        cell_path=str(cell),
        step_interval=2,
        expected_last_step=2,
        source_kind="synthetic",
    )
    result = ingest_aimd_trajectory(store, [spec])
    assert result["status"] == "ok", result
    assert result["variable_cell"] is True
    assert result["segments"][0]["companions"]["thermo"] == dict(matched_rows=2, unmatched_rows=1)
    with trajectory_snapshot(store) as connection:
        rows = [
            decode_frame(row, 1) for row in connection.execute("SELECT * FROM frames ORDER BY step")
        ]
    assert rows[0]["forces"] is None
    item = rows[1]
    assert item["thermo"]["potential_ev"] == pytest.approx(-3 * units.Hartree)
    assert item["forces"][0] == pytest.approx(
        [0.01 * units.Hartree / units.Bohr, -0.02 * units.Hartree / units.Bohr, 0]
    )
    assert item["cell_angstrom"][0][0] == 6
    assert item["time_fs"] == 1
    assert item["scf"] == "unknown"
    assert item["positions_angstrom"] == read(xyz, index=1).positions.tolist()
    json.dumps(result, allow_nan=False)
    thermo.write_text(thermo.read_text().replace("-3 -2.8", "-4 -2.8"))
    conflict = ingest_aimd_trajectory(tmp_path / "conflict.db", [spec])
    assert conflict["frame_count"] == 0
    assert "aligned energy" in conflict["error"]["message"]


@pytest.mark.parametrize("column", ["Kin.[eV]", "Pot.[eV]", "Cons Qty[eV]"])
@pytest.mark.parametrize("restart", [False, True])
def test_cp2k_mixed_thermo_units_rejected_on_initial_and_restarted_table(tmp_path, column, restart):
    xyz, thermo = tmp_path / "a.xyz", tmp_path / "a.ener"
    atoms = [("H", [1, 2, 3])]
    _positions(xyz, [(0, 0, -2, atoms), (1, 1, -2, atoms)])
    header = "# Step Nr. Time[fs] Kin.[a.u.] Temp[K] Pot.[a.u.] Cons Qty[a.u.] UsedTime[s]\n"
    broken = header.replace(column.replace("eV", "a.u."), column)
    row = "0 0 0.1 300 -2 -1.9 0.1\n"
    thermo.write_text((header + row + broken if restart else broken + row) + "1 1 0.1 300 -2 -1.9 0.1\n")
    result = ingest_aimd_trajectory(
        tmp_path / "mixed.db", [_cp2k(xyz, last=1, thermo_path=str(thermo))]
    )
    assert result["status"] == "failed" and result["frame_count"] == 0
    assert "energy header" in result["error"]["message"]
    assert result["error"]["path"] == str(thermo)


def test_resume_cross_process_restart_overlap_and_failed_segment_rollback(tmp_path):
    first, second, third = (tmp_path / name for name in ("first.xyz", "second.xyz", "third.xyz"))
    _positions(first, [(0, 0, -2, [("H", [1, 0, 0])]), (1, 1, -2, [("H", [2, 0, 0])])])
    _positions(second, [(0, 0, -2, [("H", [7, 0, 0])]), (2, 2, -2, [("H", [4, 0, 0])])])
    third.write_text("1\ni=0, time=0, E=-2\n")
    base, restart, bad = (
        _cp2k(first, last=1),
        _cp2k(second, last=2, step_offset=1, time_offset_fs=1),
        _cp2k(third, last=0, step_offset=4, time_offset_fs=4),
    )
    store = tmp_path / "trajectory.db"
    assert ingest_aimd_trajectory(store, [base])["frame_count"] == 2
    executable = """
import json, sys
from chem_compute_md.aimd_trajectory import ingest_aimd_trajectory
print(json.dumps(ingest_aimd_trajectory(sys.argv[1], json.loads(sys.argv[2]))))
"""
    import chem_compute_md

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(Path(chem_compute_md.__file__).parents[1]),
            env.get("PYTHONPATH", ""),
        ]
    )
    result = json.loads(
        subprocess.check_output(
            [sys.executable, "-c", executable, str(store), json.dumps([base, restart, bad])],
            env=env,
            text=True,
            timeout=30,
        )
    )
    assert result["frame_count"] == 3
    assert result["cached_segments"] == 1
    assert result["segments"][1]["overlap_frames"] == 1
    assert result["discontinuities"] == 1
    assert result["error"]["code"] == "truncated_frame"
    _positions(third, [(0, 0, -2, [("O", [3, 0, 0])])])
    assert (
        ingest_aimd_trajectory(store, [base, restart, bad])["error"]["code"]
        == "atom_identity_changed"
    )
    _positions(third, [(0, 0, -2, [("H", [3, 0, 0])])])
    assert ingest_aimd_trajectory(store, [base, restart, bad])["frame_count"] == 4
    first.write_text(first.read_text().replace("H 1 0 0", "H 4 0 0"))
    assert (
        ingest_aimd_trajectory(store, [base, restart, bad])["error"]["code"]
        == "committed_source_changed"
    )


def test_vasp_xml_complete_documents_match_ase_replay(tmp_path):
    source = Path(ase.__file__).parent / "test/testdata/vasp/vasprun_pstress.xml"
    if not source.is_file():
        pytest.skip("ASE installation excludes native VASP test data")
    store = tmp_path / "trajectory.db"
    result = ingest_aimd_trajectory(
        store, [dict(path=str(source), format="vasprun_xml", source_kind="replay")]
    )
    original = read(source, index=":")
    assert result["status"] == "ok", result
    assert result["frame_count"] == len(original)
    with trajectory_snapshot(store) as connection:
        for row, atoms in zip(
            connection.execute("SELECT * FROM frames ORDER BY step"), original, strict=True
        ):
            frame = decode_frame(row, len(atoms))
            assert frame["cell_angstrom"] == pytest.approx(atoms.cell.array)
            assert frame["positions_angstrom"] == pytest.approx(atoms.positions)
            assert frame["forces"] == pytest.approx(atoms.get_forces())
            assert frame["thermo"]["electronic_free_energy_ev"] == pytest.approx(
                atoms.get_potential_energy(force_consistent=True), rel=0, abs=2e-6
            )
    sidecar = tmp_path / "vasp-forces.xyz"
    with sidecar.open("w") as output:
        for step, atoms in enumerate(original, start=1):
            output.write(f"{len(atoms)}\ni={step}, time={0.5 * step}\n")
            for symbol, force in zip(atoms.symbols, atoms.get_forces(), strict=True):
                components = " ".join(f"{x:.12g}" for x in force)
                output.write(f"{symbol} {components}\n")
    aligned = tmp_path / "aligned.db"
    spec = dict(
        path=source,
        format="vasprun_xml",
        source_kind="replay",
        timestep_fs=0.5,
        force_path=sidecar,
        vasp_force_unit="eV/angstrom",
        expected_last_step=len(original),
    )
    bound = ingest_aimd_trajectory(aligned, [spec])
    assert bound["frame_count"] == len(original), bound
    rows = sidecar.read_text().splitlines()
    first_components = rows[2].split()
    first_components[1] = str(float(first_components[1]) + 0.1)
    rows[2] = " ".join(first_components)
    sidecar.write_text("\n".join(rows) + "\n")
    with pytest.raises(ValueError, match="force companion disagrees with native forces"):
        ingest_aimd_trajectory(aligned, [spec], replace_changed_suffix=True)
    np.testing.assert_allclose(
        get_aimd_frame(aligned, 1)["forces_ev_per_angstrom"], original[0].get_forces()
    )
    cut = tmp_path / "partial.xml"
    cut.write_bytes(source.read_bytes()[:-20])
    failure = ingest_aimd_trajectory(
        tmp_path / "partial.db", [dict(path=str(cut), format="vasprun_xml")]
    )
    assert failure["error"]["code"] == "invalid_or_truncated_xml"
    assert failure["frame_count"] == 0


def test_vasp_xdatcar_variable_cell_oszicar_and_truncation(tmp_path):
    path, log = tmp_path / "XDATCAR", tmp_path / "OSZICAR"
    path.write_text(
        "AIMD\n2\n2 0 0\n1 3 0\n0 0 4\nH\n1\nDirect configuration= 1\n0.5 0 0\n"
        "Direct configuration= 2\n0.25 0 0\n"
        "AIMD\n1\n5 0 0\n1 3 0\n0 0 4\nH\n1\nDirect configuration= 3\n0.5 0 0\n"
    )
    log.write_text(
        " 1 T= 300 E= -1 F= -2 E0= -2.1 EK= 1 SP= 0 SK= 0\n"
        " 3 T= 310 E= -1.1 F= -2.1 E0= -2.2 EK= 1 SP= 0 SK= 0\n"
    )
    spec = dict(path=str(path), thermo_path=str(log), format="vasp_xdatcar", timestep_fs=0.5)
    store = tmp_path / "vasp.db"
    report = ingest_aimd_trajectory(store, [spec])
    assert report["frame_count"] == 3, report
    with trajectory_snapshot(store) as connection:
        frames = [
            decode_frame(row, 1) for row in connection.execute("SELECT * FROM frames ORDER BY step")
        ]
    assert [frame["positions_angstrom"][0][0] for frame in frames] == [2, 1, 2.5]
    assert [frame["time_fs"] for frame in frames] == [0.5, 1, 1.5]
    assert frames[0]["thermo"]["kinetic_ev"] == 1
    assert frames[1]["thermo"] == {}
    assert np.linalg.det(frames[2]["cell_angstrom"]) == pytest.approx(60)
    decimated = tmp_path / "decimated.db"
    mapping = dict(spec, xdatcar_step_scale=2, xdatcar_step_offset=-1, step_interval=2)
    result = ingest_aimd_trajectory(decimated, [mapping])
    assert (result["first_step"], result["last_step"], result["discontinuities"]) == (1, 5, 0)
    assert get_aimd_frame(decimated, 3)["thermo"]["temperature_k"] == 310
    path.write_text(path.read_text() + "Direct configuration= 4\n")
    report = ingest_aimd_trajectory(tmp_path / "broken.db", [spec])
    assert report["error"]["code"] == "truncated_frame"
    assert report["frame_count"] == 0


def test_cp2k_native_log_scf_and_indexed_forces_are_step_bound(tmp_path):
    xyz, log = tmp_path / "first.xyz", tmp_path / "md.log"
    atoms = [("H", [1, 0, 0])]
    _positions(xyz, [(0, 0, -2, atoms), (1, 1, -2.1, atoms), (2, 2, -2.2, atoms)])
    log.write_text(
        " *** SCF run converged in 8 steps ***\n"
        " ENERGY| Total FORCE_EVAL ( QS ) energy (a.u.): -2\n"
        " ATOMIC FORCES in [a.u.]\n 1 1 H 0.01 0 0\n SUM OF ATOMIC FORCES\n"
        " INITIAL POTENTIAL ENERGY[hartree] = -2\n"
        " *** SCF run NOT converged ***\n"
        " ENERGY| Total FORCE_EVAL ( QS ) energy [hartree] -2.1\n"
        " MD| Step number 1\n MD| Time [fs] 1\n MD| Potential energy [hartree] -2.1\n"
        " *** SCF run converged in 8 steps ***\n"
        " ENERGY| Total FORCE_EVAL ( QS ) energy [hartree] -2.3\n"
        " MD| Step number 2\n MD| Time [fs] 2\n MD| Potential energy [hartree] -2.2\n"
    )
    spec = _cp2k(xyz, last=2, log_path=str(log))
    store = tmp_path / "log.db"
    result = ingest_aimd_trajectory(store, [spec])
    assert result["status"] == "ok", result
    with trajectory_snapshot(store) as connection:
        frames = [
            decode_frame(row, 1) for row in connection.execute("SELECT * FROM frames ORDER BY step")
        ]
    assert [frame["scf"] for frame in frames] == ["converged", "failed", "unknown"]
    assert frames[0]["forces"][0, 0] == pytest.approx(0.01 * units.Hartree / units.Bohr)
    assert frames[1]["forces"] is None


def test_cp2k_log_recovers_rewritten_footer_after_step_gap(tmp_path):
    xyz, log = tmp_path / "cp-pos.xyz", tmp_path / "cp.out"
    atoms = [("H", [1, 0, 0])]
    _positions(xyz, [(0, 0, -2, atoms), (1, 0.5, -2, atoms), (3, 2, -2, atoms)])

    def footer(step, time):
        return (
            " SCF run converged\n ENERGY| Total FORCE_EVAL ( QS ) energy [hartree] -2\n"
            f" MD| Step number {step}\n MD| Time [fs] {time}\n MD| Potential energy [hartree] -2\n"
        )

    prefix = footer(0, 0) + footer(1, 0.5)
    log.write_text(prefix + footer(3, 1.5))
    spec = _cp2k(
        xyz, last=3, log_path=str(log), allow_partial_tail=True, pause_on_companion_conflict=True
    )
    store = tmp_path / "log-tail.db"
    waiting = ingest_aimd_trajectory(store, [spec])
    assert waiting["pending_tail"]["code"] == "companion_time_conflict"
    assert waiting["frame_count"] == 2
    log.write_text(prefix + footer(3, 2))
    closed = dict(spec, allow_partial_tail=False)
    recovered = ingest_aimd_trajectory(store, [closed])
    assert recovered["status"] == "ok"
    assert recovered["normalized_source_frames_read"] == 1
    assert recovered["discontinuities"] == 1
    assert recovered["source_bytes_hashed"] == log.stat().st_size
    fresh = tmp_path / "log-fresh.db"
    ingest_aimd_trajectory(fresh, [closed])
    assert get_aimd_frame(store, 3) == get_aimd_frame(fresh, 3)
    assert get_aimd_frame(store, 3)["scf"] == "converged"

    # Optional electronic evidence may arrive for a frame already committed without it.
    late = tmp_path / "late.out"
    late.write_text(prefix)
    optional = dict(spec, log_path=late, sparse_companions=["log"])
    sparse_store = tmp_path / "optional.db"
    assert ingest_aimd_trajectory(sparse_store, [optional])["frame_count"] == 3
    assert get_aimd_frame(sparse_store, 3)["scf"] == "unknown"
    with late.open("a") as handle:
        handle.write(footer(3, 2))
    report = ingest_aimd_trajectory(sparse_store, [dict(optional, allow_partial_tail=False)])
    assert report["status"] == "ok"
    assert report["frame_count"] == 3
    assert report["normalized_source_frames_read"] == 3
    assert get_aimd_frame(sparse_store, 3)["scf"] == "converged"


def test_vasp_outcar_convergence_needs_aligned_energy(tmp_path):
    path, thermo, log = (tmp_path / name for name in ("XDATCAR", "OSZICAR", "OUTCAR"))
    path.write_text("AIMD\n1\n3 0 0\n0 3 0\n0 0 3\nH\n1\nDirect configuration= 1\n0.5 0 0\n")
    thermo.write_text("1 T= 300 E= -1 F= -2 E0= -2.1 EK= 1 SP= 0 SK= 0\n")
    log.write_text(
        "Iteration 1(1)\nIteration 1(2)\naborting loop because EDIFF is reached\nfree energy TOTEN = -2\n"
    )
    spec = dict(path=str(path), thermo_path=str(thermo), log_path=str(log), format="vasp_xdatcar")
    store = tmp_path / "aligned.db"
    assert ingest_aimd_trajectory(store, [spec])["status"] == "ok"
    with trajectory_snapshot(store) as connection:
        assert connection.execute("SELECT scf FROM frames").fetchone()[0] == "converged"
    log.write_text(log.read_text().replace("-2", "-6"))
    result = ingest_aimd_trajectory(tmp_path / "conflict.db", [spec])
    assert result["status"] == "failed"
    assert "aligned energy" in result["error"]["message"]


def test_mid_ingest_source_mutation_does_not_commit_frames_or_identity(tmp_path, monkeypatch):
    source = tmp_path / "run.xyz"
    _positions(source, [(0, 0, -2, [("H", [1, 0, 0])])])
    original = aimd_trajectory.read_frames

    def mutate_after_parse(segment, audit, **kwargs):
        yield from original(segment, audit, **kwargs)
        with source.open("a") as handle:
            handle.write("\n")

    database = tmp_path / "cache.db"
    with monkeypatch.context() as patch:
        patch.setattr(aimd_trajectory, "read_frames", mutate_after_parse)
        result = ingest_aimd_trajectory(database, [_cp2k(source)])
    assert result["error"]["code"] == "source_changed"
    assert (result["frame_count"], result["symbols"], result["segments"]) == (0, [], [])
    assert ingest_aimd_trajectory(database, [_cp2k(source)])["frame_count"] == 1


def test_xdatcar_resumes_from_variable_cell_checkpoint_and_verifies_byte_prefix(tmp_path):
    source, pressure, store = (tmp_path / name for name in ("XDATCAR", "pressure.csv", "run.db"))
    header = "VASP\n1\n8 0 0\n1 8 0\n0 0 8\nH\n1\n"
    initial = header + "Direct configuration= 0\n0.5 0 0\nDirect configuration= 1\n0.5 0 0\n"
    source.write_text(initial)
    pressure.write_text("step,time_fs,pressure\n0,0,1000\n1,1,1000\n")
    spec = dict(
        format="vasp_xdatcar",
        path=source,
        timestep_fs=1,
        allow_partial_tail=True,
        first_native_step=0,
        expected_last_step=3,
        pressure_path=pressure,
        pressure_unit="bar",
        pressure_kind="thermodynamic",
    )
    initial_result = ingest_aimd_trajectory(store, [spec])
    assert initial_result["frame_count"] == 2 and initial_result["status"] == "partial"
    with pressure.open("a") as out:
        out.write("2,2,1000\n3,3,2000\n")
    extra = (
        header.replace("8 0 0", "9 0 0")
        + "Direct configuration= 2\n0.5 0 0\nDirect configuration= 3\n0.5 0 0\n"
    )
    source.write_text(initial.replace("0.5 0 0", "0.4 0 0") + extra)
    blocked = ingest_aimd_trajectory(store, [spec])
    assert blocked["error"]["code"] == "tail_prefix_changed"
    source.write_text(initial + extra)
    final_spec = dict(spec, allow_partial_tail=False)
    ready = ingest_aimd_trajectory(store, [final_spec])
    assert ready["recomputed_source_frames"] == 2 and ready["frame_count"] == 4
    rebuilt = tmp_path / "full.db"
    assert ingest_aimd_trajectory(rebuilt, [final_spec])["frame_count"] == 4
    assert get_aimd_frame(store, 3) == get_aimd_frame(rebuilt, 3)
    assert get_aimd_frame(store, 3)["positions_angstrom"] == [[4.5, 0, 0]]


def test_cp2k_open_tail_waits_for_complete_companion_and_resumes(tmp_path):
    source, log = tmp_path / "run.xyz", tmp_path / "run.ener"
    atoms = [("H", [1, 0, 0])]
    _positions(source, [(0, 0, -2, atoms), (1, 1, -2, atoms)])
    header = "# Step Nr. Time[fs] Kin.[a.u.] Temp[K] Pot.[a.u.] Cons Qty[a.u.] UsedTime[s]\n"
    log.write_text(header + "0 0 0.1 300 -2 -1.9 0.1\n1 1 0.1")
    store = tmp_path / "tail.db"
    spec = _cp2k(source, last=1, allow_partial_tail=True, thermo_path=str(log))
    partial = ingest_aimd_trajectory(store, [spec])
    assert partial["frame_count"] == 1
    assert partial["pending_tail"]["path"] == str(log)
    assert get_aimd_frame(store, 0)["thermo"]["temperature_k"] == 300
    log.write_text(log.read_text() + " 301 -2 -1.9 0.1\n")
    result = ingest_aimd_trajectory(store, [dict(spec, allow_partial_tail=False)])
    assert result["status"] == "ok"
    assert result["committed_segments_updated"] == 1
    assert get_aimd_frame(store, 1)["thermo"]["temperature_k"] == 301


def test_ahead_energy_row_is_not_lost_when_velocity_pauses_the_frame(tmp_path):
    position, energy, velocity = (tmp_path / name for name in ("pos.xyz", "run.ener", "vel.xyz"))
    atoms = [("H", [1, 0, 0])]
    _positions(position, [(step, step, -2, atoms) for step in range(3)])
    energy.write_text(
        "# Step Nr. Time[fs] Kin.[a.u.] Temp[K] Pot.[a.u.] Cons Qty[a.u.] UsedTime[s]\n"
        "1 1 0.1 301 -2 -1.9 0.1\n2 2 0.1 302 -2 -1.9 0.1\n"
    )
    _positions(velocity, [(0, 0, -2, atoms)])
    options = _cp2k(
        position,
        last=2,
        allow_partial_tail=True,
        thermo_path=str(energy),
        velocity_path=str(velocity),
        velocity_unit="angstrom/ps",
    )
    store = tmp_path / "ahead.db"
    initial = ingest_aimd_trajectory(store, [options])
    assert initial["frame_count"] == 1
    assert initial["complete_frame_watermark"]["pending_native_step"] == 1
    assert initial["complete_frame_watermark"]["waiting_on"] == str(velocity)
    _positions(velocity, [(step, step, -2, atoms) for step in range(3)])
    final = ingest_aimd_trajectory(store, [dict(options, allow_partial_tail=False)])
    assert final["status"] == "ok" and final["normalized_source_frames_read"] == 2
    assert final["source_bytes_hashed"] == velocity.stat().st_size
    assert get_aimd_frame(store, 1)["thermo"]["temperature_k"] == 301
    assert get_aimd_frame(store, 2)["thermo"]["temperature_k"] == 302


def test_vasp_xml_eof_exposes_only_closed_ionic_blocks_and_rejects_corruption(tmp_path):
    source = tmp_path / "vasprun.xml"
    first = (
        '<modeling><atominfo><array name="atoms"><set><rc><c>H</c></rc></set></array></atominfo>'
        '<calculation><structure><crystal><varray name="basis"><v>5 0 0</v><v>0 5 0</v><v>0 0 5</v>'
        '</varray></crystal><varray name="positions"><v>0.5 0 0</v>'
        "</varray></structure></calculation>"
    )
    source.write_text(first + "<calcula")
    store = tmp_path / "tail.db"
    spec = dict(format="vasprun_xml", path=str(source), allow_partial_tail=True)
    result = ingest_aimd_trajectory(store, [spec])
    assert result["pending_tail"]["code"] == "truncated_xml_tail"
    assert result["frame_count"] == 1
    source.write_text(first + "<calculation></structure>")
    assert ingest_aimd_trajectory(store, [spec])["error"]["code"] == "invalid_or_truncated_xml"
    source.write_text(first + "</modeling>")
    assert ingest_aimd_trajectory(store, [dict(spec, allow_partial_tail=False)])["status"] == "ok"


def test_xdatcar_uses_only_position_aligned_outcar_forces(tmp_path):
    trajectory = tmp_path / "XDATCAR"
    trajectory.write_text("AIMD\n1\n3 0 0\n0 3 0\n0 0 3\nH\n1\nDirect configuration= 1\n0.5 0 0\n")
    outcar = tmp_path / "OUTCAR"
    text = (
        "Iteration 1(1)\naborting loop because EDIFF is reached\n"
        "POSITION TOTAL-FORCE (eV/Angst)\n----------\n4.5 0 0 0.1 0.2 0.3\n"
        "----------\nin kB 10 20 30 1 2 3\nfree energy TOTEN = -2\n"
    )
    outcar.write_text(text)
    spec = dict(path=str(trajectory), log_path=str(outcar), format="vasp_xdatcar")
    store = tmp_path / "aligned.db"
    assert ingest_aimd_trajectory(store, [spec])["status"] == "ok"
    frame = get_aimd_frame(store, 1)
    assert frame["scf"] == "converged"
    assert frame["forces_ev_per_angstrom"] == [[0.1, 0.2, 0.3]]
    assert frame["stress_source"] == "vasp_outcar"
    assert frame["stress_ev_per_angstrom3"] == pytest.approx(
        -0.1 * units.GPa * np.array([10, 20, 30, 2, 3, 1])
    )
    assert frame["thermo"]["hydrostatic_pressure_from_stress_gpa"] == pytest.approx(2.0)
    outcar.write_text(text.replace("4.5", "4.6"))
    error = ingest_aimd_trajectory(tmp_path / "mismatched.db", [spec])["error"]
    assert "positions disagree" in error["message"]


def test_pressure_units_trace_and_distinct_thermodynamic_pressure(tmp_path):
    source, stress, pressure = (
        tmp_path / name for name in ("cp2k.xyz", "stress.csv", "pressure.csv")
    )
    _positions(source, [(0, 0, -2, [("H", [1, 0, 0])])])
    stress.write_text("step,time_fs,xx,yy,zz,yz,xz,xy\n0,0,10,20,30,0,0,0\n")
    pressure.write_text("step,time_fs,pressure\n0,0,20000\n")
    spec = _cp2k(
        source,
        last=0,
        stress_path=str(stress),
        stress_unit="kbar",
        stress_sign="pressure_positive",
        pressure_path=str(pressure),
        pressure_unit="bar",
        pressure_kind="hydrostatic_stress",
    )
    assert ingest_aimd_trajectory(tmp_path / "ok.db", [spec])["status"] == "ok"
    frame = get_aimd_frame(tmp_path / "ok.db", 0)
    assert frame["stress_source"] == "stress_csv"
    assert frame["thermo"]["reported_hydrostatic_pressure_gpa"] == pytest.approx(2.0)
    pressure.write_text("step,time_fs,pressure\n0,0,25000\n")
    error = ingest_aimd_trajectory(tmp_path / "invalid.db", [spec])["error"]
    assert "disagrees with tensor trace" in error["message"]
    thermodynamic = dict(spec, pressure_kind="thermodynamic")
    assert ingest_aimd_trajectory(tmp_path / "thermo.db", [thermodynamic])["status"] == "ok"
    frame = get_aimd_frame(tmp_path / "thermo.db", 0)
    assert frame["thermo"]["reported_thermodynamic_pressure_gpa"] == pytest.approx(2.5)
    assert frame["thermo"]["hydrostatic_pressure_from_stress_gpa"] == pytest.approx(2.0)


def test_variable_time_gap_repair_respects_both_physical_anchors(tmp_path):
    source, repair = (tmp_path / name for name in ("run.xyz", "repair.xyz"))
    atoms = [("H", [1, 0, 0])]
    _positions(source, [(0, 0, -2, atoms), (2, 1.4, -2, atoms)])
    spec = _cp2k(source, last=2)
    patch = _cp2k(repair, last=2, fill_missing_steps=True)
    store = tmp_path / "variable-gap.db"
    assert ingest_aimd_trajectory(store, [spec])["discontinuities"] == 1
    _positions(repair, [(0, 0, -2, atoms), (1, 1.5, -2, atoms), (2, 1.4, -2, atoms)])
    denied = ingest_aimd_trajectory(store, [spec, patch])
    assert denied["frame_count"] == 2
    assert "bracketing frames" in denied["error"]["message"]
    _positions(repair, [(0, 0, -2, atoms), (1, 0.3, -2, atoms), (2, 1.4, -2, atoms)])
    completed = ingest_aimd_trajectory(store, [spec, patch])
    assert completed["discontinuities"] == 0
    assert get_aimd_frame(store, 1)["time_fs"] == pytest.approx(0.3)


def test_cp2k_energy_force_log_labels_the_matching_single_point(tmp_path):
    source, log = tmp_path / "cp2k-pos.xyz", tmp_path / "cp2k.out"
    _positions(source, [(0, 0, -2, [("H", [1, 0, 0])])])
    log.write_text(
        " GLOBAL| Run type                                                ENERGY_FORCE\n"
        " *** SCF run converged in 8 steps ***\n"
        " ENERGY| Total FORCE_EVAL ( QS ) energy [hartree] -2\n"
        " ATOMIC FORCES in [a.u.]\n 1 1 H 0.01 0 0\n SUM OF ATOMIC FORCES\n"
        " STRESS| Analytical stress tensor [GPa]\n"
        " STRESS| x 1 2 3\n STRESS| y 2 4 5\n STRESS| z 3 5 6\n"
    )
    spec = _cp2k(source, last=0, log_path=str(log))
    store = tmp_path / "single-point.db"
    assert ingest_aimd_trajectory(store, [spec])["status"] == "ok"
    label = get_aimd_frame(store, 0)
    assert label["source_calculation_mode"] == "single_point"
    assert label["scf"] == "converged"
    assert label["forces_ev_per_angstrom"][0][0] == pytest.approx(0.01 * units.Hartree / units.Bohr)
    assert label["stress_ev_per_angstrom3"] == pytest.approx(
        -units.GPa * np.array([1, 4, 6, 5, 3, 2])
    )
    log.write_text(log.read_text().replace("[hartree] -2", "[hartree] -3"))
    rejected = ingest_aimd_trajectory(tmp_path / "mismatched.db", [spec])
    assert "aligned energy" in rejected["error"]["message"]


@pytest.mark.parametrize(
    "suffix", [
        "E***",
        "\n *** SCF run NOT converged ***",
        "\n ENERGY| Total FORCE_EVAL ( QS ) energy [hartree] ******",
        "\n ENERGY| Total FORCE_EVAL ( QS ) energy [eV] -2",
    ]
)
def test_cp2k_single_point_rejects_corrupted_or_unfinished_energy(tmp_path, suffix):
    source, log = tmp_path / "cp2k-pos.xyz", tmp_path / "cp2k.out"
    _positions(source, [(0, 0, -2, [("H", [1, 0, 0])])])
    log.write_text(
        " GLOBAL| Run type ENERGY_FORCE\n *** SCF run converged in 8 steps ***\n"
        f" ENERGY| Total FORCE_EVAL ( QS ) energy [hartree] -2{suffix}\n"
    )
    result = ingest_aimd_trajectory(tmp_path / "broken.db", [_cp2k(source, last=0, log_path=str(log))])
    assert result["status"] == "failed" and result["frame_count"] == 0


@pytest.mark.parametrize("second_header", [False, True])
def test_cp2k_single_point_cannot_take_last_of_multiple_evaluations(tmp_path, second_header):
    source, log = tmp_path / "cp2k-pos.xyz", tmp_path / "cp2k.out"
    _positions(source, [(0, 0, -2, [("H", [1, 0, 0])])])
    header = " GLOBAL| Run type ENERGY_FORCE\n"
    block = (
        " *** SCF run converged in 8 steps ***\n"
        " ENERGY| Total FORCE_EVAL ( QS ) energy [hartree] -2\n"
        " ATOMIC FORCES in [a.u.]\n 1 1 H 0.01 0 0\n SUM OF ATOMIC FORCES\n"
    )
    log.write_text(header + block + (header if second_header else "") + block.replace("0.01", "0.02"))
    spec = _cp2k(source, last=0, log_path=str(log))
    result = ingest_aimd_trajectory(tmp_path / "single.db", [spec])
    assert result["status"] == "failed"
    assert "split" in result["error"]["message"]


def test_vasp_variable_time_and_indexed_stress(tmp_path):
    source, times, stress = (tmp_path / name for name in ("XDATCAR", "time.csv", "stress.csv"))
    source.write_text(
        "AIMD\n1\n3 0 0\n0 3 0\n0 0 3\nH\n1\nDirect configuration= 1\n0.5 0 0\n"
        "Direct configuration= 2\n0.4 0 0\nDirect configuration= 3\n0.3 0 0\n"
    )
    times.write_text("step,time_fs\n1,0.2\n2,0.7\n3,1.5\n")
    table = (
        "step,time_fs,xx,yy,zz,yz,xz,xy\n1,0.2,1,2,3,4,5,6\n2,0.7,1,2,3,4,5,6\n3,1.5,1,2,3,4,5,6\n"
    )
    stress.write_text(table)
    spec = dict(
        path=str(source),
        format="vasp_xdatcar",
        time_path=str(times),
        stress_path=str(stress),
        stress_unit="kbar",
        stress_sign="pressure_positive",
        time_offset_fs=6,
        step_offset=10,
    )
    store = tmp_path / "variable.db"
    valid = ingest_aimd_trajectory(store, [spec])
    assert valid["status"] == "ok" and valid["discontinuities"] == 0
    assert get_aimd_frame(store, 13)["time_fs"] == 7.5
    assert get_aimd_frame(store, 12)["stress_ev_per_angstrom3"] == pytest.approx(
        -0.1 * units.GPa * np.arange(1, 7)
    )
    stress.write_text(table.replace("2,0.7,1", "2,0.9,1"))
    rejected = ingest_aimd_trajectory(tmp_path / "mismatch.db", [spec])
    assert "companion time differs" in rejected["error"]["message"]
    stress.write_text(table.replace("3,1.5,1", "2,1.5,1"))
    conflict = ingest_aimd_trajectory(tmp_path / "conflict.db", [spec])
    assert conflict["error"]["code"] == "companion_step_reset"


def test_sealed_suffix_rolls_back_when_an_earlier_replayed_artifact_moves(tmp_path, monkeypatch):
    coords = [tmp_path / f"source-{index}.xyz" for index in range(3)]
    for coord in coords:
        _positions(coord, [(step, step, -2, [("H", [1, 0, 0])]) for step in range(3)])
    specs = [
        _cp2k(path, last=2, step_offset=2 * index, time_offset_fs=2 * index)
        for index, path in enumerate(coords)
    ]
    store = tmp_path / "run.db"
    assert ingest_aimd_trajectory(store, specs)["frame_count"] == 7
    original = coords[1].read_bytes()
    coords[1].write_bytes(original.replace(b"i = 1, time = 1, E = -2", b"i = 1, time = 1, E = -3"))
    parser = aimd_trajectory._append

    def move_after_replay(connection, index, segment, *, meter):
        audit = parser(connection, index, segment, meter=meter)
        if index == 2:
            coords[1].write_bytes(original)
        return audit

    monkeypatch.setattr(aimd_trajectory, "_append", move_after_replay)
    with pytest.raises(ValueError, match="source changed during suffix replacement"):
        ingest_aimd_trajectory(store, specs, replace_changed_suffix=True)
    frame = get_aimd_frame(store, 3, check_source=lambda path: path)
    assert frame["thermo"]["potential_ev"] == pytest.approx(-2 * units.Hartree)


def test_suffix_window_replacement_preserves_prefix_across_processes(tmp_path, monkeypatch):
    source, tail, replacement = (
        tmp_path / name for name in ("first.xyz", "tail.xyz", "replacement.xyz")
    )
    atoms = [("H", [1, 0, 0])]
    _positions(source, [(0, 0, -2, atoms), (1, 1, -2, atoms)])
    _positions(tail, [(0, 0, -2, atoms), (1, 1, -2, atoms)])
    with tail.open("a") as handle:
        handle.write("1\ni=2, time=2, E=-2\n")
    initial = _cp2k(source, last=1)
    open_tail = _cp2k(tail, last=2, step_offset=1, time_offset_fs=1, allow_partial_tail=True)
    store = tmp_path / "window.sqlite"
    assert ingest_aimd_trajectory(store, [initial, open_tail])["frame_count"] == 3
    corrected = dict(open_tail, path=str(replacement), allow_partial_tail=False)
    _positions(replacement, [(0, 0, -2, atoms), (1, 1, -3, atoms), (2, 2, -2, atoms)])
    bad = ingest_aimd_trajectory(store, [corrected], start_segment=1, replace_open_tail_paths=True)
    assert bad["error"]["code"] == "tail_prefix_changed"
    assert get_aimd_frame(store, 2)["thermo"]["potential_ev"] == -2 * units.Hartree
    _positions(replacement, [(0, 0, -2, atoms), (1, 1, -2, atoms), (2, 2, -2, atoms)])
    program = (
        "import json,sys\n"
        "from chem_compute_md.aimd_trajectory import ingest_aimd_trajectory\n"
        "print(json.dumps(ingest_aimd_trajectory(sys.argv[1], [json.loads(sys.argv[2])], "
        "start_segment=1, replace_open_tail_paths=True)))\n"
    )
    children = [
        subprocess.Popen(
            [sys.executable, "-c", program, str(store), json.dumps(corrected)],
            stdout=subprocess.PIPE,
            text=True,
        )
        for _ in range(2)
    ]
    reports = [json.loads(child.communicate(timeout=30)[0]) for child in children]
    assert all(child.returncode == 0 for child in children)
    assert sorted(report["committed_segments_updated"] for report in reports) == [0, 1]
    assert all(
        report["prefix_segments_skipped"] == 1 and report["frame_count"] == 4 for report in reports
    )
    assert get_aimd_frame(store, 3)["source"]["path"] == str(replacement)
    source.write_text("changed")
    with pytest.raises(ValueError, match="cached source bytes have changed"):
        get_aimd_frame(store, 3, check_source=lambda path: path)


def test_velocity_restarts_match_units_and_reject_conflicting_overlap(tmp_path):
    coord_a, coord_b, vel_a, vel_b = (
        tmp_path / name for name in ("a.xyz", "b.xyz", "a.vel", "b.vel")
    )
    atoms = [("H", [1, 0, 0])]
    for coord in (coord_a, coord_b):
        _positions(coord, [(0, 0, -2, atoms), (1, 0.5, -2, atoms)])
    _positions(vel_a, [(0, 0, -2, [("H", [0.01, 0, 0])]), (1, 0.5, -2, [("H", [0.01, 0, 0])])])
    velocity_au = 0.01 * (units.AUT / units.fs) / units.Bohr
    _positions(
        vel_b,
        [(0, 0, -2, [("H", [velocity_au * 2, 0, 0])]), (1, 0.5, -2, [("H", [velocity_au, 0, 0])])],
    )
    first = _cp2k(coord_a, last=1, velocity_path=str(vel_a), velocity_unit="angstrom/fs")
    second = _cp2k(
        coord_b,
        last=1,
        velocity_path=str(vel_b),
        velocity_unit="bohr/atomic_time",
        step_offset=1,
        time_offset_fs=0.5,
    )
    store = tmp_path / "velocities.db"
    denied = ingest_aimd_trajectory(store, [first, second])
    assert denied["frame_count"] == 2 and "velocities differ" in denied["error"]["message"]
    _positions(
        vel_b,
        [(0, 0, -2, [("H", [velocity_au, 0, 0])]), (1, 0.5, -2, [("H", [velocity_au, 0, 0])])],
    )
    resumed = ingest_aimd_trajectory(store, [second], start_segment=1)
    assert resumed["frame_count"] == 3 and resumed["discontinuities"] == 0
    assert get_aimd_frame(store, 2)["velocities_angstrom_per_fs"][0] == pytest.approx([0.01, 0, 0])


def test_cp2k_indexed_forces_keep_explicit_ev_per_angstrom(tmp_path):
    import sqlite3

    pos, force, store = (tmp_path / name for name in ("pos.xyz", "force.xyz", "run.db"))
    _positions(pos, [(0, 0, -2, [("H", [1, 0, 0])])])
    _positions(force, [(0, 0, -2, [("H", [0.01, 0, 0])])])
    spec = _cp2k(pos, last=0, force_path=str(force), cp2k_force_unit="eV/angstrom")
    assert ingest_aimd_trajectory(store, [spec])["status"] == "ok"
    frame = get_aimd_frame(store, 0)
    assert frame["unit_conversion"]["force_to_ev_per_angstrom"] == 1
    assert frame["forces_ev_per_angstrom"][0][0] == 0.01
    # A legacy store cannot be retroactively certified by the reader's installed ASE.
    with sqlite3.connect(store) as conn:
        audit = json.loads(conn.execute("SELECT audit FROM segments").fetchone()[0])
        del audit["unit_conversion"]
        conn.execute("UPDATE segments SET audit=?", (json.dumps(audit),))
    legacy = get_aimd_frame(store, 0)
    assert "unit_conversion" not in legacy
    assert legacy["forces_ev_per_angstrom"] == frame["forces_ev_per_angstrom"]
