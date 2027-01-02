"""Transactional, on-disk normalization of ordered AIMD output segments."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from collections.abc import Callable
from contextlib import closing, contextmanager, suppress
from pathlib import Path

import ase
import numpy as np
from ase.geometry import find_mic

from .aimd_models import Segment, TrajectorySourceError
from .aimd_trajectory_sources import SPARSE_BACKFILL, SourceFrame, indexed_velocity, read_frames

SCHEMA = "chem.compute.md.aimd-trajectory.v1"
NATIVE_PARSER = "chem.compute.md.native-evidence.v2"
RESUME_CURSOR_VERSION = 3
APPLICATION_ID = 0x41494D44
TAIL_ERRORS = {"truncated_frame", "truncated_xml_tail", "incomplete_companion_tail"}
COMPANION_CONFLICTS = {
    "companion_missing_step",
    "companion_step_reset",
    "companion_time_conflict",
    "companion_energy_conflict",
    "companion_force_conflict",
    "companion_atom_order_conflict",
    "companion_stress_conflict",
    "companion_cell_volume_conflict",
}
UNITS = dict(
    positions="angstrom",
    cell="angstrom",
    time="fs",
    forces="eV/angstrom",
    energy="eV",
    temperature="K",
    stress="eV/angstrom^3",
    pressure="GPa",
    velocities="angstrom/fs",
    stress_sign="tensile_positive",
    stress_order=["xx", "yy", "zz", "yz", "xz", "xy"],
)


def _parser_version(source: dict) -> str:
    if source.get("format") == "qe_pw_output" and source.get("input_path"):
        # Prior paired imports retained only chemical symbols, not QE type/if_pos evidence.
        return "chem.compute.md.pwscf-paired.v1"
    if source.get("format") == "cp2k_xyz" and source.get("cell_path"):
        # Old .cell readers reshaped the columns without checking their labels.
        return "chem.compute.md.cp2k-cell.v1"
    # The CP2K-style XYZ reader also supplies indexed force/velocity companions.
    # Earlier versions silently kept the last duplicate step, time or energy.
    # Sealed vasprun.xml now uses the same document checks as a growing tail.
    if (
        source.get("format") in {"cp2k_xyz", "vasprun_xml"}
        or source.get("force_path")
        or source.get("velocity_path")
    ):
        return "chem.compute.md.native-evidence.v3"
    if source.get("format") == "qe_pw_output" or source.get("log_path"):
        return NATIVE_PARSER
    return SCHEMA


_OVERLAP_POLICY = "earliest_frame_retained_after_comparing_geometry_and_common_evidence_and_scf_veto"


def _legacy_fixed_review(source, audit):
    """Advisory only: a new constraint check need not invalidate saved geometries."""
    cp = audit.get("companions", {}).get("cp2k_input", {})
    if (cp.get("run_type") != "GEO_OPT" or source.get("allow_partial_tail")
            or not source.get("log_path") or not source.get("input_path")
            or "fixed_atoms_review_version" in cp):
        return False
    review = cp.get("fixed_atoms_review")
    if not review:
        return "FIXED_ATOMS" in cp.get("sampling_declarations", {}).get("constraint_sections", [])
    return review.get("status") == "unverified" and review.get("reason") in {
        "initial_geo_opt_evaluation_required", "literal_atom_numbers_required",
        "unpaired_geo_opt_evaluation",
    }


def _current_parser(source, audit):
    if audit.get("parser_version") != _parser_version(source):
        return False
    # A legacy join could discard an incoming SCF failure on an unknown anchor.
    if (
        audit.get("overlap_frames")
        and audit.get("overlap_policy") != _OVERLAP_POLICY
        and (source.get("log_path") or source.get("format") in {"vasprun_xml", "qe_pw_output"})
    ):
        return False
    pwscf = audit.get("companions", {}).get("pwscf", {})
    if source.get("qe_upf_paths") and "qe_upf_review" not in pwscf:
        return False
    if pwscf.get("input_calculation") == "scf" and "kpoint_review" not in pwscf:
        return False
    if pwscf.get("input_occupations") == "smearing" and "qe_smearing" not in pwscf:
        return False
    # Older CP2K audits inferred the active thermostat from a parameter
    # subsection. Refresh only stores containing that ambiguous declaration.
    cp2k = audit.get("companions", {}).get("cp2k_input", {})
    if cp2k.get("run_type") in {"ENERGY", "ENERGY_FORCE"} and "static_geometry_review" not in cp2k:
        return False
    thermostat = cp2k.get("sampling_declarations", {}).get("thermostat")
    return thermostat is None or "kind_source" in thermostat


def _json(value) -> str:
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _fingerprint(path: Path) -> tuple:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _receipt(path: Path, *, prefix=None) -> tuple[dict, tuple, bool]:
    stamp = _fingerprint(path)
    matched = False
    with path.open("rb") as handle:
        if prefix is not None and stamp[2] >= prefix["bytes"]:
            digest = hashlib.sha256()
            remaining = prefix["bytes"]
            while remaining and (chunk := handle.read(min(remaining, 1 << 20))):
                digest.update(chunk)
                remaining -= len(chunk)
            matched = not remaining and digest.hexdigest() == prefix["sha256"]
            digest = hashlib.file_digest(handle, lambda: digest).hexdigest()
        else:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if _fingerprint(path) != stamp:
        raise TrajectorySourceError("source_changed", "source changed while hashing", path=path)
    return {"path": str(path), "sha256": digest, "bytes": stamp[2]}, stamp, matched


def _segment_receipts(segment, previous, *, check_path=None, verify_resume=False):
    stored = json.loads(previous["receipts"]) if previous else {}
    audit = json.loads(previous["audit"]) if previous else {}
    fingerprints = audit.get("_file_fingerprints", {})
    can_resume = (
        verify_resume
        and bool(audit.get("_resume_cursor"))
        and audit.get("_resume_cursor_version") == RESUME_CURSOR_VERSION
        and audit["added_frames"] > 0
        and _current_parser(segment.model_dump(), audit)
        and audit["ase_version"] == ase.__version__
    )
    receipts, stamps = {}, {}
    hashed_bytes = 0
    for role, path in segment.paths().items():
        if check_path is not None:
            path = check_path(path)
        stamp = _fingerprint(path)
        old = stored.get(role)
        same_path = old is not None and old["path"] == str(path)
        if same_path and fingerprints.get(role) == list(stamp):
            receipts[role], stamps[role] = stored[role], stamp
        else:
            prefix = None
            if can_resume and same_path:
                prefix = audit.get("_resume_prefixes", {}).get(role)
                if prefix is None and stamp[2] > old["bytes"]:
                    prefix = old
            receipts[role], stamps[role], prefix_matches = _receipt(path, prefix=prefix)
            can_resume = can_resume and (prefix_matches or receipts[role] == old)
            hashed_bytes += stamps[role][2]
        if segment.qe_expected_sha256 and receipts[role]["sha256"] != segment.qe_expected_sha256[role]:
            raise TrajectorySourceError(
                "qe_handoff_artifact_changed",
                f"{role} differs from the sealed PWscf handoff; verify this attempt or import separately",
                path=path,
            )
    return receipts, stamps, hashed_bytes, can_resume


def _connect(path: Path, *, read_only: bool = False) -> sqlite3.Connection:
    mode = "ro" if read_only else "rw"
    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode={mode}", uri=True, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA trusted_schema=OFF")
    return connection


def _check_store(connection: sqlite3.Connection, *, allow_create: bool = False) -> None:
    app = connection.execute("PRAGMA application_id").fetchone()[0]
    version = connection.execute("PRAGMA user_version").fetchone()[0]
    if app == APPLICATION_ID and version == 1:
        return
    existing = connection.execute("SELECT name FROM sqlite_master LIMIT 1").fetchone()
    if not allow_create or app or version or existing:
        raise ValueError("not a supported AIMD trajectory store")
    connection.execute(f"PRAGMA application_id={APPLICATION_ID}")
    connection.execute("PRAGMA user_version=1")
    connection.execute("""
        CREATE TABLE segments (
            idx INTEGER PRIMARY KEY, spec TEXT NOT NULL, receipts TEXT NOT NULL, audit TEXT NOT NULL
        )
    """)
    connection.execute("""
        CREATE TABLE frames (
            step INTEGER PRIMARY KEY, time_fs REAL, segment INTEGER NOT NULL, native_step INTEGER,
            source_frame INTEGER NOT NULL, gap_before INTEGER NOT NULL, structure TEXT NOT NULL,
            thermo TEXT NOT NULL, scf TEXT NOT NULL, forces BLOB
        )
    """)
    connection.execute("""
        CREATE TABLE atom_identity (id INTEGER PRIMARY KEY CHECK (id=1), symbols TEXT, pbc TEXT)
    """)
    connection.execute("CREATE INDEX frames_by_segment ON frames(segment, step)")


def _create_store_exclusively(path: Path) -> None:
    if path.exists():
        return
    fd, temporary = tempfile.mkstemp(prefix=".aimd-", suffix=".sqlite", dir=path.parent)
    os.close(fd)
    staging = Path(temporary)
    try:
        with closing(_connect(staging)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            _check_store(connection, allow_create=True)
        # Another process may have published the complete cache already.
        with suppress(FileExistsError):
            os.link(staging, path)
    finally:
        staging.unlink()


def verify_aimd_sources(
    connection, check_path: Callable[[Path], Path], *, report=False, stamps=None
):
    verified = {}
    result = []
    for row in connection.execute("SELECT idx, spec, receipts FROM segments ORDER BY idx"):
        sources = Segment.model_validate_json(row["spec"]).paths()
        receipts = json.loads(row["receipts"])
        if sources.keys() != receipts.keys():
            raise ValueError("cache_source_manifest_invalid")
        failures = []
        for role, raw_path in sources.items():
            try:
                path = check_path(raw_path)
                if path not in verified:
                    verified[path], stamp, _ = _receipt(path)
                    if stamps is not None:
                        stamps[path] = stamp
                if verified[path] != receipts[role]:
                    raise TrajectorySourceError(
                        "committed_source_changed", "cached source bytes have changed", path=path
                    )
            except (OSError, ValueError) as exc:
                if not report:
                    raise
                detail = (
                    exc.as_dict()
                    if isinstance(exc, TrajectorySourceError)
                    else {"path": str(raw_path), "code": "source_unavailable", "message": str(exc)}
                )
                failures.append({"role": role, **detail})
        result.append({"index": row["idx"], "verified": not failures, "failures": failures})
    return result


@contextmanager
def trajectory_snapshot(
    store_path: str | Path, *, check_source=None, cache_write=False, recheck_sources=False
):
    """Read one consistent snapshot and optionally commit derived index entries."""
    with closing(_connect(Path(store_path), read_only=not cache_write)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE" if cache_write else "BEGIN")
        _check_store(connection)
        stamps = {} if cache_write or recheck_sources else None
        if check_source is not None:
            verify_aimd_sources(connection, check_source, stamps=stamps)
        yield connection
        for path, stamp in (stamps or {}).items():
            if _fingerprint(path) != stamp:
                raise TrajectorySourceError(
                    "source_changed",
                    "source changed while reading the trajectory snapshot",
                    path=path,
                )


def trajectory_metadata(connection: sqlite3.Connection, *, extent: bool = True) -> dict:
    identity = connection.execute("SELECT symbols, pbc FROM atom_identity WHERE id=1").fetchone()
    segments = [
        dict(
            index=row["idx"],
            source=json.loads(row["spec"]),
            artifacts=json.loads(row["receipts"]),
            **{
                name: value
                for name, value in json.loads(row["audit"]).items()
                if not name.startswith("_")
            },
        )
        for row in connection.execute("SELECT * FROM segments ORDER BY idx")
    ]
    metadata = dict(
        schema_version=SCHEMA,
        units=UNITS,
        variable_cell=any(segment["cell_changed"] for segment in segments) if segments else None,
        symbols=json.loads(identity["symbols"]) if identity else [],
        pbc=json.loads(identity["pbc"]) if identity else None,
        atom_identity_basis="zero_based_file_order_and_element_sequence",
        same_element_permutations_verifiable=False,
        segments=segments,
        scientific_qualification="not_evaluated",
    )
    for item in segments:
        if not _current_parser(item["source"], item):
            metadata["parser_refresh_from_segment"] = item["index"]
            break
    for item in segments:
        if not _legacy_fixed_review(item["source"], item):
            continue
        start = item["index"]
        suffix = segments[start:]
        metadata["cp2k_fixed_atoms_refresh"] = dict(
            reason="legacy_unverified_fixed_atoms_review",
            from_segment=start,
            next_step="Inspect with report_stale_segments=true. Verify original files before replay. "
                      "Use ordered segments.items[].source in a new store_path to retain the old cache.",
            scope="Reparse may check QUICKSTEP startup, LIST ranges and tail positions. "
                  "No mask inferred from the cache.",
        )
        if not any(seg["source"].get("allow_partial_tail") or
                   (start and seg["source"].get("fill_missing_steps")) for seg in suffix):
            metadata["cp2k_fixed_atoms_refresh"]["optional_suffix_replay"] = dict(
                operation="ingest", start_segment=start, replace_changed_suffix=True,
                requires="Resupply all original segments from start_segment through the end, "
                         "with confirmed expected_last_step for each. This replaces cached rows.",
            )
        break
    if extent:
        first, last = connection.execute(
            "SELECT (SELECT step FROM frames ORDER BY step LIMIT 1), "
            "(SELECT step FROM frames ORDER BY step DESC LIMIT 1)"
        ).fetchone()
        repaired = any(segment["recovered_frames"] for segment in segments)
        if repaired:
            gaps = connection.execute("SELECT COUNT(*) FROM frames WHERE gap_before=1").fetchone()[
                0
            ]
        else:
            gaps = sum(segment["gaps"] for segment in segments)
        n = sum(segment["added_frames"] + segment["recovered_frames"] for segment in segments)
        metadata.update(frame_count=n, first_step=first, last_step=last, discontinuities=gaps)
    return metadata


def decode_frame(row: sqlite3.Row, natoms: int) -> dict:
    frame = dict(row)
    frame.update(json.loads(frame.pop("structure")))
    frame["thermo"] = json.loads(frame["thermo"])
    if frame["forces"] is not None:
        frame["forces"] = np.frombuffer(frame["forces"], dtype="<f8").reshape(natoms, 3)
    return frame


def get_aimd_frame(store_path: str | Path, step: int, *, check_source=None) -> dict:
    """Return one serialized frame with its ordered atom identity and artifact receipts."""
    with trajectory_snapshot(store_path, check_source=check_source) as connection:
        return read_aimd_frame(connection, step, review_forces=True)


def _qe_relax_forces(pwscf, forces):
    """Describe input-axis projection separately from the original stdout vectors."""
    review = dict(
        status="raw_only",
        units="eV/angstrom",
        atom_index_base=0,
        scope="Whole-frame maxima of Cartesian atom norms. Raw stdout forces on fixed sites "
        "need not vanish. Projection uses input if_pos only, not XML or the optimizer's "
        "stopping test. SCF convergence does not establish geometry convergence.",
    )
    if forces is None:
        return dict(review, status="not_printed")
    raw = np.linalg.norm(forces, axis=1)

    def maximum(norms, indices):
        if not len(indices):
            return None
        index = int(indices[np.argmax(norms[indices])])
        return dict(atom_index=index, norm_ev_per_angstrom=float(norms[index]))

    review["raw_max"] = maximum(raw, np.arange(len(raw)))
    metadata = pwscf.get("input_metadata") or {}
    sites = metadata.get("sites") or {}
    flags = sites.get("explicit_cartesian_if_pos")
    if not flags:
        return dict(review, reason="no_explicit_input_if_pos")
    if (
        pwscf.get("site_label_check") != "matched"
        or pwscf.get("force_type_check") != "observed_rows_match_input"
        or len(sites.get("atom_types_1based", [])) != len(raw)
    ):
        return dict(review, reason="unverified_atom_order")
    if metadata.get("sampling_declarations", {}).get("constraints_card") is not False:
        return dict(review, reason="additional_constraints_not_projected")
    mask = np.ones(forces.shape, dtype=int)
    for row in flags:
        mask[row["atom_1based"] - 1] = row["if_pos"]
    projected = forces * mask
    mobile = np.flatnonzero(mask.any(axis=1))
    free = np.flatnonzero(mask.all(axis=1))
    return dict(
        review,
        status="input_if_pos_projection",
        basis="cartesian",
        mask_source="Paired QE input ATOMIC_POSITIONS; omitted rows in this mask use QE 1 1 1.",
        explicit_rows=len(flags),
        if_pos=mask.tolist(),
        fully_free_atoms=len(free),
        fixed_atoms=len(raw) - len(mobile),
        partially_free_atoms=len(mobile) - len(free),
        projected_forces_ev_per_angstrom=projected.tolist(),
        projected_max=maximum(np.linalg.norm(projected, axis=1), mobile),
        fully_free_max=maximum(raw, free),
    )


def cp2k_optimization_evidence(companions, native_step, scf):
    """Review a numbered geometry without assigning an unnumbered evaluation to it."""
    review = {}
    if boundary := companions.get("cp2k_optimization_boundary"):
        review["source_optimization_boundary"] = boundary
    if stop := companions.get("cp2k_optimization_termination"):
        review["source_optimization_termination"] = stop
        if endpoint := companions.get("cp2k_optimization_endpoint"):
            details = endpoint.copy()
            closed = details.pop("closed")
            ambiguous = details.pop("ambiguous")
            number = details["last_numbered_step"]
            role = "unverified"
            if number is not None and not ambiguous and stop not in {"multiple_runs", "conflicting_markers"}:
                if native_step < number:
                    role = "intermediate"
                elif (native_step == number and closed and details["program_ended"]
                      and scf == "converged" and stop in {"converged", "step_limit"}):
                    role = stop + "_numbered_step"
            review["cp2k_optimization_frame"] = dict(role=role, **details)
    return review


def read_aimd_frame(connection: sqlite3.Connection, step: int, *, review_forces=False) -> dict:
    row = connection.execute("SELECT * FROM frames WHERE step=?", (step,)).fetchone()
    if row is None:
        raise ValueError(f"no committed AIMD frame at step {step}")
    identity = connection.execute("SELECT symbols, pbc FROM atom_identity WHERE id=1").fetchone()
    symbols = json.loads(identity["symbols"])
    frame = decode_frame(row, len(symbols))
    segment = connection.execute(
        "SELECT spec, receipts, audit FROM segments WHERE idx=?", (frame["segment"],)
    ).fetchone()
    forces = frame.pop("forces")
    source = json.loads(segment["spec"])
    audit = json.loads(segment["audit"])
    if conversion := audit.get("unit_conversion"):
        frame["unit_conversion"] = conversion
        if forces is not None:
            origin = frame["force_source"]
            unit = (source["cp2k_force_unit"] if origin == "indexed_xyz"
                    else conversion["energy_unit"] + "/bohr")
            conversion.update(
                force_source=origin, force_unit=unit,
                force_to_ev_per_angstrom=1.0 if unit == "eV/angstrom"
                else conversion["energy_to_ev"] / conversion["bohr_to_angstrom"],
            )
    cp2k = audit.get("companions", {}).get("cp2k_input", {})
    if review := cp2k.get("fixed_atoms_review"):
        artifacts = json.loads(segment["receipts"])
        frame["cp2k_fixed_atoms"] = dict(
            review, input_sha256=artifacts["input_path"]["sha256"],
            log_sha256=artifacts.get("log_path", {}).get("sha256"),
        )
    frame.update(cp2k_optimization_evidence(audit.get("companions", {}), frame["native_step"], frame["scf"]))
    pwscf = audit.get("companions", {}).get("pwscf", {})
    if pwscf:
        frame["qe_upf_review"] = pwscf.get("qe_upf_review", {"check": "unbound"})
    if review_forces and pwscf.get("input_calculation") == "relax":
        frame["qe_relax_force_review"] = _qe_relax_forces(pwscf, forces)
    if "input_cutoffs_ry" in pwscf:
        frame["qe_input_cutoffs_ry"] = pwscf["input_cutoffs_ry"]
    if "kpoint_review" in pwscf:
        frame["qe_kpoint_review"] = pwscf["kpoint_review"]
    smearing = pwscf.get("qe_smearing")
    if smearing:
        frame["qe_smearing"] = smearing
    if _legacy_fixed_review(source, audit):
        frame["cp2k_fixed_atoms_refresh"] = dict(
            reason="legacy_unverified_fixed_atoms_review", operation="inspect", report_stale_segments=True
        )
    if not _current_parser(source, audit):
        frame["parser_refresh_from_segment"] = frame["segment"]
    return dict(
        schema_version=SCHEMA,
        units=UNITS,
        atom_index_base=0,
        symbols=symbols,
        pbc=json.loads(identity["pbc"]),
        source=source,
        artifacts=json.loads(segment["receipts"]),
        source_calculation_mode=audit.get("calculation_mode", "unknown"),
        forces_ev_per_angstrom=forces.tolist() if forces is not None else None,
        **frame,
    )


def _check_overlap(old, incoming: SourceFrame, pbc) -> None:
    structure = json.loads(old["structure"])
    cell = np.asarray(structure["cell_angstrom"])
    if not np.allclose(incoming.cell, cell, rtol=0, atol=2e-6):
        raise ValueError("overlap cell differs by more than 2e-6 Å")
    displacement = incoming.positions - np.asarray(structure["positions_angstrom"])
    _, distances = find_mic(displacement, cell, pbc)
    if np.any(distances > 2e-5):
        raise ValueError("overlap geometry differs after minimum-image reduction")
    if (
        old["time_fs"] is not None
        and incoming.time_fs is not None
        and abs(old["time_fs"] - incoming.time_fs) > 0.001
    ):
        raise ValueError("overlap time differs by more than 0.001 fs")
    energies = json.loads(old["thermo"])
    for key, value in incoming.thermo.items():
        if (
            key in energies
            and value is not None
            and energies[key] is not None
            and abs(value - energies[key]) > (0.1 if key == "temperature_k" else 0.002)
        ):
            raise ValueError(f"overlap {key} differs")
    if old["forces"] is not None and incoming.forces is not None:
        forces = np.frombuffer(old["forces"], dtype="<f8").reshape(incoming.forces.shape)
        if not np.allclose(forces, incoming.forces, rtol=0, atol=2e-5):
            raise ValueError("overlap forces differ by more than 2e-5 eV/Å")
    if (
        structure.get("stress_ev_per_angstrom3") is not None
        and incoming.stress is not None
        and not np.allclose(
            structure["stress_ev_per_angstrom3"], incoming.stress, rtol=0, atol=1e-6
        )
    ):
        raise ValueError("overlap stress differs")
    # The retained frame belongs to the earlier source. Do not relabel it
    # from a later run, or silently admit a failed step to sampling as unknown.
    if old["scf"] == "unknown" and incoming.scf_status not in {"unknown", "converged"}:
        raise ValueError(
            f"overlap SCF {incoming.scf_status} would be hidden by the retained unknown frame; "
            "verify both evaluations and supply the earlier SCF evidence"
        )
    if "unknown" not in (old["scf"], incoming.scf_status) and old["scf"] != incoming.scf_status:
        raise ValueError("overlap SCF evidence disagrees")
    old_velocity = structure.get("velocities_angstrom_per_fs")
    if (
        old_velocity is not None
        and incoming.velocities is not None
        and not np.allclose(
            old_velocity,
            incoming.velocities,
            rtol=0,
            atol=1e-6,
        )
    ):
        raise ValueError("overlap velocities differ")


def _insert(connection, index: int, step: int, frame: SourceFrame, gap: bool) -> None:
    structure = {
        "positions_angstrom": frame.positions.tolist(),
        "cell_angstrom": frame.cell.tolist(),
        "stress_ev_per_angstrom3": frame.stress.tolist() if frame.stress is not None else None,
        "stress_source": frame.stress_source,
    }
    if frame.velocities is not None:
        structure["velocities_angstrom_per_fs"] = frame.velocities.tolist()
        structure["velocity_source"] = frame.velocity_source
    if frame.force_source is not None:
        structure["force_source"] = frame.force_source
    force_blob = (
        frame.forces.astype("<f8", copy=False).tobytes() if frame.forces is not None else None
    )
    connection.execute(
        "INSERT INTO frames VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            step,
            frame.time_fs,
            index,
            frame.native_step,
            frame.source_frame,
            int(gap),
            _json(structure),
            _json(frame.thermo),
            frame.scf_status,
            force_blob,
        ),
    )


def _fill_missing(connection, index, step, frame, segment, anchor):
    bounds = [
        connection.execute(
            f"SELECT step, time_fs FROM frames WHERE step {operator} ? ORDER BY step {order} LIMIT 1",
            (step,),
        ).fetchone()
        for operator, order in (("<", "DESC"), (">", "ASC"))
    ]
    left, right = bounds
    if (
        left is None
        or right is None
        or left["step"] != anchor
        or (step - left["step"]) % segment.step_interval
        or (right["step"] - left["step"]) % segment.step_interval
    ):
        raise ValueError("gap repair must be bracketed and on the expected step grid")
    if frame.time_fs is None or any(row["time_fs"] is None for row in bounds):
        raise ValueError("gap repair requires bracketed physical times")
    if not left["time_fs"] < frame.time_fs < right["time_fs"]:
        raise ValueError("gap repair time disagrees with bracketing frames")
    if segment.timestep_fs is not None and any(
        abs(frame.time_fs - bound["time_fs"] - segment.timestep_fs * (step - bound["step"])) > 0.001
        for bound in bounds
    ):
        raise ValueError("gap repair time disagrees with the declared fixed timestep")
    _insert(connection, index, step, frame, step - left["step"] != segment.step_interval)
    return right["step"]


def _segment_frames(segment, companions, *, resume=None, late_velocity=None):
    try:
        yield from read_frames(segment, companions, resume=resume, late_velocity=late_velocity)
    except TrajectorySourceError as exc:
        pausable = exc.code in TAIL_ERRORS or (
            segment.pause_on_companion_conflict and exc.code in COMPANION_CONFLICTS
        )
        if not segment.allow_partial_tail or not pausable:
            raise
        companions["pending_tail"] = exc.as_dict()


def _store_late_velocity(connection, index, segment, symbols, native_step, row):
    step = native_step + segment.step_offset
    current = connection.execute(
        "SELECT segment, native_step, time_fs, structure FROM frames WHERE step=?", (step,)
    ).fetchone()
    if current is None or current["segment"] != index or current["native_step"] != native_step:
        return False
    structure = json.loads(current["structure"])
    if structure.get("velocities_angstrom_per_fs") is not None:
        return False
    try:
        time, velocity = indexed_velocity(segment, row, symbols, native_step)
    except ValueError:
        return False
    if time + segment.time_offset_fs != current["time_fs"]:
        return False
    structure["velocities_angstrom_per_fs"] = velocity.tolist()
    structure["velocity_source"] = "indexed_xyz"
    connection.execute("UPDATE frames SET structure=? WHERE step=?", (_json(structure), step))
    return True


def _unit_conversion(segment, prior_audit):
    """Freeze parser factors at ingest; never reconstruct old evidence with today's ASE."""
    if segment.format == "qe_pw_output":
        from ase.io.espresso import units

        provider, energy_unit = "ase.io.espresso.units", "Ry"
        factor, bohr = units["Ry"], units["Bohr"]
    elif segment.format == "cp2k_xyz":
        from ase import units

        provider, energy_unit = "ase.units", "hartree"
        factor, bohr = units.Hartree, units.Bohr
    else:
        return {}
    conversion = dict(
        provider=provider, ase_version=ase.__version__, energy_unit=energy_unit,
        energy_to_ev=factor, bohr_to_angstrom=bohr,
    )
    # A resumed segment may contain previously committed rows with unknown factors.
    if prior_audit is not None and prior_audit.get("unit_conversion") != conversion:
        return {}
    return {"unit_conversion": conversion}


def _optimization_boundary(previous, current, overlap):
    """Assess only the saved GEO_OPT boundary, never restoration of optimizer state."""
    inputs = [side.get("cp2k_input", {}) for side in (previous, current)]
    if not overlap:
        return "missing_initial_overlap"
    if any(item.get("run_type") != "GEO_OPT" for item in inputs):
        return "unverified_input_pair"
    if any(side.get("cp2k_optimization_termination") in (None, "multiple_runs", "conflicting_markers")
           for side in (previous, current)):
        return "unverified_log_pair"
    if not any(item["sampling_declarations"]["constraint_sections"] for item in inputs):
        return "overlap_only"
    masks = [item.get("fixed_atoms_review", {}) for item in inputs]
    if any(review.get("status") != "input_geometry_matched" for review in masks):
        return "unverified_fixed_atoms"
    if any(masks[0][key] != masks[1][key] for key in ("active_mask", "mask_basis")):
        return "fixed_atoms_changed"
    return "overlap_and_fixed_atoms_matched"


def _append(connection, index: int, segment: Segment, *, prior_audit=None, meter=None) -> dict:
    previous = connection.execute(
        "SELECT step, time_fs, segment, structure FROM frames ORDER BY step DESC LIMIT 1"
    ).fetchone()
    last_step, last_time, last_segment, previous_structure = (
        previous if previous else (None, None, None, None)
    )
    reference_cell = (
        np.asarray(json.loads(previous_structure)["cell_angstrom"]) if previous_structure else None
    )
    cell_changed = False
    last_known_time = last_time
    if last_step is not None and last_time is None:
        earlier = connection.execute(
            "SELECT time_fs FROM frames WHERE time_fs IS NOT NULL ORDER BY step DESC LIMIT 1"
        ).fetchone()
        last_known_time = earlier[0] if earlier else None
    prior = connection.execute(
        "SELECT spec, audit FROM segments WHERE idx=?", (last_segment,)
    ).fetchone()
    prior_spec = json.loads(prior["spec"]) if prior else None
    if prior_spec and (
        Segment.model_validate(prior_spec).engine != segment.engine
        or prior_spec["method_ref"] != segment.method_ref
        or prior_spec.get("trajectory_id") != segment.trajectory_id
    ):
        raise TrajectorySourceError(
            "method_changed",
            "use separate stores for distinct engines, method references or trajectories",
            path=segment.path,
        )
    identity = connection.execute("SELECT symbols, pbc FROM atom_identity WHERE id=1").fetchone()
    symbols = tuple(json.loads(identity["symbols"])) if identity else None
    if identity and tuple(json.loads(identity["pbc"])) != segment.pbc:
        raise TrajectorySourceError("periodicity_changed", "PBC flags changed", path=segment.path)
    companions = {}
    added, overlaps, gaps, rows, observed_last = 0, 0, 0, 0, None
    last_overlap = first_new_step = None
    missing_boundary_overlap = False
    recovered = 0
    observed_modes = set()
    repair_left, pending_right = None, None
    resume = None
    late_velocity_count = 0

    def late_velocity(step, row):
        nonlocal late_velocity_count
        if not _store_late_velocity(connection, index, segment, symbols, step, row):
            return False
        late_velocity_count += 1
        return True

    if prior_audit is not None:
        rows = prior_audit["source_frames"]
        added = prior_audit["added_frames"]
        overlaps = prior_audit["overlap_frames"]
        gaps = prior_audit["gaps"]
        cell_changed = prior_audit["cell_changed"]
        missing_boundary_overlap = prior_audit["missing_boundary_overlap"]
        observed_last = prior_audit["last_native_step_observed"]
        observed_modes.add(prior_audit["calculation_mode"])
        resume = prior_audit["_resume_cursor"]
        companions["_resume_cursor"] = resume
    for frame in _segment_frames(
        segment, companions, resume=resume, late_velocity=late_velocity if resume else None
    ):
        if meter is not None:
            meter["normalized_source_frames_read"] += 1
        rows += 1
        observed_modes.add(frame.calculation_mode)
        observed_last = frame.native_step
        if (
            rows == 1
            and segment.format == "mlmd_extxyz"
            and prior is not None
            and json.loads(prior["audit"])["companions"]["mlmd"] != companions["mlmd"]
        ):
            raise TrajectorySourceError(
                "mlmd_source_changed",
                "MLMD model, parent, constraints or integration clock changed",
                path=segment.path,
                step=frame.native_step,
            )
        if rows == 1 and segment.first_native_step not in (None, frame.native_step):
            raise TrajectorySourceError(
                "unexpected_first_step",
                "declared first native step differs from source",
                path=segment.path,
                step=frame.native_step,
            )
        step = frame.native_step + segment.step_offset
        if pending_right is not None and step > pending_right:
            raise TrajectorySourceError(
                "gap_repair_anchor_missing",
                "restart did not verify the right anchor",
                path=segment.path,
                step=frame.native_step,
            )
        if symbols is None:
            symbols = frame.symbols
            connection.execute(
                "INSERT INTO atom_identity VALUES (1, ?, ?)", (_json(symbols), _json(segment.pbc))
            )
        if frame.symbols != symbols:
            raise TrajectorySourceError(
                "atom_identity_changed",
                "ordered atom symbols changed",
                path=segment.path,
                step=frame.native_step,
            )
        if last_step is not None and step <= last_step:
            old = connection.execute("SELECT * FROM frames WHERE step=?", (step,)).fetchone()
            try:
                if old is None and segment.fill_missing_steps:
                    pending_right = _fill_missing(
                        connection, index, step, frame, segment, repair_left
                    )
                    repair_left = step
                    recovered += 1
                    if (
                        reference_cell is not None
                        and np.max(np.abs(reference_cell - frame.cell)) > 2e-6
                    ):
                        cell_changed = True
                    continue
                if old is None:
                    raise ValueError("overlap lands on a missing historical step")
                _check_overlap(old, frame, segment.pbc)
                if pending_right == step:
                    stored = connection.execute(
                        "SELECT spec FROM segments WHERE idx=?", (old["segment"],)
                    ).fetchone()
                    recorded_stride = json.loads(stored["spec"])["step_interval"]
                    if step - repair_left == segment.step_interval == recorded_stride:
                        connection.execute("UPDATE frames SET gap_before=0 WHERE step=?", (step,))
                    pending_right = None
            except ValueError as exc:
                raise TrajectorySourceError(
                    "restart_overlap_conflict", str(exc), path=segment.path, step=frame.native_step
                ) from exc
            overlaps += 1
            last_overlap = step
            repair_left = step
            continue
        gap = last_step is not None and step - last_step != segment.step_interval
        if added == 0:
            first_new_step = step
            missing_boundary_overlap = last_overlap is not None and last_overlap != last_step
            gap |= missing_boundary_overlap or bool(
                prior_spec and prior_spec["step_interval"] != segment.step_interval
            )
        if frame.time_fs is not None and last_known_time is not None:
            if frame.time_fs <= last_known_time:
                raise TrajectorySourceError(
                    "nonmonotone_time",
                    "time must increase across stored steps; check restart offsets",
                    path=segment.path,
                    step=frame.native_step,
                )
            if segment.timestep_fs is not None and not gap and last_time is not None:
                gap = (
                    abs(frame.time_fs - last_time - segment.timestep_fs * (step - last_step))
                    > 0.001
                )
        if last_step is not None and (frame.time_fs is None) != (last_time is None):
            gap = True
        if reference_cell is None:
            reference_cell = frame.cell
        elif not cell_changed:
            cell_changed = bool(np.max(np.abs(reference_cell - frame.cell)) > 2e-6)
        try:
            _insert(connection, index, step, frame, gap)
        except (ValueError, OverflowError) as exc:
            raise TrajectorySourceError(
                "invalid_frame_value", str(exc), path=segment.path, step=frame.native_step
            ) from exc
        if frame.time_fs is not None:
            last_known_time = frame.time_fs
        last_time = frame.time_fs
        last_step = step
        added += 1
        gaps += int(gap)
    if pending_right is not None:
        raise TrajectorySourceError(
            "gap_repair_anchor_missing",
            "restart ended before verifying the right anchor",
            path=segment.path,
            step=observed_last,
        )
    expected_end = segment.expected_last_step
    pending = companions.pop("pending_tail", None)
    resume_cursor = companions.pop("_resume_cursor", None)
    if (not rows and pending is None) or (
        expected_end is not None
        and expected_end != observed_last
        and (
            not segment.allow_partial_tail
            or (observed_last is not None and observed_last > expected_end)
        )
    ):
        raise TrajectorySourceError(
            "incomplete_segment",
            f"expected last native step {segment.expected_last_step}; found {observed_last}",
            path=segment.path,
            step=observed_last,
        )
    cp2k = companions.get("cp2k_input", {})
    if "fixed_atoms_review" in cp2k:
        cp2k["fixed_atoms_review_version"] = "quickstep-startup.v1"
    if "fixed_atoms_review" in cp2k and companions.get("cp2k_optimization_termination") == "multiple_runs":
        cp2k["fixed_atoms_review"] = dict(status="unverified", reason="multiple_runs")
    if (previous and first_new_step is not None and last_segment != index
            and not segment.fill_missing_steps and (
                cp2k.get("run_type") == "GEO_OPT" or "cp2k_optimization_termination" in companions
            )):
        # A consecutive step number alone is not a checked restart. Wait for the
        # complete segment, since a later displacement can invalidate a fixed layer.
        anchor = previous["step"]
        overlap = last_overlap == anchor == segment.step_offset
        missing_boundary_overlap |= not overlap
        check = _optimization_boundary(json.loads(prior["audit"])["companions"], companions, overlap)
        companions["cp2k_optimization_boundary"] = dict(
            check=check, previous_segment=last_segment, previous_step=anchor,
            first_new_step=first_new_step, initial_overlap=overlap,
            scope="Saved configurations only; not proof of a checkpoint restart or convergence.",
        )
        if check not in {"overlap_only", "overlap_and_fixed_atoms_matched"}:
            gaps += connection.execute(
                "UPDATE frames SET gap_before=1 WHERE step=? AND gap_before=0", (first_new_step,)
            ).rowcount
    if segment.input_path and companions.get("pwscf", {}).get("input_calculation") == "scf":
        # Capture the actual paired input during ingestion; do not reconstruct
        # missing cutoffs from stdout rounding, method names or QE defaults.
        from io import StringIO

        from ase.io.espresso import read_fortran_namelist

        from .aimd_pwscf import _read_text

        system = read_fortran_namelist(StringIO(_read_text(segment.input_path, 1024 * 1024)))[0]["system"]
        companions["pwscf"]["input_cutoffs_ry"] = {
            key: value for key in ("ecutwfc", "ecutrho")
            if type(value := system.get(key)) in (int, float) and np.isfinite(value) and value > 0
        }
    if segment.qe_upf_paths:
        from .aimd_engine_run import qe_upf_review

        companions["pwscf"]["qe_upf_review"] = qe_upf_review(segment)
    return dict(
        **_unit_conversion(segment, prior_audit),
        source_frames=rows,
        added_frames=added,
        recovered_frames=recovered,
        calculation_mode=next(iter(observed_modes)) if len(observed_modes) == 1 else "mixed",
        overlap_frames=overlaps,
        gaps=gaps,
        cell_changed=cell_changed,
        companions=companions,
        expected_end_verified=expected_end is not None and observed_last == expected_end,
        last_native_step_observed=observed_last,
        pending_tail=pending,
        complete_frame_watermark=dict(
            native_step=observed_last,
            step=observed_last + segment.step_offset if observed_last is not None else None,
            pending_native_step=pending["native_step"] if pending else None,
            waiting_on=pending["path"] if pending else None,
        ),
        open_segment=segment.allow_partial_tail,
        overlap_policy=_OVERLAP_POLICY,
        missing_boundary_overlap=missing_boundary_overlap,
        velocity_continuity="unknown",
        source_units=(
            dict(position="angstrom", cell="angstrom", time="fs", mlp_energy="eV", momenta="ASE")
            if segment.format == "mlmd_extxyz"
            else dict(
                position_xyz=segment.cp2k_position_unit,
                force_xyz=segment.cp2k_force_unit,
                force_log="hartree/bohr",
                energy="hartree",
                cell="angstrom",
                time="fs",
            )
            if segment.format == "cp2k_xyz"
            else dict(
                position="PWscf printed units", force="Ry/bohr", energy="Ry", stress="Ry/bohr^3"
            )
            if segment.format == "qe_pw_output"
            else dict(
                position="fractional",
                force="eV/angstrom" if segment.format == "vasprun_xml" else None,
                force_xyz=segment.vasp_force_unit,
                energy="eV",
                cell="angstrom",
                timestep="fs",
            )
        ),
        parser_version=_parser_version(segment.model_dump()),
        ase_version=ase.__version__,
        _resume_cursor_version=RESUME_CURSOR_VERSION if resume_cursor else None,
        _resume_cursor=resume_cursor if segment.allow_partial_tail else None,
        _late_velocity_frames_updated=late_velocity_count,
    )


def _hash_prefix(path, length):
    digest = hashlib.sha256()
    remaining = length
    with path.open("rb") as handle:
        while remaining and (chunk := handle.read(min(remaining, 1 << 20))):
            digest.update(chunk)
            remaining -= len(chunk)
    return digest.hexdigest(), length - remaining


def _record_conflicted_prefix(segment, audit, receipts, meter, *, verified_prefixes=None):
    conflict = audit["pending_tail"]
    cursor = audit["_resume_cursor"]
    if not cursor:
        return
    pending_path = (
        conflict["path"]
        if conflict and conflict["code"] in TAIL_ERRORS | COMPANION_CONFLICTS
        else None
    )
    for role, path in segment.paths().items():
        stream = cursor["streams"].get(role.removesuffix("_path"))
        if stream is None:
            continue
        # XML trailers and the unfinished native log record can be replaced when they complete.
        if (
            str(path) != pending_path
            and role != "log_path"
            and (role != "path" or segment.format != "vasprun_xml")
        ):
            continue
        offset = stream.get("offset")
        if offset is None or not 0 < offset <= receipts[role]["bytes"]:
            continue
        if offset == receipts[role]["bytes"]:
            audit.setdefault("_resume_prefixes", {})[role] = receipts[role]
            continue
        prior = (verified_prefixes or {}).get(role)
        if prior is not None and prior["bytes"] == offset:
            audit.setdefault("_resume_prefixes", {})[role] = prior
            continue
        digest, consumed = _hash_prefix(path, offset)
        meter["source_bytes_hashed"] += consumed
        if consumed == offset:
            audit.setdefault("_resume_prefixes", {})[role] = dict(sha256=digest, bytes=offset)


def _replace_open_segment(connection, index, segment, *, meter):
    # SQLite spills the preserved prefix to disk. The replacement is transactional.
    connection.execute(
        "CREATE TEMP TABLE prior_tail AS SELECT * FROM frames WHERE segment=?", (index,)
    )
    connection.execute("CREATE UNIQUE INDEX temp.prior_tail_step ON prior_tail(step)")
    connection.execute("DELETE FROM frames WHERE segment=?", (index,))
    audit = _append(connection, index, segment, meter=meter)
    identity = connection.execute("SELECT symbols FROM atom_identity").fetchone()
    natoms = len(json.loads(identity[0])) if identity else 0
    # Equal encoded rows have equal evidence. Decode only differences that may be a valid backfill.
    changes = connection.execute("""
        SELECT old.* FROM prior_tail AS old
        LEFT JOIN frames AS new ON new.step=old.step AND new.segment=old.segment
        WHERE new.step IS NULL OR new.native_step IS NOT old.native_step
          OR new.source_frame IS NOT old.source_frame OR new.time_fs IS NOT old.time_fs
          OR new.gap_before IS NOT old.gap_before OR new.structure IS NOT old.structure
          OR new.thermo IS NOT old.thermo OR new.scf IS NOT old.scf OR new.forces IS NOT old.forces
        ORDER BY old.step
    """)
    for old in changes:
        new = connection.execute(
            "SELECT * FROM frames WHERE step=? AND segment=?", (old["step"], index)
        ).fetchone()
        if new is None:
            raise TrajectorySourceError(
                "tail_prefix_changed",
                "rewritten tail lost a committed frame",
                path=segment.path,
                step=old["native_step"],
            )
        frame = decode_frame(new, natoms)
        previous = decode_frame(old, natoms)
        for field in (
            "native_step",
            "source_frame",
            "positions_angstrom",
            "cell_angstrom",
            "time_fs",
            "gap_before",
        ):
            if frame[field] != previous[field]:
                raise TrajectorySourceError(
                    "tail_prefix_changed",
                    f"rewritten tail changed committed {field}",
                    path=segment.path,
                    step=old["native_step"],
                )
        lost_fields = any(
            frame["thermo"].get(key) != value for key, value in previous["thermo"].items()
        )
        lost_forces = previous["forces"] is not None and not np.array_equal(
            previous["forces"], frame["forces"]
        )
        lost_scf = previous["scf"] != "unknown" and previous["scf"] != frame["scf"]
        stress_key = "stress_ev_per_angstrom3"
        lost_stress = previous.get(stress_key) is not None and previous[stress_key] != frame.get(
            stress_key
        )
        velocity_key = "velocities_angstrom_per_fs"
        lost_velocity = previous.get(velocity_key) is not None and previous[
            velocity_key
        ] != frame.get(velocity_key)
        if lost_fields or lost_forces or lost_scf or lost_stress or lost_velocity:
            raise TrajectorySourceError(
                "tail_prefix_changed",
                "rewritten tail changed committed frame evidence",
                path=segment.path,
                step=old["native_step"],
            )
    connection.execute("DROP TABLE prior_tail")
    return audit


def _replay_changed_suffix(connection, sources, start, check_source, meter):
    """Replace a changed suffix as one transaction while keeping readers on a complete snapshot."""
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        recorded = {
            row["idx"]: row for row in connection.execute("SELECT * FROM segments ORDER BY idx")
        }
        existing = len(recorded)
        if start > existing or start + len(sources) < existing:
            raise ValueError(
                "suffix replacement requires every committed segment from start_segment"
            )
        checked_stamps = set()
        for index in range(start):
            previous = recorded[index]
            source = Segment.model_validate_json(previous["spec"])
            if source.allow_partial_tail:
                raise ValueError("suffix replacement cannot skip an open segment")
            try:
                receipts, stamps, hashed, _ = _segment_receipts(
                    source, previous, check_path=check_source
                )
            except (OSError, ValueError) as exc:
                raise ValueError(f"cannot verify earlier source at segment {index}: {exc}") from exc
            meter["source_bytes_hashed"] += hashed
            if _json(receipts) != previous["receipts"]:
                raise ValueError(f"earlier source is stale; begin replacement at segment {index}")
            checked_stamps.update((path, stamps[role]) for role, path in source.paths().items())
        cached = 0
        first_changed = None
        for index, source in enumerate(sources, start):
            previous = recorded.get(index)
            evidence, first_stamps, hashed, _ = _segment_receipts(source, previous)
            meter["source_bytes_hashed"] += hashed
            receipts = _json(evidence)
            if (
                previous is None
                or source != Segment.model_validate_json(previous["spec"])
                or previous["receipts"] != receipts
                or not _current_parser(source.model_dump(), previous_audit := json.loads(previous["audit"]))
                or _legacy_fixed_review(source.model_dump(), previous_audit)
            ):
                first_changed = index
                break
            checked_stamps.update(
                (path, first_stamps[role]) for role, path in source.paths().items()
            )
            cached += 1
        if first_changed is None:
            if any(_fingerprint(path) != stamp for path, stamp in checked_stamps):
                raise ValueError("source changed during suffix verification")
            return trajectory_metadata(connection) | dict(
                cached_segments=cached,
                committed_segments_added=0,
                committed_segments_updated=0,
                recomputed_source_frames=0,
                **meter,
                replayed_segments=[],
            )
        suffix = sources[first_changed - start :]
        if any(source.expected_last_step is None for source in suffix):
            raise ValueError(
                "sealed suffix replacement requires expected_last_step for each replayed segment"
            )
        if first_changed and (
            any(source.fill_missing_steps for source in suffix)
            or any(
                Segment.model_validate_json(recorded[index]["spec"]).fill_missing_steps
                for index in range(first_changed, existing)
            )
        ):
            raise ValueError(
                "historical gap repairs in the replaced suffix require a rebuild at segment zero"
            )
        connection.execute("DELETE FROM frames WHERE segment>=?", (first_changed,))
        connection.execute("DELETE FROM segments WHERE idx>=?", (first_changed,))
        if not first_changed:
            connection.execute("DELETE FROM atom_identity")
        recomputed = 0
        replayed = []
        for index, source in enumerate(suffix, first_changed):
            spec = _json(source.model_dump(mode="json"))
            if index == first_changed:
                receipts, stamps = evidence, first_stamps
            else:
                receipts, stamps, hashed, _ = _segment_receipts(source, recorded.get(index))
                meter["source_bytes_hashed"] += hashed
            audit = _append(connection, index, source, meter=meter)
            audit["_file_fingerprints"] = stamps
            if any(_fingerprint(path) != stamps[role] for role, path in source.paths().items()):
                raise TrajectorySourceError(
                    "source_changed", "source changed during ingest", path=source.path
                )
            connection.execute(
                "INSERT INTO segments VALUES (?, ?, ?, ?)",
                (index, spec, _json(receipts), _json(audit)),
            )
            recomputed += audit["source_frames"]
            replayed.append(dict(segment=index, source_frames=audit["source_frames"]))
            checked_stamps.update((path, stamps[role]) for role, path in source.paths().items())
        if any(_fingerprint(path) != stamp for path, stamp in checked_stamps):
            raise ValueError("source changed during suffix replacement")
        return trajectory_metadata(connection) | dict(
            cached_segments=cached,
            committed_segments_added=max(0, start + len(sources) - existing),
            committed_segments_updated=max(0, existing - first_changed),
            recomputed_source_frames=recomputed,
            first_recomputed_segment=first_changed,
            **meter,
            replayed_segments=replayed,
        )


def ingest_aimd_trajectory(
    store_path: str | Path,
    segments: list[dict],
    *,
    start_segment: int = 0,
    replace_open_tail_paths: bool = False,
    replace_changed_suffix: bool = False,
    check_source=None,
) -> dict:
    """Ingest segments atomically, with an optional explicit suffix window.

    Full ingestion rehashes the submitted prefix. Window ingestion leaves earlier
    segments untouched and ordinary reads still verify the full source manifest.
    Replacement of the last open segment checks all its previously committed frames.
    """
    store_path = Path(store_path).resolve()
    if not segments:
        raise ValueError("at least one source segment is required")
    sources = [Segment.model_validate(document) for document in segments]
    if start_segment < 0:
        raise ValueError("segment window start must be nonnegative")
    if any(segment.allow_partial_tail for segment in sources[:-1]):
        raise ValueError("only the final segment can remain open")
    sources = [segment.resolved(Path.resolve) for segment in sources]
    for segment in sources:
        for path in segment.paths().values():
            if store_path == path or (
                store_path.exists() and path.exists() and store_path.samefile(path)
            ):
                raise ValueError("trajectory store must differ from source files")
    if (start_segment or replace_changed_suffix) and not store_path.is_file():
        raise ValueError("segment window requires an existing AIMD cache")
    _create_store_exclusively(store_path)
    with closing(_connect(store_path)) as connection:
        _check_store(connection)
        connection.execute("PRAGMA temp_store=FILE")
        meter = dict(
            normalized_source_frames_read=0, source_bytes_hashed=0, late_velocity_frames_updated=0
        )
        if replace_changed_suffix:
            if replace_open_tail_paths or any(source.allow_partial_tail for source in sources):
                raise ValueError("suffix replacement accepts sealed segments only")
            try:
                result = _replay_changed_suffix(
                    connection, sources, start_segment, check_source or Path, meter
                )
            except TrajectorySourceError as exc:
                committed = trajectory_metadata(connection)
                exc.ingest_attempt = meter | dict(
                    rolled_back=True,
                    committed_frames=committed["frame_count"],
                    last_committed_step=committed["last_step"],
                )
                raise
            return dict(
                status="ok",
                open_segment=False,
                pending_tail=None,
                first_requested_segment=start_segment,
                prefix_segments_skipped=start_segment,
                store_path=str(store_path),
                **result,
            )
        existing = connection.execute("SELECT COUNT(*) FROM segments").fetchone()[0]
        if start_segment > existing or existing > start_segment + len(sources):
            raise ValueError("resupply the entire already-committed source manifest")
        if start_segment:
            prefix = connection.execute("SELECT spec FROM segments WHERE idx<?", (start_segment,))
            if any(Segment.model_validate_json(row[0]).allow_partial_tail for row in prefix):
                raise ValueError("segment window cannot skip an open segment")
        cached = 0
        added = 0
        updated = 0
        recomputed = 0
        for index, segment in enumerate(sources, start_segment):
            previous = None
            try:
                with connection:
                    connection.execute("BEGIN IMMEDIATE")
                    spec = _json(segment.model_dump(mode="json"))
                    previous = connection.execute(
                        "SELECT spec, receipts, audit FROM segments WHERE idx=?", (index,)
                    ).fetchone()
                    receipts, stamps, hashed, resume = _segment_receipts(
                        segment, previous, verify_resume=True
                    )
                    meter["source_bytes_hashed"] += hashed
                    receipts_json = _json(receipts)
                    if previous is not None:
                        if receipts_json == previous[
                            "receipts"
                        ] and segment == Segment.model_validate_json(previous["spec"]):
                            cached += 1
                            continue
                        old_spec = Segment.model_validate_json(previous["spec"])
                        last = connection.execute("SELECT MAX(idx) FROM segments").fetchone()[0]
                        updated_paths = (
                            segment.paths()
                            if replace_open_tail_paths
                            and segment.paths().keys() == old_spec.paths().keys()
                            else {}
                        )
                        if (
                            not old_spec.allow_partial_tail
                            or index != last
                            or segment
                            != old_spec.model_copy(
                                update={
                                    "allow_partial_tail": segment.allow_partial_tail,
                                    **updated_paths,
                                }
                            )
                        ):
                            raise TrajectorySourceError(
                                "committed_source_changed",
                                "manifest or bytes differ from the committed segment",
                                path=segment.path,
                            )
                    reused_frames = 0
                    verified_prefixes = None
                    if previous is None:
                        audit = _append(connection, index, segment, meter=meter)
                    else:
                        old_audit = json.loads(previous["audit"])
                        if resume:
                            connection.execute("SAVEPOINT resume_tail")
                            try:
                                audit = _append(
                                    connection, index, segment, prior_audit=old_audit, meter=meter
                                )
                            except TrajectorySourceError as exc:
                                if exc.code != SPARSE_BACKFILL:
                                    raise
                                connection.execute("ROLLBACK TO resume_tail")
                                resume = False
                            else:
                                reused_frames = old_audit["source_frames"]
                                verified_prefixes = old_audit.get("_resume_prefixes")
                            connection.execute("RELEASE resume_tail")
                        if not resume:
                            audit = _replace_open_segment(connection, index, segment, meter=meter)
                    audit["_file_fingerprints"] = stamps
                    _record_conflicted_prefix(
                        segment, audit, receipts, meter, verified_prefixes=verified_prefixes
                    )
                    if any(
                        _fingerprint(path) != stamps[role] for role, path in segment.paths().items()
                    ):
                        raise TrajectorySourceError(
                            "source_changed",
                            "source changed during ingest",
                            path=segment.path,
                        )
                    connection.execute(
                        "INSERT OR REPLACE INTO segments VALUES (?, ?, ?, ?)",
                        (index, spec, receipts_json, _json(audit)),
                    )
                added += previous is None
                updated += previous is not None
                recomputed += audit["source_frames"] - reused_frames
                meter["late_velocity_frames_updated"] += audit["_late_velocity_frames_updated"]
            except (OSError, TrajectorySourceError) as exc:
                error = (
                    exc.as_dict()
                    if isinstance(exc, TrajectorySourceError)
                    else {"code": "source_io", "message": str(exc)}
                )
                return dict(
                    status="partial" if index or previous is not None else "failed",
                    failed_segment=index,
                    cached_segments=cached,
                    committed_segments_added=added,
                    committed_segments_updated=updated,
                    recomputed_source_frames=recomputed,
                    **meter,
                    error=error,
                    complete_frame_watermark=dict(
                        **(json.loads(previous["audit"]).get("complete_frame_watermark") or {})
                    )
                    if previous
                    else None,
                    store_path=str(store_path),
                    **trajectory_metadata(connection),
                )
        connection.execute("BEGIN")
        metadata = trajectory_metadata(connection)
        tail = metadata["segments"][-1]
        incomplete = tail.get("pending_tail") or (
            tail.get("open_segment") and not tail.get("expected_end_verified")
        )
        return dict(
            status="partial" if incomplete else "ok",
            cached_segments=cached,
            committed_segments_added=added,
            committed_segments_updated=updated,
            recomputed_source_frames=recomputed,
            **meter,
            complete_frame_watermark=tail.get("complete_frame_watermark"),
            pending_tail=tail.get("pending_tail"),
            open_segment=bool(tail.get("open_segment")),
            first_requested_segment=start_segment,
            prefix_segments_skipped=start_segment,
            store_path=str(store_path),
            **metadata,
        )
