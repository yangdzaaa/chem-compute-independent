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
from .aimd_trajectory_sources import SourceFrame, read_frames

SCHEMA = "chem.compute.md.aimd-trajectory.v1"
APPLICATION_ID = 0x41494D44
UNITS = dict(
    positions="angstrom",
    cell="angstrom",
    time="fs",
    forces="eV/angstrom",
    energy="eV",
    temperature="K",
)


def _json(value) -> str:
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _fingerprint(path: Path) -> tuple:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _receipt(path: Path) -> tuple[dict, tuple]:
    stamp = _fingerprint(path)
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if _fingerprint(path) != stamp:
        raise TrajectorySourceError("source_changed", "source changed while hashing", path=path)
    return {"path": str(path), "sha256": digest, "bytes": stamp[2]}, stamp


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


def _verify_sources(connection, check_path: Callable[[Path], Path]) -> None:
    verified = {}
    for row in connection.execute("SELECT spec, receipts FROM segments ORDER BY idx"):
        sources = Segment.model_validate_json(row["spec"]).paths()
        receipts = json.loads(row["receipts"])
        if sources.keys() != receipts.keys():
            raise ValueError("cache_source_manifest_invalid")
        for role, raw_path in sources.items():
            path = check_path(raw_path)
            if path not in verified:
                verified[path], _ = _receipt(path)
            if verified[path] != receipts[role]:
                raise TrajectorySourceError(
                    "committed_source_changed", "cached source bytes have changed", path=path
                )


@contextmanager
def trajectory_snapshot(store_path: str | Path, *, check_source=None):
    """Read one consistent database snapshot, even during a concurrent append."""
    with closing(_connect(Path(store_path), read_only=True)) as connection:
        connection.execute("BEGIN")
        _check_store(connection)
        if check_source is not None:
            _verify_sources(connection, check_source)
        yield connection


def trajectory_metadata(connection: sqlite3.Connection) -> dict:
    identity = connection.execute("SELECT symbols, pbc FROM atom_identity WHERE id=1").fetchone()
    segments = [
        dict(
            index=row["idx"],
            source=json.loads(row["spec"]),
            artifacts=json.loads(row["receipts"]),
            **json.loads(row["audit"]),
        )
        for row in connection.execute("SELECT * FROM segments ORDER BY idx")
    ]
    n, first, last, gaps = connection.execute(
        "SELECT COUNT(*), MIN(step), MAX(step), SUM(gap_before) FROM frames"
    ).fetchone()
    return dict(
        schema_version=SCHEMA,
        units=UNITS,
        frame_count=n,
        first_step=first,
        last_step=last,
        discontinuities=gaps or 0,
        variable_cell=any(segment["cell_changed"] for segment in segments) if segments else None,
        symbols=json.loads(identity["symbols"]) if identity else [],
        pbc=json.loads(identity["pbc"]) if identity else None,
        atom_identity_basis="zero_based_file_order_and_element_sequence",
        same_element_permutations_verifiable=False,
        segments=segments,
        scientific_qualification="not_evaluated",
    )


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
        return read_aimd_frame(connection, step)


def read_aimd_frame(connection: sqlite3.Connection, step: int) -> dict:
    row = connection.execute("SELECT * FROM frames WHERE step=?", (step,)).fetchone()
    if row is None:
        raise ValueError(f"no committed AIMD frame at step {step}")
    identity = connection.execute("SELECT symbols, pbc FROM atom_identity WHERE id=1").fetchone()
    symbols = json.loads(identity["symbols"])
    frame = decode_frame(row, len(symbols))
    segment = connection.execute(
        "SELECT spec, receipts FROM segments WHERE idx=?", (frame["segment"],)
    ).fetchone()
    forces = frame.pop("forces")
    return dict(
        schema_version=SCHEMA,
        units=UNITS,
        atom_index_base=0,
        symbols=symbols,
        pbc=json.loads(identity["pbc"]),
        source=json.loads(segment["spec"]),
        artifacts=json.loads(segment["receipts"]),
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
    if "unknown" not in (old["scf"], incoming.scf_status) and old["scf"] != incoming.scf_status:
        raise ValueError("overlap SCF evidence disagrees")


def _insert(connection, index: int, step: int, frame: SourceFrame, gap: bool) -> None:
    structure = {
        "positions_angstrom": frame.positions.tolist(),
        "cell_angstrom": frame.cell.tolist(),
    }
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


def _append(connection, index: int, segment: Segment) -> dict:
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
    last_known_time = connection.execute(
        "SELECT time_fs FROM frames WHERE time_fs IS NOT NULL ORDER BY step DESC LIMIT 1"
    ).fetchone()
    last_known_time = last_known_time[0] if last_known_time else None
    prior = connection.execute("SELECT spec FROM segments WHERE idx=?", (last_segment,)).fetchone()
    prior_spec = json.loads(prior["spec"]) if prior else None
    if prior_spec and (
        prior_spec["format"].startswith("vasp") != segment.format.startswith("vasp")
        or prior_spec["method_ref"] != segment.method_ref
    ):
        raise TrajectorySourceError(
            "method_changed",
            "use separate stores for distinct engines or method references",
            path=segment.path,
        )
    identity = connection.execute("SELECT symbols, pbc FROM atom_identity WHERE id=1").fetchone()
    symbols = tuple(json.loads(identity["symbols"])) if identity else None
    if identity and tuple(json.loads(identity["pbc"])) != segment.pbc:
        raise TrajectorySourceError("periodicity_changed", "PBC flags changed", path=segment.path)
    companions = {}
    added, overlaps, gaps, rows, observed_last = 0, 0, 0, 0, None
    last_overlap = None
    missing_boundary_overlap = False
    for frame in read_frames(segment, companions):
        rows += 1
        observed_last = frame.native_step
        if rows == 1 and segment.first_native_step not in (None, frame.native_step):
            raise TrajectorySourceError(
                "unexpected_first_step",
                "declared first native step differs from source",
                path=segment.path,
                step=frame.native_step,
            )
        step = frame.native_step + segment.step_offset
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
                if old is None:
                    raise ValueError("overlap lands on a missing historical step")
                _check_overlap(old, frame, segment.pbc)
            except ValueError as exc:
                raise TrajectorySourceError(
                    "restart_overlap_conflict", str(exc), path=segment.path, step=frame.native_step
                ) from exc
            overlaps += 1
            last_overlap = step
            continue
        gap = last_step is not None and step - last_step != segment.step_interval
        if added == 0:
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
    if not rows or segment.expected_last_step not in (None, observed_last):
        raise TrajectorySourceError(
            "incomplete_segment",
            f"expected last native step {segment.expected_last_step}; found {observed_last}",
            path=segment.path,
            step=observed_last,
        )
    return dict(
        source_frames=rows,
        added_frames=added,
        overlap_frames=overlaps,
        gaps=gaps,
        cell_changed=cell_changed,
        companions=companions,
        expected_end_verified=segment.expected_last_step is not None,
        overlap_policy="earliest_frame_retained_after_comparing_geometry_and_common_evidence",
        missing_boundary_overlap=missing_boundary_overlap,
        velocity_continuity="unknown",
        source_units=(
            dict(
                position_xyz=segment.cp2k_position_unit,
                force_xyz=segment.cp2k_force_unit,
                force_log="hartree/bohr",
                energy="hartree",
                cell="angstrom",
                time="fs",
            )
            if segment.format == "cp2k_xyz"
            else dict(
                position="fractional",
                force="eV/angstrom" if segment.format == "vasprun_xml" else None,
                energy="eV",
                cell="angstrom",
                timestep="fs",
            )
        ),
        parser_version=SCHEMA,
        ase_version=ase.__version__,
    )


def ingest_aimd_trajectory(store_path: str | Path, segments: list[dict]) -> dict:
    """Append immutable closed segments. Repeat the ordered manifest to resume in a new process.

    A segment and its source receipts commit together. On interruption retry with the
    same prefix. Failed segments are rolled back and can be corrected before retrying.
    Previously committed atoms are not reparsed, but source bytes are rehashed.
    """
    store_path = Path(store_path).resolve()
    if not segments:
        raise ValueError("at least one source segment is required")
    sources = [Segment.model_validate(document) for document in segments]
    sources = [
        segment.model_copy(update={key: path.resolve() for key, path in segment.paths().items()})
        for segment in sources
    ]
    for segment in sources:
        for path in segment.paths().values():
            if store_path == path or (
                store_path.exists() and path.exists() and store_path.samefile(path)
            ):
                raise ValueError("trajectory store must differ from source files")
    _create_store_exclusively(store_path)
    with closing(_connect(store_path)) as connection:
        _check_store(connection)
        existing = connection.execute("SELECT COUNT(*) FROM segments").fetchone()[0]
        if existing > len(sources):
            raise ValueError("resupply the entire already-committed source manifest")
        cached = 0
        added = 0
        for index, segment in enumerate(sources):
            try:
                with connection:
                    connection.execute("BEGIN IMMEDIATE")
                    spec = _json(segment.model_dump(mode="json"))
                    receipts, stamps = {}, {}
                    for role, path in segment.paths().items():
                        receipts[role], stamps[role] = _receipt(path)
                    previous = connection.execute(
                        "SELECT spec, receipts FROM segments WHERE idx=?", (index,)
                    ).fetchone()
                    receipts_json = _json(receipts)
                    if previous is not None:
                        if (spec, receipts_json) != tuple(previous):
                            raise TrajectorySourceError(
                                "committed_source_changed",
                                "manifest or bytes differ from the committed segment",
                                path=segment.path,
                            )
                        cached += 1
                        continue
                    audit = _append(connection, index, segment)
                    if any(
                        _fingerprint(path) != stamps[role] for role, path in segment.paths().items()
                    ):
                        raise TrajectorySourceError(
                            "source_changed",
                            "source changed during ingest",
                            path=segment.path,
                        )
                    connection.execute(
                        "INSERT INTO segments VALUES (?, ?, ?, ?)",
                        (index, spec, receipts_json, _json(audit)),
                    )
                added += 1
            except (OSError, TrajectorySourceError) as exc:
                error = (
                    exc.as_dict()
                    if isinstance(exc, TrajectorySourceError)
                    else {"code": "source_io", "message": str(exc)}
                )
                return dict(
                    status="partial" if index else "failed",
                    failed_segment=index,
                    cached_segments=cached,
                    committed_segments_added=added,
                    error=error,
                    store_path=str(store_path),
                    **trajectory_metadata(connection),
                )
        connection.execute("BEGIN")
        return dict(
            status="ok",
            cached_segments=cached,
            committed_segments_added=added,
            store_path=str(store_path),
            **trajectory_metadata(connection),
        )
