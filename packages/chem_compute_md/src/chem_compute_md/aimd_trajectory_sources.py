"""Streaming AIMD source adapters. Normalized positions and cells use Å."""

from __future__ import annotations

import csv
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET
from xml.parsers import expat

import numpy as np
from ase import units
from ase.data import atomic_numbers
from ase.geometry import find_mic
from ase.io.vasp import (
    read_lattice_velocities,
    read_vasp,
    read_vasp_configuration,
    read_velocities_if_present,
)
from ase.stress import full_3x3_to_voigt_6_stress

from .aimd_cp2k_input import StaticGeometry, crosscheck_input, input_evidence
from .aimd_models import Segment, TrajectorySourceError
from .aimd_pwscf import normalized_images
from .aimd_trajectory_logs import cp2k_log, vasp_log


@dataclass
class SourceFrame:
    native_step: int
    source_frame: int
    symbols: tuple[str, ...]
    positions: np.ndarray
    cell: np.ndarray
    time_fs: float | None = None
    forces: np.ndarray | None = None
    thermo: dict[str, Any] = field(default_factory=dict)
    scf_status: str = "unknown"
    calculation_mode: str = "unknown"
    stress: np.ndarray | None = None
    stress_source: str | None = None
    velocities: np.ndarray | None = None
    velocity_source: str | None = None
    force_source: str | None = None


def _number(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = float(text.replace("D", "E").replace("d", "e"))
    if not math.isfinite(value):
        raise ValueError("nonfinite number in source")
    return value


def _matrix(element, rows: int) -> np.ndarray:
    if element is None:
        raise ValueError("missing matrix in source")
    matrix = np.array([[_number(token) for token in line.text.split()] for line in element])
    if matrix.shape != (rows, 3):
        raise ValueError(f"expected a {rows} x 3 matrix")
    return matrix


def _vasp_xml_children(path, offset, encoding):
    """Stream complete VASP root children and their physical byte boundaries."""
    parser = expat.ParserCreate(encoding)
    context = b"<modeling>" if offset else b""
    depth = 0
    tree = None
    complete = []
    chunk = b""
    chunk_offset = len(context)

    def start(tag, attributes):
        nonlocal depth, tree
        if depth == 0 and tag != "modeling":
            raise ValueError("expected a VASP modeling document")
        if depth == 1 and tag in {"atominfo", "incar", "parameters", "calculation"}:
            tree = ET.TreeBuilder()
        if tree is not None:
            tree.start(tag, attributes)
        depth += 1

    def end(tag):
        nonlocal depth, tree
        depth -= 1
        if tree is None:
            return
        tree.end(tag)
        if depth == 1:
            node = tree.close()
            boundary = None
            if tag == "calculation":
                # Expat points to the start of a closing tag, including one split over chunks.
                start = parser.CurrentByteIndex
                relative = start - chunk_offset
                if relative >= 0 and chunk.startswith(b"</calculation>", relative):
                    boundary = offset + start + len(b"</calculation>") - len(context)
                else:
                    token = parser.GetInputContext() or b""
                    if token.startswith(b"</calculation") and (end := token.find(b">")) >= 0:
                        boundary = offset + start + end + 1 - len(context)
            complete.append((node, boundary, encoding))
            tree = None

    def declaration(_version, declared_encoding, _standalone):
        nonlocal encoding
        encoding = declared_encoding

    def doctype(*_):
        raise ValueError("unexpected document type in VASP XML")

    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.CharacterDataHandler = lambda data: tree.data(data) if tree is not None else None
    parser.XmlDeclHandler = declaration
    parser.StartDoctypeDeclHandler = doctype
    if context:
        parser.Parse(context, False)
    with path.open("rb") as handle:
        handle.seek(offset)
        while chunk := handle.read(1 << 16):
            failure = None
            try:
                parser.Parse(chunk, False)
            except expat.ExpatError as exc:
                failure = exc
            yield from complete
            complete.clear()
            if failure is not None:
                raise failure
            chunk_offset += len(chunk)
        parser.Parse(b"", True)
        yield from complete


def _vasp_xml(segment: Segment, cursor=None) -> Iterator[SourceFrame]:
    state = cursor or {}
    symbols = tuple(state.get("symbols", ()))
    count = state.get("index", 0)
    parameters = state.get("parameters", {}).copy()
    first = segment.first_native_step if segment.first_native_step is not None else 1
    try:
        # Sealing a trajectory must not change which documents are accepted.
        children = _vasp_xml_children(
            segment.path, state.get("offset", 0), state.get("encoding")
        )
        for node, offset, encoding in children:
            if node.tag == "atominfo":
                symbols = tuple(
                    entry[0].text.strip() for entry in node.findall("array[@name='atoms']/set/rc")
                )
            elif node.tag in {"incar", "parameters"}:
                parameters = parameters.copy()
                for entry in node.iter("i"):
                    name = entry.get("name")
                    if name in {"NELM", "IBRION"}:
                        parameters[name] = int(entry.text)
                    elif name in {"EDIFF", "POTIM", "PSTRESS"}:
                        parameters[name] = _number(entry.text)
            else:
                step = first + count * segment.step_interval
                potim, ibrion = parameters.get("POTIM"), parameters.get("IBRION")
                dt = segment.timestep_fs or (potim if ibrion == 0 and potim and potim > 0 else None)
                if segment.timestep_fs and potim and not np.isclose(segment.timestep_fs, potim):
                    raise ValueError("declared VASP timestep disagrees with XML POTIM")
                frame = _vasp_xml_frame(
                    node,
                    symbols,
                    step,
                    count,
                    parameters.get("NELM"),
                    parameters.get("EDIFF"),
                    parameters.get("PSTRESS", 0.0),
                )
                if ibrion is not None:
                    frame.calculation_mode = {-1: "single_point", 0: "md"}.get(
                        ibrion, "ionic_steps"
                    )
                if dt is not None and segment.time_path is None:
                    frame.time_fs = step * dt
                count += 1
                if cursor is not None and offset is None:
                    cursor.clear()
                elif cursor is not None:
                    cursor.update(
                        offset=offset,
                        index=count,
                        symbols=symbols,
                        parameters=parameters,
                        encoding=encoding,
                    )
                yield frame
    except expat.ExpatError as exc:
        truncated = exc.code in {
            expat.errors.codes[name]
            for name in (
                "no element found",
                "unclosed token",
                "partial character",
                "unclosed CDATA section",
            )
        }
        raise TrajectorySourceError(
            "truncated_xml_tail"
            if segment.allow_partial_tail and truncated
            else "invalid_or_truncated_xml",
            str(exc),
            path=segment.path,
            step=first + count * segment.step_interval,
        ) from exc


def _vasp_xml_frame(node, symbols, step, count, nelm, ediff, pstress) -> SourceFrame:
    if not symbols:
        raise ValueError("missing VASP atominfo")
    structure = node.find("structure")
    if structure is None:
        raise ValueError("complete VASP calculation has no structure")
    cell = _matrix(structure.find("crystal/varray[@name='basis']"), 3)
    positions = _matrix(structure.find("varray[@name='positions']"), len(symbols)) @ cell
    force_data = node.find("varray[@name='forces']")
    forces = _matrix(force_data, len(symbols)) if force_data is not None else None
    stress_data = node.find("varray[@name='stress']")
    stress = (
        _stress_voigt(_matrix(stress_data, 3), -0.1 * units.GPa)
        if stress_data is not None
        else None
    )
    thermo = {}
    energy = node.find("energy")
    free = energy.findtext("i[@name='e_fr_energy']") if energy is not None else None
    if free is not None:
        # Correct the external PV term using the convention of ASE's VASP XML reader.
        thermo["vasp_xml_free_energy_ev"] = _number(free)
        correction = pstress * 0.1 * units.GPa * np.linalg.det(cell) if pstress else 0.0
        thermo["electronic_free_energy_ev"] = thermo["vasp_xml_free_energy_ev"] - correction
    kinetic = energy.findtext("i[@name='kinetic']") if energy is not None else None
    if kinetic is not None:
        thermo["kinetic_ev"] = _number(kinetic)
        if thermo["kinetic_ev"] < 0:
            raise ValueError("VASP XML ionic kinetic energy is negative")
    scf = node.findall("scstep")
    native_scf_energy = scf[-1].findtext("energy/i[@name='e_fr_energy']") if scf else None
    if native_scf_energy is not None:
        thermo["vasp_scf_free_energy_ev"] = _number(native_scf_energy)
    status = "unknown"
    if len(scf) >= 2 and ediff is not None and ediff > 0:
        previous = scf[-2].findtext("energy/i[@name='e_fr_energy']")
        last = native_scf_energy
        # XML does not expose the band-structure energy change used in the EDIFF test.
        if (
            previous is not None
            and last is not None
            and nelm
            and len(scf) >= nelm
            and abs(_number(last) - _number(previous)) >= ediff
        ):
            status = "limit_reached"
    if status == "unknown" and nelm and scf and len(scf) >= nelm:
        status = "limit_or_convergence_at_last_iteration"
    return SourceFrame(
        step,
        count,
        symbols,
        positions,
        cell,
        forces=forces,
        force_source="vasprun_xml" if forces is not None else None,
        thermo=thermo,
        scf_status=status,
        stress=stress,
        stress_source="vasprun_xml" if stress is not None else None,
    )


def _stress_voigt(tensor, factor):
    matrix = np.asarray(tensor)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("invalid stress tensor")
    if not np.allclose(matrix, matrix.T, rtol=0, atol=1e-6):
        raise ValueError("stress tensor is not symmetric")
    return full_3x3_to_voigt_6_stress(matrix) * factor


def _indexed_csv(path, header, *, growing, cursor=None):
    with path.open(newline="") as handle:
        if cursor and "offset" in cursor:
            handle.seek(cursor["offset"])
        elif next(csv.reader([_required_line(handle, growing=growing)])) != header:
            raise ValueError(f"unexpected indexed CSV columns in {path.name}")
        for line in iter(handle.readline, ""):
            if growing and not line.endswith(("\n", "\r")):
                raise EOFError("indexed CSV ends in a partial row")
            values = next(csv.reader([line]))
            if len(values) != len(header):
                raise ValueError(f"invalid indexed CSV row in {path.name}")
            if cursor is not None:
                cursor["offset"] = handle.tell()
            yield int(values[0]), tuple(_number(value) for value in values[1:])


def _companion_at(companions, segment, role, step, *, required=False):
    companion = companions.get(role)
    if companion is None:
        return None
    sparse = role in segment.sparse_companions
    if sparse:
        try:
            return companion.at(step)
        except TrajectorySourceError as exc:
            if segment.allow_partial_tail and exc.code == "incomplete_companion_tail":
                return None
            raise
    row = companion.frame_at(step, segment.allow_partial_tail)
    if row is None and required:
        raise TrajectorySourceError(
            "companion_missing_step",
            f"missing {role} at saved step {step}",
            path=companion.path,
            step=step,
        )
    return row


def _log_at(companions, segment, step):
    if "log" not in companions:
        return None
    if segment.pause_on_companion_conflict:
        return _companion_at(companions, segment, "log", step, required=True)
    return companions["log"].at(step)


def indexed_velocity(segment, row, ordered_symbols, step):
    _, symbols, vectors, metadata = row
    if symbols != ordered_symbols:
        raise TrajectorySourceError(
            "companion_atom_order_conflict",
            "velocity atom order disagrees with the trajectory",
            path=segment.velocity_path,
            step=step,
        )
    if "time" not in metadata:
        raise ValueError("velocity companion requires an explicit physical time")
    factor = {
        "angstrom/fs": 1.0,
        "angstrom/ps": 0.001,
        "bohr/atomic_time": units.Bohr / (units.AUT / units.fs),
        "m/s": 1e-5,
    }[segment.velocity_unit]
    converted = vectors * factor
    if not np.isfinite(converted).all():
        raise ValueError("nonfinite indexed velocity")
    return _number(metadata["time"]), converted


def _attach_indexed_evidence(frame, segment, companions):
    step = frame.native_step
    if segment.format != "cp2k_xyz":
        force_row = _companion_at(companions, segment, "force", step, required=True)
        if force_row is not None:
            _, symbols, vectors, metadata = force_row
            if symbols != frame.symbols:
                raise TrajectorySourceError(
                    "companion_atom_order_conflict",
                    "VASP force companion atom order disagrees",
                    path=companions["force"].path,
                    step=step,
                )
            if "time" not in metadata:
                raise ValueError("VASP force companion requires physical time")
            frame.time_fs = _check_time(
                frame.time_fs, _number(metadata["time"]), companions["force"].path, step
            )
            if segment.vasp_force_unit == "hartree/bohr":
                vectors = vectors * (units.Hartree / units.Bohr)
            if frame.forces is not None and not np.allclose(
                frame.forces, vectors, rtol=0, atol=2e-5
            ):
                raise TrajectorySourceError(
                    "companion_force_conflict",
                    "VASP force companion disagrees with native forces",
                    path=companions["force"].path,
                    step=step,
                )
            if frame.forces is None:
                frame.forces = vectors
                frame.force_source = "indexed_xyz"
    row = _companion_at(companions, segment, "velocity", step, required=True)
    if row is not None:
        velocity_time, frame.velocities = indexed_velocity(segment, row, frame.symbols, step)
        frame.time_fs = _check_time(frame.time_fs, velocity_time, segment.velocity_path, step)
        frame.velocity_source = "indexed_xyz"
    row = _companion_at(companions, segment, "time", step, required=True)
    if row is not None:
        frame.time_fs = _check_time(frame.time_fs, row[0], companions["time"].path, step)
    row = _companion_at(companions, segment, "stress", step, required=True)
    if row is not None:
        time, *stress = row
        frame.time_fs = _check_time(frame.time_fs, time, companions["stress"].path, step)
        sign = -1 if segment.stress_sign == "pressure_positive" else 1
        converted = np.asarray(stress) * _PRESSURE_FACTORS[segment.stress_unit] * sign
        if frame.stress is not None and not np.allclose(frame.stress, converted, rtol=0, atol=1e-6):
            raise TrajectorySourceError(
                "companion_stress_conflict",
                "stress CSV disagrees with native stress",
                path=companions["stress"].path,
                step=step,
            )
        if frame.stress is None:
            frame.stress, frame.stress_source = converted, "stress_csv"
    hydrostatic = None
    if frame.stress is not None:
        hydrostatic = -float(frame.stress[:3].mean()) / units.GPa
        frame.thermo["hydrostatic_pressure_from_stress_gpa"] = hydrostatic
    row = _companion_at(companions, segment, "pressure", step, required=True)
    if row is not None:
        time, pressure = row
        frame.time_fs = _check_time(frame.time_fs, time, companions["pressure"].path, step)
        scalar = pressure * _PRESSURE_FACTORS[segment.pressure_unit] / units.GPa
        if segment.pressure_kind == "hydrostatic_stress":
            if hydrostatic is not None and abs(hydrostatic - scalar) > 0.002:
                raise TrajectorySourceError(
                    "companion_stress_conflict",
                    "hydrostatic pressure CSV disagrees with tensor trace",
                    path=companions["pressure"].path,
                    step=step,
                )
            frame.thermo["reported_hydrostatic_pressure_gpa"] = scalar
        else:
            frame.thermo["reported_thermodynamic_pressure_gpa"] = scalar


_PRESSURE_FACTORS = {
    "Pa": 1e-9 * units.GPa,
    "bar": 1e-4 * units.GPa,
    "kbar": 0.1 * units.GPa,
    "GPa": units.GPa,
    "atm": 101325e-9 * units.GPa,
    "eV/angstrom^3": 1,
    "Ha/bohr^3": units.Hartree / units.Bohr**3,
}


_VASP_STEP = re.compile(r"^\s*Direct configuration\s*=\s*(\d+)\s*$", flags=re.I)
_VASP_THERMO = re.compile(r"^\s*(\d+)\s+T\s*=")
_VASP_FIELDS = re.compile(r"\b(T|E|F|E0|EK|SP|SK)\s*=\s*(\S+)")
SPARSE_BACKFILL = "sparse_companion_backfill"


def _required_line(handle, *, growing: bool = False) -> str:
    line = handle.readline()
    if not line or (growing and not line.endswith("\n")):
        raise EOFError("frame ended before all atom records were available")
    return line


def xdatcar_frames(segment: Segment, cursor=None, *, opener=Path.open) -> Iterator[SourceFrame]:
    with opener(segment.path) as handle:

        def line_required():
            return _required_line(handle, growing=segment.allow_partial_tail)

        symbols = ()
        cell = None
        index = 0
        if cursor and "offset" in cursor:
            handle.seek(cursor["offset"])
            symbols, cell, index = (
                tuple(cursor["symbols"]),
                np.asarray(cursor["cell"]),
                cursor["index"],
            )
        while line := handle.readline():
            if not line.strip():
                continue
            step_match = _VASP_STEP.fullmatch(line)
            if not step_match:
                header = line + "".join(line_required() for _ in range(6))
                step_match = _VASP_STEP.fullmatch(line_required())
                if not step_match:
                    raise ValueError("expected a VASP 5+ XDATCAR Direct configuration marker")
                count = sum(int(token) for token in header.splitlines()[6].split())
                coordinates = "".join(line_required() for _ in range(count))
                atoms = read_vasp(StringIO(header + "Direct\n" + coordinates))
                symbols, cell = tuple(atoms.symbols), atoms.cell.array
                positions = atoms.positions
            else:
                if cell is None:
                    raise ValueError("missing initial XDATCAR cell header")
                scaled = [[_number(t) for t in line_required().split()] for _ in symbols]
                positions = np.asarray(scaled) @ cell
            step = int(step_match[1]) * segment.xdatcar_step_scale + segment.xdatcar_step_offset
            time_fs = step * segment.timestep_fs if segment.timestep_fs is not None else None
            if cursor is not None:
                cursor.update(
                    offset=handle.tell(), index=index + 1, symbols=list(symbols), cell=cell.tolist()
                )
            yield SourceFrame(step, index, symbols, positions, cell, time_fs)
            index += 1


def _vasp_thermo(path: Path, *, growing: bool = False, cursor=None):
    mapping = dict(
        T="temperature_k",
        E="vasp_oszicar_e_ev",
        F="electronic_free_energy_ev",
        E0="electronic_extrapolated_ev",
        EK="kinetic_ev",
        SP="thermostat_potential_ev",
        SK="thermostat_kinetic_ev",
    )
    with path.open() as handle:
        if cursor and "offset" in cursor:
            handle.seek(cursor["offset"])
        for line in iter(handle.readline, ""):
            match = _VASP_THERMO.match(line)
            if match:
                if growing and not line.endswith("\n"):
                    raise EOFError("OSZICAR thermo row is incomplete")
                if cursor is not None:
                    cursor["offset"] = handle.tell()
                yield (
                    int(match[1]),
                    {mapping[key]: _number(value) for key, value in _VASP_FIELDS.findall(line)},
                )


_CP2K_TITLE = re.compile(r"(?:^|,)\s*(i|time|E)\s*=\s*([^,\s]+)", flags=re.I)


def _cp2k_xyz(path: Path, *, growing: bool = False, cursor=None):
    with path.open() as handle:
        index = 0
        if cursor and "offset" in cursor:
            handle.seek(cursor["offset"])
            index = cursor["index"]
        while line := handle.readline():
            if not line.strip():
                continue
            if growing and not line.endswith("\n"):
                raise EOFError("CP2K atom count row is incomplete")
            count = int(line)
            if count <= 0:
                raise ValueError("atom count must be positive")
            fields = _CP2K_TITLE.findall(_required_line(handle, growing=growing))
            metadata = {key.lower(): value for key, value in fields}
            if len(metadata) != len(fields):
                raise ValueError("duplicate CP2K XYZ step, time or energy in frame title")
            if "i" not in metadata:
                raise ValueError("missing CP2K XYZ step i= in frame title")
            rows = [_required_line(handle, growing=growing).split() for _ in range(count)]
            if any(len(row) != 4 for row in rows):
                raise ValueError("expected element and three Cartesian components")
            data = np.array([[_number(v) for v in row[1:]] for row in rows])
            if cursor is not None:
                cursor.update(offset=handle.tell(), index=index + 1)
            yield int(metadata["i"]), (index, tuple(row[0] for row in rows), data, metadata)
            index += 1


_CP2K_ENERGY_HEADER = re.compile(
    r"#Step(?:Nr\.?)?Time\[fs\]Kin\.?\[a\.u\.\]Temp\[K\]Pot\.?\[a\.u\.\]"
    r"Cons(?:Qty)?(?:\[a\.u\.\])?UsedTime\[s\]",
    re.I,
)


_CP2K_CELL_HEADER = re.compile(
    r"#Step(?:Nr\.?)?Time\[fs\]((?:[abc][xyz](?:\[angstrom\])?){9})"
    r"Volume(?:\[angstrom(?:\^|\*\*)?3\])?",
    re.I,
)
_CELL_COMPONENTS = tuple(vector + axis for vector in "abc" for axis in "xyz")


def _check_cp2k_header(header: str, cell: bool, path: Path) -> tuple[int, ...]:
    compact = "".join(header.split())
    if cell:
        # Native tables repeat the unit; compact exports may state it only once.
        # A transpose has the same determinant, so the volume cannot verify order.
        match = _CP2K_CELL_HEADER.fullmatch(compact)
        if not match or "[angstrom]" not in match[1].lower():
            raise ValueError(f"unrecognized CP2K cell header or units in {path}")
        columns = re.findall(r"[abc][xyz]", match[1].lower())
        if set(columns) != set(_CELL_COMPONENTS):
            raise ValueError(f"missing or repeated CP2K cell component in {path}")
        return tuple(1 + columns.index(key) for key in _CELL_COMPONENTS)
    if not _CP2K_ENERGY_HEADER.fullmatch(compact):
        raise ValueError(f"unrecognized CP2K energy header or units in {path}")
    return ()


def _cp2k_table(path: Path, *, cell: bool, growing: bool = False, cursor=None):
    with path.open() as handle:
        if cursor and "offset" in cursor:
            handle.seek(cursor["offset"])
            header = cursor["header"]
        else:
            header = next((line for line in iter(handle.readline, "") if line.strip()), "")
        order = _check_cp2k_header(header, cell, path)
        for line in iter(handle.readline, ""):
            if not line.strip() or line.lstrip().startswith("#"):
                if re.match(r"^\s*#\s*Step(?:Nr)?\b", line, re.I):
                    if growing and not line.endswith("\n"):
                        raise EOFError("CP2K companion table header is incomplete")
                    order = _check_cp2k_header(line, cell, path)
                    header = line
                continue
            if growing and not line.endswith("\n"):
                raise EOFError("CP2K companion table row is incomplete")
            step, *values = line.split()
            if len(values) != (11 if cell else 6):
                raise ValueError(f"incomplete CP2K table record in {path} at step {step}")
            row = [_number(value) for value in values]
            if cursor is not None:
                cursor.update(offset=handle.tell(), header=header)
            if cell:
                lattice = np.asarray([row[i] for i in order]).reshape(3, 3)
                yield int(step), (row[0], lattice, row[10])
            else:
                time, kinetic, temperature, potential, conserved, _elapsed = row
                yield (
                    int(step),
                    (
                        time,
                        dict(
                            kinetic_ev=kinetic * units.Hartree,
                            temperature_k=temperature,
                            potential_ev=potential * units.Hartree,
                            cp2k_conserved_ev=conserved * units.Hartree,
                        ),
                    ),
                )


class _Companion:
    """Monotone merge by native step, allowing dense thermo and sparse output."""

    def __init__(self, rows, path):
        self.rows = iter(rows)
        self.path = path
        self.previous = -1
        self.current = None
        self.skipped = 0
        self.matched = 0
        self.consumed = True
        self.cursor = None
        self.before_current = {}
        self.before_step = -1

    def advance(self):
        if self.cursor is not None:
            self.before_current = self.cursor.copy()
            self.before_step = self.previous
        try:
            self.current = next(self.rows, None)
        except EOFError as exc:
            self.current = None
            raise TrajectorySourceError(
                "incomplete_companion_tail", str(exc), path=self.path
            ) from exc
        except TrajectorySourceError:
            raise
        except ValueError as exc:
            raise TrajectorySourceError("invalid_source", str(exc), path=self.path) from exc
        if self.current is not None:
            step, _ = self.current
            if step <= self.previous:
                raise TrajectorySourceError(
                    "companion_step_reset",
                    "companion steps must increase within a segment",
                    path=self.path,
                    step=step,
                )
            self.previous = step

    def at(self, step):
        if self.consumed:
            self.consumed = False
            self.advance()
        while self.current is not None and self.current[0] < step:
            self.skipped += 1
            self.advance()
        if self.current is not None and self.current[0] == step:
            _, row = self.current
            self.matched += 1
            self.consumed = True
            return row
        return None

    def checkpoint(self, cursor):
        lookahead = self.current is not None and not self.consumed
        return (self.before_current if lookahead else cursor) | dict(
            matched=self.matched,
            skipped=self.skipped,
            last_consumed_step=self.before_step if lookahead else self.previous,
        )

    def frame_at(self, step, growing):
        try:
            row = self.at(step)
        except TrajectorySourceError as exc:
            if exc.code != "incomplete_companion_tail":
                raise
            raise TrajectorySourceError(exc.code, str(exc), path=self.path, step=step) from exc
        if row is None and growing and self.current is None:
            raise TrajectorySourceError(
                "incomplete_companion_tail",
                "aligned companion has not reached this frame",
                path=self.path,
                step=step,
            )
        return row

    def finish(self):
        if self.consumed:
            self.advance()
            self.consumed = False
        while self.current is not None:
            self.skipped += 1
            self.advance()
        return {"matched_rows": self.matched, "unmatched_rows": self.skipped}


def _check_time(observed: float | None, reference: float | None, path, step) -> float | None:
    if observed is not None and reference is not None and abs(observed - reference) > 0.001:
        raise TrajectorySourceError(
            "companion_time_conflict",
            f"native companion time differs by more than 0.001 fs ({observed} versus {reference})",
            path=path,
            step=step,
        )
    return observed if observed is not None else reference


def _cp2k_frames(segment: Segment, companions, cursor=None) -> Iterator[SourceFrame]:
    scale = units.Bohr if segment.cp2k_position_unit == "bohr" else 1.0
    force_scale = units.Hartree / units.Bohr if segment.cp2k_force_unit == "hartree/bohr" else 1.0
    for step, (index, symbols, positions, metadata) in _cp2k_xyz(
        segment.path, growing=segment.allow_partial_tail, cursor=cursor
    ):
        time = _number(metadata["time"]) if "time" in metadata else None
        if segment.timestep_fs is not None:
            time = _check_time(step * segment.timestep_fs, time, segment.path, step)
        thermo = {"potential_ev": _number(metadata["e"]) * units.Hartree} if "e" in metadata else {}
        if "cell" in companions:
            cell_row = _companion_at(companions, segment, "cell", step, required=True)
            cell_time, cell, reported_volume = cell_row
            time = _check_time(time, cell_time, companions["cell"].path, step)
            if not math.isclose(np.linalg.det(cell), reported_volume, rel_tol=2e-6, abs_tol=1e-8):
                raise TrajectorySourceError(
                    "companion_cell_volume_conflict",
                    "CP2K cell volume disagrees with lattice vectors",
                    path=companions["cell"].path,
                    step=step,
                )
        else:
            cell = np.asarray(segment.fixed_cell_angstrom, dtype=float)
        energy_row = _companion_at(
            companions, segment, "thermo", step, required=segment.pause_on_companion_conflict
        )
        if energy_row is not None:
            energy_time, terms = energy_row
            time = _check_time(time, energy_time, companions["thermo"].path, step)
            _check_energy(
                thermo.get("potential_ev"),
                terms["potential_ev"],
                3e-6,
                companions["thermo"].path,
                step,
            )
            thermo.update(terms)
        force_row = _companion_at(
            companions, segment, "force", step, required=segment.pause_on_companion_conflict
        )
        forces = force_source = None
        if force_row is not None:
            _, force_symbols, components, force_metadata = force_row
            if force_symbols != symbols:
                raise TrajectorySourceError(
                    "companion_atom_order_conflict",
                    "CP2K force atom order differs",
                    path=companions["force"].path,
                    step=step,
                )
            force_time = _number(force_metadata["time"]) if "time" in force_metadata else None
            time = _check_time(time, force_time, companions["force"].path, step)
            if "e" in force_metadata:
                _check_energy(
                    thermo.get("potential_ev"),
                    _number(force_metadata["e"]) * units.Hartree,
                    3e-6,
                    companions["force"].path,
                    step,
                )
            forces = components * force_scale
            force_source = "indexed_xyz"
        status = "unknown"
        stress = None
        calculation_mode = "md" if energy_row is not None else "unknown"
        log_row = _log_at(companions, segment, step)
        if log_row:
            time = _check_time(time, log_row["time_fs"], companions["log"].path, step)
            log_energy = log_row["potential_hartree"] * units.Hartree
            native_energy = thermo.get("potential_ev")
            _check_energy(native_energy, log_energy, 3e-6, companions["log"].path, step)
            calculation_mode = log_row["calculation_mode"]
            if native_energy is not None:
                status = log_row["scf_status"]
                if log_row.get("pressure_stress_gpa") is not None:
                    stress = _stress_voigt(log_row["pressure_stress_gpa"], -units.GPa)
                native_forces = log_row["indexed_forces"]
                if native_forces:
                    ids, labels, xyz = zip(*native_forces, strict=True)
                    if ids != tuple(range(1, len(symbols) + 1)) or labels != symbols:
                        raise TrajectorySourceError(
                            "companion_atom_order_conflict",
                            "CP2K log force atom order differs",
                            path=companions["log"].path,
                            step=step,
                        )
                    log_forces = np.asarray(xyz) * units.Hartree / units.Bohr
                    if forces is not None and not np.allclose(
                        forces, log_forces, rtol=0, atol=2e-5
                    ):
                        raise TrajectorySourceError(
                            "companion_force_conflict",
                            "CP2K native force artifacts disagree",
                            path=companions["log"].path,
                            step=step,
                        )
                    if forces is None:
                        forces = log_forces
                        force_source = "cp2k_log"
        yield SourceFrame(
            step,
            index,
            symbols,
            positions * scale,
            cell,
            time,
            forces,
            thermo,
            status,
            calculation_mode,
            stress,
            "cp2k_log" if stress is not None else None,
            force_source=force_source,
        )


def _check_energy(first, second, atol, path, step):
    if first is not None and second is not None and abs(first - second) > atol:
        raise TrajectorySourceError(
            "companion_energy_conflict",
            "native companions disagree on aligned energy",
            path=path,
            step=step,
        )


def _vasp_log_alignment(frame, log, segment):
    reference = frame.thermo.get(
        "vasp_scf_free_energy_ev", frame.thermo.get("electronic_free_energy_ev")
    )
    _check_energy(reference, log["energy_ev"], 0.002, segment.log_path, frame.native_step)
    if log["position_force_rows"] is not None:
        rows = np.asarray(log["position_force_rows"])
        if rows.shape != (len(frame.symbols), 6):
            raise TrajectorySourceError(
                "companion_atom_order_conflict",
                "OUTCAR position/force atom count differs",
                path=segment.log_path,
                step=frame.native_step,
            )
        _, distances = find_mic(rows[:, :3] - frame.positions, frame.cell, segment.pbc)
        if np.max(distances) > 3e-5:
            raise TrajectorySourceError(
                "companion_atom_order_conflict",
                "OUTCAR atom positions disagree with the trajectory frame",
                path=segment.log_path,
                step=frame.native_step,
            )
        if frame.forces is not None and not np.allclose(
            frame.forces, rows[:, 3:], rtol=0, atol=2e-5
        ):
            raise TrajectorySourceError(
                "companion_force_conflict",
                "OUTCAR and trajectory forces disagree",
                path=segment.log_path,
                step=frame.native_step,
            )
        if frame.forces is None:
            frame.forces = rows[:, 3:]
            frame.force_source = "vasp_outcar"
        if log["stress_kbar"] is not None:
            stress = -0.1 * units.GPa * np.asarray(log["stress_kbar"])
            if frame.stress is not None and not np.allclose(
                frame.stress, stress, rtol=0, atol=1e-6
            ):
                raise TrajectorySourceError(
                    "companion_stress_conflict",
                    "OUTCAR stress disagrees with vasprun.xml stress",
                    path=segment.log_path,
                    step=frame.native_step,
                )
            if frame.stress is None:
                frame.stress, frame.stress_source = stress, "vasp_outcar"
        if reference is None and log["energy_ev"] is not None:
            frame.thermo["vasp_scf_free_energy_ev"] = log["energy_ev"]
            reference = log["energy_ev"]
    if reference is not None and log["energy_ev"] is not None and log["scf_status"] == "converged":
        if frame.scf_status == "limit_reached":
            raise ValueError(
                f"OUTCAR disagrees with XML electronic evidence at step {frame.native_step}"
            )
        frame.scf_status = "converged"


def _contcar_velocities(path):
    with path.open() as handle:
        for _ in range(5):
            handle.readline()
        symbols = handle.readline().split("!")[0].split()
        if not symbols or any(symbol not in atomic_numbers for symbol in symbols):
            raise ValueError("VASP velocity snapshot requires explicit element symbols")
        handle.seek(0)
        atoms = read_vasp_configuration(handle)
        header = handle.readline().strip().lower()
        if header.startswith("l"):
            read_lattice_velocities(handle)
        elif header and not header.startswith(("c", "k")):
            raise ValueError("VASP velocity snapshot requires a Cartesian velocity block")
        try:
            velocities = read_velocities_if_present(handle, len(atoms))
        except AssertionError as exc:
            raise ValueError("truncated VASP snapshot velocity block") from exc
        if velocities is None or not np.isfinite(velocities).all():
            raise ValueError("VASP snapshot lacks complete finite velocities")
        return atoms, velocities * units.fs


def _qe_frames(segment, audit):
    start = segment.first_native_step or 0
    for ordinal, atoms, status, mode, basis, temperature in normalized_images(segment, audit):
        results = atoms.calc.results
        energy = results.get("energy")
        forces, stress = results.get("forces"), results.get("stress")
        thermo = dict(qe_total_energy_ev=energy) if energy is not None else {}
        if energy is not None and basis == "fixed_total_energy":
            thermo["potential_ev"] = energy
        elif energy is not None and basis == "smearing_free_energy":
            thermo["electronic_free_energy_ev"] = energy
        if temperature is not None:
            thermo["temperature_k"] = temperature
        yield SourceFrame(
            start + ordinal * segment.step_interval,
            ordinal,
            tuple(atoms.symbols),
            atoms.positions,
            atoms.cell.array,
            forces=forces,
            thermo=thermo,
            scf_status=status,
            calculation_mode=mode,
            stress=stress,
            stress_source="qe_pwscf" if stress is not None else None,
            force_source="qe_pwscf" if forces is not None else None,
        )


def read_frames(
    segment: Segment, audit: dict, *, resume=None, late_velocity=None
) -> Iterator[SourceFrame]:
    """Yield complete ordered frames and update companion counts after exhaustion."""
    track = (segment.allow_partial_tail or resume is not None) and segment.paths().keys() <= {
        "path",
        "input_path",
        "time_path",
        "stress_path",
        "pressure_path",
        "velocity_path",
        "force_path",
        "cell_path",
        "thermo_path",
        "log_path",
    }
    previous = resume["last_native_step"] if resume else None
    cursors = {role.removesuffix("_path"): {} for role in segment.paths()} if track else {}
    if resume:
        cursors = {name: state.copy() for name, state in resume["streams"].items()}
    companions = {}
    cp2k_input = None
    try:
        growing = segment.allow_partial_tail
        snapshot = (
            _contcar_velocities(segment.velocity_contcar_path)
            if segment.velocity_contcar_path is not None
            else None
        )
        snapshot_matched = False
        if segment.velocity_path is not None:
            path = segment.velocity_path
            companions["velocity"] = _Companion(
                _cp2k_xyz(path, growing=growing, cursor=cursors.get("velocity")), path
            )
        for role, columns in (
            ("time", ["step", "time_fs"]),
            ("stress", ["step", "time_fs", "xx", "yy", "zz", "yz", "xz", "xy"]),
            ("pressure", ["step", "time_fs", "pressure"]),
        ):
            if path := getattr(segment, f"{role}_path"):
                companions[role] = _Companion(
                    _indexed_csv(path, columns, growing=growing, cursor=cursors.get(role)), path
                )
        if segment.format == "mlmd_extxyz":
            from .aimd_mlmd import mlmd_frames

            frames = mlmd_frames(segment, audit)
        elif segment.format == "qe_pw_output":
            frames = _qe_frames(segment, audit)
        elif segment.format == "cp2k_xyz":
            if segment.input_path is not None:
                geometry = StaticGeometry()
                cp2k_input = input_evidence(segment.input_path, geometry=geometry)
                audit["cp2k_input"] = cp2k_input
                dt = cp2k_input.get("timestep_fs")
                if (
                    dt is not None
                    and segment.timestep_fs is not None
                    and not math.isclose(dt, segment.timestep_fs, rel_tol=1e-8, abs_tol=1e-10)
                ):
                    raise TrajectorySourceError(
                        "cp2k_input_timestep_conflict",
                        "declared timestep disagrees with CP2K input",
                        path=segment.input_path,
                    )
            for name, path in segment.paths().items():
                if name == "cell_path":
                    companions["cell"] = _Companion(
                        _cp2k_table(path, cell=True, growing=growing, cursor=cursors.get("cell")),
                        path,
                    )
                if name == "thermo_path":
                    companions["thermo"] = _Companion(
                        _cp2k_table(
                            path, cell=False, growing=growing, cursor=cursors.get("thermo")
                        ),
                        path,
                    )
                if name == "force_path":
                    companions["force"] = _Companion(
                        _cp2k_xyz(path, growing=growing, cursor=cursors.get("force")), path
                    )
                if name == "log_path":
                    companions["log"] = _Companion(
                        cp2k_log(
                            path,
                            segment.first_native_step or 0,
                            cursor=cursors.get("log"),
                            audit=audit,
                            growing=growing,
                        ),
                        path,
                    )
            frames = _cp2k_frames(segment, companions, cursors.get("path"))
        else:
            if segment.force_path is not None:
                companions["force"] = _Companion(
                    _cp2k_xyz(segment.force_path, growing=growing, cursor=cursors.get("force")),
                    segment.force_path,
                )
            if segment.thermo_path is not None:
                companions["thermo"] = _Companion(
                    _vasp_thermo(
                        segment.thermo_path, growing=growing, cursor=cursors.get("thermo")
                    ),
                    segment.thermo_path,
                )
            if segment.log_path is not None:
                companions["log"] = _Companion(
                    vasp_log(segment.log_path, cursor=cursors.get("log"), growing=growing),
                    segment.log_path,
                )
            frames = (
                _vasp_xml(segment, cursors.get("path"))
                if segment.format == "vasprun_xml"
                else xdatcar_frames(segment, cursors.get("path"))
            )
        for name, companion in companions.items():
            companion.cursor = cursors.get(name)
        if resume:
            resume_streams = resume["streams"].copy()
            for name, companion in companions.items():
                state = resume["streams"][name]
                companion.previous = state["last_consumed_step"]
                companion.matched = state["matched"]
                companion.skipped = state["skipped"]
                if name in segment.sparse_companions or name == "log":
                    companion.consumed = False
                    while True:
                        try:
                            companion.advance()
                        except TrajectorySourceError as exc:
                            if growing and exc.code == "incomplete_companion_tail":
                                break
                            if exc.code == "companion_step_reset" and exc.step <= previous:
                                raise TrajectorySourceError(
                                    SPARSE_BACKFILL,
                                    "nonmonotone companion row in the committed frame range",
                                    path=companion.path,
                                    step=exc.step,
                                ) from exc
                            raise
                        if companion.current is None or companion.current[0] > previous:
                            break
                        step, row = companion.current
                        if (
                            name != "velocity"
                            or late_velocity is None
                            or not late_velocity(step, row)
                        ):
                            raise TrajectorySourceError(
                                SPARSE_BACKFILL,
                                "late sparse companion row falls within the committed frame range",
                                path=companion.path,
                                step=step,
                            )
                        companion.matched += 1
                    resume_streams[name] = companion.checkpoint(cursors[name])
            audit["_resume_cursor"] = dict(last_native_step=previous, streams=resume_streams)
        for frame in frames:
            if cp2k_input is not None:
                endpoint = audit.get("cp2k_optimization_endpoint", {})
                # CP2K may save one more XYZ after the last numbered step.
                # Permit only a fixed-coordinate check, never pair its energy or SCF.
                unpaired_tail = (
                    frame.calculation_mode == "unknown" and previous == frame.native_step - 1
                    and previous is not None and previous == endpoint.get("last_numbered_step")
                    and endpoint["closed"] and endpoint["program_ended"] and not endpoint["ambiguous"]
                    and endpoint["post_optimization_evaluations"] == 1
                    and audit.get("cp2k_optimization_termination") == "converged"
                )
                crosscheck_input(segment, cp2k_input, frame, geometry, unpaired_tail=unpaired_tail)
            step = frame.native_step
            if step < 0 or (previous is not None and step <= previous):
                raise TrajectorySourceError(
                    "step_reset",
                    "split restarted trajectories into separate source segments",
                    path=segment.path,
                    step=step,
                )
            if segment.format != "cp2k_xyz" and "thermo" in companions:
                row = _companion_at(
                    companions,
                    segment,
                    "thermo",
                    step,
                    required=segment.pause_on_companion_conflict,
                )
                if row:
                    if segment.format == "vasprun_xml":
                        # OSZICAR F is rounded, and its pressure convention need not match XML.
                        free_energy = row.pop("electronic_free_energy_ev", None)
                        candidates = [
                            frame.thermo[key]
                            for key in (
                                "vasp_xml_free_energy_ev",
                                "electronic_free_energy_ev",
                                "vasp_scf_free_energy_ev",
                            )
                            if key in frame.thermo
                        ]
                        if candidates and free_energy is not None:
                            _check_energy(
                                min(candidates, key=lambda value: abs(value - free_energy)),
                                free_energy,
                                0.002,
                                companions["thermo"].path,
                                step,
                            )
                        if free_energy is not None:
                            row["vasp_oszicar_f_ev"] = free_energy
                        kinetic = frame.thermo.get("kinetic_ev")
                        if kinetic is not None:
                            _check_energy(
                                kinetic,
                                row.pop("kinetic_ev", None),
                                0.002,
                                companions["thermo"].path,
                                step,
                            )
                    frame.thermo.update(row)
                    if segment.format == "vasp_xdatcar":
                        frame.calculation_mode = "md"
            if segment.engine == "vasp":
                log = _log_at(companions, segment, step)
                if log:
                    _vasp_log_alignment(frame, log, segment)
            _attach_indexed_evidence(frame, segment, companions)
            if frame.time_fs is None and segment.timestep_fs is not None:
                frame.time_fs = frame.native_step * segment.timestep_fs
            if snapshot is not None and step == segment.velocity_contcar_native_step:
                atoms, raw_velocities = snapshot
                if tuple(atoms.get_chemical_symbols()) != frame.symbols or not np.allclose(
                    atoms.cell.array, frame.cell, atol=2e-6, rtol=0
                ):
                    raise ValueError("VASP velocity snapshot identity or cell disagrees")
                _, changes = find_mic(atoms.positions - frame.positions, frame.cell, segment.pbc)
                if np.any(changes > 2e-6):
                    raise ValueError("VASP velocity snapshot coordinates disagree")
                frame.time_fs = _check_time(
                    frame.time_fs,
                    segment.velocity_contcar_time_fs,
                    segment.velocity_contcar_path,
                    step,
                )
                frame.velocities = raw_velocities
                frame.velocity_source = "vasp_contcar"
                snapshot_matched = True
            if frame.time_fs is not None:
                frame.time_fs += segment.time_offset_fs
            if not frame.symbols or any(s not in atomic_numbers or s == "X" for s in frame.symbols):
                raise ValueError("frame has an invalid element label")
            atom_shape = (len(frame.symbols), 3)
            if frame.positions.shape != atom_shape or frame.cell.shape != (3, 3):
                raise ValueError("geometry does not match the atom order or cell dimensions")
            if not (np.isfinite(frame.positions).all() and np.isfinite(frame.cell).all()):
                raise ValueError("nonfinite geometry")
            if frame.forces is not None and (
                frame.forces.shape != atom_shape or not np.isfinite(frame.forces).all()
            ):
                raise ValueError("invalid force array for the atom order")
            if frame.velocities is not None and (
                frame.velocities.shape != atom_shape or not np.isfinite(frame.velocities).all()
            ):
                raise ValueError("invalid velocity array for the atom order")
            determinant = np.linalg.det(frame.cell)
            if not math.isfinite(determinant) or determinant <= 1e-8:
                raise ValueError("expected right-handed, nonsingular cell in Å")
            previous = step
            if track and cursors["path"].get("offset") is not None:
                streams = {"path": cursors["path"].copy()}
                streams.update(
                    {name: item.checkpoint(cursors[name]) for name, item in companions.items()}
                )
                audit["_resume_cursor"] = dict(last_native_step=step, streams=streams)
            elif track:
                audit.pop("_resume_cursor", None)
            yield frame
        if snapshot is not None and not snapshot_matched:
            raise ValueError("VASP velocity snapshot step is absent from the trajectory")
        for name, companion in companions.items():
            try:
                audit[name] = companion.finish()
            except TrajectorySourceError as exc:
                if (
                    not growing
                    or name not in segment.sparse_companions
                    or exc.code != "incomplete_companion_tail"
                ):
                    raise
        if snapshot is not None:
            audit["velocity_contcar"] = {"matched_rows": 1, "unmatched_rows": 0}
    except (EOFError, OSError, ValueError, TypeError, ArithmeticError, LookupError) as exc:
        if isinstance(exc, TrajectorySourceError):
            raise
        raise TrajectorySourceError(
            "truncated_frame" if isinstance(exc, EOFError) else "invalid_source",
            str(exc),
            path=segment.path,
            step=previous,
        ) from exc
    finally:
        audit["stream_watermarks"] = {
            name: dict(
                last_parsed_native_step=companion.previous if companion.previous >= 0 else None,
                matched_rows=companion.matched,
                sparse=name in segment.sparse_companions,
            )
            for name, companion in companions.items()
        }
