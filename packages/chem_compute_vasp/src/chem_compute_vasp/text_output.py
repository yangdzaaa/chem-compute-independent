from __future__ import annotations

import hashlib
import math
import os
import re
from collections import deque
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from statistics import median
from typing import Any
from xml.parsers import expat

from chem_compute_core.log_stream import scan_text_log

from chem_compute_vasp.execution_settings import MAX_SETTING_LENGTH, METHOD_TAGS, XmlSettings
from chem_compute_vasp.force_metrics import ForceMetrics, poscar_free_mask
from chem_compute_vasp.periodic_sampling import OutcarGrid
from chem_compute_vasp.walltime_monitor import parse_outcar_loop_seconds

JsonDict = dict[str, Any]

AIMD_TEMPERATURE_HISTORY_SCHEMA_VERSION = "chem.compute.vasp.outcar-aimd-temperature.v1"
AIMD_TEMPERATURE_PATTERN = re.compile(
    r"^\s*(?:\d+\s+)?(?:temperature\s+)?T\s*=\s*"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)(?=\s|K\b|$)",
    re.IGNORECASE,
)
_LATTICE_TEMPERATURE = re.compile(
    r"^\s*kin\.\s+lattice\s+EKIN_LAT\s*=\s*\S+\s+\(temperature\s+(\S+)\s+K\)",
    re.IGNORECASE,
)
_OUTCAR_TOTAL_ENERGY_RECORD = re.compile(r"free[ \t]+energy[ \t]+TOTEN[ \t]*=[ \t]*(\S*)")


def collect_ionic_mode(line: str, settings: JsonDict) -> None:
    """Separate VASP's effective ionic parameters from the INCAR echo."""
    if "NSW" in line:
        match = re.fullmatch(r"\s*NSW\s*=\s*(\d+)\s*(number of steps for IOM)?\s*", line)
        if match:
            settings["NSW" if match[2] else "requested_nsw"] = int(match[1])
    elif "IBRION" in line:
        match = re.match(r"\s*IBRION\s*=\s*(-?\d+)\s+ionic relax", line)
        if match:
            settings["IBRION"] = int(match[1])


def collect_ionic_settings(line: str, settings: JsonDict) -> None:
    if "NSW" in line or "IBRION" in line:
        collect_ionic_mode(line, settings)
    elif "NBLOCK" in line and (match := re.match(r"\s*NBLOCK\s*=\s*(\d+);\s*KBLOCK\s*=\s*(\d+)", line)):
        settings.update(NBLOCK=int(match[1]), KBLOCK=int(match[2]))
    elif "POTIM" in line and (match := re.match(r"\s*POTIM\s*=\s*(\S+)\s+time-step for ionic-motion", line)):
        settings["POTIM"] = match[1]


_OUTCAR_OTHER_ENERGIES = {
    "energy_without_entropy_ev": re.compile(r"energy\s+without\s+entropy\s*=\s*(\S*)"),
    "energy_sigma0_ev": re.compile(r"energy\(sigma->0\)\s*=\s*(\S*)"),
}
_XML_ENERGIES = {
    "e_fr_energy": "free_energy_ev",
    "e_0_energy": "energy_sigma0_ev",
    "e_wo_entrp": "energy_without_entropy_ev",
}
_OUTCAR_ENERGY_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?")
_OUTCAR_NIONS_RECORD = re.compile(r"\bNIONS\s*=\s*(\d+)", re.IGNORECASE)
_OUTCAR_MAGNETIZATION_RECORD = re.compile(r"\bnumber of electron\s+\S+\s+magnetization\b(.*)$")
_OUTCAR_TIMING_RECORD = re.compile(r"(Total CPU time used|Elapsed time) \(sec\):\s*(\S+)")
_OUTCAR_TIMING_FIELDS = {
    "Total CPU time used": "cpu_seconds",
    "Elapsed time": "elapsed_seconds",
}
_VASP_FREQUENCY_MODE_RECORD = re.compile(
    r"^\s*(\d+)\s+f(?P<imaginary>/i)?\s*=\s*"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)\s+THz\b"
    r"(.*)$",
    re.IGNORECASE,
)
_VASP_FREQUENCY_CM_RECORD = re.compile(
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)\s*cm\s*[-^]?\s*1\b",
    re.IGNORECASE,
)
_THZ_TO_CM1 = 33.3564095198152
_VASP_FREQUENCY_MEV = re.compile(r"(?<!\S)([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)\s*meV\b", re.I)
_FREQUENCY_ROW_LIMIT = 8192


def _finite_outcar_energy_number(token: str) -> float | None:
    """Parse one complete finite OUTCAR energy number without suffix recovery."""
    if not _OUTCAR_ENERGY_NUMBER.fullmatch(token):
        return None
    value = float(token)
    return value if math.isfinite(value) else None


def outcar_cell_moment(record: re.Match[str]) -> float | None:
    """Keep a signed collinear moment, or the magnitude of the entire spin vector."""
    fields = record[1].split()
    if len(fields) not in (1, 3):
        return None
    components = []
    for field in fields:
        number = _finite_outcar_energy_number(field.upper().replace("D", "E"))
        if number is None:
            return None
        components.append(number)
    moment = components[0] if len(fields) == 1 else math.hypot(*components)
    return moment if math.isfinite(moment) else None


class ElectronicCycleTracker:
    """Track the existing OUTCAR cycle/EDIFF observations from the consumed text."""

    ITERATION = re.compile(r"Iteration\s+(\d+)\(\s*(\d+)\)")
    LIMIT_FAILURE = re.compile(
        r"aborting loop because\s+NELM\b|\bNELM\s+(?:was\s+)?reached\b|"
        r"electronic self-consistency was not achieved", re.I,
    )

    @classmethod
    def failure_marker(cls, line: str) -> bool:
        # A printed NELM setting or an iteration number alone says nothing about EDIFF.
        return "EDIFF was not reached" in line or (
            ("NELM" in line or "self-consistency" in line) and bool(cls.LIMIT_FAILURE.search(line))
        )

    def __init__(self) -> None:
        self.cycles = 0
        self.all_cycles_converged = True
        self.current = False
        self.converged = False
        self.last_iteration: tuple[int, int] | None = None
        self.recent: list[dict[str, Any]] = []

    def consume_line(self, line: str) -> None:
        iteration = self.ITERATION.search(line)
        if iteration:
            self.last_iteration = (int(iteration[1]), int(iteration[2]))
        if iteration and int(iteration[2]) == 1:
            ionic = int(iteration[1])
            if self.recent and ionic <= self.recent[-1]["ionic_iteration"]:
                self.recent.clear()
            self.recent.append({"ionic_iteration": ionic, "scf_converged": None})
            del self.recent[:-20]
            if self.current:
                self.all_cycles_converged &= self.converged
            self.cycles += 1
            self.current, self.converged = True, False
        elif iteration:
            # EDIFF belongs to the electronic iteration that emitted it.
            self.converged = False
            if self.recent:
                self.recent[-1]["scf_converged"] = None
        failed = self.failure_marker(line)
        if self.current and (failed or "EDIFF is reached" in line):
            self.converged = not failed
            if self.recent and self.last_iteration and self.recent[-1]["ionic_iteration"] == self.last_iteration[0]:
                self.recent[-1]["scf_converged"] = self.converged

    def result(self) -> JsonDict:
        last = bool(self.current and self.converged)
        return {
            "cycles": self.cycles,
            "all_cycles_converged": self.all_cycles_converged and last,
            "last_cycle_converged": last,
        }


def observe_outcar_completion(summary: JsonDict, text: str) -> None:
    """Only the current run and electronic iteration can supply terminal markers."""
    start = 0
    if "Iteration" in text or "vasp." in text:
        for match in re.finditer(r"(?m)^[ \t]*vasp\.\d|Iteration\s+\d+\(\s*\d+\)", text):
            start = match.end()
    if start:
        summary["completed"] = summary["reached_required_accuracy"] = False
    lower = text[start:].lower()
    summary["completed"] |= (
        "general timing and accounting informations" in lower or "voluntary context switches" in lower
    )
    summary["reached_required_accuracy"] |= "reached required accuracy" in lower


class IonicStopTracker:
    """Bind force and ionic energy to the last two distinct electronic cycles."""

    def __init__(self) -> None:
        self.step = 0
        self.force_seen = self.accuracy = False
        self.headers = 0
        self.energy = None
        self.previous = None

    def consume_line(self, line: str, forces: ForceMetrics) -> None:
        match = ElectronicCycleTracker.ITERATION.search(line)
        if match and int(match[2]) == 1:
            step = int(match[1])
            self.previous = self.energy if step == self.step + 1 and self.headers == 1 else None
            self.step = step
            self.energy = None
            self.headers = 0
            self.force_seen = self.accuracy = False
        if "TOTAL-FORCE" in line.upper():
            self.force_seen = True
            self.accuracy = False
            self.energy = None
        if not self.force_seen or not forces.latest_complete:
            return
        if "FREE ENERGIE OF THE ION-ELECTRON SYSTEM" in line:
            self.headers += 1
        if self.headers == 1 and self.energy is None:
            record = re.search(r"free\s+energy\s+TOTEN\s*=\s*(\S+)", line, re.I)
            if record:
                try:
                    value = float(record[1])
                    self.energy = value if math.isfinite(value) else None
                except ValueError:
                    pass
        if "reached required accuracy" in line.lower():
            self.accuracy = True

    def result(self) -> dict[str, Any]:
        delta = None
        if self.previous is not None and self.energy is not None and self.headers == 1:
            delta = abs(self.energy - self.previous)
        return {"step": self.step, "final_force_seen": self.force_seen,
                "final_accuracy": self.accuracy, "absolute_energy_change_ev": delta}


def ionic_stop_check(ediffg: float, stop: JsonDict, forces: JsonDict) -> JsonDict:
    force = forces.get("active_max_force_ev_per_ang")
    delta = stop.get("absolute_energy_change_ev")
    blockers = []
    if not stop.get("final_force_seen") or not forces.get("latest_force_block_complete"):
        blockers.append("final_ionic_force_table_missing")
    if not stop.get("final_accuracy"):
        blockers.append("ionic_accuracy_marker_missing")
    if not math.isfinite(ediffg) or ediffg == 0:
        blockers.append("no_finite_nonzero_ionic_threshold")
    elif ediffg < 0:
        if force is None or not math.isfinite(force) or force >= -ediffg:
            blockers.append("active_force_not_converged")
    elif delta is None or not math.isfinite(delta) or delta >= ediffg:
        blockers.append("adjacent_ionic_energy_change_missing_or_above_threshold")
    return {**stop, "active_max_force_ev_per_ang": force, "blockers": blockers,
            "force_threshold_ev_per_ang": -ediffg if ediffg < 0 else None,
            "energy_threshold_ev": ediffg if ediffg > 0 else None}


class RelaxationStep:
    """Bind the last force table to its OUTCAR iteration and ionic energy footer."""

    def __init__(self) -> None:
        self.line_number = 0
        self.cycle = 0
        self.cell: list[tuple[float, ...]] | None = None
        self.cell_rows: list[tuple[float, ...]] | None = None
        self.cell_cycle: int | None = None
        self.input_cell: list[tuple[float, ...]] | None = None
        self.input_positions: list[tuple[float, ...]] | None = None
        self.reading_input_positions = False
        self.force_cycle = 0
        self.step: JsonDict = {}

    def consume_line(self, line: str, forces: ForceMetrics) -> None:
        self.line_number += 1
        if (iteration := ElectronicCycleTracker.ITERATION.search(line)) and int(iteration[2]) == 1:
            self.cycle += 1
        if "direct lattice vectors" in line and "reciprocal lattice vectors" in line:
            self.cell = None
            self.cell_rows = []
        elif self.cell_rows is not None:
            values = [_finite_outcar_energy_number(part) for part in line.split()[:3]]
            if len(values) != 3 or any(value is None for value in values):
                self.cell_rows = None
            else:
                self.cell_rows.append(tuple(value for value in values if value is not None))
                if len(self.cell_rows) == 3:
                    self.cell, self.cell_rows = self.cell_rows, None
                    self.cell_cycle = self.cycle
                    if not self.cycle:
                        self.input_cell = self.cell

        if not self.cycle and "position of ions in fractional coordinates" in line:
            self.input_positions = []
            self.reading_input_positions = True
        elif self.reading_input_positions and self.input_positions is not None:
            values = [_finite_outcar_energy_number(part) for part in line.split()]
            if len(values) != 3 or any(value is None for value in values):
                self.reading_input_positions = False
            else:
                self.input_positions.append(tuple(value for value in values if value is not None))
                self.reading_input_positions = len(self.input_positions) != forces.atom_count

        if "TOTAL-FORCE" in line.upper():
            self.force_cycle = self.cycle
            self.step = {
                "ionic_iteration": forces.block_iteration,
                "force_table_line": self.line_number,
                "cell_ang": self.cell,
                "cell_from_force_iteration": forces.block_iteration is not None and self.cell_cycle == self.cycle,
                "energy_footer_line": None,
                "ionic_accuracy_reached": False,
                "energy_footer_count": 0,
                "energies_ev": {},
            }
        if not self.step or not forces.latest_complete or self.force_cycle != self.cycle:
            return
        if "FREE ENERGIE OF THE ION-ELECTRON SYSTEM" in line:
            self.step["energy_footer_count"] += 1
            self.step["energy_footer_line"] = self.line_number
            self.step["energies_ev"] = {}
        if (
            self.step["energy_footer_line"] is not None
            and "energy_sigma0_ev" not in self.step["energies_ev"]
        ):
            if energy := _OUTCAR_TOTAL_ENERGY_RECORD.search(line):
                self.step["energies_ev"].setdefault(
                    "free_energy_ev", _finite_outcar_energy_number(energy[1])
                )
            for key, pattern in _OUTCAR_OTHER_ENERGIES.items():
                if energy := pattern.search(line):
                    self.step["energies_ev"][key] = _finite_outcar_energy_number(energy[1])
        if "reached required accuracy" in line.lower():
            self.step["ionic_accuracy_reached"] = True

    def result(self, forces: ForceMetrics) -> JsonDict:
        if not self.step:
            return {}
        return {
            **self.step,
            "input_cell_ang": self.input_cell,
            "input_positions_direct": self.input_positions,
            "force_table_is_final": bool(
                self.step["ionic_iteration"] is not None and self.force_cycle and self.force_cycle == self.cycle
            ),
            "force_table_complete": forces.latest_complete,
            "positions_ang": forces.last_positions if forces.latest_complete else [],
        }


def _fixed_coordinate_conflict(
    step: JsonDict, text: str, mask: tuple[tuple[bool, ...], ...]
) -> int | None:
    """Test fixed *direct* components against the evaluated force positions, not a trial CONTCAR."""
    import io

    import numpy as np
    from ase import Atoms
    from ase.io import ParseError, read

    try:
        original = read(io.StringIO(text), format="vasp")
        cell = np.asarray(step["cell_ang"])
        positions = np.asarray(step["positions_ang"])
        if (not isinstance(original, Atoms) or len(original) != len(mask) or positions.shape != (len(mask), 3)
                or cell.shape != (3, 3) or not np.isfinite(cell).all()):
            return None
        inverse = np.linalg.inv(cell)
        delta = positions @ inverse - original.get_scaled_positions(wrap=False)
        # OUTCAR prints Cartesian positions to five decimals. Bound fractional
        # rounding error separately along each reciprocal vector, even for tilted slabs.
        tol = 2e-5 * np.linalg.norm(inverse, axis=0)
        moved = ~np.asarray(mask) & (np.abs(delta - np.rint(delta)) > tol)
        if moved.any():
            return int(np.flatnonzero(moved.any(axis=1))[0]) + 1
    except (ParseError, ValueError, IndexError, KeyError, AssertionError, StopIteration, np.linalg.LinAlgError):
        pass
    return None


def _requires_frame_cell(structure: Path) -> bool:
    """Read the local constraint policy only for a mixed direct-coordinate mask."""
    from chem_compute_vasp.calculation_analysis import incar_values, variable_cell

    incar = structure.with_name("INCAR")
    try:
        if incar.is_symlink():
            return True
        if not incar.is_file():
            return False
        with incar.open("rb") as stream:
            data = stream.read(65_537)
        return len(data) > 65_536 or variable_cell(incar_values(data.decode(errors="replace")))
    except OSError:
        return True


def stream_outcar_summary(
    path: Path,
    buffer_bytes: int = 2_000_000,
    *,
    poscar_path: Path | None = None,
    capture_relaxation_step: bool = False,
    capture_initial_geometry: bool = False,
    capture_frequency_rows: bool = False,
    project_lattice_forces: bool = True,
    health_options: JsonDict | None = None,
    grid_observer: OutcarGrid | None = None,
    contents: bytes | None = None,
    history_limit: int | None = None,
    include_final_force_vectors: bool = False,
    observe: Callable[[str], None] | None = None,
    source_out: JsonDict | None = None,
    require_observed_lattice: bool | None = None,
) -> JsonDict:
    def start_run():
        return outcar_collector(
            poscar_path or path.parent / "POSCAR",
            capture_relaxation_step=capture_relaxation_step,
            capture_initial_geometry=capture_initial_geometry,
            capture_frequency_rows=capture_frequency_rows,
            project_lattice_forces=project_lattice_forces,
            health_options=health_options, grid_observer=grid_observer,
            history_limit=history_limit,
            include_final_force_vectors=include_final_force_vectors,
            require_observed_lattice=require_observed_lattice,
        )

    consume, snapshot = start_run()
    headers = 0
    locate = bool((health_options or {}).get("_locate_force_frames"))
    lines_seen = line_offset = 0

    def consume_block(text: str) -> None:
        nonlocal headers, consume, snapshot, lines_seen, line_offset
        # Blocks end at line boundaries. Preserve the complete source identity
        # and observer stream, but never merge terminal fields across runs.
        start = 0
        if "vasp." in text:
            previous_headers = headers
            for header in re.finditer(r"^[ \t]*vasp\.\d", text, re.M):
                headers += 1
                if headers > 1:
                    start = header.start()
            if headers > 1 and headers > previous_headers:
                consume, snapshot = start_run()
                if locate:
                    line_offset = lines_seen + text.count("\n", 0, start)
        if locate:
            lines_seen += text.count("\n")
        consume(text[start:])
        if observe is not None:
            observe(text)

    identity = scan_text_log(path, consume_block, buffer_bytes=buffer_bytes, contents=contents)
    if source_out is not None:
        source_out.update(identity)
    payload = snapshot()
    if line_offset:
        for segment in payload["trajectory_health"]["segments"]:
            for row in segment["frames"]:
                if row.get("force_table_line"):
                    row["force_table_line"] += line_offset
    return {**payload, **identity, "run_header_count": headers}


def _species_conflict(poscar: JsonDict, elements: list[str], counts: list[int]) -> JsonDict | None:
    """Compare ordered atoms, not block boundaries. Incomplete labels prove nothing."""
    if (not counts or len(elements) != len(counts) or min(counts) < 1
            or sum(counts) != poscar["atom_count"]):
        return None
    labels = elements + poscar["symbols"]
    try:
        from ase.data import atomic_numbers
    except ImportError:  # Text-only deployments use the POSCAR symbol syntax.
        if not all(re.fullmatch(r"[A-Z][a-z]?", s) and s != "X" for s in labels):
            return None
    else:
        if not all(atomic_numbers.get(s) for s in labels):
            return None

    def expand(labels, sizes):
        return (label for label, n in zip(labels, sizes, strict=True) for _ in range(n))

    rows = zip(expand(poscar["symbols"], poscar["counts"]), expand(elements, counts), strict=True)
    for i, (expected, actual) in enumerate(rows, 1):
        if expected != actual:
            return {"first_atom_1based": i, "poscar": expected, "outcar_vrhfin": actual}
    return None


def outcar_collector(
    structure: Path,
    *,
    capture_relaxation_step: bool = False,
    capture_initial_geometry: bool = False,
    capture_frequency_rows: bool = False,
    project_lattice_forces: bool = True,
    health_options: JsonDict | None = None,
    grid_observer: OutcarGrid | None = None,
    history_limit: int | None = None,
    checkpoint: JsonDict | None = None,
    include_final_force_vectors: bool = False,
    require_observed_lattice: bool | None = None,
):
    """Share one line parser between complete scans and local progress observations."""
    summary: JsonDict = {
        "completed": False,
        "reached_required_accuracy": False,
        "nelm_reached": False,
        "error_markers": [],
        "version_line": None,
        "run_header_count": 0,
        "total_energy_ev": None,
        "ionic_energy_records": {},
        "toten_print_resolution_ev": None,
        "free_energy_ev": None,
        "energy_sigma0_ev": None,
        "energy_without_entropy_ev": None,
        "energy_sources": {
            "total_energy_ev": "OUTCAR.free energy TOTEN",
            "free_energy_ev": "OUTCAR.free energy TOTEN",
            "energy_sigma0_ev": "OUTCAR.energy(sigma->0)",
            "energy_without_entropy_ev": "OUTCAR.energy without entropy",
        },
        "max_force_ev_per_ang": None,
        "aimd_temperature_history_schema_version": AIMD_TEMPERATURE_HISTORY_SCHEMA_VERSION,
        "aimd_temperature_history": [],
        "ionic_settings": {},
        "nions": None,
        "frequency_mode_count": 0,
        "frequency_mode_blockers": [],
        "frequency_imaginary_mode_count": 0,
        "frequency_imaginary_modes_cm1": [],
    }
    checkpoint_summary_fields = set(summary) | {"force_mask_warning", "last_reported_total_moment_mu_b"}
    timing: JsonDict = dict.fromkeys(_OUTCAR_TIMING_FIELDS.values())
    recent_electronic_seconds: deque[float] = deque(maxlen=20)
    loop_counts = {"LOOP": 0, "LOOP+": 0}
    loop_totals = {"LOOP": 0.0, "LOOP+": 0.0}
    frequency_modes: dict[int, float] = {}
    # The diagnostic export preserves file order and duplicate indices, unlike
    # the unique mode summary. Only requested exports retain the extra columns.
    if capture_frequency_rows:
        summary["frequency_rows"] = []
        summary["frequency_rows_truncated"] = False
    cycles = ElectronicCycleTracker()
    ionic_stop = IonicStopTracker()
    tail = ""
    temperatures = 0
    forces = ForceMetrics(capture_final_step=capture_relaxation_step)
    structure_text = None
    mask_digest = None
    try:
        if structure.is_file() and project_lattice_forces:
            if (health_options or {}).get("_locate_force_frames"):
                data = structure.read_bytes()
                mask_digest = hashlib.sha256(data).hexdigest()
                structure_text = data.decode("utf-8")
            else:
                structure_text = structure.read_text(encoding="utf-8")
            forces = ForceMetrics.from_poscar(structure_text, capture_final_step=capture_relaxation_step)
            if forces.lattice is not None and (
                require_observed_lattice if require_observed_lattice is not None else _requires_frame_cell(structure)
            ):
                # A bounded variable-cell suffix may have lost the frame's basis.
                forces.require_frame_lattice = True
                forces.lattice = []
        elif structure.is_file():
            forces = ForceMetrics(poscar_free_mask(structure), capture_final_step=capture_relaxation_step)
    except (ValueError, IndexError, OSError) as exc:
        summary["force_mask_warning"] = str(exc)
    from chem_compute_vasp.ionic_health import IonicHealth

    health = IonicHealth(health_options) if health_options is not None else None
    pairs = None
    if capture_initial_geometry:
        from chem_compute_vasp.displacement_pairs import DisplacementPairs

        pairs = DisplacementPairs()
    requested_iteration = (health_options or {}).get("_candidate_iteration")
    selected_geometry: JsonDict = {}
    poscar_species = parse_poscar_summary_text(structure_text) if structure_text and health else None
    initial_elements: list[str] = []
    initial_counts: list[int] = []
    forces.track_positions = capture_relaxation_step or health is not None
    relaxation = RelaxationStep() if forces.track_positions or capture_initial_geometry else None
    if checkpoint:
        summary.update(checkpoint["summary"])
        timing.update(checkpoint["timing"])
        recent_electronic_seconds.extend(checkpoint["recent_electronic_seconds"])
        loop_counts.update(checkpoint["loop_counts"])
        loop_totals.update(checkpoint["loop_totals"])
        frequency_modes.update((int(index), value) for index, value in checkpoint["frequency_modes"].items())
        vars(cycles).update(checkpoint["cycles"])
        vars(ionic_stop).update(checkpoint["ionic_stop"])
        vars(forces).update(checkpoint["forces"])
        if relaxation is not None and checkpoint.get("relaxation"):
            vars(relaxation).update(checkpoint["relaxation"])
        tail, temperatures = checkpoint["tail"], checkpoint["temperatures"]

    def frequency_issue(reason: str) -> None:
        if reason not in summary["frequency_mode_blockers"]:
            summary["frequency_mode_blockers"].append(reason)

    def consume(text: str) -> None:
        nonlocal tail, temperatures
        window = tail + text
        observe_outcar_completion(summary, text)
        summary["nelm_reached"] |= detect_nelm_reached(window)
        summary["error_markers"] = sorted(
            set(summary["error_markers"] + collect_outcar_error_markers(window))
        )
        if summary["version_line"] is None:
            summary["version_line"] = first_matching_line(text, "vasp.")
        for line in text.splitlines():
            # Dense band tables carry no named records. Keep the physical line
            # count and always feed rows to an open geometry or spin table.
            if (forces.rows is None and forces.cell_rows is None
                    and (relaxation is None or (
                        relaxation.cell_rows is None and not relaxation.reading_input_positions
                    ))
                    and not (grid_observer and grid_observer.reading)
                    and (health is None or not (
                        health.grid.reading or health.reading_moments or health.header_settings.in_echo
                    ))
                    and not line.strip(" \t0123456789.+-EeDd")):
                if relaxation is not None:
                    relaxation.line_number += 1
                continue
            if re.match(r"^\s*vasp\.\d", line):
                summary["run_header_count"] += 1
                if relaxation is not None and summary["run_header_count"] > 1:
                    relaxation.cell = relaxation.cell_rows = None
                summary["ionic_settings"].clear()
                initial_elements.clear()
                initial_counts.clear()
                if forces.mask_warning == "outcar_poscar_species_mismatch":
                    forces.mask_warning = None
                summary.pop("species_conflict", None)
            if capture_initial_geometry or poscar_species:
                if "VRHFIN" in line and (symbol := re.match(r"\s*VRHFIN\s*=\s*([A-Z][a-z]?)\s*:", line)):
                    initial_elements.append(symbol[1])
                if "ions per type" in line and (counts := re.match(r"\s*ions per type\s*=([ 0-9\t]+)$", line)):
                    initial_counts[:] = [int(n) for n in counts[1].split()]
                    if poscar_species and (conflict := _species_conflict(
                        poscar_species, initial_elements, initial_counts
                    )):
                        summary["species_conflict"] = conflict
                        forces.mask_warning = "outcar_poscar_species_mismatch"
            if "=" in line:
                collect_ionic_settings(line, summary["ionic_settings"])
                if pairs is not None and ("NFREE" in line or "IBRION" in line):
                    pairs.configure(line)
                    if pairs.enabled:
                        forces.track_positions = True
            if grid_observer is not None:
                grid_observer.consume(line)
            cycles.consume_line(line)
            if "Iteration" in line and cycles.ITERATION.search(line):
                summary["ionic_energy_records"] = {}
            elif "FREE ENERGIE OF THE ION-ELECTRON SYSTEM" in line:
                # SCF energies may be almost identical to the final values. They
                # do not fill an empty or interrupted ion-electron footer.
                summary["ionic_energy_records"] = {"headers": summary["ionic_energy_records"].get("headers", 0) + 1}
                for field in ("free_energy_ev", "total_energy_ev", "energy_sigma0_ev", "energy_without_entropy_ev",
                              "toten_print_resolution_ev"):
                    summary[field] = None
            if history_limit and (moment := _OUTCAR_MAGNETIZATION_RECORD.search(line)):
                summary["last_reported_total_moment_mu_b"] = outcar_cell_moment(moment)
            forces.consume_line(line)
            ionic_stop.consume_line(line, forces)
            if relaxation is not None:
                relaxation.consume_line(line, forces)
                if pairs is not None and forces.steps != pairs.frames and pairs.enabled:
                    pairs.collect(forces, relaxation, cycles)
                if health is not None:
                    record = _OUTCAR_TOTAL_ENERGY_RECORD.search(line)
                    cell = relaxation.cell
                    if (forces.require_frame_lattice or health.params.get("ISIF") in {
                        "3", "4", "5", "6", "7", "8",
                    }) and not relaxation.step.get(
                        "cell_from_force_iteration"
                    ):
                        # Do not pair a fresh variable-cell force table with
                        # the input or a previous iteration's lattice.
                        cell = None
                    health.consume(line, forces, cell, ElectronicCycleTracker.ITERATION.search(line),
                                   _finite_outcar_energy_number(record[1]) if record else None,
                                   parse_outcar_loop_seconds(line))
                    if health.capture_identity and health.bound is not None and "force_table_line" not in health.bound:
                        health.bound["force_table_line"] = relaxation.step.get("force_table_line")
                        if requested_iteration and (
                            health.bound["ionic_iteration"] == requested_iteration
                            or (requested_iteration == "last_scf_converged" and health.bound["scf_converged"] is True)
                        ):
                            # Save only the two possible extrema from this table.
                            # A later optimization step replaces forces.last.
                            peaks = {
                                row for row in (
                                    health.bound.get("max_force_atom_1based"),
                                    health.bound.get("active_max_force_atom_1based"),
                                ) if row is not None
                            }
                            selected_geometry.update(
                                step=forces.steps,
                                peak_forces=[
                                    (row, forces.last[row - 1],
                                     forces.last_active[row - 1] if forces.last_active else None)
                                    for row in sorted(peaks) if forces.last
                                ],
                                # This per-table dictionary receives its own
                                # ionic footer later in the stream.
                                force_step=relaxation.step,
                                positions_ang=forces.last_positions,
                                cell_ang=relaxation.step.get("cell_ang"),
                                cell_from_force_iteration=relaxation.step.get("cell_from_force_iteration"),
                            )
            if (sample := parse_outcar_loop_seconds(line)) is not None:
                tag, seconds = sample
                loop_counts[tag] += 1
                loop_totals[tag] += seconds
                if tag == "LOOP":
                    recent_electronic_seconds.append(seconds)
            if (record := _OUTCAR_TIMING_RECORD.search(line)) is not None:
                timing[_OUTCAR_TIMING_FIELDS[record[1]]] = _finite_outcar_energy_number(record[2])
            nions_match = _OUTCAR_NIONS_RECORD.search(line)
            if nions_match:
                summary["nions"] = int(nions_match[1])
            frequency_match = _VASP_FREQUENCY_MODE_RECORD.match(line)
            if frequency_match:
                try:
                    mode_index = int(frequency_match[1])
                    frequency_thz = float(frequency_match[3])
                except ValueError:
                    mode_index = 0
                    frequency_thz = math.nan
                if mode_index > 0 and math.isfinite(frequency_thz):
                    cm_match = _VASP_FREQUENCY_CM_RECORD.search(frequency_match[4])
                    frequency_cm1 = (
                        float(cm_match[1])
                        if cm_match is not None
                        else frequency_thz * _THZ_TO_CM1
                    )
                    if math.isfinite(frequency_cm1):
                        if mode_index in frequency_modes:
                            frequency_issue("duplicate_frequency_mode_index")
                        if not frequency_match["imaginary"] and frequency_thz * frequency_cm1 < 0:
                            frequency_issue("frequency_sign_mismatch")
                        frequency_modes[mode_index] = (
                            -abs(frequency_cm1) if frequency_match["imaginary"] else frequency_cm1
                        )
                        if capture_frequency_rows:
                            if len(summary["frequency_rows"]) < _FREQUENCY_ROW_LIMIT:
                                mev = _VASP_FREQUENCY_MEV.search(frequency_match[4])
                                summary["frequency_rows"].append((
                                    mode_index, "f/i" if frequency_match["imaginary"] else "f",
                                    frequency_thz, frequency_cm1 if cm_match else None,
                                    float(mev[1]) if mev and math.isfinite(float(mev[1])) else None,
                                    frequency_modes[mode_index],
                                ))
                            else:
                                summary["frequency_rows_truncated"] = True
                    else:
                        frequency_issue("invalid_frequency_mode_record")
                else:
                    frequency_issue("invalid_frequency_mode_record")
            elif "=" in line and "f" in line and re.match(r"^\s*\d+\s+f(?:/i)?\s*=", line):
                frequency_issue("invalid_frequency_mode_record")
            for energy in _OUTCAR_TOTAL_ENERGY_RECORD.finditer(line):
                if counts := summary["ionic_energy_records"]:
                    counts["free_energy_ev"] = counts.get("free_energy_ev", 0) + 1
                # The last record is authoritative even if it is empty or
                # malformed: never retain an older energy or a numeric prefix.
                summary["last_toten_cycle"] = cycles.cycles
                summary["total_energy_ev"] = _finite_outcar_energy_number(energy[1])
                if summary["total_energy_ev"] is not None:
                    exponent = Decimal(energy[1]).as_tuple().exponent
                    summary["toten_print_resolution_ev"] = 10.0 ** exponent if -323 <= exponent <= 308 else None
                else:
                    summary["toten_print_resolution_ev"] = None
                summary["free_energy_ev"] = summary["total_energy_ev"]
                summary["energy_sigma0_ev"] = None
                summary["energy_without_entropy_ev"] = None
            for key, pattern in _OUTCAR_OTHER_ENERGIES.items():
                for energy in pattern.finditer(line):
                    if counts := summary["ionic_energy_records"]:
                        counts[key] = counts.get(key, 0) + 1
                    summary[key] = _finite_outcar_energy_number(energy[1])
            temperature = (
                _LATTICE_TEMPERATURE.match(line)
                if "EKIN_LAT" in line else AIMD_TEMPERATURE_PATTERN.match(line)
            )
            if temperature:
                try:
                    value = float(temperature[1])
                except ValueError:
                    continue
                if math.isfinite(value) and value >= 0:
                    temperatures += 1
                    summary["aimd_temperature_history"].append(
                        {
                            "observation": temperatures,
                            "temperature_k": value,
                        }
                    )
        tail = window[-512:]
        if history_limit:
            # A partial vector can look like a complete signed scalar.
            if not text.endswith("\n") and _OUTCAR_MAGNETIZATION_RECORD.search(text.rpartition("\n")[2]):
                summary["last_reported_total_moment_mu_b"] = None
            del forces.history[:-history_limit]
            del summary["aimd_temperature_history"][:-history_limit]

    def snapshot() -> JsonDict:
        if history_limit:
            summary["aimd_temperature_count"] = temperatures
            summary["force_table_pending"] = forces.rows is not None
            summary["first_force_block"] = forces.first
        summary["last_ionic_iteration"], summary["last_electronic_iteration"] = cycles.last_iteration or (None, None)
        summary.update(forces.result())
        if pairs is not None and pairs.enabled:
            summary["central_difference_review"] = pairs.review(forces, cycles.cycles, len(frequency_modes))
        if health is not None:
            summary["trajectory_health"] = health.result(forces, structure.parent, structure)
            if health.capture_identity and relaxation is not None:
                if requested_iteration:
                    summary["_selected_geometry"] = selected_geometry
                summary["_force_binding"] = {
                    "poscar_sha256": mask_digest, "elements": health.elements, "counts": health.counts,
                    "cell_ang": relaxation.input_cell, "positions_direct": relaxation.input_positions,
                }
        if relaxation is not None and capture_relaxation_step:
            summary["force_history_scope"] = "last_complete_block"
            summary["final_ionic_step"] = relaxation.result(forces)
            if include_final_force_vectors and forces.latest_complete:
                summary["final_ionic_step"]["forces_ev_per_angstrom"] = forces.last
        elif relaxation is not None and (health_options or {}).get("_review_terminal_geometry"):
            # Diagnostics need final coordinates without limiting the force history.
            summary["_terminal_frame"] = relaxation.result(forces)
        step = summary.get("_terminal_frame") or summary.get("final_ionic_step")
        if (step and (health_options or {}).get("_review_terminal_geometry")
                and structure_text and forces.mask and not forces.mask_warning and not all(map(all, forces.mask))
                and step["force_table_complete"] and step["force_table_is_final"]
                and (step["cell_from_force_iteration"] or not (
                    require_observed_lattice or forces.require_frame_lattice
                    or (health is not None and health.params.get("ISIF") in {"3", "4", "5", "6", "7", "8"})
                ))
                and (atom := _fixed_coordinate_conflict(step, structure_text, forces.mask))):
            summary["fixed_coordinate_conflict_atom_1based"] = atom
        if relaxation is not None and capture_initial_geometry:
            summary["initial_geometry"] = {
                "cell_ang": relaxation.input_cell,
                "positions_direct": relaxation.input_positions,
            }
            if initial_counts and len(initial_counts) == len(initial_elements):
                summary["initial_geometry"]["species_blocks"] = [
                    [name, count] for name, count in zip(initial_elements, initial_counts, strict=True)
                ]
        if any(loop_counts.values()) or any(value is not None for value in timing.values()):
            timing.update(
                electronic_samples=loop_counts["LOOP"],
                ionic_samples=loop_counts["LOOP+"],
                median_electronic_step_seconds=(
                    median(recent_electronic_seconds) if recent_electronic_seconds else None
                ),
            )
            if loop_counts["LOOP"] and loop_totals["LOOP+"] > 1e-6:
                ratio = loop_totals["LOOP"] / loop_totals["LOOP+"]
                timing["loop_to_ionic_time_ratio"] = ratio
                timing["loop_time_cross_check"] = 0.7 <= ratio <= 1.3
            summary["timing"] = timing
        frequencies = [frequency_modes[index] for index in sorted(frequency_modes)]
        imaginary = [value for value in frequencies if value < 0]
        summary["frequency_mode_count"] = len(frequencies)
        summary["frequency_zero_mode_count"] = frequencies.count(0.0)
        summary["frequency_min_cm1"] = min(frequencies, default=None)
        summary["electronic_cycles"] = cycles.result()
        summary["ionic_stop"] = ionic_stop.result()
        summary["frequency_imaginary_mode_count"] = len(imaginary)
        summary["frequency_imaginary_modes_cm1"] = (
            imaginary if (health_options or {}).get("_all_imaginary_modes") else imaginary[:20]
        )
        if checkpoint is not None:
            checkpoint.update(
                summary={key: summary[key] for key in sorted(checkpoint_summary_fields & summary.keys())},
                timing=timing, recent_electronic_seconds=list(recent_electronic_seconds),
                loop_counts=loop_counts, loop_totals=loop_totals, frequency_modes=frequency_modes,
                cycles=vars(cycles), ionic_stop=vars(ionic_stop), tail=tail, temperatures=temperatures,
                forces={key: value for key, value in vars(forces).items() if key not in {"mask", "last_active"}},
                relaxation=vars(relaxation) if relaxation is not None else None,
            )
        # Completeness can change when an incremental reader gets another mode.
        # Keep these derived issues out of the saved checkpoint.
        result = summary.copy()
        result["frequency_mode_blockers"] = list(summary["frequency_mode_blockers"])
        if frequencies and max(frequency_modes) != len(frequencies):
            result["frequency_mode_blockers"].append("frequency_mode_index_gap")
        if result["frequency_zero_mode_count"]:
            result["frequency_mode_blockers"].append("zero_frequency_requires_explicit_method")
        return result

    return consume, snapshot


def record_grid_vector(generation: JsonDict, setting_key: str, setting: str) -> None:
    values = [_finite_outcar_energy_number(token) for token in setting.split()]
    if setting_key in generation or len(values) != 3 or None in values:
        generation["ambiguous"] = True
    elif setting_key == "divisions":
        if all(x.is_integer() and 0 < x <= 2**31 - 1 for x in values):
            generation["divisions"] = [int(x) for x in values]
        else:
            generation["ambiguous"] = True
    else:
        generation["usershift"] = values


def stream_vasprun_summary(
    path: Path, buffer_bytes: int = 2_000_000, *, ionic_steps: list[int] | None = None,
    inspect_spectra: bool = False,
) -> JsonDict:
    """Parse XML events, keeping no calculation trees in memory."""
    parser = expat.ParserCreate()
    result: JsonDict = {
        "xml_root_seen": False,
        "calculation_count": 0,
        "generator_version": None,
        "xml_well_formed": True,
        **dict.fromkeys(_XML_ENERGIES.values()),
        "energy_sources": {
            key: "vasprun.xml.calculation.energy." + name
            for name, key in _XML_ENERGIES.items()
        },
    }
    stack: list[str] = []
    version_parts: list[str] = []
    reading_version = False
    energy_key: str | None = None
    energy_parts: list[str] = []
    calculation_energies: JsonDict = {}
    wanted = set(ionic_steps or ())
    frames: dict[int, JsonDict] = {}
    first_forces: list[JsonDict] = []
    recent_forces: deque[JsonDict] = deque(maxlen=20)
    recent_free_energies: deque[float | None] = deque(maxlen=2)
    executed_settings: JsonDict = {}
    method_settings = XmlSettings()
    generation: JsonDict = {}
    ordered_species: list[str] = []
    reading_atoms = False
    species_cell = False
    species_taken = False
    species_parts: list[str] = []
    final_frame: JsonDict | None = None
    frame: JsonDict = {}
    arrays: dict[str, list] = {}
    vector_parts: list[str] = []
    active_array: str | None = None
    read_vector = False
    setting_key: str | None = None
    setting_parts: list[str] = []
    setting_length = 0
    spectral_table: str | None = None
    spectral_parts: list[str] = []
    energy_fields: set[str] = set()
    energy_errors: set[str] = set()

    def start(name: str, attributes: dict[str, str]) -> None:
        nonlocal setting_length
        nonlocal spectral_table
        nonlocal reading_version, energy_key, frame, active_array, read_vector, setting_key
        nonlocal reading_atoms, species_cell, species_taken
        if not stack:
            result["xml_root_seen"] = name == "modeling"
        stack.append(name)
        if stack == ["modeling", "kpoints", "generation"]:
            if generation:
                generation["ambiguous"] = True
            generation["centering"] = attributes.get("param", "")[:40]
        if (stack == ["modeling", "kpoints", "generation", "v"]
                and attributes.get("name") in {"divisions", "usershift"}):
            setting_key = attributes["name"]
            setting_parts.clear()
            setting_length = 0
        if inspect_spectra and name == "r":
            if stack[:4] == ["modeling", "calculation", "eigenvalues", "array"]:
                spectral_table = "eigenvalues"
            elif stack[:5] == ["modeling", "calculation", "dos", "total", "array"]:
                spectral_table = "dos"
            spectral_parts.clear()
        if stack == ["modeling", "calculation"]:
            if inspect_spectra:
                result["spectral_rows"] = {"eigenvalues": 0, "dos": 0}
                result["invalid_spectral_row"] = False
            calculation_energies.clear()
            energy_fields.clear()
            energy_errors.clear()
            calculation_energies.update(dict.fromkeys(_XML_ENERGIES.values()))
            if ionic_steps is not None:
                frame = {"step": result["calculation_count"] + 1, "electronic_steps": 0}
                arrays.clear()
        if ionic_steps is not None and stack[:2] == ["modeling", "calculation"]:
            if stack[2:] == ["scstep"]:
                frame["electronic_steps"] += 1
            if name == "varray":
                key = attributes.get("name")
                if (key in {"forces", "epsilon", "epsilon_ion"} and stack[2:] == ["varray"]) or (
                    key == "positions" and stack[2:] == ["structure", "varray"]
                ) or (key == "basis" and stack[2:] == ["structure", "crystal", "varray"]):
                    if key in arrays:
                        raise ValueError("vasprun_ionic_array_repeated:" + key)
                    if key == "forces" and attributes.get("unit") not in {None, "eV/angstrom"}:
                        raise ValueError("vasprun_force_unit_invalid")
                    active_array = key
                    arrays[key] = []
            if name == "v" and active_array is not None:
                vector_parts.clear()
                read_vector = True
        if name in {"i", "v"} and len(stack) >= 3 and stack[0] == "modeling" and stack[1] in method_settings.values:
            key = attributes.get("name")
            if key in METHOD_TAGS or key in {"LEPSILON", "ENMAX"}:
                setting_key = key
                setting_parts.clear()
                setting_length = 0
        if ionic_steps is not None:
            if stack == ["modeling", "atominfo", "array"] and attributes.get("name") == "atoms":
                reading_atoms = True
            if reading_atoms and name == "rc":
                species_taken = False
            if reading_atoms and name == "c" and not species_taken:
                species_cell = True
                species_parts.clear()
        if stack == ["modeling", "calculation", "energy", "i"]:
            energy_key = _XML_ENERGIES.get(attributes.get("name", ""))
            energy_parts.clear()
            if energy_key:
                if energy_key in energy_fields:
                    energy_errors.add("duplicate_" + energy_key)
                energy_fields.add(energy_key)
        if stack == ["modeling", "calculation", "energy"]:
            if "block" in energy_fields:
                energy_errors.add("energy_ambiguous")
            energy_fields.add("block")
        if len(stack) > 256:
            raise ValueError("vasprun_xml_depth_exceeds_limit")
        if name == "i" and attributes.get("name") == "version" and "generator" in stack:
            version_parts.clear()
            reading_version = True

    def end(name: str) -> None:
        nonlocal spectral_table
        nonlocal reading_version, energy_key, final_frame, active_array, read_vector, setting_key
        nonlocal reading_atoms, species_cell, species_taken
        if name == "r" and spectral_table is not None:
            # Check row presence and numeric integrity, without promoting it to
            # a complete k-grid, occupancy or DOS normalization check.
            tokens = "".join(spectral_parts).split()
            if len(tokens) < 2 or any(_finite_outcar_energy_number(token) is None for token in tokens):
                result["invalid_spectral_row"] = True
            else:
                result["spectral_rows"][spectral_table] += 1
            spectral_table = None
        if species_cell and name == "c":
            ordered_species.append("".join(species_parts).strip())
            species_cell, species_taken = False, True
        if name == "array" and stack == ["modeling", "atominfo", "array"]:
            reading_atoms = False
        if name == "v" and read_vector:
            values = [_finite_outcar_energy_number(token) for token in "".join(vector_parts).split()]
            if len(values) != 3 or None in values:
                raise ValueError("vasprun_ionic_vector_invalid")
            arrays[active_array].append(values)
            read_vector = False
        if name == "varray":
            active_array = None
        if stack == ["modeling", "calculation"]:
            result["calculation_count"] += 1
            result.update(calculation_energies)
            result["energy_value_errors"] = sorted(energy_errors)
            if ionic_steps is not None:
                spectrum = arrays.get("forces", [])
                magnitudes = [math.hypot(*row) for row in spectrum]
                peak = max(magnitudes, default=None)
                final_frame = {**frame, **calculation_energies, "forces_ev_per_angstrom": spectrum,
                               **{key: arrays[key] for key in ("epsilon", "epsilon_ion") if key in arrays},
                               "max_force_ev_per_ang": peak,
                               "max_force_atom_1based": magnitudes.index(peak) + 1 if magnitudes else None,
                               "cell_angstrom": arrays.get("basis"), "fractional_positions": arrays.get("positions")}
                if frame["step"] in wanted:
                    frames[frame["step"]] = final_frame
                if len(first_forces) < 20:
                    first_forces.append({"step": frame["step"], "max_force_ev_per_ang": peak})
                recent_forces.append({"step": frame["step"], "max_force_ev_per_ang": peak})
                recent_free_energies.append(calculation_energies["free_energy_ev"])
        if name == "i" and energy_key is not None:
            calculation_energies[energy_key] = _finite_outcar_energy_number(
                "".join(energy_parts).strip()
            )
            if calculation_energies[energy_key] is None:
                energy_errors.add("invalid_" + energy_key)
            energy_key = None
        if name == "i" and reading_version:
            result["generator_version"] = "".join(version_parts).strip()
            reading_version = False
        if name in {"i", "v"} and setting_key is not None:
            setting = "".join(setting_parts).strip()
            if stack[1] == "kpoints":
                record_grid_vector(generation, setting_key, setting)
            else:
                method_settings.record(stack[1], setting_key, setting)
            if stack[1] == "parameters" and setting_key in {
                "NELM", "NSW", "IBRION", "ISIF", "EDIFFG", "ISMEAR", "SIGMA", "LEPSILON", "ENCUT", "ENMAX",
            }:
                executed_settings[setting_key] = (
                    {"T": True, "TRUE": True, "F": False, "FALSE": False}.get(setting.strip(".").upper())
                    if setting_key == "LEPSILON" else _finite_outcar_energy_number(setting)
                )
            setting_key = None
        stack.pop()

    def characters(text: str) -> None:
        nonlocal setting_key, setting_length
        if spectral_table is not None:
            if sum(map(len, spectral_parts)) + len(text) > 1024:
                result["invalid_spectral_row"] = True
            else:
                spectral_parts.append(text)
        if species_cell:
            if sum(map(len, species_parts)) + len(text) > 64:
                raise ValueError("vasprun_atom_species_exceeds_limit")
            species_parts.append(text)
        if setting_key is not None:
            setting_length += len(text)
            if setting_length > MAX_SETTING_LENGTH:
                # Never compare a vector prefix, nor discard independent energies.
                setting_key = None
                setting_parts.clear()
            else:
                setting_parts.append(text)
        if read_vector:
            if sum(map(len, vector_parts)) + len(text) > 1024:
                raise ValueError("vasprun_vector_exceeds_limit")
            vector_parts.append(text)
        if energy_key is not None:
            if sum(map(len, energy_parts)) + len(text) > 1024:
                raise ValueError("vasprun_energy_exceeds_limit")
            energy_parts.append(text)
        if reading_version:
            if sum(map(len, version_parts)) + len(text) > 1024:
                raise ValueError("vasprun_version_exceeds_limit")
            version_parts.append(text)

    def reject_doctype(*_args: object) -> None:
        raise ValueError("vasprun_doctype_forbidden")

    parser.StartElementHandler, parser.EndElementHandler = start, end
    parser.CharacterDataHandler = characters
    parser.StartDoctypeDeclHandler = reject_doctype
    parse_error = False
    frame_parse_error = None

    if buffer_bytes < 128:
        raise ValueError("max_bytes must be at least 128")
    digest = hashlib.sha256()
    consumed = 0
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        while consumed < before.st_size:
            chunk = stream.read(min(buffer_bytes, before.st_size - consumed))
            if not chunk:
                break
            digest.update(chunk)
            consumed += len(chunk)
            if not parse_error:
                try:
                    parser.Parse(chunk, False)
                except expat.ExpatError:
                    parse_error = True
                except ValueError as exc:
                    if ionic_steps is None:
                        raise
                    frame_parse_error = str(exc)
                    parse_error = True
        after = os.fstat(stream.fileno())
    current = path.stat()
    unchanged = before.st_size == consumed and all(
        getattr(before, field) == getattr(after, field) == getattr(current, field)
        for field in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    )
    result.update(read_strategy="stream", source_bytes=before.st_size, consumed_bytes=consumed,
                  consumed_byte_ranges=[[0, consumed]], source_sha256=digest.hexdigest(),
                  source_unchanged=unchanged, truncated=not unchanged)
    if not parse_error:
        try:
            parser.Parse("", True)
        except expat.ExpatError:
            parse_error = True
    result["xml_well_formed"] = not parse_error
    if not parse_error:
        result.update(method_settings.snapshot())
    result["status"] = "ok" if not parse_error and not result["truncated"] else "BLOCK"
    if generation and result["status"] == "ok":
        # KGAMMA and KSPACING in parameters may be defaults overridden by KPOINTS.
        if generation.get("ambiguous") or not generation.get("divisions"):
            result["kpoints_generation"] = {"status": "insufficient_evidence"}
        else:
            result["kpoints_generation"] = {
                "status": "observed", "observed_mesh": generation["divisions"],
                "centering": generation["centering"], "usershift": generation.get("usershift"),
                "scope": "vasprun.xml kpoints/generation, not input source or irreducible weights",
            }
    if ionic_steps is not None:
        from chem_compute_vasp.diagnostic_trends import _force_trend

        force_field = "max_force_ev_per_ang"
        first_windows = {
            str(count): _force_trend(first_forces[:count], force_field)
            if len(first_forces) >= count and all(row[force_field] is not None for row in first_forces[:count])
            else None
            for count in (5, 10, 20)
        }
        result.update(last_complete_ionic_frame=final_frame, selected_ionic_frames=list(frames.values()),
                      missing_ionic_steps=sorted(wanted - frames.keys()),
                      ionic_frame_source="closed_calculation_elements",
                      ordered_species=ordered_species or None,
                      executed_ionic_settings=executed_settings,
                      recent_ionic_free_energies_ev=list(recent_free_energies),
                      process_health={"first_force_block": first_forces[0] if first_forces else None,
                                      "first_raw_force_windows": first_windows,
                                      "recent_raw_force_trend": _force_trend(list(recent_forces), force_field)
                                      if recent_forces and all(row[force_field] is not None for row in recent_forces)
                                      else None},
                      scientific_qualification_status="not_evaluated", can_promote_to_success=False)
        if frame_parse_error:
            result["blockers"] = [frame_parse_error]
    return result


def read_bounded(path: Path, max_bytes: int) -> str:
    if max_bytes < 128:
        raise ValueError("max_bytes must be at least 128")
    with path.open("rb") as handle:
        if path.stat().st_size > max_bytes:
            head = handle.read(max_bytes // 2)
            handle.seek(-(max_bytes - len(head)), 2)
            data = (
                head.rsplit(b"\n", 1)[0]
                + b"\n[log middle omitted]\n"
                + handle.read(max_bytes - len(head)).split(b"\n", 1)[-1]
            )
        else:
            data = handle.read(max_bytes)
    return data.decode("utf-8", errors="replace")


def first_matching_line(text: str, needle: str) -> str | None:
    needle_lower = needle.lower()
    for line in text.splitlines():
        if needle_lower in line.lower():
            return line.strip()
    return None


OUTCAR_ERROR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("zbrent_fatal_error", re.compile(r"\bZBRENT:\s*fatal error\b", re.I)),
    ("edddav_error", re.compile(r"\bERROR\s+EDDDAV\b|\bError\s+EDDDAV\b")),
    ("eddrmm_error", re.compile(r"\bERROR\s+EDDRMM\b|\bError\s+EDDRMM\b")),
    ("very_bad_news", re.compile(r"\bVERY BAD NEWS!\b", re.I)),
    ("brmix_serious", re.compile(r"\bBRMIX:\s+very serious problems\b", re.I)),
    ("zhegv_failed", re.compile(r"\b(call to\s+)?ZHEGV\s+failed\b", re.I)),
    ("internal_error", re.compile(r"\binternal error in subroutine\b", re.I)),
    ("segmentation_fault", re.compile(r"\bsegmentation fault\b|\bSIGSEGV\b", re.I)),
    ("walltime_stop", re.compile(r"\bwall\s*time\b.*\bexceeded\b|\btime limit\b", re.I)),
    ("out_of_memory", re.compile(r"\bout of memory\b|\bOOM\b|\bcannot allocate memory\b", re.I)),
    ("disk_full", re.compile(r"no space left on device|disk quota exceeded|ENOSPC",re.I)),
    ("mpi_abort", re.compile(r"\bMPI_Abort\b|\bMPI_ABORT\b|\bmpirun noticed\b", re.I)),
    ("forrtl_error", re.compile(r"\bforrtl:\s*(severe|error)\b", re.I)),
)


NELM_REACHED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bNELM\b[^\n]{0,80}\breached\b", re.I),
    re.compile(r"\breached\b[^\n]{0,80}\bNELM\b", re.I),
    re.compile(r"\baborting loop because\b[^\n]{0,80}\bNELM\b", re.I),
)


def collect_outcar_error_markers(text: str) -> list[str]:
    markers: list[str] = []
    for marker, pattern in OUTCAR_ERROR_PATTERNS:
        if pattern.search(text):
            markers.append(marker)
    return markers


def detect_nelm_reached(text: str) -> bool:
    if re.search(
        r"electronic self-consistency was not achieved.{0,240}\bNELM\b", text, re.I | re.S
    ):
        return True
    for line in text.splitlines():
        if any(pattern.search(line) for pattern in NELM_REACHED_PATTERNS):
            return True
    return False


STDERR_ERROR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("traceback", re.compile(r"\bTraceback \(most recent call last\):", re.I)),
    ("segmentation_fault", re.compile(r"\bsegmentation fault\b|\bSIGSEGV\b", re.I)),
    ("mpi_abort", re.compile(r"\bMPI_Abort\b|\bMPI_ABORT\b|\bmpirun noticed\b", re.I)),
    ("launcher_missing", re.compile(r"\bvasp_launcher_missing\b|\b(?:mpirun|srun): command not found\b", re.I)),
    (
        "module_missing",
        re.compile(
            r"\bvasp_module_missing\b|\bmodule:\s*command not found\b|"
            r"\b(?:Lmod|Environment Modules).{0,240}"
            r"\b(?:unknown|not found|cannot locate|is not loaded)\b",
            re.I | re.S,
        ),
    ),
    ("executable_missing", re.compile(r"\bvasp_executable_missing\b", re.I)),
    ("mpi_library_missing", re.compile(r"\bvasp_mpi_library_missing\b", re.I)),
    ("mpi_rank_mismatch", re.compile(r"\bvasp_mpi_rank_mismatch\b", re.I)),
    ("disk_full", re.compile(r"no space left on device|disk quota exceeded|ENOSPC", re.I)),
    ("shared_library_missing",re.compile(r"error while loading shared libraries|cannot open shared object file",re.I)),
    ("slurm_cancelled", re.compile(r"\bCANCELLED\b|\bDUE TO TIME LIMIT\b", re.I)),
    ("walltime_stop", re.compile(r"\bwall\s*time\b.*\bexceeded\b|\btime limit\b", re.I)),
    ("out_of_memory", re.compile(r"\bout of memory\b|\bOOM\b|\bcannot allocate memory\b", re.I)),
    ("forrtl_error", re.compile(r"\bforrtl:\s*(severe|error)\b", re.I)),
    ("zbrent_fatal_error", re.compile(r"\bZBRENT:\s*fatal error\b", re.I)),
    ("vasp_error", re.compile(r"\bERROR\s+(EDDDAV|EDDRMM)\b", re.I)),
)


def parse_vasp_stderr(path: Path, max_bytes: int = 1_000_000) -> JsonDict:
    markers: set[str] = set()
    nonempty_tail: list[str] = []

    def consume(text: str) -> None:
        markers.update(marker for marker, pattern in STDERR_ERROR_PATTERNS if pattern.search(text))
        nonempty_tail[:] = (
            nonempty_tail + [line.strip() for line in text.splitlines() if line.strip()]
        )[-10:]

    receipt = scan_text_log(path, consume, buffer_bytes=max_bytes)
    return {
        "path": str(path),
        "size": path.stat().st_size,
        "markers": sorted(markers),
        "tail": nonempty_tail,
        **receipt,
    }


def parse_runbook_summary(path: Path) -> JsonDict:
    text = read_bounded(path, 200_000)
    lower = text.lower()
    return {
        "path": str(path),
        "lower_text": lower,
        "mentions_restart": "restart" in lower or "rerun" in lower,
        "mentions_acceptance": "accept" in lower or "验收" in lower,
        "mentions_adsorption": "adsorption" in lower or "adsorb" in lower or "吸附" in lower,
    }


def parse_poscar_summary(path: Path) -> JsonDict | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    summary = parse_poscar_summary_text(
        path.read_text(encoding="utf-8", errors="replace")
    )
    if summary is None:
        return None
    return {"path": str(path), **summary}


def parse_poscar_summary_text(text: str) -> JsonDict | None:
    lines = [line.strip() for line in text.splitlines()]
    if len(lines) < 8:
        return None
    scale = parse_float(lines[1])
    symbols_line_index = 5
    counts_line_index = 6
    symbols = lines[symbols_line_index].split()
    try:
        counts = [int(part) for part in lines[counts_line_index].split()]
    except ValueError:
        return None
    if any(value<1 for value in counts):
        return None
    first_atom = 9 if lines[7].lower().startswith("s") else 8
    if len(lines) < first_atom + sum(counts):
        return None
    if not symbols or not counts or len(symbols) != len(counts):
        return None
    return {
        "title": lines[0],
        "scale": scale,
        "symbols": symbols,
        "counts": counts,
        "atom_count": sum(counts),
        "coordinate_mode": lines[first_atom - 1],
    }


def parse_float(text: str) -> float | None:
    try:
        return float(text.split()[0])
    except (IndexError, ValueError):
        return None
