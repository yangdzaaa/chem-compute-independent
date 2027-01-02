"""Bounded ASE-based replay of one Quantum ESPRESSO PWscf output."""

import math
import re
from decimal import Decimal
from io import StringIO
from itertools import pairwise
from typing import Any

import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.geometry import find_mic
from ase.io.espresso import (
    get_atomic_species,
    read_espresso_in,
    read_espresso_out,
    read_fortran_namelist,
    units,
)

from .aimd_models import TrajectorySourceError
from .aimd_qe_checkpoint import (
    _DYNAMICS,
    POSITION_TOLERANCE,
    RY_TIME_FS,
    dynamics_clock,
    evaluated_frame,
    md_xml,
    parse_qe_xml,
    structure,
)

MAX_PW_OUTPUT_BYTES = 16 * 1024 * 1024
MAX_PW_IMAGES = 4096
_START = re.compile(r"^\s*Program PWSCF\b")
_SITE = re.compile(r"^\s*(\d+)\s+(\S+)\s+tau\(\s*(\d+)\s*\)\s*=")
_POSITIONS = re.compile(r"^\s*ATOMIC_POSITIONS\b")
_CELL = re.compile(r"^\s*CELL_PARAMETERS\b")
_VERSION = re.compile(r"Program PWSCF\s+v[.\s]*([^\s]+)")
_ENERGY = re.compile(r"^\s*!\s+total energy\s*=")
_FORCE_UNIT = re.compile(r"\(\s*(?:cartesian axes,\s*)?Ry/au\s*\)", re.I)
_FORCE = re.compile(r"^\s*atom\s+(\d+)\s+type\s+(\d+)\s+force\s*=")
_SMEARING = re.compile(r"^\s*smearing contrib\.", flags=re.I)
_TEMPERATURE = re.compile(r"^\s*temperature\s*=\s*(\S+)\s*K\s*$", flags=re.I)
_RESULT_BLOCKS = ("Forces acting on atoms", "total   stress")
_SMEARING_HEADER = re.compile(
    r"^\s*number of k points\s*=\s*\d+\s+(.{1,48}?)\s+smearing,\s*width\s*\(Ry\)\s*=\s*(\d{1,12}\.\d{1,15})\s*$",
    re.I,
)


def record_smearing(line, printed):
    """Keep the literal precision, not an invented exact output width."""
    if match := _SMEARING_HEADER.match(line):
        item = dict(kind=match[1].lower(), width_ry=match[2])
        if printed and any(printed.get(k) != v for k, v in item.items()):
            printed["multiple"] = True
        else:
            printed.update(item)


def smearing_review(metadata, printed):
    if metadata.get("occupations") != "smearing" and not printed:
        return {}
    kind, width = metadata.get("smearing"), metadata.get("degauss_ry")
    status = "unverified"
    single = printed and not printed.get("multiple")
    non_gaussian = {"mp", "methfessel-paxton", "mv", "marzari-vanderbilt", "cold", "fd", "fermi-dirac"}
    if (printed and metadata.get("occupations") == "fixed") or (
        single and printed["kind"] == "gaussian" and kind in non_gaussian
    ):
        status = "conflict"
    elif single and width is not None:
        value = Decimal(printed["width_ry"])
        half_unit = Decimal("0.5").scaleb(value.as_tuple().exponent)
        if abs(Decimal(str(width)) - value) > half_unit:
            status = "conflict"
        elif kind in {"gauss", "gaussian"}:
            status = "compatible_at_printed_precision" if printed["kind"] == "gaussian" else "conflict"
    return dict(qe_smearing=dict(
        input_kind=kind, input_degauss_ry=width, stdout=printed or None, check=status,
    ))


def _read_text(path, limit):
    with path.open("rb") as stream:
        body = stream.read(limit + 1)
    if len(body) > limit:
        raise ValueError(f"{path.name} exceeds the bounded PWscf replay size")
    return body.decode("utf-8")


def _site_declarations(
    cards: list[str], species: list[tuple[str, float, str]], count: int
) -> dict[str, Any]:
    """Keep PWscf type indices before ASE reduces labels like Fe1 and Fe2 to Fe."""
    types = {label: index for index, (label, _, _) in enumerate(species, 1)}
    rows = iter(line for line in cards if line.strip() and not line.startswith("#"))
    next(line for line in rows if line.startswith("ATOMIC_POSITIONS"))
    by_atom = []
    flags = []
    for number in range(1, count + 1):
        fields = re.split(r"[!#]", next(rows), maxsplit=1)[0].split()
        if fields[0] not in types:
            raise ValueError(f"PWscf atom {number} label is not declared in ATOMIC_SPECIES")
        by_atom.append(types[fields[0]])
        if len(fields) > 4:
            mask = [int(x) for x in fields[4:]]
            if len(mask) != 3 or not set(mask) <= {0, 1}:
                raise ValueError(f"PWscf atom {number} requires three binary if_pos flags")
            flags.append(dict(atom_1based=number, if_pos=mask))
    return dict(
        species_labels_in_type_order=list(types),
        atom_types_1based=by_atom,
        explicit_cartesian_if_pos=flags,
    )


def _grid(cards):
    lines = [line.split("!", 1)[0].strip() for line in cards]
    headers = [i for i, text in enumerate(lines) if re.match(r"^k_points\b", text, re.I)]
    if len(headers) != 1:
        return None
    i = headers[0]
    mode = lines[i][8:].strip(" (){}").casefold()
    if mode == "gamma":
        return dict(card=mode, mesh=[1] * 3, offsets=[0] * 3)
    if mode == "automatic":
        values = next((text for text in lines[i+1:] if text), "").split()
        if (len(values) == 6 and all(re.fullmatch(r"[0-9]{1,10}", x) and int(x) for x in values[:3])
                and set(values[3:]) <= {"0", "1"}):
            return dict(card=mode, mesh=list(map(int, values[:3])), offsets=list(map(int, values[3:])))
    return None


class KPointReview:
    """Check membership of printed Cartesian points, not symmetry reduction or completeness of a mesh."""

    def __init__(self, grid):
        self.grid = grid
        self.axes = []
        self.count = None
        self.reading = self.invalid = False
        self.seen = 0
        self.off_grid = None
        self.preview = []

    def record(self, line):
        text = line.strip()
        if text.startswith("a(") and self.count is None:
            match = re.fullmatch(r"a\(\s*([123])\)\s*=\s*\(([^()]+)\)", text)
            if match and int(match[1]) == len(self.axes) + 1:
                axis = match[2].split()
                if len(axis) == 3 and all(re.fullmatch(r"-?\d{1,10}\.\d{6,}", x) for x in axis):
                    self.axes.append(list(map(float, axis)))
        if text.startswith("number of k points"):
            match = re.match(r"number of k points\s*=\s*(\d{1,10})\b", text)
            if self.count is not None or not match:
                self.invalid = True
            else:
                self.count = int(match[1])
        if self.count and not self.seen and text == "cart. coord. in units 2pi/alat":
            self.reading = True
        elif self.reading:
            match = re.match(r"k\(\s*(\d{1,10})\)\s*=\s*\(([^()]+)\),\s*wk\s*=", text)
            if not match or int(match[1]) != self.seen + 1:
                self.reading = False
                return
            xyz = match[2].split()
            if len(xyz) != 3 or not all(re.fullmatch(r"-?\d{1,10}\.\d{7,}", x) for x in xyz):
                self.invalid = True
                return
            point = np.array(xyz, dtype=float)
            self.seen += 1
            if self.seen <= 8:
                self.preview.append(point.tolist())
            if self.grid and len(self.axes) == 3:
                # a_i in alat, k in 2pi/alat. Propagate PWscf's rounded axes and k components.
                axes = np.asarray(self.axes)
                mesh = self.grid["mesh"]
                index = (axes @ point) * mesh - np.array(self.grid["offsets"]) / 2
                error = (np.abs(axes).sum(axis=1) * 5e-8 + abs(point).sum() * 5e-7 + 1e-12) * mesh
                if np.any(error >= .25):
                    self.invalid = True
                elif self.off_grid is None and np.any(abs(index - np.rint(index)) > error):
                    self.off_grid = self.seen

    def report(self):
        status = "unverified"
        if self.grid and not self.invalid and self.count and self.seen == self.count and len(self.axes) == 3:
            status = "off_grid" if self.off_grid else "on_grid"
        return dict(check=status, declared=self.grid, reported_count=self.count,
                    printed_rows=self.seen, first_off_grid_1based=self.off_grid,
                    preview_cartesian_2pi_over_alat=self.preview,
                    scope="Printed point membership only; mesh equivalence, weights and symmetry not verified.")


def input_evidence(path):
    text = _read_text(path, 1024 * 1024)
    sections, cards = read_fortran_namelist(StringIO(text))
    control = sections.get("control", {})
    system = sections.get("system", {})
    ions = sections.get("ions", {})
    mode = str(control.get("calculation", "scf")).strip().lower()
    if mode not in {"scf", "md", "vc-md", "relax", "vc-relax"}:
        raise ValueError("PWscf input calculation is outside the supported replay modes")
    occupations = str(system.get("occupations", "fixed")).strip().lower()
    try:
        species = get_atomic_species(cards, system["ntyp"])
        if not species or len({item[0] for item in species}) != len(species):
            raise ValueError("PWscf input requires distinct atomic species labels")
        atoms = read_espresso_in(StringIO(text))
        sites = _site_declarations(cards, species, len(atoms))
    except (KeyError, StopIteration, TypeError, IndexError, AssertionError) as exc:
        raise ValueError(
            "PWscf input has incomplete or unsupported geometry or species cards"
        ) from exc
    smearing = {}
    if occupations == "smearing":
        width = system.get("degauss")
        smearing = dict(
            smearing=str(system.get("smearing", "")).strip().lower() or None,
            degauss_ry=width if type(width) in (int, float) and math.isfinite(width) else None,
        )
    return dict(
        **smearing,
        calculation=mode,
        **({"kpoints": _grid(cards)} if mode == "scf" else {}),
        sites=sites,
        occupations=occupations,
        pseudo_dir=control.get("pseudo_dir"),
        pseudopotentials={label: filename for label, _, filename in species},
        restart_mode=control.get("restart_mode", "from_scratch"),
        timestep_ry_au=control.get("dt"),
        prefix=control.get("prefix"),
        outdir=control.get("outdir"),
        sampling_declarations=dict(
            ion_dynamics=ions.get("ion_dynamics"),
            ion_temperature=ions.get("ion_temperature"),
            constraints_card=any(
                line.split(None, 1)[0].upper() == "CONSTRAINTS" for line in cards if line.strip()
            ),
            fixed_coordinate_atoms=sorted(
                {
                    int(index)
                    for constraint in atoms.constraints
                    for index in constraint.get_indices()
                }
            ),
            external_bias="unverified",
        ),
    ), atoms


def _status(lines):
    signals = [
        "failed" if "convergence not achieved" in line else "converged"
        for line in map(str.casefold, lines)
        if "convergence not achieved" in line or "convergence has been achieved" in line
    ]
    return signals[-1] if signals else "unknown"


def _temperature(lines):
    values = [
        float(match[1].replace("D", "E").replace("d", "e"))
        for line in lines
        if (match := _TEMPERATURE.match(line))
    ]
    if len(values) > 1:
        raise ValueError("PWscf output has multiple thermostat temperatures for one geometry")
    if values and (not math.isfinite(values[0]) or values[0] < 0):
        raise ValueError("PWscf output has an invalid thermostat temperature")
    return values[0] if values else None


def normalized_images(segment, evidence, *, capture_scf_forces=False):
    """Keep QE configuration ordinals distinct from native integration steps."""
    path = segment.path
    try:
        text = _read_text(path, MAX_PW_OUTPUT_BYTES)
        lines = text.splitlines(keepends=True)
        starts = [i for i, line in enumerate(lines) if _START.match(line)]
        if len(starts) != 1:
            raise ValueError(
                "PWscf output must contain exactly one run; split concatenated restarts"
            )
        # A final-coordinate echo can be followed by a fresh electronic evaluation.
        # If it has no results, ASE and the evidence association both omit it.
        marks = [starts[0], *(i for i, line in enumerate(lines) if _POSITIONS.match(line))]
        if len(marks) > MAX_PW_IMAGES:
            raise ValueError("PWscf output exceeds the bounded configuration count")
        footer = [i for i, line in enumerate(lines) if line.strip() == "JOB DONE."]
        complete = len(footer) == 1 and footer[0] > marks[-1]
        if complete:
            tail = lines[footer[0] + 1 :]
            if _status(tail) != "unknown" or any(
                _ENERGY.match(line) or _FORCE.match(line) or _DYNAMICS.match(line)
                or _TEMPERATURE.match(line) or _CELL.match(line)
                or any(marker in line for marker in _RESULT_BLOCKS)
                for line in tail
            ):
                raise ValueError("PWscf evidence after JOB DONE. Split concatenated outputs.")
        runs = [int(match[1]) for line in lines if (match := _DYNAMICS.match(line))]
        if any(left >= right for left, right in pairwise(runs)):
            raise ValueError("PWscf dynamics iterations reset; split the restart")
        input_metadata, input_atoms = (
            input_evidence(segment.input_path) if segment.input_path else ({}, None)
        )
        declared = input_metadata.get("calculation")
        occupations = input_metadata.get("occupations")
        restarting = input_metadata.get("restart_mode") == "restart"
        bounds = list(zip(marks, [*marks[1:], len(lines)], strict=True))
        all_bounds = bounds
        xml_steps = None
        native_status = None
        if segment.qe_xml_path is not None:
            root, native_status = md_xml(segment.qe_xml_path)
            dt = input_metadata["timestep_ry_au"]
            if dt is None or not math.isclose(
                float(dt) * RY_TIME_FS, segment.timestep_fs, rel_tol=2e-6
            ):
                raise ValueError("PWscf MD timestep disagrees with the declared input dt")
            runs = dynamics_clock(lines, segment.timestep_fs)
            xml_steps = root.findall("step")
            if (
                declared != "md"
                or not runs
                or len(xml_steps) != len(runs)
                or len(bounds) != len(runs) + 1
                or runs[0] != (segment.first_native_step or 0) + 1
                or native_status not in {0, 255}
                or (
                    native_status == 255
                    and not any("Program stopped by user request" in line for line in lines)
                )
            ):
                raise ValueError("PWscf MD XML, trajectory extent or stop evidence disagrees")
            # The last printed position card belongs to the next geometry. A stopped
            # electronic loop may have printed partial SCF output there.
            bounds = bounds[: len(xml_steps)]
        elif restarting and declared in {"md", "vc-md"}:
            raise ValueError("PWscf MD restart requires XML to bind its first evaluated geometry")
        elif declared in {"md", "vc-md"} and any(
            "Program stopped by user request" in line for line in lines
        ):
            raise ValueError("stopped PWscf MD requires XML to identify the evaluated prefix")
        statuses = [_status(lines[begin:end]) for begin, end in bounds]
        all_temperatures = [_temperature(lines[begin:end]) for begin, end in all_bounds]
        temperatures = all_temperatures[: len(bounds)]
        dynamic_temperatures = (
            all_temperatures[-len(runs) :] if runs else all_temperatures
        )
        if declared in {"md", "vc-md"} and input_metadata.get("sampling_declarations", {}).get(
            "ion_temperature"
        ) not in {None, "initial"} and any(value is None for value in dynamic_temperatures):
            raise ValueError("PWscf thermostat temperature evidence is incomplete")
        has_values = [_single_evaluation(lines[begin:end]) for begin, end in bounds]
        last_observed = max(
            (
                i
                for i, (has_energy, status) in enumerate(zip(has_values, statuses, strict=True))
                if has_energy or status == "failed"
            ),
            default=-1,
        )
        if last_observed < 0:
            raise ValueError("PWscf output contains no result-bearing or failed configuration")
        if xml_steps is not None and last_observed != len(xml_steps) - 1:
            raise ValueError("PWscf MD stdout lacks an XML-matched electronic evaluation")
        if any(not has_values[i] and statuses[i] == "unknown" for i in range(last_observed)):
            raise ValueError(
                "PWscf has an unresolved interior configuration; recover its electronic evidence"
            )
        if not complete:
            raise ValueError("PWscf output is incomplete; recover a closed output with JOB DONE.")
        if declared == "scf" and (
            len(marks) != 1 or runs or any("number of bfgs steps" in line for line in lines)
        ):
            raise ValueError("PWscf declared SCF but output contains ionic updates")
        if declared in {"md", "vc-md"} and not runs:
            raise ValueError("PWscf MD input lacks matching dynamics records")
        mode = (
            "single_point"
            if declared == "scf" and statuses == ["converged"]
            else "md"
            if declared in {"md", "vc-md"} and runs
            else "ionic_steps"
            if runs or len(marks) > 1
            else "unknown"
        )
        _check_cell_cards(lines, bounds[: last_observed + 1], declared)
        end = bounds[last_observed][1]
        images = read_espresso_out(StringIO("".join(lines[:end])), results_required=False)
        version_match = _VERSION.search(lines[starts[0]])
        printed = {}
        for line in lines:
            record_smearing(line, printed)
        evidence["pwscf"] = dict(
            **smearing_review(input_metadata, printed),
            version=version_match[1] if version_match else None,
            input_calculation=declared,
            input_occupations=occupations,
            input_metadata=input_metadata or None,
            observed_dynamics_iterations=len(runs),
            step_basis=(
                "evaluated_configuration_before_native_verlet_advance"
                if xml_steps is not None
                else "printed_configuration_ordinal_with_declared_origin_and_stride"
            ),
            native_exit_status=native_status,
            thermostat_temperature_evidence=(
                "stdout_ionic_temperature"
                if any(value is not None for value in dynamic_temperatures)
                else None
            ),
            native_dynamics_thermo="not_bound_to_geometry_in_stdout_replay",
            job_done=complete,
        )
        if declared == "scf" or (not declared and len(marks) == 1 and not runs):
            review = KPointReview(input_metadata.get("kpoints"))
            for line in lines:
                review.record(line)
            evidence["pwscf"]["kpoint_review"] = review.report()
        sites = input_metadata.get("sites", {})
        types = sites.get("atom_types_1based")
        evidence["pwscf"]["site_label_check"] = "matched" if types else "no_input"
        evidence["pwscf"]["force_type_check"] = "no_force_table" if types else "no_input"
        expected_count = last_observed + 1
        for ordinal, (atoms, (begin, end)) in enumerate(
            zip(images, bounds[:expected_count], strict=True)
        ):
            if ordinal == 0 and input_atoms is not None:
                _match_input(input_atoms, atoms, segment.pbc)
            if sites and not _match_site_labels(lines, begin, end, sites):
                evidence["pwscf"]["site_label_check"] = "incomplete"
            _check_force_indices(lines[begin:end], atoms, types)
            if types and "forces" in atoms.calc.results:
                evidence["pwscf"]["force_type_check"] = "observed_rows_match_input"
                if capture_scf_forces and declared == "scf":
                    native = [
                        [float(x) for x in line[row.end():].split()]
                        for line in lines[begin:end] if (row := _FORCE.match(line))
                    ]
                    if np.shape(native) != (len(types), 3) or not np.allclose(
                        np.asarray(native) * (units["Ry"] / units["Bohr"]),
                        atoms.calc.results["forces"], atol=1e-10, rtol=0,
                    ):
                        raise ValueError("PWscf raw force rows disagree with the converted frame")
                    evidence["pwscf"]["forces_ry_per_bohr"] = native
            basis = _energy_basis(lines[begin:end], occupations)
            if xml_steps is not None:
                precise = evaluated_frame(xml_steps[ordinal], atoms, statuses[ordinal])
                _match_input(
                    atoms, precise, segment.pbc, allow_displaced=(restarting and ordinal == 0)
                )
                precise.calc = SinglePointCalculator(precise, **atoms.calc.results)
                atoms = precise
            yield ordinal, atoms, statuses[ordinal], mode, basis, temperatures[ordinal]
    except (
        OSError,
        ValueError,
        IndexError,
        KeyError,
        TypeError,
        ArithmeticError,
        RuntimeError,
        AssertionError,
    ) as exc:
        message = str(exc)
        points = evidence.get("pwscf", {}).get("kpoint_review", {})
        if isinstance(exc, IndexError) and points.get("reported_count") and points["printed_rows"] < points["reported_count"]:
            message = (
                f"PWscf frame parsing failed; only {points['printed_rows']} of "
                f"{points['reported_count']} reported k-point rows recognized. Check stdout completeness."
            )
        raise TrajectorySourceError("qe_output_unusable", message, path=path) from exc


def _check_cell_cards(lines, bounds, declared):
    explicit_cell_needed = declared in {"vc-md", "vc-relax"}
    for (begin, _), (start, _) in pairwise(bounds):
        cards = [index for index in range(begin + 1, start) if _CELL.match(lines[index])]
        if cards and cards != [start - 5]:
            raise ValueError("PWscf cell card is not aligned to its following ATOMIC_POSITIONS")
        if explicit_cell_needed and not cards:
            raise ValueError(
                "PWscf variable-cell replay requires an explicit cell per position card"
            )
        explicit_cell_needed |= bool(cards)


def _single_evaluation(lines):
    # ASE's espresso reader assumes QE's native units for every parsed value.
    # A converted block must never be scaled a second time.
    energy_count = 0
    for line in lines:
        if _ENERGY.match(line):
            if line.split()[-1] != "Ry":
                raise ValueError("PWscf total energy requires native Ry units")
            energy_count += 1
        elif _RESULT_BLOCKS[0] in line and not _FORCE_UNIT.search(line):
            raise ValueError("PWscf forces require native Cartesian Ry/au units")
        elif _RESULT_BLOCKS[1] in line and "(Ry/bohr**3)" not in line:
            raise ValueError("PWscf stress requires native Ry/bohr**3 units")
    signal_count = sum(
        "convergence not achieved" in line or "convergence has been achieved" in line
        for line in map(str.casefold, lines)
    )
    if (
        energy_count > 1
        or signal_count > 1
        or any(sum(marker in line for line in lines) > 1 for marker in _RESULT_BLOCKS)
    ):
        raise ValueError(
            "PWscf output has multiple electronic evaluations for one printed geometry"
        )
    return energy_count == 1


def _energy_basis(lines, occupations):
    if any(_SMEARING.match(line) for line in lines):
        if occupations == "fixed":
            raise ValueError("PWscf output reports smearing but input declares fixed occupations")
        return "smearing_free_energy"
    return "fixed_total_energy" if occupations == "fixed" else "unresolved"


def _match_input(reference, actual, pbc, *, allow_displaced=False):
    if reference.get_chemical_symbols() != actual.get_chemical_symbols():
        raise ValueError("PWscf input atom order disagrees with output")
    if not np.allclose(reference.cell.array, actual.cell.array, atol=3e-5, rtol=0):
        raise ValueError("PWscf input cell disagrees with output")
    if not allow_displaced:
        _, distances = find_mic(actual.positions - reference.positions, actual.cell, pbc)
        if np.any(distances > POSITION_TOLERANCE):
            index = int(np.argmax(distances))
            raise ValueError(
                "PWscf positions disagree between the paired sources: "
                f"atom {index + 1} (1-based) differs by {distances[index]:.8g} angstrom after MIC; "
                "check ATOMIC_POSITIONS units and the selected geometry"
            )


def _match_site_labels(lines: list[str], begin: int, end: int, sites: dict[str, Any]) -> bool:
    """Compare native site numbers and type labels, never an ASE-inferred suffix."""
    labels = sites["species_labels_in_type_order"]
    types = sites["atom_types_1based"]
    if _POSITIONS.match(lines[begin]):
        rows = lines[begin + 1 : min(begin + 1 + len(types), end)]
        if len(rows) != len(types) or any(not line.strip() for line in rows):
            return False
        observed = [line.split()[0] for line in rows]
    else:
        header = next((i for i in range(begin, end) if "site n." in lines[i] and "positions" in lines[i]), None)
        if header is None:
            return False
        observed = []
        for i, line in enumerate(lines[header + 1 : header + 1 + len(types)], 1):
            if not (row := _SITE.match(line)):
                return False
            if int(row[1]) != i or int(row[3]) != i:
                raise ValueError(f"PWscf site number disagrees with atom order at atom {i}")
            observed.append(row[2])
    complete = len(observed) == len(types)
    for i, label in enumerate(observed):
        if label != labels[types[i] - 1]:
            if label in labels:
                raise ValueError(f"PWscf atom {i + 1} species label {label} disagrees with input")
            complete = False  # e.g. output shows only the element for multiple types.
    return complete


def _check_force_indices(lines: list[str], atoms: Any, types: list[int] | None) -> None:
    if "forces" not in atoms.calc.results:
        return
    header = next(i for i, line in enumerate(lines) if _RESULT_BLOCKS[0] in line)
    first = next(
        (i for i in range(header + 1, len(lines)) if _FORCE.match(lines[i])),
        len(lines),
    )
    rows = [_FORCE.match(line) for line in lines[first : first + len(atoms)]]
    if len(rows) != len(atoms) or (types is not None and len(rows) != len(types)):
        raise ValueError("PWscf force atom indices disagree with the output atom order")
    for index, row in enumerate(rows, 1):
        if row is None or int(row[1]) != index:
            raise ValueError("PWscf force atom indices disagree with the output atom order")
        if types is not None and int(row[2]) != types[index - 1]:
            raise ValueError(
                f"PWscf atom {index} force type {row[2]} disagrees with input type {types[index - 1]}"
            )


def _check_xml_forces(raw, atoms):
    """QEXSD uses Hartree/Bohr, whereas the PWscf stdout table uses Ry/Bohr."""
    root, status = parse_qe_xml(raw, single_point=True)
    output = root.find("output")
    if output is None or status or root.get("Units") != "Hartree atomic units":
        raise ValueError("PWscf XML output or units unconfirmed")
    table = output.find("forces")
    if table is None:
        return "not_printed"
    precise, _ = structure(output)
    _match_input(atoms, precise, atoms.pbc)
    if table.get("order", "F") != "F" or table.get("dims", f"3 {len(atoms)}").split() != ["3", str(len(atoms))]:
        raise ValueError("unsupported QE XML force ordering")
    forces = np.array([float(v) for v in (table.text or "").split()]).reshape(len(atoms), 3)
    if not np.allclose(
        forces * (units["Hartree"] / units["Bohr"]), atoms.calc.results["forces"],
        rtol=0, atol=3e-7,
    ):
        raise ValueError("PWscf XML and stdout force components disagree")
    return "matched"


def _single_point_forces(segment, raw_xml):
    """Read a finished single point without requiring a trajectory store or rerun."""
    evidence = {}
    [(_, atoms, scf, _, basis, _)] = normalized_images(segment, evidence, capture_scf_forces=True)
    report = evidence["pwscf"]
    native = report.get("forces_ry_per_bohr")
    context = dict(
        scf=scf, energy_basis=basis, total_energy_ev=atoms.calc.results.get("energy"),
        source="stdout.log",
        **({"qe_smearing": report["qe_smearing"]} if "qe_smearing" in report else {}),
    )
    if native is None:
        return dict(
            status="not_printed", **context,
            next="Recover the complete PWscf force table or request a new single point with "
                 "tprnfor=.true. at the same geometry and settings. Energy alone gives no forces.",
        )
    forces = atoms.calc.results["forces"]
    norms = np.linalg.norm(forces, axis=1)
    if not np.isfinite(norms).all():
        raise ValueError("PWscf nonfinite atomic force")
    result = dict(
        status="observed", **context, atom_index_base=0,
        native_units="Ry/au", coordinate_frame="cartesian",
        cell_angstrom=atoms.cell.tolist(), site_label_check=report["site_label_check"],
        atoms=[
            dict(
                atom_index=i, pwscf_atom_number=i + 1, symbol=atom.symbol,
                position_angstrom=atom.position.tolist(), force_ry_per_bohr=native[i],
                force_ev_per_angstrom=forces[i].tolist(), norm_ev_per_angstrom=float(norms[i]),
            )
            for i, atom in enumerate(atoms)
        ],
        scope="Unprojected single-point forces in input order. Review mobile atoms and constraints "
              "before relaxing. This is not a geometry convergence verdict.",
    )
    try:
        result["xml_force_check"] = _check_xml_forces(raw_xml, atoms) if raw_xml is not None else "not_sealed"
    except ValueError as exc:
        return result | dict(status="review", xml_force_check="unverified", diagnostic=str(exc))
    if scf == "converged" and report["site_label_check"] == "matched":
        # Retain ties at stdout precision instead of identifying one arbitrary atom.
        result.update(
            max_scope="all_atoms_unprojected",
            max_norm_ev_per_angstrom=float(norms.max()),
            max_atom_indices=np.flatnonzero(np.isclose(norms, norms.max(), rtol=0, atol=3e-7)).tolist(),
        )
    return result


def single_point_forces(segment, raw_xml, source_mobility=None):
    """Group raw forces by sealed source metadata; do not transform or zero them."""
    review = _single_point_forces(segment, raw_xml)
    atoms = review.get("atoms")
    if not atoms:
        return review
    if not source_mobility:
        return review | dict(mobility_status="no_sealed_selective_flags")
    if not isinstance(source_mobility, dict):
        return review | dict(mobility_status="source_atom_mapping_unverified")
    flags = source_mobility.get("selective_free_direct")
    if (
        review["site_label_check"] != "matched"
        or not source_mobility.get("source_poscar_sha256")
        or not source_mobility.get("periodic_boundary_flags")
        or source_mobility.get("symbols") != [atom["symbol"] for atom in atoms]
        or not isinstance(flags, list) or len(flags) != len(atoms)
        or any(not isinstance(row, list) or len(row) != 3 or not all(type(x) is bool for x in row) for row in flags)
    ):
        return review | dict(mobility_status="source_atom_mapping_unverified")
    groups = {name: [] for name in ("fixed", "partially_free", "fully_free")}
    for atom, row in zip(atoms, flags, strict=True):
        group = "fully_free" if all(row) else "partially_free" if any(row) else "fixed"
        atom.update(source_mobility=group, selective_free_direct=row)
        groups[group].append(atom["atom_index"])
    review.update(
        mobility_status="source_selective_dynamics_only", source_groups=groups,
        source_poscar_sha256=source_mobility["source_poscar_sha256"],
        periodic_boundary_flags=source_mobility["periodic_boundary_flags"],
        mobility_scope="Source flags refer to direct lattice directions, not Cartesian components. "
                       "Fully free maxima exclude partial sites. No force projection or QE constraints.",
    )
    if groups["fully_free"] and "max_atom_indices" in review:
        indices = groups["fully_free"]
        maximum = max(atoms[i]["norm_ev_per_angstrom"] for i in indices)
        review["fully_free_max_norm_ev_per_angstrom"] = maximum
        review["fully_free_max_atom_indices"] = [
            i for i in indices if abs(atoms[i]["norm_ev_per_angstrom"] - maximum) <= 3e-7
        ]
    return review
