"""Bounded ASE-based replay of one Quantum ESPRESSO PWscf output."""

import re
from io import StringIO
from itertools import pairwise

import numpy as np
from ase.geometry import find_mic
from ase.io.espresso import (
    get_atomic_species,
    read_espresso_in,
    read_espresso_out,
    read_fortran_namelist,
)

from .aimd_models import TrajectorySourceError

MAX_PW_OUTPUT_BYTES = 16 * 1024 * 1024
MAX_PW_IMAGES = 4096
_START = re.compile(r"^\s*Program PWSCF\b")
_POSITIONS = re.compile(r"^\s*ATOMIC_POSITIONS\b")
_CELL = re.compile(r"^\s*CELL_PARAMETERS\b")
_DYNAMICS = re.compile(r"^\s*Entering Dynamics:\s+iteration\s*=\s*(\d+)")
_VERSION = re.compile(r"Program PWSCF\s+v[.\s]*([^\s]+)")
_ENERGY = re.compile(r"^\s*!\s+total energy\s*=\s*\S+\s+Ry\b")
_FORCE = re.compile(r"^\s*atom\s+(\d+)\s+type\s+(\d+)\s+force\s*=")
_SMEARING = re.compile(r"^\s*smearing contrib\.", flags=re.I)
_RESULT_BLOCKS = ("Forces acting on atoms", "total   stress")


def _read_text(path, limit):
    with path.open("rb") as stream:
        body = stream.read(limit + 1)
    if len(body) > limit:
        raise ValueError(f"{path.name} exceeds the bounded PWscf replay size")
    return body.decode("utf-8")


def input_evidence(path):
    text = _read_text(path, 1024 * 1024)
    sections, cards = read_fortran_namelist(StringIO(text))
    control = sections.get("control", {})
    system = sections.get("system", {})
    mode = str(control.get("calculation", "scf")).strip().lower()
    if mode not in {"scf", "md", "vc-md", "relax", "vc-relax"}:
        raise ValueError("PWscf input calculation is outside the supported replay modes")
    occupations = str(system.get("occupations", "fixed")).strip().lower()
    try:
        species = get_atomic_species(cards, system["ntyp"])
        if not species or len({item[0] for item in species}) != len(species):
            raise ValueError("PWscf input requires distinct atomic species labels")
        atoms = read_espresso_in(StringIO(text))
    except (KeyError, StopIteration, TypeError, IndexError, AssertionError) as exc:
        raise ValueError("PWscf input has incomplete or unsupported geometry or species cards") from exc
    return dict(
        calculation=mode,
        occupations=occupations,
        pseudo_dir=control.get("pseudo_dir"),
        pseudopotentials={label: filename for label, _, filename in species},
        restart_mode=control.get("restart_mode", "from_scratch"),
        prefix=control.get("prefix"),
        outdir=control.get("outdir"),
    ), atoms


def _status(lines):
    signals = [
        "failed" if "convergence not achieved" in line else "converged"
        for line in map(str.casefold, lines)
        if "convergence not achieved" in line or "convergence has been achieved" in line
    ]
    return signals[-1] if signals else "unknown"


def normalized_images(segment, evidence):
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
        runs = [int(match[1]) for line in lines if (match := _DYNAMICS.match(line))]
        if any(left >= right for left, right in pairwise(runs)):
            raise ValueError("PWscf dynamics iterations reset; split the restart")
        input_metadata, input_atoms = (
            input_evidence(segment.input_path) if segment.input_path else ({}, None)
        )
        declared = input_metadata.get("calculation")
        occupations = input_metadata.get("occupations")
        bounds = list(zip(marks, [*marks[1:], len(lines)], strict=True))
        statuses = [_status(lines[begin:end]) for begin, end in bounds]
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
        evidence["pwscf"] = dict(
            version=version_match[1] if version_match else None,
            input_calculation=declared,
            input_occupations=occupations,
            input_metadata=input_metadata or None,
            observed_dynamics_iterations=len(runs),
            step_basis="printed_configuration_ordinal_with_declared_origin_and_stride",
            native_dynamics_thermo="not_bound_to_geometry_in_stdout_replay",
            job_done=complete,
        )
        expected_count = last_observed + 1
        for ordinal, (atoms, (begin, end)) in enumerate(
            zip(images, bounds[:expected_count], strict=True)
        ):
            if ordinal == 0 and input_atoms is not None:
                _match_input(input_atoms, atoms, segment.pbc)
            _check_force_indices(lines[begin:end], atoms)
            basis = _energy_basis(lines[begin:end], occupations)
            yield ordinal, atoms, statuses[ordinal], mode, basis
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
        raise TrajectorySourceError("qe_output_unusable", str(exc), path=path) from exc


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
    energy_count = sum(bool(_ENERGY.match(line)) for line in lines)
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


def _match_input(reference, actual, pbc):
    if reference.get_chemical_symbols() != actual.get_chemical_symbols():
        raise ValueError("PWscf input atom order disagrees with output")
    if not np.allclose(reference.cell.array, actual.cell.array, atol=3e-5, rtol=0):
        raise ValueError("PWscf input cell disagrees with output")
    _, distances = find_mic(actual.positions - reference.positions, actual.cell, pbc)
    if np.any(distances > 3e-5):
        raise ValueError("PWscf input positions disagree with output")


def _check_force_indices(lines, atoms):
    if "forces" not in atoms.calc.results:
        return
    header = next(i for i, line in enumerate(lines) if _RESULT_BLOCKS[0] in line)
    first = next(
        (i for i in range(header + 1, len(lines)) if _FORCE.match(lines[i])),
        len(lines),
    )
    rows = [_FORCE.match(line) for line in lines[first : first + len(atoms)]]
    if len(rows) != len(atoms) or any(
        match is None or int(match[1]) != index for index, match in enumerate(rows, 1)
    ):
        raise ValueError("PWscf force atom indices disagree with the output atom order")
