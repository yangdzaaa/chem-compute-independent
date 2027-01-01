"""Quantum ESPRESSO evidence for the fixed-cell, single-rank Verlet workflow."""

import math
import re
from xml.etree import ElementTree as ET

import numpy as np
from ase import Atoms
from ase import units as ase_units
from ase.data import atomic_numbers
from ase.io.espresso import units

SAVE = "scratch/aimd.save"
NATIVE_XML = SAVE + "/data-file-schema.xml"
VERLET = "scratch/aimd.md"
STOP_FILE = "aimd.EXIT"
POSITION_TOLERANCE = 3e-5  # Å; stdout's initial positions use limited precision.
MAX_XML_BYTES = 16 * 1024**2
RY_TIME_FS = ase_units._hbar / ase_units.Ry / ase_units._e * 1e15
_DYNAMICS = re.compile(r"^\s*Entering Dynamics:\s+iteration\s*=\s*(\d+)")
_CLOCK = re.compile(r"^\s*time\s*=\s*(\d+\.\d+) pico-seconds\s*$")


def md_xml(path):
    with path.open("rb") as stream:
        raw = stream.read(MAX_XML_BYTES + 1)
    return parse_qe_xml(raw)


def parse_qe_xml(raw, *, single_point=False):
    if len(raw) > MAX_XML_BYTES:
        raise ValueError("PWscf MD XML exceeds the replay limit")
    markup = raw.decode("utf-8-sig")
    if re.search(r"<!\s*(DOCTYPE|ENTITY)\b", markup, re.I):
        raise ValueError("unsupported PWscf MD XML size or declaration")
    try:
        root = ET.fromstring(markup)
    except ET.ParseError as exc:
        raise ValueError("PWscf MD XML is incomplete or invalid") from exc
    status = root.findall("exit_status")
    if single_point:
        status.extend(root.findall("status"))  # QEXSD 20.04.20 (PWscf 6.7)
    if not root.tag.endswith("}espresso") or len(status) != 1:
        raise ValueError("PWscf MD XML lacks a unique native exit status")
    return root, int(status[0].text or "")


def structure(parent):
    atomic = parent.find("atomic_structure")
    if atomic is None:
        raise ValueError("PWscf MD XML lacks atomic_structure")
    atoms = atomic.findall("atomic_positions/atom")
    symbols = [atom.get("name") for atom in atoms]
    if (
        not symbols
        or any(
            atom.get("index") != str(index) or symbol not in atomic_numbers
            for index, (atom, symbol) in enumerate(zip(atoms, symbols, strict=True), 1)
        )
        or atomic.get("nat") != str(len(atoms))
    ):
        raise ValueError("PWscf MD XML atom identifiers disagree")
    geometry = Atoms(
        symbols,
        positions=np.vstack([_values(atom.text, 3) for atom in atoms]) * units["Bohr"],
        cell=np.vstack([_values(atomic.findtext(f"cell/a{i}"), 3) for i in range(1, 4)])
        * units["Bohr"],
        pbc=True,
    )
    alat = float(atomic.get("alat") or "")
    if not math.isfinite(alat) or alat <= 0 or np.linalg.det(geometry.cell) <= 0:
        raise ValueError("PWscf MD XML has an invalid cell or lattice scale")
    return geometry, alat


def _values(raw, length):
    values = np.asarray([float(value) for value in (raw or "").split()])
    if values.shape != (length,) or not np.isfinite(values).all():
        raise ValueError("PWscf MD native evidence has incomplete or nonfinite values")
    return values


def dynamics_clock(lines, dt):
    """PWscf prints the time of the next geometry after the current evaluation."""
    steps = []
    for index, line in enumerate(lines):
        if match := _DYNAMICS.match(line):
            step = int(match[1])
            clock = _CLOCK.match(lines[index + 1]) if index + 1 < len(lines) else None
            if (
                step < 1
                or (steps and step != steps[-1] + 1)
                or not clock
                or not math.isclose(step * dt, float(clock[1]) * 1000, abs_tol=0.050001)
            ):
                raise ValueError("PWscf MD iteration or native time disagrees with the timestep")
            steps.append(step)
    return steps


def evaluated_frame(xml_step, stdout_atoms, status):
    precise, _ = structure(xml_step)
    scf = xml_step.findtext("scf_conv/convergence_achieved")
    if scf != "true" or status != "converged":
        raise ValueError("PWscf MD stdout and XML lack matched converged SCF evidence")
    results = stdout_atoms.calc.results
    native_force = _values(xml_step.findtext("forces"), 3 * len(precise)).reshape(-1, 3)
    stress_tensor = _values(xml_step.findtext("stress"), 9).reshape(3, 3)
    native_stress = stress_tensor.flat[[0, 4, 8, 5, 2, 1]]
    for key, native, tolerance in (
        ("energy", _values(xml_step.findtext("total_energy/etot"), 1)[0] * units["Hartree"], 2e-7),
        ("forces", native_force * units["Hartree"] / units["Bohr"], 3e-7),
        ("stress", -native_stress * units["Hartree"] / units["Bohr"] ** 3, 6e-7),
    ):
        if key not in results or not np.allclose(results[key], native, rtol=0, atol=tolerance):
            raise ValueError(f"PWscf MD stdout and XML {key} disagree")
    return precise


def verlet_geometry(data, *, step, dt, last, output, alat, masses):
    """Validate the two geometries QE uses to restore position-Verlet history."""
    tokens = data.split()
    natoms = len(masses)
    if len(tokens) != 7 + 10 * natoms or tokens[:2] != [b"1", str(step).encode()]:
        raise ValueError("PWscf position-Verlet file has the wrong layout or integration step")
    values = _values(b" ".join(tokens[2:]), len(tokens) - 2)
    end_pair = 1 + 6 * natoms
    if not math.isclose(values[end_pair + 3 + natoms] * 1000, step * dt, abs_tol=1e-5):
        raise ValueError("PWscf position-Verlet file time disagrees with the trajectory")
    # PWscf stores masses in Rydberg atomic units (twice the electron mass ratio).
    native_masses = values[end_pair + 2 : end_pair + 2 + natoms]
    mass_factor = units["_amu"] / (2 * units["_me"])
    if not np.allclose(native_masses, masses * mass_factor, rtol=3e-6, atol=0) or not math.isclose(
        values[end_pair + 2 + natoms], sum(native_masses), rel_tol=1e-10
    ):
        raise ValueError("PWscf position-Verlet atom masses disagree")
    next_positions, last_positions = values[1:end_pair].reshape(2, natoms, 3) * alat * units["Bohr"]
    for actual, expected in ((next_positions, output), (last_positions, last)):
        # A lattice shift in one Verlet level changes the integrator's displacement.
        if np.any(np.linalg.norm(actual - expected.positions, axis=1) > POSITION_TOLERANCE):
            raise ValueError("PWscf position-Verlet geometry disagrees with the native output")
    return next_positions
