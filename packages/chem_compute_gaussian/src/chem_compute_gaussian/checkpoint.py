"""Bounded inspection of Gaussian formatted checkpoints and orbital summaries."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from chem_compute_core.log_stream import scan_text_log

from .log_metadata import NUMBER_PATTERN, finite_number

_COUNT = re.compile(
    r"^(?:Number of )?(atoms|electrons|alpha electrons|beta electrons|independent functions|"
    r"Multiplicity)\s+I\s+(\d+)\s*$"
)
_COORDS = re.compile(r"^Current cartesian coordinates\s+R\s+N=\s*(\d+)\s*$")
_ORBITALS = re.compile(r"^(Alpha|Beta) Orbital Energies\s+R\s+N=\s*(\d+)\s*$")
_REAL = re.compile(NUMBER_PATTERN, re.ASCII)
_SCALAR = re.compile(r"^(Charge|SCF Energy|S\*\*2(?: after annihilation)?)\s+([IR])\s+(\S+)\s*$")
_ARRAY = re.compile(r"^(Atomic numbers|Alpha MO coefficients|Beta MO coefficients)\s+([IR])\s+N=\s*(\d+)\s*$")


class _WavefunctionFields:
    """Collect identity fields alongside the geometry scan, never storing MO matrices."""

    def __init__(self) -> None:
        self.invalid = False
        self.array = ""
        self.numbers: list[int] = []
        self.positions: list[float] = []
        self.scalars: dict[str, int | float] = {}
        self.sizes: dict[str, int] = {}
        self.observed: dict[str, int] = {}

    def consume(self, line: str) -> None:
        if line[:1].isalpha():
            self.array = ""
            if match := _SCALAR.fullmatch(line):
                name, kind, token = match.groups()
                self.invalid |= name in self.scalars or kind != ("I" if name == "Charge" else "R")
                if name == "Charge" and re.fullmatch(r"[+-]?\d+", token):
                    self.scalars[name] = int(token)
                elif name != "Charge" and _valid_real(token):
                    self.scalars[name] = finite_number(token)
                else:
                    self.invalid = True
            elif header := _ARRAY.fullmatch(line):
                self.array, kind, count = header.groups()
                self.invalid |= self.array in self.sizes or kind != ("I" if self.array == "Atomic numbers" else "R")
                self.sizes[self.array] = int(count)
                self.observed[self.array] = 0
            return
        if not self.array:
            return
        fields = line.split()
        self.observed[self.array] += len(fields)
        if self.array == "Atomic numbers":
            for token in fields:
                if len(self.numbers) >= 10000 or not re.fullmatch(r"\d{1,3}", token):
                    self.invalid = True
                else:
                    self.numbers.append(int(token))
        elif not all(map(_valid_real, fields)):
            self.invalid = True

    def result(self, fields: dict[str, int], method: str, basis: str) -> dict[str, Any]:
        nmo = fields.get("independent functions", 0)
        nbasis = fields.get("basis functions", 0)
        channels = ("Alpha", "Beta") if method.upper().startswith("U") else ("Alpha",)
        return {
            "invalid": self.invalid or self.sizes != self.observed,
            "method": method, "basis": basis, "charge": self.scalars.get("Charge"),
            "multiplicity": fields.get("Multiplicity"), "scf_energy_hartree": self.scalars.get("SCF Energy"),
            "s2": self.scalars.get("S**2"), "s2_after": self.scalars.get("S**2 after annihilation"),
            "numbers": self.numbers, "positions_bohr": self.positions,
            "mo_coefficients_complete": 0 < nmo <= nbasis and all(
                self.sizes.get(channel + " MO coefficients") == nmo * nbasis
                and self.observed.get(channel + " MO coefficients") == nmo * nbasis
                and fields.get(channel.lower() + " electrons", nmo + 1) <= nmo for channel in channels
            ),
        }


def _valid_real(token: str) -> bool:
    # float() also permits underscores in numeric literals, unlike an FCHK field.
    if not _REAL.fullmatch(token):
        return False
    try:
        finite_number(token)
    except ValueError:
        return False
    return True


def _orbital_error(fields, method, sizes, observed):
    """Check the declared spin axes before cclib may collapse shared occupations."""
    alpha, beta = fields.get("alpha electrons"), fields.get("beta electrons")
    if alpha is None or beta is None or "Alpha" not in sizes:
        return "fchk_orbital_occupations_unavailable"
    if alpha + beta != fields.get("electrons"):
        return "fchk_electron_counts_inconsistent"
    if abs(alpha - beta) + 1 != fields.get("Multiplicity"):
        return "fchk_spin_counts_inconsistent"
    if method.upper().startswith("U") and "Beta" not in sizes:
        return "fchk_unrestricted_beta_energies_missing"
    nmo = fields.get("independent functions")
    if not nmo or observed != sizes or any(n != nmo for n in sizes.values()):
        return "fchk_orbital_data_invalid"
    return None


def checkpoint_geometry(
    path: Path, *, buffer_bytes: int = 1_000_000, text: str | None = None, include_state: bool = False,
) -> dict:
    """Check the actual 3N values as well as the two declared counts."""
    fields = {}
    declared = None
    observed = 0
    in_coords = invalid = False
    number = 0
    method = ""
    basis = ""
    state = _WavefunctionFields() if include_state else None
    spin = None
    sizes, counts = {}, {}
    invalid_orbitals = False

    def consume(text):
        nonlocal declared, observed, in_coords, invalid, number, method, spin
        nonlocal invalid_orbitals, basis
        for line in text.splitlines():
            number += 1
            if number == 2 and len(parts := line.split()) >= 2:
                method = parts[1]
                if len(parts) == 3:
                    basis = parts[2]
            if state is not None:
                state.consume(line)
                if line.startswith("Number of basis functions") and (
                    functions := re.fullmatch(r"Number of basis functions\s+I\s+(\d+)\s*", line)
                ):
                    invalid |= "basis functions" in fields
                    fields["basis functions"] = int(functions[1])
            if spin and line[:1].isalpha():
                spin = None
            if orbitals := _ORBITALS.match(line):
                spin = orbitals[1]
                sizes[spin] = int(orbitals[2]) if spin not in sizes else -1
                counts[spin] = 0
            elif spin:
                values = line.split()
                counts[spin] += len(values)
                invalid_orbitals |= not all(map(_valid_real, values))
            if field := _COUNT.match(line):
                invalid |= field[1] in fields
                fields[field[1]] = int(field[2])
            if coords := _COORDS.match(line):
                invalid |= declared is not None
                declared = int(coords[1])
                in_coords = True
            elif in_coords:
                if line[:1].isalpha():
                    in_coords = False
                    continue
                for token in line.split():
                    invalid |= not _valid_real(token)
                    if state is not None and not invalid and observed < 30000:
                        state.positions.append(finite_number(token))
                    observed += 1

    if text is None:
        identity = scan_text_log(path, consume, buffer_bytes=buffer_bytes)
    else:
        consume(text)
        identity = {"source_unchanged": True}
    atoms = fields.get("atoms")
    return {
        **identity,
        **({"wavefunction": state.result(fields, method, basis)} if state is not None else {}),
        "source": str(path),
        "atom_count": atoms,
        "coordinate_count": declared,
        "observed_coordinate_count": observed,
        "coordinate_triplets": observed // 3 if observed % 3 == 0 else None,
        "coordinate_count_matches_atoms": bool(
            atoms and declared == observed == 3 * atoms and not invalid and identity["source_unchanged"]
        ),
        "alpha_electrons": fields.get("alpha electrons"),
        "beta_electrons": fields.get("beta electrons"),
        "electrons": fields.get("electrons"),
        "orbital_error": (
            "fchk_orbital_data_invalid" if invalid_orbitals else _orbital_error(fields, method, sizes, counts)
        ),
    }


def checkpoint_occupations(data: dict, geometry: dict) -> None:
    # cclib 1.8.1 FChk.after_parsing drops the beta HOMO whenever there is
    # one shared energy axis. Retain both printed occupations for ROHF.
    electrons = [geometry["alpha_electrons"], geometry["beta_electrons"]]
    if None in electrons or not data.get("moenergies"):
        raise ValueError("fchk_orbital_occupations_unavailable")
    homos = [n - 1 for n in electrons]
    if len(data["moenergies"]) == 1 and homos[0] == homos[1]:
        homos.pop()
    if any(index >= len(data["moenergies"][spin % len(data["moenergies"])])
           for spin, index in enumerate(homos)):
        raise ValueError("fchk_orbital_data_invalid")
    data["homos"] = homos


def checkpoint_frontier(data: dict, geometry: dict) -> dict:
    from chem_compute_core.molecular_analysis import frontier_orbitals

    checkpoint_occupations(data, geometry)
    result = frontier_orbitals({"analysis_id": geometry["source_sha256"], "data": data})
    for channel in result["channels"]:
        channel.pop("orbitals", None)
        channel["occupation_source"] = "fchk_electron_counts"
        if channel.get("status"):
            raise ValueError("fchk_orbital_data_invalid")
    return result
