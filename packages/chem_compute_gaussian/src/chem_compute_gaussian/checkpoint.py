"""Bounded inspection of Gaussian formatted checkpoints and orbital summaries."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from chem_compute_core._ester.orbitals import FchkOrbitalAudit
from chem_compute_core.log_stream import scan_text_log

from .log_metadata import NUMBER_PATTERN, finite_number

_COUNT = re.compile(
    r"^(?:Number of )?(atoms|electrons|alpha electrons|beta electrons|independ[ae]nt functions|basis functions|"
    r"Multiplicity)\s+I\s+(\d+)\s*$"
)
_COORDS = re.compile(r"^Current cartesian coordinates\s+R\s+N=\s*(\d+)\s*$")
_ORBITALS = re.compile(r"^(Alpha|Beta) Orbital Energies\s+R\s+N=\s*(\d+)\s*$")
_REAL = re.compile(NUMBER_PATTERN, re.ASCII)
_SCALAR = re.compile(r"^(Charge|SCF Energy|Total Energy|S\*\*2(?: after annihilation)?)\s+([IR])\s+(\S+)\s*$")
_ARRAY = re.compile(
    r"^(Atomic numbers|Nuclear charges|(?:Alpha|Beta) (?:MO coefficients|Orbital Occupation Numbers)|"
    r"Overlap Matrix|(?:Total|Spin) SCF Density)\s+([IR])\s+N=\s*(\d+)\s*$"
)
_IDENTITY = re.compile(
    r"^(?:Atomic numbers|Nuclear charges|Charge|SCF Energy|Total Energy|S\*\*2(?: after annihilation)?|"
    r"(?:Alpha|Beta) (?:MO coefficients|Orbital Occupation Numbers|Orbital Energies)|"
    r"Overlap Matrix|(?:Total|Spin) SCF Density|Multiplicity|Number of "
    r"(?:atoms|electrons|alpha electrons|beta electrons|independ[ae]nt functions|basis functions))"
    r"(?:\s+[A-Z](?:\s|$)|\s*$)"
)


class _WavefunctionFields:
    """Keep printed state evidence separate from independent coordinate validity."""

    def __init__(self) -> None:
        self.invalid = False
        self.array = ""
        self.numbers: list[int] = []
        self.positions: list[float] = []
        self.scalars: dict[str, int | float] = {}
        self.ambiguous: set[str] = set()
        self.sizes: dict[str, int] = {}
        self.observed: dict[str, int] = {}
        self.issues: list[str] = []
        self.small: dict[str, list[float]] = {}
        self.audit: FchkOrbitalAudit | None = None

    def consume(self, line: str, basis: int) -> None:
        if line[:1].isalpha():
            self.array = ""
            if match := _SCALAR.fullmatch(line):
                name, kind, token = match.groups()
                if name in self.scalars or name in self.ambiguous or kind != ("I" if name == "Charge" else "R"):
                    self.invalid = True
                    self.ambiguous.add(name)
                    return
                if name == "Charge" and re.fullmatch(r"[+-]?\d+", token):
                    self.scalars[name] = int(token)
                elif name != "Charge" and _valid_real(token):
                    self.scalars[name] = finite_number(token)
                else:
                    self.invalid = True
                    self.ambiguous.add(name)
            elif header := _ARRAY.fullmatch(line):
                self.array, kind, count = header.groups()
                self.invalid |= self.array in self.sizes or kind != ("I" if self.array == "Atomic numbers" else "R")
                self.sizes[self.array] = int(count)
                self.observed[self.array] = 0
                if self.array == "Nuclear charges" or self.array.endswith("Occupation Numbers"):
                    self.small[self.array] = []
                elif self.array != "Atomic numbers" and self.audit is None:
                    self.audit = FchkOrbitalAudit(basis)
                    self.invalid |= basis <= 0
            elif _IDENTITY.match(line) and not (_COUNT.fullmatch(line) or _ORBITALS.fullmatch(line)):
                # A malformed second declaration must not be ignored just
                # because an earlier field happened to parse successfully.
                self.invalid = True
                self.ambiguous.update(k for k in ("SCF Energy", "Total Energy") if line.startswith(k))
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
        else:
            try:
                values = [_real(token) for token in fields]
            except ValueError:
                self.invalid = True
                return
            if self.array in self.small:
                if len(self.small[self.array]) + len(values) <= 30000:
                    self.small[self.array].extend(values)
                else:
                    self.invalid = True
            elif self.audit is not None:
                self.audit.consume(self.array, values)

    def result(self, fields: dict[str, int], method: str, basis: str, scf: bool) -> dict[str, Any]:
        nmo = fields.get("independent functions", 0)
        nbasis = fields.get("basis functions", 0)
        channels = ("Alpha", "Beta") if method.upper().startswith("U") else ("Alpha",)
        for name in self.ambiguous:
            self.scalars.pop(name, None)
        alpha, beta = fields.get("alpha electrons", -1), fields.get("beta electrons", -1)
        if "Nuclear charges" in self.small:
            nuclear = self.small["Nuclear charges"]
            if nuclear != self.numbers:
                self.issues.append("fchk_nuclear_charges_inconsistent")
        if (self.numbers and "Charge" in self.scalars and "electrons" in fields
                and sum(self.numbers) - self.scalars["Charge"] != fields["electrons"]):
            self.issues.append("fchk_atomic_electron_count_mismatch")
        for spin in ("Alpha", "Beta"):
            occupations = self.small.get(spin + " Orbital Occupation Numbers")
            if occupations is not None and (
                len(occupations) != nmo or spin not in channels or any(
                    value != (int(i < alpha) + int(i < beta) if len(channels) == 1
                              else int(i < (alpha if spin == "Alpha" else beta)))
                    for i, value in enumerate(occupations)
                )
            ):
                self.issues.append("fchk_occupations_inconsistent" if scf else "fchk_noncanonical_occupations")
        checks = {}
        if self.audit is not None:
            checks = self.audit.review(nmo, alpha, beta, scf=scf)
            self.issues.extend(self.audit.issues)
        if any(key.endswith("MO coefficients") for key in self.sizes):
            required = {channel + " MO coefficients" for channel in channels}
            if ({k for k in self.sizes if k.endswith("MO coefficients")} != required
                    or any(self.sizes[k] != nmo * nbasis for k in required)):
                self.issues.append("fchk_coefficient_dimensions_invalid")
        return {
            "invalid": self.invalid or self.sizes != self.observed,
            "orbital_checks": checks, "issues": list(dict.fromkeys(self.issues)),
            "method": method, "basis": basis, "charge": self.scalars.get("Charge"),
            "multiplicity": fields.get("Multiplicity"), "scf_energy_hartree": self.scalars.get("SCF Energy"),
            "total_energy_hartree": self.scalars.get("Total Energy"),
            "s2": self.scalars.get("S**2"), "s2_after": self.scalars.get("S**2 after annihilation"),
            "numbers": self.numbers, "positions_bohr": self.positions,
            "mo_coefficients_complete": 0 < nmo <= nbasis and all(
                self.sizes.get(channel + " MO coefficients") == nmo * nbasis
                and self.observed.get(channel + " MO coefficients") == nmo * nbasis
                and fields.get(channel.lower() + " electrons", nmo + 1) <= nmo for channel in channels
            ),
        }


def _real(token: str) -> float:
    # float() also permits underscores in numeric literals, unlike an FCHK field.
    if not _REAL.fullmatch(token):
        raise ValueError("fchk_invalid_real")
    value = finite_number(token)
    if not value and re.search(r"[1-9]", re.split("[eEdD]", token, maxsplit=1)[0]):
        raise ValueError("fchk_real_underflow")
    return value


def _valid_real(token: str) -> bool:
    try:
        _real(token)
    except ValueError:
        return False
    return True


def _orbital_error(
    fields: dict[str, int], method: str, sizes: dict[str, int], observed: dict[str, int],
) -> str | None:
    """Check the declared spin axes before cclib may collapse shared occupations."""
    alpha, beta = fields.get("alpha electrons"), fields.get("beta electrons")
    if alpha is None or beta is None or "Alpha" not in sizes:
        return "fchk_orbital_occupations_unavailable"
    if alpha + beta != fields.get("electrons"):
        return "fchk_electron_counts_inconsistent"
    if alpha - beta + 1 != fields.get("Multiplicity"):
        return "fchk_spin_counts_inconsistent"
    if method.upper().startswith("U") and "Beta" not in sizes:
        return "fchk_unrestricted_beta_energies_missing"
    nmo = fields.get("independent functions")
    if (not nmo or not alpha <= nmo <= fields.get("basis functions", nmo)
            or observed != sizes or any(n != nmo for n in sizes.values())):
        return "fchk_orbital_data_invalid"
    return None


def checkpoint_geometry(
    path: Path, *, buffer_bytes: int = 1_000_000, text: str | None = None, include_state: bool = False,
) -> dict:
    """Check the actual 3N values as well as the two declared counts."""
    fields: dict[str, int] = {}
    declared = None
    observed = 0
    in_coords = invalid = False
    number = 0
    method = ""
    basis = ""
    state = _WavefunctionFields()
    nonzero: set[str] = set()
    generated = False
    possible_atom_count = None
    spin = None
    sizes, counts = {}, {}
    invalid_orbitals = False

    def consume(text: str) -> None:
        nonlocal declared, observed, in_coords, invalid, number, method, spin
        nonlocal invalid_orbitals, basis, generated, possible_atom_count
        for line in text.splitlines():
            number += 1
            if number == 1:
                generated = line.strip().casefold() == "generated by multiwfn"
                if (first := _COUNT.fullmatch(line)) and first[1] == "atoms":
                    possible_atom_count = int(first[2])
                continue
            # A geometry-only excerpt can start at the atom count. Don't
            # interpret the next field as a method, or a real title as a count.
            if number == 2 and (_COORDS.match(line) or _IDENTITY.match(line)):
                if possible_atom_count is not None:
                    fields["atoms"] = possible_atom_count
            elif number == 2 and len(parts := line.split()) >= 2:
                method = parts[1]
                if len(parts) == 3:
                    basis = parts[2]
            state.consume(line, fields.get("basis functions", 0))
            if spin and line[:1].isalpha():
                spin = None
            if orbitals := _ORBITALS.match(line):
                spin = orbitals[1]
                sizes[spin] = int(orbitals[2]) if spin not in sizes else -1
                counts[spin] = 0
            elif spin:
                values = line.split()
                counts[spin] += len(values)
                try:
                    energies = [_real(token) for token in values]
                    if any(energies):
                        nonzero.add(spin)
                except ValueError:
                    invalid_orbitals = True
            if field := _COUNT.match(line):
                label = field[1].replace("independant", "independent")
                if label in fields:
                    if label == "atoms":
                        invalid = True
                    else:
                        state.issues.append("fchk_duplicate_electronic_field")
                fields[label] = int(field[2])
            if coords := _COORDS.match(line):
                invalid |= declared is not None
                declared = int(coords[1])
                in_coords = True
            elif line.startswith("Current cartesian coordinates"):
                invalid = True
                in_coords = False
            elif in_coords:
                if line[:1].isalpha():
                    in_coords = False
                    continue
                for token in line.split():
                    invalid |= not _valid_real(token)
                    if include_state and not invalid and observed < 30000:
                        state.positions.append(finite_number(token))
                    observed += 1

    if text is None:
        identity = scan_text_log(path, consume, buffer_bytes=buffer_bytes)
    else:
        consume(text)
        identity = {"source_unchanged": True}
    atoms = fields.get("atoms")
    # Do not apply a canonical occupied-MO density test to a natural orbital
    # or post-HF export. SCF and correlated energies are different observations.
    scf = bool(method) and not generated and not re.search(r"(?i)MP[234]|CCSD|CIS|CAS|CI[SD]|QCISD|ADC", method)
    if generated:
        state.issues.append("fchk_orbital_energy_semantics_unknown")
    if scf and sizes.keys() - nonzero:
        state.issues.append("fchk_zero_orbital_energy_axis")
    wave = state.result(fields, method, basis, scf)
    error = "fchk_orbital_data_invalid" if invalid_orbitals else _orbital_error(fields, method, sizes, counts)
    if not error and wave["invalid"]:
        error = "fchk_wavefunction_invalid"
    if not error and wave["issues"]:
        error = wave["issues"][0]
    return {
        **identity,
        **({"wavefunction": wave} if include_state else {}),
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
        "orbital_error": error,
        "orbital_checks": wave["orbital_checks"],
        "scf_energy_hartree": wave["scf_energy_hartree"],
        "total_energy_hartree": wave["total_energy_hartree"],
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
