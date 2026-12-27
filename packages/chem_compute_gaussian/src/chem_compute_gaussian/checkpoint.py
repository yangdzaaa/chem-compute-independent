"""Bounded inspection of Gaussian formatted checkpoints and orbital summaries."""

from __future__ import annotations

import re
from pathlib import Path

from chem_compute_core.log_stream import scan_text_log

from .log_metadata import NUMBER_PATTERN, finite_number

_COUNT = re.compile(
    r"^(?:Number of )?(atoms|electrons|alpha electrons|beta electrons|independent functions|"
    r"Multiplicity)\s+I\s+(\d+)\s*$"
)
_COORDS = re.compile(r"^Current cartesian coordinates\s+R\s+N=\s*(\d+)\s*$")
_ORBITALS = re.compile(r"^(Alpha|Beta) Orbital Energies\s+R\s+N=\s*(\d+)\s*$")
_REAL = re.compile(NUMBER_PATTERN, re.ASCII)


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
    path: Path, *, buffer_bytes: int = 1_000_000, text: str | None = None,
) -> dict:
    """Check the actual 3N values as well as the two declared counts."""
    fields = {}
    declared = None
    observed = 0
    in_coords = invalid = False
    number = 0
    method = ""
    spin = None
    sizes, counts = {}, {}
    invalid_orbitals = False

    def consume(text):
        nonlocal declared, observed, in_coords, invalid, number, method, spin
        nonlocal invalid_orbitals
        for line in text.splitlines():
            number += 1
            if number == 2 and len(parts := line.split()) >= 2:
                method = parts[1]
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
                    observed += 1

    if text is None:
        identity = scan_text_log(path, consume, buffer_bytes=buffer_bytes)
    else:
        consume(text)
        identity = {"source_unchanged": True}
    atoms = fields.get("atoms")
    return {
        **identity,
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
