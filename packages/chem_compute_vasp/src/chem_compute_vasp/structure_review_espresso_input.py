"""Check PWscf movement flags before ASE can discard source constraints."""

from __future__ import annotations

import re
from collections.abc import Callable
from io import StringIO
from typing import Any

from chem_compute_core.project_constraints import constraints_from_ase


def checked_espresso_structure(raw: bytes) -> tuple[Any, list[str], dict[str, str]]:
    from ase.io.espresso import read_espresso_in, read_fortran_namelist

    namelist: Callable[[StringIO], tuple[dict[str, Any], list[str]]] = read_fortran_namelist
    read: Callable[[StringIO], Any] = read_espresso_in
    text = raw.decode("utf-8")
    sections, cards = namelist(StringIO(text))
    # Let ASE handle Fortran syntax, units and coordinate expressions. Its
    # input parser ignores separate constraints and coerces if_pos to bool.
    words = [re.split(r"[!#]", line, maxsplit=1)[0].split() for line in cards]
    starts = []
    for i, fields in enumerate(words):
        if not fields:
            continue
        card = fields[0].upper()
        if card == "CONSTRAINTS":
            if i + 1 == len(words) or words[i + 1][:1] != ["0"]:
                raise ValueError("espresso_constraints_not_representable")
        elif card == "ATOMIC_POSITIONS":
            starts.append(i + 1)
    count = sections.get("system", {}).get("nat")
    if type(count) is not int or count <= 0 or len(starts) != 1 or starts[0] + count > len(words):
        raise ValueError("espresso_ordered_positions_required")
    expected = {}
    labels = []
    for index, fields in enumerate(words[starts[0] : starts[0] + count]):
        if len(fields) not in (4, 7):
            raise ValueError("invalid_espresso_if_pos")
        labels.append(fields[0])
        flags = fields[4:]
        if any(not re.fullmatch(r"[+-]?[0-9]+", v) or int(v) not in (0, 1) for v in flags):
            raise ValueError("invalid_espresso_if_pos")
        mask = [int(v) == 0 for v in flags]
        if any(mask):
            expected[str(index)] = mask

    atoms = read(StringIO(text))
    actual = constraints_from_ase(atoms, [str(i) for i in range(len(atoms))])
    if (
        len(atoms) != count
        or any(row["basis"] != "cartesian" for row in actual)
        or {row["site_id"]: row["mask"] for row in actual} != expected
    ):
        raise ValueError("espresso_if_pos_readback_mismatch")
    # Retain only explicitly supplied electronic boundary conditions. They
    # are not declarations of geometric periodicity or POSCAR flags.
    system = sections["system"]
    boundary = {key: str(system[key]) for key in ("assume_isolated", "esm_bc") if key in system}
    return atoms, labels, boundary
