"""Saved ORCA HESS quantities, adapted from Ester Studio hess-scientific-reader.

Copyright (c) 2026 Zixuan Zhang, unofficial Chem Compute adaptation. No Hessian
diagonalization or inference of stationary-point convergence is performed.
"""
from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Any

import numpy as np
from ase.data import atomic_numbers
from ase.units import Bohr

from .inputs import NUMBER, printed_number


def parse_hess(text: str) -> dict[str, Any]:
    sections = {}
    comments = {}
    wanted = {"$atoms", "$vibrational_frequencies", "$normal_modes", "$ir_spectrum", "$raman_spectrum",
        "$charge", "$multiplicity", "$actual_temperature", "$act_energy", "$hessian", "$constraints"}
    current = None
    for line_number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if line.startswith("$"):
            current = line.lower()
            if current not in wanted:
                current = None
                continue
            if current in sections:
                raise ValueError("duplicate_hess_section:" + current)
            sections[current] = []
        elif current and line:
            if line.startswith("#"):
                comments.setdefault(current, []).append(line.lstrip("# ").lower())
            else:
                sections[current].append((line_number, line))
    atoms = sections.get("$atoms", [])
    if not atoms or int(atoms[0][1]) != len(atoms) - 1:
        raise ValueError("hess_atoms_missing_or_truncated")
    rows = [line.split() for _, line in atoms[1:]]
    if not rows or any(len(row) != 5 or row[0].capitalize() not in atomic_numbers for row in rows):
        raise ValueError("hess_invalid_atom_row")
    count, dim = len(rows), len(rows) * 3
    result: dict[str, Any] = {"atomnos": [atomic_numbers[row[0].capitalize()] for row in rows],
        "atommasses": [printed_number(row[1]) for row in rows],
        "atomcoords": [[[printed_number(value) * Bohr for value in row[2:5]] for row in rows]],
        "source_lines": {key: lines[0][0] for key, lines in sections.items() if lines},
        "displacement_convention": "cartesian", "normal_termination": None}
    if any(mass <= 0 for mass in result["atommasses"]):
        raise ValueError("hess_nonpositive_atomic_mass")
    for section, key in (("$charge", "charge"), ("$multiplicity", "mult")):
        if section in sections:
            if len(sections[section]) != 1:
                raise ValueError("hess_invalid_" + key)
            token = sections[section][0][1]
            # .hess accepts decimal/exponent notation. Never round it through
            # binary64 before deciding whether the declaration is integral.
            if not re.fullmatch(NUMBER, token, re.ASCII):
                raise ValueError("hess_invalid_" + key)
            try:
                exact = Decimal(token.replace("d", "E").replace("D", "E"))
            except InvalidOperation as exc:
                raise ValueError("hess_invalid_" + key) from exc
            if (exact.copy_abs() >= 2**53 or exact != exact.to_integral_value()
                    or (key == "mult" and exact < 1)):
                raise ValueError("hess_invalid_" + key)
            result[key] = int(exact)
    frequencies = sections.get("$vibrational_frequencies", [])
    if "$vibrational_frequencies" in sections:
        if len(frequencies) != dim + 1 or int(frequencies[0][1]) != dim:
            raise ValueError("hess_frequency_dimension_mismatch")
        pairs = [line.split() for _, line in frequencies[1:]]
        if any(len(row) != 2 or int(row[0]) != i for i, row in enumerate(pairs)):
            raise ValueError("hess_frequency_index_mismatch")
        result["vibfreqs"] = [printed_number(row[1]) for row in pairs]
        result["mode_indices"] = list(range(dim))
    modes = sections.get("$normal_modes", [])
    if "$normal_modes" in sections:
        if not modes or [int(n) for n in modes[0][1].split()] != [dim, dim]:
            raise ValueError("hess_mode_dimension_mismatch")
        matrix = _matrix(modes, dim)
        result["vibdisps"] = matrix.T.reshape(dim, count, 3).tolist()
    # Bound extra storage, and keep the printed spectrum readable even when
    # an optional force-constant block is damaged or otherwise unsupported.
    if "$hessian" in sections:
        block = sections["$hessian"]
        if dim > 300 or "$constraints" in sections:
            result["hessian_issue"] = "requires_small_unconstrained_hessian"
        else:
            try:
                if not block or block[0][1].split() != [str(dim)]:
                    raise ValueError("wrong_dimension")
                matrix = _matrix(block, dim)
                if not np.allclose(matrix, matrix.T, atol=1e-8, rtol=1e-6):
                    raise ValueError("asymmetric")
                result["hessian_hartree_bohr2"] = matrix.tolist()
            except (ValueError, OverflowError):
                result["hessian_issue"] = "invalid_cartesian_hessian"
    for key, target in (("$actual_temperature", "temperature"), ("$act_energy", "electronic_energy_hartree")):
        if key in sections:
            if len(sections[key]) != 1:
                raise ValueError("hess_invalid_" + target)
            value = printed_number(sections[key][0][1])
            # ORCA 6.1.1 analytical Freq can print two zeros here even when
            # the companion output has a finite nonzero total and 298.15 K.
            if value == 0:
                result.setdefault("unverified_hess_scalars", {})[key] = value
            elif target == "temperature" and value < 0:
                raise ValueError("hess_invalid_temperature")
            else:
                result[target] = value
    for section, target in (("$ir_spectrum", "vibirs"), ("$raman_spectrum", "vibramans")):
        if section not in sections or "vibfreqs" not in result:
            continue
        if section == "$raman_spectrum" and not any(
            re.fullmatch(r"wavenumber\s+activity\s+depolarization", line) for line in comments.get(section, [])):
            result.setdefault("warnings", []).append("hess_raman_activity_unit_unconfirmed")
            continue
        lines = sections[section]
        if len(lines) != dim + 1 or int(lines[0][1]) != dim:
            raise ValueError("hess_spectrum_dimension_mismatch")
        table = [[printed_number(t) for t in line.split()] for _, line in lines[1:]]
        widths = {5, 6} if section == "$ir_spectrum" else {3}
        if any(len(row) != len(table[0]) or len(row) not in widths or not np.isfinite(row).all()
            or abs(row[0] - frequency) > .05 or row[1] < 0
            for row, frequency in zip(table, result["vibfreqs"], strict=True)):
            raise ValueError("hess_spectrum_frequency_pairing_mismatch")
        # ORCA 6.1.1 six-column IR: wavenumber, eps, Int (km/mol), Tx, Ty, Tz.
        column = 2 if section == "$ir_spectrum" and all(len(row) == 6 for row in table) else 1
        if any(not np.isfinite(row[column]) or row[column] < 0 for row in table):
            raise ValueError("hess_invalid_spectrum_intensity")
        if section == "$ir_spectrum" and column == 1:
            result["ir_transition_dipole_squared"] = [row[1] for row in table]
        else:
            result[target] = [row[column] for row in table]
        if section == "$raman_spectrum":
            # Same static Raman depolarization convention as the ORCA output reader.
            if any(not 0 <= row[2] <= 0.75 + 1e-6 for row in table):
                raise ValueError("hess_invalid_raman_depolarization")
            result["raman_depolarization"] = [row[2] for row in table]
    for key in ("atomcoords", "atommasses", "vibfreqs", "vibirs", "vibramans",
                "temperature", "electronic_energy_hartree"):
        if key in result and not np.isfinite(result[key]).all():
            raise ValueError("hess_nonfinite_quantity:" + key)
    return result


def _matrix(modes, dim):
    if dim * dim > 20_000_000:
        raise ValueError("hess_mode_matrix_limit")
    matrix, seen = np.zeros((dim, dim)), np.zeros((dim, dim), dtype=bool)
    columns, next_row = [], dim
    for _, line in modes[1:]:
        tokens = line.split()
        if next_row == dim:
            if not tokens or any(not re.fullmatch(r"\d+", token) for token in tokens):
                raise ValueError("hess_mode_column_header_invalid")
            columns = [int(t) for t in tokens]
            if len(columns) > 5 or len(set(columns)) != len(columns) or any(i >= dim for i in columns):
                raise ValueError("hess_mode_column_index_invalid")
            next_row = 0
        else:
            if int(tokens[0]) != next_row or len(tokens) != len(columns) + 1 or seen[next_row, columns].any():
                raise ValueError("hess_mode_row_invalid_or_duplicate")
            matrix[next_row, columns] = [printed_number(t) for t in tokens[1:]]
            seen[next_row, columns] = True
            next_row += 1
    if next_row != dim or not seen.all() or not np.isfinite(matrix).all():
        raise ValueError("hess_mode_matrix_truncated_or_nonfinite")
    return matrix
