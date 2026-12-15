"""Saved ORCA HESS quantities, adapted from Ester Studio hess-scientific-reader.

Copyright (c) 2026 Zixuan Zhang, unofficial Chem Compute adaptation. No Hessian
diagonalization or inference of stationary-point convergence is performed.
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np
from ase.data import atomic_numbers
from ase.units import Bohr


def parse_hess(text: str) -> dict[str, Any]:
    sections = {}
    comments = {}
    wanted = {"$atoms", "$vibrational_frequencies", "$normal_modes", "$ir_spectrum", "$raman_spectrum",
        "$charge", "$multiplicity", "$actual_temperature", "$act_energy"}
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
    count, dim = len(rows), len(rows) * 3
    result: dict[str, Any] = {"atomnos": [atomic_numbers[row[0].capitalize()] for row in rows],
        "atommasses": [float(row[1]) for row in rows],
        "atomcoords": [[[float(value) * Bohr for value in row[2:5]] for row in rows]],
        "source_lines": {key: lines[0][0] for key, lines in sections.items() if lines},
        "displacement_convention": "cartesian", "normal_termination": None}
    for section, key in (("$charge", "charge"), ("$multiplicity", "mult")):
        if sections.get(section):
            value = float(sections[section][0][1])
            if not value.is_integer() or (key == "mult" and value < 1):
                raise ValueError("hess_invalid_" + key)
            result[key] = int(value)
    frequencies = sections.get("$vibrational_frequencies", [])
    if frequencies:
        if int(frequencies[0][1]) != dim or len(frequencies) != dim + 1:
            raise ValueError("hess_frequency_dimension_mismatch")
        pairs = [line.split() for _, line in frequencies[1:]]
        if [int(row[0]) for row in pairs] != list(range(dim)):
            raise ValueError("hess_frequency_index_mismatch")
        result["vibfreqs"] = [float(row[1]) for row in pairs]
        result["mode_indices"] = list(range(dim))
    modes = sections.get("$normal_modes", [])
    if modes:
        if [int(n) for n in modes[0][1].split()] != [dim, dim]:
            raise ValueError("hess_mode_dimension_mismatch")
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
                matrix[next_row, columns] = [float(t.replace("D", "E")) for t in tokens[1:]]
                seen[next_row, columns] = True
                next_row += 1
        if not seen.all() or not np.isfinite(matrix).all():
            raise ValueError("hess_mode_matrix_truncated_or_nonfinite")
        result["vibdisps"] = matrix.T.reshape(dim, count, 3).tolist()
    for key, target in (("$actual_temperature", "temperature"), ("$act_energy", "electronic_energy_hartree")):
        if key in sections and len(sections[key]) == 1:
            result[target] = float(sections[key][0][1])
    for section, target in (("$ir_spectrum", "vibirs"), ("$raman_spectrum", "vibramans")):
        if section not in sections or "vibfreqs" not in result:
            continue
        if section == "$raman_spectrum" and not any(
            re.fullmatch(r"wavenumber\s+activity\s+depolarization", line) for line in comments.get(section, [])):
            result.setdefault("warnings", []).append("hess_raman_activity_unit_unconfirmed")
            continue
        lines = sections[section]
        if int(lines[0][1]) != dim or len(lines) != dim + 1:
            raise ValueError("hess_spectrum_dimension_mismatch")
        table = [[float(t.replace("D", "E")) for t in line.split()] for _, line in lines[1:]]
        if any(len(row) < 2 or abs(row[0] - frequency) > .05 or row[1] < 0
            for row, frequency in zip(table, result["vibfreqs"], strict=True)):
            raise ValueError("hess_spectrum_frequency_pairing_mismatch")
        # ORCA six-column IR: frequency, T², km/mol, Tx, Ty, Tz.
        column = 2 if section == "$ir_spectrum" and all(len(row) == 6 for row in table) else 1
        if any(not np.isfinite(row[column]) or row[column] < 0 for row in table):
            raise ValueError("hess_invalid_spectrum_intensity")
        if section == "$ir_spectrum" and column == 1:
            result["ir_transition_dipole_squared"] = [row[1] for row in table]
        else:
            result[target] = [row[column] for row in table]
    for key in ("atomcoords", "atommasses", "vibfreqs", "vibirs", "vibramans"):
        if key in result and not np.isfinite(result[key]).all():
            raise ValueError("hess_nonfinite_quantity:" + key)
    return result
