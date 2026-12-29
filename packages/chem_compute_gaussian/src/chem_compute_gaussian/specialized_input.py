"""Structural checks for the specialized Gaussian input tools."""

from __future__ import annotations

import re

from .log_metadata import finite_number
from .state_values import state_integer


def _state_and_geometry(block: str) -> tuple[list[int], list[str]]:
    first, *rows = block.splitlines()
    parts = first.replace(",", " ").split()
    if len(parts) < 2 or len(parts) % 2 or not all(re.fullmatch(r"[+-]?\d+", p) for p in parts):
        raise ValueError("charge_multiplicity_missing")
    state = [state_integer(part, "multiplicity" if i % 2 else "charge") for i, part in enumerate(parts)]
    if not rows:
        raise ValueError("gaussian_state_or_geometry_missing")
    return state, rows


def _check_qst(route: str, blocks: list[str]) -> dict:
    from .qst import mapped_sections

    kind = re.search(r"\bqst([23])\b", route, re.I)
    if not kind or len(blocks) < 1 + 2 * int(kind[1]):
        raise ValueError("qst_route_and_geometries_required")
    count = int(kind[1])
    geometries = [_state_and_geometry(block) for block in blocks[2:2 * count + 1:2]]
    state, first = geometries[0]
    if len(state) != 2 or any(other != state for other, _ in geometries[1:]):
        raise ValueError("qst_electronic_state_incompatible")
    # The written input is already mapped. Verify its actual order without
    # guessing the correspondence of chemically distinct same-element sites.
    mapped_sections(
        kind[0].lower(), "\n".join(first), ["\n".join(rows) for _, rows in geometries[1:]],
        [list(range(len(first))) for _ in geometries[1:]], *state, route,
    )
    for _, rows in geometries[1:]:
        for row in rows:
            xyz = row.split()[1:]
            if re.fullmatch(r"[+-]?\d+", xyz[0]):
                raise ValueError("gaussian_cartesian_first_coordinate_requires_float")
            if any(re.fullmatch(r"[+-]?\d+", field) for field in xyz[1:]):
                raise ValueError("gaussian_cartesian_trailing_coordinate_requires_float")
    return {"geometry_count": count, "atom_count": len(first), "atom_order_scope": "elements_only"}


def _check_counterpoise(route: str, state: list[int], rows: list[str]) -> dict:
    from ase.data import atomic_numbers

    match = re.search(r"\bcounterpoise\s*=\s*(\d+)(?=\s|$)", route, re.I)
    if not match or int(match[1]) < 2 or re.search(r"\b(?:oniom|scrf)\b", route, re.I):
        raise ValueError("gaussian_counterpoise_route_invalid")
    count = int(match[1])
    if len(state) != 2 * (count + 1) or sum(state[2::2]) != state[0]:
        raise ValueError("gaussian_counterpoise_fragment_states_required")
    labels = [re.findall(r"\bfragment\s*=\s*(\d+)\s*(?=[,)])", row, re.I) for row in rows]
    if (
        any(len(label) != 1 for label in labels)
        or count > len(rows)
        or {int(label[0]) for label in labels} != set(range(1, count + 1))
    ):
        raise ValueError("gaussian_counterpoise_fragment_labels_invalid")
    nuclear = [0] * (count + 1)
    for row, label in zip(rows, labels, strict=True):
        atom, _, tail = row.partition(")")
        symbol = atom.partition("(")[0].strip().capitalize()
        if not atomic_numbers.get(symbol):
            raise ValueError("gaussian_counterpoise_element_labels_required")
        _check_xyz(tail.split())
        nuclear[int(label[0])] += atomic_numbers[symbol]
    nuclear[0] = sum(nuclear)
    for index, total in enumerate(nuclear):
        electrons = total - state[2 * index]
        spin = state[2 * index + 1] - 1
        if spin > electrons or (electrons - spin) % 2:
            raise ValueError("gaussian_counterpoise_electronic_state_incompatible")
    return {"fragment_count": count, "fragment_states": [
        {"charge": state[i], "multiplicity": state[i + 1]} for i in range(2, len(state), 2)
    ]}


def _check_xyz(columns: list[str]) -> None:
    if len(columns) == 4 and re.fullmatch(r"[+-]?\d+", columns[0]):
        columns = columns[1:]
    if len(columns) != 3:
        raise ValueError("gaussian_cartesian_coordinates_required")
    try:
        for value in columns:
            finite_number(value)
    except ValueError as exc:
        raise ValueError("gaussian_cartesian_coordinates_required") from exc


def _check_oniom(route: str, rows: list[str]) -> dict:
    if not re.search(r"\boniom\s*=?\s*\(", route, re.I) or route.count(":") not in {1, 2}:
        raise ValueError("gaussian_oniom_layer_methods_required")
    required = {"H", "L"} if route.count(":") == 1 else {"H", "M", "L"}
    layers = []
    for line in rows:
        # Ignore the atom label, e.g. the H of hydrogen. A link atom may
        # follow the layer, so the last field is not always the layer.
        columns = line.split()
        index = 5 if len(columns) >= 6 and re.fullmatch(r"[+-]?\d+", columns[1]) and (
            columns[4].upper() not in {"H", "M", "L", "HIGH", "MEDIUM", "LOW"}
        ) else 4
        if index >= len(columns) or not re.fullmatch(r"H(?:igh)?|M(?:edium)?|L(?:ow)?", columns[index], re.I):
            raise ValueError("gaussian_oniom_cartesian_layer_missing")
        _check_xyz(columns[1:index])
        layers.append(columns[index][0].upper())
    if set(layers) != required:
        raise ValueError("gaussian_oniom_layer_model_mismatch")
    return {"layer_atom_counts": {key: layers.count(key) for key in sorted(required)}}


def audit_specialized(kind: str, text: str, routes: list[str]) -> dict:
    if len(routes) != 1:
        raise ValueError("gaussian_specialized_input_single_route_required")
    route = routes[0]
    blocks = re.split(r"\n[ \t]*\n(?:[ \t]*\n)*", text.replace("\r\n", "\n").strip())
    if kind == "qst_atom_order":
        return _check_qst(route, blocks)
    if len(blocks) < 3:
        raise ValueError("gaussian_state_or_geometry_missing")
    state, rows = _state_and_geometry(blocks[2])
    if kind == "counterpoise":
        return _check_counterpoise(route, state, rows)
    return _check_oniom(route, rows)
