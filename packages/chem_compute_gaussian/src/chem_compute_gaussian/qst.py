"""QST multiple geometries share one route and one atom order."""

import math
import re

from ase.data import atomic_numbers

OPTIMIZATION = re.compile(r"(?<![\w/])opt\b\s*=?\s*(?:\(([^()]*)\)|([\w-]+))?", re.I)


def mapped_sections(
    kind: str, reactant: str, sections: list[str], maps: list[list[int]] | None,
    charge: int, multiplicity: int, route: str,
) -> list[str]:
    from .toolkit import route_keywords, uses_checkpoint_geometry

    n = int(kind[-1])
    if len(sections) != n - 1 or not maps or len(maps) != n - 1:
        raise ValueError("qst_requires_product_then_optional_guess_and_explicit_maps")
    optimizations = OPTIMIZATION.findall(route_keywords(route))
    if len(optimizations) != 1:
        raise ValueError("qst_route_requires_matching_cartesian_optimization")
    options = re.findall(r"[\w-]+", "".join(optimizations[0]).lower())
    if (
        options.count(kind) != 1
        or ("qst3" if kind == "qst2" else "qst2") in options
        or {"ts", "restart", "modredundant"}.intersection(options)
        or uses_checkpoint_geometry(route)
    ):
        raise ValueError("qst_route_requires_matching_cartesian_optimization")

    def parse(text: str) -> tuple[list[int], list[str]]:
        lines = text.splitlines()
        elements = []
        for line in lines:
            fields = line.split()
            if (
                len(fields) != 4
                or fields[0] not in atomic_numbers
                or not atomic_numbers[fields[0]]
                or not all(math.isfinite(float(v)) for v in fields[1:])
            ):
                raise ValueError("qst_requires_cartesian_element_rows")
            elements.append(atomic_numbers[fields[0]])
        return elements, lines

    z, _ = parse(reactant)
    if type(charge) is not int or type(multiplicity) is not int:
        raise ValueError("qst_electronic_state_incompatible")
    electrons = sum(z) - charge
    if not 1 <= multiplicity <= electrons + 1 or (electrons - multiplicity + 1) % 2:
        raise ValueError("qst_electronic_state_incompatible")
    result = [reactant]
    for block, order in zip(sections, maps, strict=True):
        atoms, lines = parse(block)
        if (
            len(atoms) != len(z)
            or any(type(i) is not int for i in order)
            or sorted(order) != list(range(len(z)))
            or [atoms[i] for i in order] != z
        ):
            raise ValueError("qst_atom_map_mismatch")
        result.append("\n".join(lines[i] for i in order))
    return result
