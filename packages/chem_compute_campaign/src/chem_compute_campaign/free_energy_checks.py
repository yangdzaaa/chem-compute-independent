"""Shared checks for assembling and replaying signed free-energy rows."""

from fractions import Fraction


def _endpoint_bonds(endpoint, name):
    if (not isinstance(endpoint, dict) or not isinstance(endpoint.get("bonds"), list)
            or not isinstance(endpoint.get("incomplete", []), list)
            or "bonds" in endpoint.get("incomplete", [])):
        raise ValueError(f"target_connectivity_unverified:{name}")
    bonds = set()
    for edge in endpoint["bonds"]:
        if (not isinstance(edge, (list, tuple)) or len(edge) != 2
                or any(type(i) is not int or i < 0 for i in edge) or edge[0] == edge[1]):
            raise ValueError(f"target_connectivity_unverified:{name}")
        bonds.add(tuple(sorted(edge)))
    return bonds


def check_trajectory(health, name):
    if (not isinstance(health, dict) or health.get("identity") != "graph_preserved"
            or health.get("retain_original_label") is not True):
        raise ValueError(f"target_species_not_confirmed:{name}")
    if (health.get("endpoint_graph_matches_initial", True) is not True
            or health.get("endpoint_has_more_fragments", False) is not False
            or _endpoint_bonds(health.get("initial"), name) != _endpoint_bonds(health.get("final"), name)):
        raise ValueError(f"target_connectivity_changed:{name}")


def check_elements(name, formula, formulas, coefficients, *, replay=False):
    from ase.formula import Formula

    if not isinstance(formulas, dict):
        raise ValueError(f"target_reference_formulas_invalid:{name}")
    balance = {}
    terms = [(formula, 1)]
    for ref, coefficient in coefficients.items():
        terms.append((formulas.get(ref, ref), coefficient))
    for species, coefficient in terms:
        if not isinstance(species, str) or not species.strip():
            raise ValueError(f"target_formula_invalid:{name}")
        counts = Formula(species, strict=True).count()
        if not counts or min(counts.values()) <= 0:
            raise ValueError(f"target_formula_invalid:{name}")
        amount = Fraction(str(coefficient))
        for element, count in counts.items():
            balance[element] = balance.get(element, 0) + amount * count
    # Creation uses signed rationals, but JSON receipts carry rounded floats (e.g. 1/3).
    tolerance = 1e-12 if replay else 0
    if any(abs(value) > tolerance for value in balance.values()):
        raise ValueError(f"target_atom_balance_mismatch:{name}")
