"""Shared checks for assembling and replaying signed free-energy rows."""

from collections.abc import Iterable, Mapping
from fractions import Fraction

from chem_compute_core.energy_evidence import energy_evidence_issue, energy_source_layers


def check_energy_context(rows: Iterable[Mapping[str, object]]) -> None:
    """Do not combine conflicting explicit reference scales or identities for one site pool."""
    seen: dict[tuple[str, str], object] = {}

    def check(field: str, value: object, pool: str = "") -> None:
        if (not isinstance(value, str) or not value.strip()
                or seen.setdefault((field, pool), value) != value):
            raise ValueError(f"reaction_reference_mismatch:{field}")

    def check_source(source: object) -> None:
        if isinstance(source, Mapping):
            for layer in energy_source_layers(source):
                for field in ("energy_reference", "method_version"):
                    if field in layer:
                        check(field, layer[field])

    for row in rows:
        check_source(row)
        sources = row.get("static_sources")
        if isinstance(sources, dict) and isinstance(sources.get("adsorbed"), dict):
            check_source(sources["adsorbed"])
            check_source(sources.get("support"))
            references = sources.get("references")
            if isinstance(references, Mapping):
                for point in references.values():
                    check_source(point)
            check("static_energy_kind", sources["adsorbed"].get("energy_kind"))
        sites = row.get("sites")
        pools = set(sites) if isinstance(sites, dict) else set()
        site = row.get("site")
        if isinstance(site, str):
            pools.add(site.strip())
        for field in ("support_id", "system_ref"):
            if field in row:
                for pool in pools:
                    check(field, row[field], pool)


def _endpoint_bonds(endpoint: object, name: str) -> set[tuple[int, int]]:
    if (not isinstance(endpoint, dict) or not isinstance(endpoint.get("bonds"), list)
            or energy_evidence_issue(endpoint) is not None
            or not isinstance(endpoint.get("incomplete", []), list)
            or "bonds" in endpoint.get("incomplete", [])):
        raise ValueError(f"target_connectivity_unverified:{name}")
    bonds: set[tuple[int, int]] = set()
    for edge in endpoint["bonds"]:
        if (not isinstance(edge, (list, tuple)) or len(edge) != 2
                or any(type(i) is not int or i < 0 for i in edge) or edge[0] == edge[1]):
            raise ValueError(f"target_connectivity_unverified:{name}")
        a, b = sorted(edge)
        bonds.add((a, b))
    return bonds


def check_trajectory(health: object, name: str) -> None:
    if (not isinstance(health, dict) or health.get("identity") != "graph_preserved"
            or energy_evidence_issue(health) is not None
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
