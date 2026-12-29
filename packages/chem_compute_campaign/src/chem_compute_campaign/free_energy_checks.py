"""Shared checks for assembling and replaying signed free-energy rows."""

import math
import re
from collections.abc import Iterable, Mapping
from fractions import Fraction
from functools import lru_cache

from chem_compute_core.energy_evidence import (
    energy_evidence_issue,
    energy_source_layers,
    same_evidence_value,
)


@lru_cache(maxsize=256)
def _counts(value: str) -> tuple[tuple[str, int], ...]:
    """Repeated slab and gas references share parsing, never a mutable result."""
    from ase.formula import Formula

    if (not value or "()" in value
            or any(not part or part.isdecimal() for part in value.split("+"))
            or re.search(r"(?<![0-9])0", value)):
        raise ValueError
    counts = Formula(value, strict=True).count()
    if not counts or "X" in counts or min(counts.values()) <= 0:
        raise ValueError
    return tuple(counts.items())


def formula_counts(value: object, issue: str) -> dict[str, int]:
    """Parse element counts, excluding empty ASE groups and dummy atoms."""
    if not isinstance(value, str):
        raise ValueError(issue)
    try:
        return dict(_counts(value))
    except (ValueError, RecursionError, OverflowError) as exc:
        raise ValueError(issue) from exc


def support_ratio(value: object) -> dict[str, int]:
    """Scale flat decimal occupancies exactly before checking the elements with ASE."""
    if isinstance(value, str) and "." in value:
        parts = re.findall(r"([A-Z][a-z]?)([0-9]+(?:\.[0-9]+)?)?", value)
        if "".join(symbol + n for symbol, n in parts) != value:
            raise ValueError("invalid_support_formula")
        amounts = [Fraction(n or "1") for _, n in parts]
        scale = math.lcm(*(n.denominator for n in amounts))
        value = "".join(f"{symbol}{n * scale}" for (symbol, _), n in zip(parts, amounts, strict=True))
    counts = formula_counts(value, "invalid_support_formula")
    divisor = math.gcd(*counts.values())
    return {element: n // divisor for element, n in counts.items()}


def support_composition(row: Mapping[str, object]) -> dict[str, int] | None:
    """Only a bare support's own formula describes the support without the adsorbate."""
    sources = row.get("static_sources")
    points = [row]
    support = None
    if isinstance(sources, Mapping):
        support = sources.get("support")
        points.extend(p for p in (support, sources.get("adsorbed")) if isinstance(p, Mapping))
    ratio = identity = None
    for point in points:
        for layer in energy_source_layers(point):
            if "support_id" in layer:
                label = layer["support_id"]
                if not isinstance(label, str) or not label.strip() or identity not in (None, label):
                    raise ValueError("site_support_mismatch")
                identity = label
            for key in (("support_formula", "formula") if point is support else ("support_formula",)):
                if key in layer:
                    current = support_ratio(layer[key])
                    if ratio is not None and current != ratio:
                        raise ValueError("site_support_formula_mismatch")
                    ratio = current
    return ratio


def check_static_series(rows: Iterable[Mapping[str, object]]) -> bool | None:
    """Reconcile individually checked points when their signed energies are combined."""
    shared: dict[tuple[str, object], dict[str, object]] = {}
    frames: dict[str, dict[str | None, tuple[str, object]]] = {}
    support_frames = set()
    complete = True
    for row in rows:
        sources = row.get("static_sources")
        if not isinstance(sources, dict):
            complete = False
            continue
        name = row["state_id"]
        for role, label, point in (
            ("adsorbed", name, sources["adsorbed"]),
            ("support", row["system_ref"], sources["support"]),
            *(("reference", ref, source) for ref, source in sources["references"].items()),
        ):
            digest, frame = point["artifact_sha256"], point.get("frame_id")
            roles = frames.setdefault(digest, {})
            key = (role, label)
            if roles.setdefault(frame, key) != key or (None in roles and len(roles) > 1):
                raise ValueError(f"site_static_frame_reused:{name}")
            if role == "support":
                support_frames.add((digest, frame))
            if role == "adsorbed":
                continue
            prior = shared.setdefault(key, {})
            for layer in energy_source_layers(point):
                for field in ("energy_ev", "energy_reference", "energy_kind", "method_version",
                              "geometry_hash", "settings", "atom_order", "constraints"):
                    if field in layer and not same_evidence_value(prior.setdefault(field, layer[field]), layer[field]):
                        raise ValueError(f"site_static_source_mismatch:{role}:{label}:{name}")
    return len(support_frames) == 1 if complete and support_frames else None


def signed_energy_kind(row: Mapping[str, object]) -> str | None:
    """Resolve explicit labels on the selected signed quantity, excluding raw static points."""
    kind = None
    for layer in energy_source_layers(row):
        if "energy_kind" not in layer:
            continue
        label = layer["energy_kind"]
        if not isinstance(label, str) or label not in ("electronic", "gibbs"):
            raise ValueError("invalid_state_energy_kind")
        if kind is not None and kind != label:
            raise ValueError("periodic_energy_source_mismatch:energy_kind")
        kind = label
    return kind


def check_energy_context(rows: Iterable[Mapping[str, object]], *, require_gibbs: bool = True) -> None:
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

    static = []
    for row in rows:
        if require_gibbs and signed_energy_kind(row) == "electronic":
            raise ValueError("free_energy_requires_gibbs_basis")
        check_source(row)
        sources = row.get("static_sources")
        if isinstance(sources, dict) and isinstance(sources.get("adsorbed"), dict):
            static.append(row)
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
        ratio = support_composition(row)
        if ratio is not None:
            for pool in pools:
                if seen.setdefault(("support_formula", pool), ratio) != ratio:
                    raise ValueError("reaction_reference_mismatch:support_formula")
            for field in ("support_id", "system_ref"):
                identity = row.get(field)
                if isinstance(identity, str) and seen.setdefault((field + "_formula", identity), ratio) != ratio:
                    raise ValueError("reaction_reference_mismatch:support_formula")
        for field in ("support_id", "system_ref"):
            if field in row:
                for pool in pools:
                    check(field, row[field], pool)
    if require_gibbs and len(static) > 1:
        check_static_series(static)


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


def check_elements(
    name: str, formula: object, formulas: object, coefficients: object, *, replay: bool = False,
) -> None:
    if not isinstance(formulas, dict):
        raise ValueError(f"target_reference_formulas_invalid:{name}")
    if not isinstance(coefficients, dict) or not coefficients:
        raise ValueError(f"target_reference_stoichiometry_invalid:{name}")
    balance: dict[str, Fraction] = {}
    terms = [(formula, 1)]
    for ref, coefficient in coefficients.items():
        if (not isinstance(ref, str) or not ref.strip()
                or (replay and type(coefficient) not in (int, float))):
            raise ValueError(f"target_reference_stoichiometry_invalid:{name}")
        terms.append((formulas.get(ref, ref), coefficient))
    for species, coefficient in terms:
        counts = formula_counts(species, f"target_formula_invalid:{name}")
        amount = Fraction(str(coefficient))
        for element, count in counts.items():
            balance[element] = balance.get(element, Fraction(0)) + amount * count
    # Creation uses signed rationals, but JSON receipts carry rounded floats (e.g. 1/3).
    tolerance = 1e-12 if replay else 0
    if any(abs(value) > tolerance for value in balance.values()):
        raise ValueError(f"target_atom_balance_mismatch:{name}")
