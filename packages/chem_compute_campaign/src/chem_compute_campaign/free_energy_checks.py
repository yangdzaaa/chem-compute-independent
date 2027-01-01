"""Shared checks for assembling and replaying signed free-energy rows."""

import math
import re
from collections.abc import Iterable, Mapping
from fractions import Fraction
from functools import lru_cache
from typing import Any

from chem_compute_core.energy_evidence import (
    energy_evidence_issue,
    energy_source_layers,
    same_evidence_value,
    species_metric_issue,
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


def reference_ledger(
    row: Mapping[str, object], points: dict[str, dict[str, Any]], coefficients: Mapping[str, float],
) -> dict[str, dict[str, Any]]:
    """Signed per-reference G°-E, not a total G or an extra correction per adsorbate."""
    if not any("thermal_correction" in point for point in points.values()):
        return {}
    from .bridge_thermochemistry import EV_TO_KJ_MOL

    if signed_energy_kind(row) == "electronic":
        raise ValueError("reference_correction_requires_gibbs_basis")
    fields = {"kind", "value", "unit", "temperature_k", "reference_state", "formula",
              "standard_state", "evidence_ref"}
    ledger = {}
    for name, point in points.items():
        term = point.get("thermal_correction")
        issue = f"reference_correction_missing_or_incompatible:{name}"
        if (
            not isinstance(term, dict) or set(term) - {"standard_pressure_bar"} != fields
            or ("standard_pressure_bar" in term and (
                type(term["standard_pressure_bar"]) not in (int, float)
                or not math.isfinite(term["standard_pressure_bar"]) or term["standard_pressure_bar"] <= 0
            ))
            or term["kind"] != "standard_gibbs_minus_electronic"
            or term["unit"] not in ("eV", "kJ/mol")
            or type(term["value"]) not in (int, float) or not math.isfinite(term["value"])
            or type(term["temperature_k"]) not in (int, float)
            or term["temperature_k"] != row.get("temperature_k")
            or term["reference_state"] != row.get("reference_state")
            or any(not isinstance(term[k], str) or not term[k].strip()
                   for k in ("reference_state", "standard_state", "evidence_ref"))
            or formula_counts(term["formula"], issue) != formula_counts(point.get("formula"), issue)
        ):
            raise ValueError(issue)
        factor = coefficients[name]
        value = term["value"] / (EV_TO_KJ_MOL if term["unit"] == "kJ/mol" else 1)
        ledger[name] = dict(source=term, coefficient=factor, per_reference_ev=value,
                            signed_ev=factor * value, artifact_sha256=point["artifact_sha256"])
    return ledger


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
            if role == "reference" and "thermal_correction" in point:
                term = point["thermal_correction"]
                if not same_evidence_value(prior.setdefault("thermal_correction", term), term):
                    raise ValueError(f"reference_correction_source_mismatch:{label}")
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
            for layer in reaction_source_layers(source):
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
        # Compare explicit surface Gibbs conventions within a site pool, not
        # across different phases or against individual gas thermal corrections.
        if require_gibbs and "standard_state" in row:
            for pool in pools:
                check("standard_state", row["standard_state"], pool)
        ratio = support_composition(row)
        if ratio is not None:
            for pool in pools:
                if seen.setdefault(("support_formula", pool), ratio) != ratio:
                    raise ValueError("reaction_reference_mismatch:support_formula")
        # The selected source may be the only place a slab identity is recorded.
        # Compare it within its site pool, not against gas or unrelated pools.
        for layer in reaction_source_layers(row):
            for field in ("support_id", "system_ref"):
                if field not in layer:
                    continue
                identity = layer[field]
                for pool in pools:
                    check(field, identity, pool)
                if (ratio is not None and isinstance(identity, str)
                        and seen.setdefault((field + "_formula", identity), ratio) != ratio):
                    raise ValueError("reaction_reference_mismatch:support_formula")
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


def _mapped_graph_issue(initial: dict[str, object], final: dict[str, object], before: set[tuple[int, int]],
                        after: set[tuple[int, int]]) -> str | None:
    """Use the IRC convention only for complete, zero-based, explicitly ordered graphs."""
    from ase.data import chemical_symbols
    from chem_compute_core.molecular_irc import species_changes

    mapped: list[list[int]] = []
    for endpoint, bonds in ((initial, before), (final, after)):
        numbers = endpoint.get("atomic_numbers")
        if (not isinstance(numbers, list)
                or any(type(n) is not int or not 0 < n < len(chemical_symbols) for n in numbers)
                or any(j >= len(numbers) for _, j in bonds)):
            return "target_atom_mapping_unverified"
        mapped.append(numbers)
    numbers, observed = mapped
    if not numbers:
        return "target_atom_mapping_unverified"
    changes = species_changes(numbers, list(map(list, before)), observed, list(map(list, after)))
    status = changes["status"]
    if status == "same_connectivity":
        return None
    missing = changes.get("missing_atoms")
    if isinstance(missing, dict) and missing.get("H"):
        return "target_missing_hydrogen"
    if status == "water_formed":
        return "target_water_formed"
    if status == "attachment_changed":
        moved = {i for edge in before - after for i in edge} & {i for edge in after - before for i in edge}
        if any(numbers[i] == 1 for i in moved):
            return "target_hydrogen_transfer"
    return f"target_{status}"


def check_trajectory(health: object, name: str) -> None:
    if not isinstance(health, dict) or energy_evidence_issue(health) is not None:
        raise ValueError(f"target_species_not_confirmed:{name}")
    initial, final = health.get("initial"), health.get("final")
    if not isinstance(initial, dict) or not isinstance(final, dict):
        raise ValueError(f"target_species_not_confirmed:{name}")
    before, after = _endpoint_bonds(initial, name), _endpoint_bonds(final, name)
    if ("atomic_numbers" in initial or "atomic_numbers" in final) and (
        issue := _mapped_graph_issue(initial, final, before, after)
    ):
        raise ValueError(f"{issue}:{name}")
    if (health.get("identity") != "graph_preserved" or health.get("retain_original_label") is not True
            or final.get("short")):
        raise ValueError(f"target_species_not_confirmed:{name}")
    if (health.get("endpoint_graph_matches_initial", True) is not True
            or health.get("endpoint_has_more_fragments", False) is not False
            or before != after):
        raise ValueError(f"target_connectivity_changed:{name}")
    events = health.get("events", [])
    if not isinstance(events, list):
        raise ValueError(f"target_connectivity_unverified:{name}")
    for event in events:
        if (not isinstance(event, dict) or not isinstance(event.get("changes"), list)
                or not all(isinstance(change, str) for change in event["changes"])):
            raise ValueError(f"target_connectivity_unverified:{name}")
        changes = event["changes"]
        if "possible_proton_transfer" in changes:
            raise ValueError(f"target_possible_proton_transfer:{name}")
        if (event.get("broken") or event.get("formed")
                or {"bond_evidence_gap", "dissociation", "connectivity_change", "recombination"}.intersection(changes)):
            raise ValueError(f"target_connectivity_changed:{name}")


def reaction_source_layers(row: Mapping[str, object]) -> list[Mapping[str, object]]:
    """Include the selected static summary, never sibling candidates or earlier attempts."""
    layers = energy_source_layers(row)
    for source in layers:
        for field in ("summary", "selected_frame"):
            selected = source.get(field)
            if isinstance(selected, Mapping):
                for child in energy_source_layers(selected):
                    if not any(child is item for item in layers):
                        layers.append(child)
    return layers


# Explicit negative results of molecular_irc.species_changes and the
# molecular frame review. Equal atom counts do not imply unchanged bonds.
_CHANGED_SPECIES = {
    "composition_changed", "atom_order_changed", "water_formed", "dissociated",
    "attachment_changed", "connectivity_changed", "proton_transfer_suspected",
    "mapping_unverified", "unverified",
}


def reaction_identity_issue(row: Mapping[str, object]) -> str | None:
    """A reusable energy must still describe its selected species and declared site."""
    name = str(row.get("state_id") or row.get("label") or "source")
    surface_bound = bool(row.get("sites") or row.get("site"))
    for source in reaction_source_layers(row):
        # A conformer screen describes connectivity, not reaction membership.
        # Inspect the selected record only, never unrelated frames or attempts.
        for evidence in (source, source.get("identity_review"), source.get("species_screen")):
            if isinstance(evidence, Mapping) and (
                evidence.get("target_graph_eligible", True) is not True
                or evidence.get("excluded_from_target", False) is not False
                or evidence.get("reaction_balance") == "not_assessed"
                or evidence.get("balanced", True) is not True
                or evidence.get("species_preserved", True) is not True
                or str(evidence.get("status", "")).strip().lower() in _CHANGED_SPECIES
                or evidence.get("missing_atoms") or evidence.get("extra_atoms")
                or evidence.get("hydrogen_transfers")
            ):
                return "target_reaction_identity_unverified"
        for selected in (source.get("summary"), source.get("selected_frame")):
            if isinstance(selected, Mapping) and (issue := species_metric_issue(selected)):
                return issue
        # A selected frame can carry its own convergence record. A positive
        # graph comparison is not an energy status; still check its other fields.
        frame = source.get("selected_frame")
        if isinstance(frame, Mapping):
            if frame.get("status") == "same_connectivity":
                frame = {k: v for k, v in frame.items() if k != "status"}
            if issue := energy_evidence_issue(frame, allow_dissociation=True):
                return issue
        states = {str(source.get(key, "")).strip().lower() for key in ("state", "status")}
        if (source.get("acceptance_withdrawn", False) is not False
                or states.intersection({"withdrawn", "retracted", "revoked"})):
            return "reference_acceptance_withdrawn"
        if states.intersection({"stale", "expired"}):
            return "reference_not_current"
        if (source.get("integrity_passed", True) is not True
                or ("artifact_sha256" in source and "observed_sha256" in source
                    and source["artifact_sha256"] != source["observed_sha256"])):
            return "reference_integrity_failed"
        if source.get("accepted", True) is not True:
            return "reference_not_accepted"
        if source.get("identity_retained", True) is not True and row.get("intact_target") is not False:
            return "target_species_not_confirmed"
        if "trajectory" in source:
            health = source["trajectory"]
            try:
                check_trajectory(health, name)
            except ValueError as exc:
                return str(exc)
            if isinstance(health, dict):
                final = health["final"]
                if surface_bound and (health.get("endpoint_contact_state") == "no_contact"
                                      or (final.get("contacts") == [] and not final.get("incomplete"))):
                    return "target_surface_contact_lost"
                if "site" in row and "site" in final and not same_evidence_value(row["site"], final["site"]):
                    return "target_site_mismatch"
        if surface_bound and source.get("endpoint_contact_state") == "no_contact":
            return "target_surface_contact_lost"
        for key in ("net_formula", "charge", "sites", "site", "multiplicity", "frame_sha256"):
            if key in row and key in source and not same_evidence_value(row[key], source[key]):
                return f"target_identity_mismatch:{key}"
    return None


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
