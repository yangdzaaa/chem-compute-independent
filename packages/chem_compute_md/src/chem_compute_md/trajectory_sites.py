"""Resolve atom groups against the same topology used to read each trajectory."""

from __future__ import annotations

import hashlib
from collections import Counter
from typing import Any

import numpy as np
from chem_compute_core.runtime_support import JsonDict


def _site(index: int, top: Any, symbols: list[str] | None) -> tuple[str | None, str, str | None]:
    if top is None:
        if symbols is None:
            raise ValueError("missing ordered atom symbols")
        return None, symbols[index], symbols[index]
    atom = top.atom(index)
    symbol = symbols[index] if symbols else atom.element.symbol if atom.element else None
    return atom.residue.name, atom.name, symbol


def xdr_elements(
    top: Any, declared: list[str] | None, water_request: JsonDict | None, digest: str | None
) -> tuple[list[Any] | None, str]:
    """Do not infer chemistry from an ambiguous coordinate label such as GRO NA."""
    from ase.data import atomic_numbers

    requested = (water_request or {}).get("symbols")
    if requested is not None:
        if declared is not None and declared != requested:
            raise ValueError("topology_symbols conflict with nearest_water symbols")
        declared = requested
    if declared is not None:
        if len(declared) != top.n_atoms or not all(atomic_numbers.get(s) for s in declared):
            raise ValueError("topology_symbols must cover every atom with a physical element")
        if not digest:
            return declared, "caller_declared"
    if digest:
        symbols: list[Any] = declared or [a.element.symbol if a.element else None for a in top.atoms]
        numbers = bytes(atomic_numbers.get(symbol, 0) for symbol in symbols)
        if 0 not in numbers and hashlib.sha256(numbers).hexdigest() == digest:
            return symbols, "verified_openmm"
        if declared is not None:
            raise ValueError("declared elements conflict with OpenMM TOP atomic numbers")
        # A digest alone cannot recover a missing element assignment.
        return [None] * top.n_atoms, "unresolved_openmm_elements"
    return None, "parsed_unverified"


def resolve_groups(options: JsonDict, top: Any, symbols: list[str] | None = None) -> None:
    """Resolve exact topology labels once per replica, before pair work or resume hashing."""
    if "rdf_sites" in options:
        field, names = "rdf_sites", ("reference", "neighbors")
    elif "msd_directional" in options:
        field, names = "msd_directional", ("mobile_atoms", "drift_atoms")
    else:
        return
    selection = options[field].copy()
    atoms = top.n_atoms if top is not None else len(symbols or [])
    if symbols is not None and len(symbols) != atoms:
        raise ValueError("topology_symbols must match atom count")
    for key in names:
        query = selection.get(key)
        if not isinstance(query, dict):
            continue
        if (
            not ("element" in query or "atom_name" in query)
            or set(query) - {"element", "atom_name", "residue_name", "expected_count"}
            or (top is None and ("atom_name" in query or "residue_name" in query))
        ):
            raise ValueError(
                "RDF/MSD selection requires atom_name or element; AIMD and embedded LAMMPS support element only"
            )
        matches = []
        for i in range(atoms):
            residue, name, element = _site(i, top, symbols)
            if residue != query.get("residue_name", residue) or name != query.get(
                "atom_name", name
            ):
                continue
            if "element" in query and not element:
                raise ValueError("unknown topology element; select atoms by name or indices")
            if element == query.get("element", element):
                matches.append(i)
        if not matches or query.get("expected_count", len(matches)) != len(matches):
            label = "RDF" if field == "rdf_sites" else "MSD"
            raise ValueError(
                f"{label} {key} matched {len(matches)} sites; check topology labels and expected_count"
            )
        selection[key] = matches
    options[field] = selection


def describe_groups(record: JsonDict, selection: JsonDict, response: str) -> None:
    """Abbreviate selector results only after archiving and calculating all correlations."""
    for key, field in (
        ("reference", "reference"),
        ("neighbors", "neighbors"),
        ("mobile_atoms", "mobile_atom_indices"),
        ("drift_atoms", "drift_reference_atom_indices"),
    ):
        if not isinstance(selection.get(key), dict):
            continue
        owner = record.get("directional", record) if key == "drift_atoms" else record
        sites = owner.get(field)
        if not sites:
            continue
        info = dict(
            selector=selection[key],
            matched_count=len(sites),
            first_indices=sites[:8],
            zero_based_indices_sha256=hashlib.sha256(np.asarray(sites, dtype="<i8")).hexdigest(),
        )
        if "element_source" in record:
            info["element_source"] = record["element_source"]
        if response == "compact" or (response == "auto" and len(sites) > 128):
            owner.pop(field)
            info["indices_omitted"] = True
            if key in ("reference", "neighbors") and "lammps_ids" in record:
                info["first_lammps_ids"] = record["lammps_ids"].pop(key)[:8]
            if key == "mobile_atoms" and "lammps_ids" in record:
                info["first_lammps_ids"] = record.pop("lammps_ids")[:8]
        record.setdefault("resolved_groups", {})[key] = info


def describe_comparison(motion: JsonDict, selection: JsonDict, response: str) -> None:
    for row in [motion, *motion.get("replicas", [])]:
        describe_groups(row, selection, response)


def site_summary(indices: list[int], top: Any, symbols: list[str] | None = None) -> list[JsonDict]:
    """Use the selected topology or the ordered symbols checked by a native reader."""
    sites = Counter(_site(index, top, symbols) for index in indices)
    return [
        dict(residue_name=residue, atom_name=name, element=element, count=count)
        for (residue, name, element), count in sites.items()
    ]
