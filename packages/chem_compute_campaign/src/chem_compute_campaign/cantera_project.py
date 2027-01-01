"""Closed, in-memory subset of Cantera's phase definitions.

https://cantera.org/3.2/yaml/phases.html allows references in elements, species,
adjacent-phases and reactions. Do not give Cantera the input path or raw YAML.
"""

import json
from hashlib import sha256

from pydantic import Field

from .kinetic_handoff import Input, Name


class ProjectMechanism(Input):
    """Single project-relative UTF-8 YAML, pinned to its original byte digest."""

    path: Name = Field(pattern=r"\.(yaml|yml)$")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


def _data(text):
    try:
        from ruamel.yaml import YAML
    except ImportError as exc:
        raise ValueError("cantera_project_yaml_requires_ruamel_yaml") from exc
    from ruamel.yaml.error import YAMLError
    from ruamel.yaml.events import CollectionEndEvent, CollectionStartEvent, DocumentStartEvent

    # Reject graph construction, non-default types and deep recursion before
    # constructing objects. The safe loader also rejects duplicate mapping keys.
    try:
        depth = 0
        for event in YAML(typ="safe", pure=True).parse(text):
            if getattr(event, "value", None) == "<<":
                raise ValueError("cantera_yaml_merge_keys_not_supported")
            if getattr(event, "anchor", None) or getattr(event, "tag", None):
                raise ValueError("cantera_yaml_tags_and_anchors_not_supported")
            if isinstance(event, DocumentStartEvent) and (event.tags or event.version):
                raise ValueError("cantera_yaml_directives_not_supported")
            if isinstance(event, CollectionStartEvent):
                depth += 1
                if depth > 32:
                    raise ValueError("cantera_yaml_nesting_limit")
            elif isinstance(event, CollectionEndEvent):
                depth -= 1
        return YAML(typ="safe", pure=True).load(text)
    except (YAMLError, RecursionError, OverflowError) as exc:
        raise ValueError("cantera_invalid_single_yaml_document") from exc


def _fields(row, keys):
    if not isinstance(row, dict) or set(row) - set(keys.split()):
        raise ValueError("cantera_unsupported_or_external_mechanism_field")


def _names(values):
    if not isinstance(values, list) or not values or not all(
        isinstance(v, str) and v and not set("/\\\x00").intersection(v) for v in values
    ):
        raise ValueError("cantera_requires_explicit_local_names")
    if len(values) != len(set(values)):
        raise ValueError("cantera_duplicate_local_names")
    return set(values)


def _local_model(doc, gas, surface):
    _fields(doc, "description generator cantera-version date input-files units phases species reactions")
    phases = doc.get("phases")
    if not isinstance(phases, list) or len(phases) != 2 or gas == surface:
        raise ValueError("cantera_requires_one_gas_and_one_surface")
    names = set()
    for phase in phases:
        _fields(phase, "name thermo elements species state adjacent-phases site-density kinetics "
                       "reactions skip-undeclared-elements")
        if phase.get("thermo") == "ideal-gas" and phase.get("name") == gas:
            if {"adjacent-phases", "site-density", "reactions", "kinetics"} & phase.keys():
                raise ValueError("cantera_fixed_gas_phase_only")
        elif phase.get("thermo") == "ideal-surface" and phase.get("name") == surface:
            if (phase.get("adjacent-phases") != [gas] or phase.get("kinetics") != "surface"
                    or phase.get("reactions", "all") not in ("all", "declared-species")):
                raise ValueError("cantera_requires_local_surface_reactions_and_gas")
        else:
            raise ValueError("cantera_project_phase_name_or_thermo_mismatch")
        _names(phase["elements"])
        local = _names(phase["species"])
        if names & local:
            raise ValueError("cantera_duplicate_local_species")
        names.update(local)
    species, reactions = doc.get("species"), doc.get("reactions")
    if not isinstance(species, list) or not isinstance(reactions, list) or not reactions:
        raise ValueError("cantera_local_species_and_reactions_required")
    for row in species:
        _fields(row, "name composition thermo sites note")
        if row["thermo"]["model"] not in ("NASA7", "NASA9", "constant-cp", "Shomate"):
            raise ValueError("cantera_unsupported_species_thermo")
    if _names([row["name"] for row in species]) != names:
        raise ValueError("cantera_local_species_inventory_mismatch")
    for row in reactions:
        _fields(row, "equation rate-constant sticking-coefficient coverage-dependencies "
                     "duplicate orders negative-A Motz-Wise note")
        if ("rate-constant" in row) == ("sticking-coefficient" in row):
            raise ValueError("cantera_one_builtin_surface_rate_required")
    # Drop inert generator metadata (including conversion-time input filenames).
    # A fresh JSON document removes YAML-specific syntax and parser ambiguities.
    return json.dumps({k: doc[k] for k in ("units", "phases", "species", "reactions") if k in doc},
                      allow_nan=False)


def project_yaml(config, read_mechanism):
    return checked_yaml(config.mechanism, config.gas_phase, config.surface_phase, read_mechanism)


def checked_yaml(source, gas_phase, surface_phase, read_mechanism):
    if read_mechanism is None:
        raise ValueError("cantera_project_file_reader_required")
    data = read_mechanism(source.path)
    if sha256(data).hexdigest() != source.sha256:
        raise ValueError("cantera_mechanism_sha256_mismatch")
    try:
        doc = _data(data.decode("utf-8-sig"))
        model = _local_model(doc, gas_phase, surface_phase)
        return model, len(doc["reactions"])
    except (TypeError, KeyError, IndexError, UnicodeError) as exc:
        raise ValueError("cantera_invalid_project_mechanism_data") from exc
