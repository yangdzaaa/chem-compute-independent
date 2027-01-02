"""Explicit standalone candidate serialization with loss and readback checks."""

from __future__ import annotations

import copy
import io
import json
import re
from collections.abc import Mapping, Sequence
from hashlib import sha256
from typing import Any, cast

from chem_compute_core.project_constraints import (
    apply_geometry_constraints,
    constraints_from_ase,
    target_constraints,
)
from chem_compute_core.project_scientific import (
    ProjectScientificAdapter,
    ScientificEditError,
    checked_geometry,
    same_geometry,
    source_site_ids,
    structure_capabilities,
    structure_dto,
)
from chem_compute_core.project_structure_candidates import _check_source, geometry_from_source
from chem_compute_core.project_structure_declarations import XYZ_STATE_FIELDS, ase_state_info
from chem_compute_core.project_structure_io import (
    XYZ_RESULT_KEYS,
    is_potential_label_column,
    is_site_charge_column,
    particle_properties,
    potential_columns,
)


def select_mlip_frame(trajectory: Any, structure_sha256: str) -> int:
    """Match the ABC arm C ordered geometry and direct active-mask digest before POSCAR grouping."""
    found = None
    for index, atoms in enumerate(trajectory):
        active = [[True] * 3 for _ in atoms]
        constraints = constraints_from_ase(atoms, [str(i) for i in range(len(atoms))])
        if any(c["basis"] != "fractional" and not all(c["mask"]) for c in constraints):
            # ABC cannot represent partially fixed Cartesian axes by a direct mask.
            continue
        for constraint in constraints:
            active[int(constraint["site_id"])] = [not fixed for fixed in constraint["mask"]]
        geometry = dict(
            species=atoms.get_chemical_symbols(), positions_angstrom=atoms.positions.tolist(),
            cell_angstrom=atoms.cell.tolist(), pbc=atoms.pbc.tolist(),
        )
        frame = dict(geometry=geometry, active_mask=active)
        if sha256(json.dumps(frame, sort_keys=True, allow_nan=False).encode()).hexdigest() == structure_sha256:
            if found is not None:
                raise ValueError("mlip_frame_ambiguous")
            found = index
    if found is None:
        raise ValueError("mlip_frame_not_found")
    return found


def order_for_poscar(atoms: Any, *, group_by_element: bool | None = None) -> tuple[Any, dict[str, Any]]:
    """Report the actual POSCAR blocks and both permutations for coordinate-only sources."""
    from itertools import groupby

    import numpy as np

    symbols = atoms.get_chemical_symbols()
    order = list(range(len(symbols)))
    columns = potential_columns(atoms)
    labels = next(iter(columns.values()), [])
    split = False
    if labels:
        first: dict[str, str] = {}
        for symbol, label in zip(symbols, labels, strict=True):
            match = re.fullmatch(r"([A-Z][a-z]?)(?:[0-9]+|[_.][A-Za-z0-9_.-]+)?", label)
            if not match:
                raise ValueError("invalid_site_potential_label")
            if match[1] != symbol:
                raise ValueError("site_potential_element_mismatch")
            if first.setdefault(symbol, label) != label:
                split = True
        if split and group_by_element:
            raise ValueError("element_grouping_would_merge_distinct_potentials")
        if split and any(symbols[i] == symbols[i - 1] and labels[i] != labels[i - 1] for i in order[1:]):
            raise ValueError("distinct_potentials_in_one_poscar_block")
    if not split and group_by_element is not False:
        groups: dict[str, list[int]] = {}
        for i, symbol in enumerate(symbols):
            groups.setdefault(symbol, []).append(i)
        order = [i for rows in groups.values() for i in rows]
    blocks = [(s, sum(1 for _ in block)) for s, block in groupby(symbols[i] for i in order)]
    inverse = np.argsort(order).tolist()
    mapping = {
        "output_to_source": order,
        "source_to_output": inverse,
        "potcar_order": [s for s, _ in blocks],
        "counts": [count for _, count in blocks],
        "source_pbc": atoms.pbc.tolist(),
        "output_pbc": [True] * 3,
        "requires_potential_and_incar_review": True,
    }
    if labels:
        mapping.update(
            potential_label_columns=list(columns),
            output_potcar_labels=[labels[i] for i in order],
            potcar_labels=[labels[i] for j, i in enumerate(order)
                           if j == 0 or symbols[order[j - 1]] != symbols[i]],
            requires_per_block_potential_assignment=split,
            element_only_potential_mapping_compatible=not split,
        )
    _map_particle_properties(mapping, atoms.arrays, order)
    ordered = atoms[order]
    if len(ordered.constraints) != len(atoms.constraints):
        raise ValueError("constraint_mapping_changed")
    ordered.set_pbc(True)
    return ordered, mapping


def _map_particle_properties(
    mapping: dict[str, Any], properties: Mapping[str, Any], order: list[int]
) -> None:
    columns = particle_properties(properties, len(order))
    for field, key in (
        ("atom_id", "output_atom_ids"),
        ("id", "output_ids"),
        ("source_index", "output_source_indices"),
    ):
        if field in columns:
            mapping[key] = [columns[field][i] for i in order]


def _check_retained_particles(original: Mapping[str, Any], proposed: Mapping[str, Any]) -> None:
    """A row permutation is legitimate only when labels follow retained site IDs."""
    try:
        columns = particle_properties(proposed["site_properties"], len(proposed["site_ids"]))
        old = particle_properties(original["site_properties"], len(original["site_ids"]))
    except ValueError as exc:
        raise ScientificEditError(str(exc)) from exc
    charges = [name for name in original["site_properties"] if is_site_charge_column(name)]
    potentials = [
        name for name, values in original["site_properties"].items()
        if is_potential_label_column(name, values)
    ]
    if not old and not charges and not potentials:
        return
    indices = {site: i for i, site in enumerate(original["site_ids"])}
    for i, site in enumerate(proposed["site_ids"]):
        if site not in indices:
            continue
        if any(
            key not in columns or columns[key][i] != values[indices[site]]
            for key, values in old.items()
        ):
            raise ScientificEditError("candidate_particle_mapping_changed")
        if any(
            key not in proposed["site_properties"]
            or proposed["site_properties"][key][i] != original["site_properties"][key][indices[site]]
            for key in potentials
        ):
            raise ScientificEditError("candidate_site_potential_mapping_changed")
        if any(
            key not in proposed["site_properties"]
            or (
                indices[site] != i
                and proposed["site_properties"][key][i]
                != original["site_properties"][key][indices[site]]
            )
            for key in charges
        ):
            raise ScientificEditError("candidate_local_charge_mapping_changed")


def serialize_structure_candidate(
    source: Mapping[str, Any],
    geometry: Mapping[str, Any],
    target_format: str,
    *,
    acknowledged_losses: Sequence[str] = (),
    source_content: bytes | None = None,
    engine: str | None = None,
    require_ack: bool = True,
    adapter: ProjectScientificAdapter | None = None,
) -> dict[str, Any]:
    import numpy as np
    from ase import Atoms
    from ase.io import write

    format = {"poscar": "vasp", "gjf": "gaussian-input", "com": "gaussian-input"}.get(
        target_format.lower(), target_format.lower()
    )
    # A native GRO edit keeps the original atom-name/residue container and
    # source sites. It needs no chemical inference; generic conversion does.
    _check_source(source, allow_unverified_gro_coordinates=format == "gro")
    proposed = checked_geometry(geometry)
    original = geometry_from_source(source)
    if "constraints" not in proposed:
        retained = set(proposed["site_ids"])
        proposed["constraints"] = [
            copy.deepcopy(item) for item in original["constraints"] if item["site_id"] in retained
        ]
    if "site_properties" not in proposed:
        if proposed["site_ids"] != original["site_ids"] and original["site_properties"]:
            raise ScientificEditError("candidate_site_properties_require_explicit_mapping")
        proposed["site_properties"] = copy.deepcopy(original["site_properties"])
    if source["format"] in {"xyz", "extxyz"}:
        _check_retained_particles(original, proposed)
    if format not in {"xyz", "extxyz", "vasp", "cif", "gaussian-input", "gro"}:
        raise ScientificEditError("candidate_target_format_not_supported")
    if source_content is not None and sha256(source_content).hexdigest() != source["source_sha256"]:
        raise ScientificEditError("candidate_source_hash_mismatch")
    if format in {"gaussian-input", "gro"}:
        if source["format"] != format or source_content is None or adapter is None:
            raise ScientificEditError("candidate_original_container_adapter_required")
        content = adapter.write_structure(source["path"], source_content, proposed)
        dto = adapter.read_structure(source["path"], content)
        return {
            "content": content,
            "structure": dto,
            "conversion_losses": [],
            "requires_regeneration": ["input_bundle_check"]
            + (["tpr_recompile"] if format == "gro" else []),
            "losses_acknowledged": True,
            "source_sha256": source["source_sha256"],
        }

    losses, regeneration = _source_losses(source, proposed)
    expected = copy.deepcopy(proposed)
    mapping = None
    if format == "xyz":
        if np.any(expected["cell"]) or any(expected["pbc"]):
            losses.append("cell_and_periodic_boundary_metadata_removed")
        expected["cell"] = [[0.0] * 3 for _ in range(3)]
        expected["pbc"] = [False] * 3
    elif format in {"vasp", "cif"}:
        if abs(float(np.linalg.det(expected["cell"]))) < 1e-12:
            raise ScientificEditError("candidate_target_requires_explicit_full_rank_cell")
        if expected["pbc"] != [True, True, True]:
            losses.append("target_imposes_three_periodic_directions")
            expected["pbc"] = [True, True, True]
    expected["constraints"], constraint_losses = target_constraints(expected, format)
    losses.extend(constraint_losses)
    state = _retained_xyz_state(source, expected, format)
    info = (source.get("metadata") or {}).get("info") or {}
    if info and (
        not state
        or not isinstance(info, Mapping)
        or any(key.casefold() not in XYZ_STATE_FIELDS for key in info)
    ):
        losses.append("source_non_geometric_header_properties_removed")
    properties = copy.deepcopy(expected.get("site_properties", {}))
    if properties and format != "extxyz":
        losses.append("site_properties_not_representable_in_target")
        expected["site_properties"] = {}
    elif format == "extxyz":
        unsupported = [
            key
            for key, values in properties.items()
            if key
            in {
                "species",
                "pos",
                "positions",
                "numbers",
                "move_mask",
                "forces",
                "stress",
                "energy",
                "free_energy",
            }
            or key.casefold() in XYZ_RESULT_KEYS
            or not _array_representable(values)
        ]
        if unsupported:
            losses.append("unsupported_or_stale_site_properties_removed")
            expected["site_properties"] = {
                key: values for key, values in properties.items() if key not in unsupported
            }
    try:
        atoms = Atoms(
            expected["symbols"],
            positions=expected["positions"],
            cell=expected["cell"],
            pbc=expected["pbc"],
            info=state,
        )
        apply_geometry_constraints(atoms, expected["constraints"], expected["site_ids"])
        for key, values in expected["site_properties"].items():
            cast(Any, atoms.new_array)(key, np.asarray(values))
        if format == "cif":
            content, dto, cif_losses = _serialize_cif(engine or source["engine"], atoms, expected)
            losses.extend(cif_losses)
        else:
            buffer = io.StringIO()
            if format == "vasp":
                from ase.io.vasp import write_vasp

                if source["format"] in {"xyz", "extxyz"}:
                    for key, values in properties.items():
                        if is_potential_label_column(key, values):
                            cast(Any, atoms.new_array)(key, np.asarray(values))
                    atoms, mapping = order_for_poscar(atoms)
                    order = mapping["output_to_source"]
                    mapping["source_pbc"] = proposed["pbc"]
                    _map_particle_properties(mapping, properties, order)
                    for field in ("symbols", "positions", "site_ids"):
                        expected[field] = [expected[field][i] for i in order]
                    regeneration.extend(["per_atom_parameters", "species_potentials_and_basis"])
                write_vasp(buffer, atoms, direct=True, sort=False, vasp5=True)
            elif format == "xyz":
                comment = " ".join(f"{key}={value}" for key, value in state.items())
                write(buffer, atoms, format=format, comment=comment)
            else:
                write(buffer, atoms, format=format)
            content = buffer.getvalue().encode("utf-8")
            dto = _read_candidate(engine or source["engine"], format, content)
    except ScientificEditError:
        raise
    except (ValueError, TypeError, RuntimeError, KeyError, OSError) as exc:
        raise ScientificEditError("candidate_cannot_be_serialized_losslessly") from exc
    if format != "cif":
        if state and dto["metadata"]["info"] != state:
            raise ScientificEditError("candidate_state_round_trip_mismatch")
        comparison = _source_ids_for_comparison(dto, expected["site_ids"])
        if not same_geometry(comparison, expected, atol=1e-8):
            raise ScientificEditError("candidate_geometry_round_trip_mismatch")
        if dto.get("metadata", {}).get("site_properties", {}) != expected["site_properties"]:
            raise ScientificEditError("candidate_site_properties_round_trip_mismatch")
    losses = list(dict.fromkeys(losses))
    regeneration = list(dict.fromkeys([*regeneration, "input_bundle_check"]))
    missing = [loss for loss in losses if loss not in acknowledged_losses]
    if require_ack and missing:
        raise ScientificEditError(
            "candidate_conversion_loss_acknowledgement_required", blockers=missing
        )
    dto.setdefault("metadata", {})["site_id_mapping"] = dict(
        zip(expected["site_ids"], dto["site_ids"], strict=True)
    )
    if mapping is not None:
        dto["metadata"]["atom_mapping"] = mapping
    dto["metadata"]["candidate_source_sha256"] = source["source_sha256"]
    return {
        "content": content,
        "structure": dto,
        "conversion_losses": losses,
        "requires_regeneration": regeneration,
        "losses_acknowledged": not missing,
        "source_sha256": source["source_sha256"],
        "target_format": format,
        "lineage": {
            "source_sha256": source["source_sha256"],
            "operation": "explicit_format_conversion",
            "target_format": format,
            "source_path": source.get("path"),
            "site_mapping": dto["metadata"]["site_id_mapping"],
        },
    }


def _retained_xyz_state(
    source: Mapping[str, Any], expected: Mapping[str, Any], target: str
) -> dict[str, int]:
    """Preserve only declared state and only across a site-preserving edit."""
    if (
        source["format"] not in {"xyz", "extxyz"}
        or target not in {"xyz", "extxyz"}
        or source["pbc"] != expected["pbc"]
        or dict(zip(source["site_ids"], source["symbols"], strict=True))
        != dict(zip(expected["site_ids"], expected["symbols"], strict=True))
    ):
        return {}
    info = (source.get("metadata") or {}).get("info") or {}
    if not isinstance(info, Mapping):
        return {}
    # Persisted workbench records may predate alias normalization on read.
    try:
        return ase_state_info(dict(info))
    except ValueError as exc:
        raise ScientificEditError(str(exc)) from exc


def _source_losses(
    source: Mapping[str, Any], geometry: Mapping[str, Any]
) -> tuple[list[str], list[str]]:
    metadata = source.get("metadata") or {}
    losses, regeneration = [], ["input_bundle_check"]
    format = source.get("format")
    if format == "gaussian-input":
        losses.append("gaussian_input_container_removed")
        regeneration.append("gaussian_route_charge_spin_connectivity_basis")
    if format == "gro":
        losses.append("gro_residue_topology_and_velocity_container_removed")
        regeneration.extend(["md_topology_and_atom_mapping", "tpr_recompile"])
    if format == "vasp":
        if any(value.strip() for value in metadata.get("site_suffixes", [])):
            losses.append("poscar_original_site_annotations_replaced")
        if metadata.get("extra_blocks_bytes", 0):
            losses.append("poscar_velocity_and_extra_state_removed")
        regeneration.append("restart_files")
    if format == "cif":
        losses.append("cif_source_symmetry_refinement_container_replaced_by_expanded_p1")
        if any(
            any(not name.isalpha() for name in item)
            for item in metadata.get("species_occupancies", [])
        ):
            losses.append("cif_species_oxidation_states_removed")
    if metadata.get("has_calculation_labels"):
        losses.append("source_calculation_labels_removed")
        regeneration.append("reference_calculation_labels")
    if geometry["symbols"] != source.get("symbols") or geometry["site_ids"] != source.get(
        "site_ids"
    ):
        regeneration.extend(
            ["per_atom_parameters", "species_potentials_and_basis", "stoichiometry_charge_spin"]
        )
    return losses, regeneration


def _read_candidate(engine: str, format: str, content: bytes) -> dict[str, Any]:
    if format in {"xyz", "extxyz"}:
        from chem_compute_core.project_structure_io import read_xyz_structure

        return read_xyz_structure(engine, "candidate." + format, content)
    from ase.io.vasp import read_vasp_configuration

    atoms = cast(Any, read_vasp_configuration)(io.StringIO(content.decode()))
    constraints = constraints_from_ase(atoms, source_site_ids(content, len(atoms)))
    for item in constraints:
        item["basis"] = "fractional"
    return structure_dto(
        engine=engine,
        path="candidate.vasp",
        content=content,
        format="vasp",
        symbols=atoms.get_chemical_symbols(),
        positions=atoms.positions.tolist(),
        cell=atoms.cell.array.tolist(),
        pbc=atoms.pbc.tolist(),
        constraints=constraints,
        metadata={"adapter_version": "ase-candidate-vasp-v1"},
        capabilities=structure_capabilities(
            {"coordinates": True, "cell": True, "constraints": True},
            save_formats=("vasp", "extxyz", "xyz", "cif"),
        ),
    )


def _serialize_cif(
    engine: str, atoms: Any, geometry: Mapping[str, Any]
) -> tuple[bytes, dict[str, Any], list[str]]:
    import numpy as np
    from pymatgen.core.structure import Structure
    from pymatgen.io.cif import CifWriter

    from chem_compute_core.project_cif_io import read_cif_structure

    labels = [f"ccsite{index}" for index in range(len(atoms))]
    structure = Structure(
        atoms.cell.array,
        atoms.get_chemical_symbols(),
        atoms.positions,
        coords_are_cartesian=True,
        to_unit_cell=False,
        labels=labels,
    )
    content = str(
        CifWriter(structure, symprec=None, significant_figures=12, refine_struct=False)
    ).encode()
    dto = read_cif_structure(engine, "candidate.cif", content)
    read_labels = dto["metadata"]["expanded_site_labels"]
    if len(read_labels) != len(labels) or set(read_labels) != set(labels):
        raise ScientificEditError("cif_candidate_site_mapping_not_unique")
    by_label = {label: i for i, label in enumerate(read_labels)}
    order = [by_label[label] for label in labels]
    if order != list(range(len(labels))):
        for key in ("symbols", "positions", "site_ids"):
            dto[key] = [dto[key][index] for index in order]
    before_fractional = atoms.get_scaled_positions(wrap=False)
    after_fractional = np.asarray(dto["positions"]) @ np.linalg.inv(dto["cell"])
    delta = after_fractional - before_fractional
    if (
        dto["symbols"] != geometry["symbols"]
        or not np.allclose(
            np.asarray(dto["cell"]) @ np.asarray(dto["cell"]).T,
            atoms.cell.array @ atoms.cell.array.T,
            atol=1e-8,
            rtol=0,
        )
        or not np.allclose(delta - np.round(delta), 0, atol=1e-8, rtol=0)
    ):
        raise ScientificEditError("cif_candidate_geometry_round_trip_mismatch")
    losses = []
    if not np.allclose(dto["cell"], geometry["cell"], atol=1e-8, rtol=0):
        losses.append("cif_cartesian_frame_reexpressed_with_same_lattice_metric")
    if not np.allclose(delta, 0, atol=1e-8, rtol=0):
        losses.append("cif_periodic_images_wrapped_into_cell")
    return content, dto, losses


def _source_ids_for_comparison(dto: Mapping[str, Any], identifiers: list[str]) -> dict[str, Any]:
    if len(dto["site_ids"]) != len(identifiers):
        raise ScientificEditError("candidate_atom_count_round_trip_mismatch")
    by_id = dict(zip(dto["site_ids"], identifiers, strict=True))
    return {
        **dto,
        "constraints": [
            {**item, "site_id": by_id[item["site_id"]]} for item in dto.get("constraints", [])
        ],
    }


def _array_representable(values: list[Any]) -> bool:
    import numpy as np

    try:
        array = np.asarray(values)
    except (TypeError, ValueError):
        return False
    return (
        array.dtype.kind in "biufUS"
        and array.ndim in {1, 2}
        and (array.dtype.kind not in "f" or bool(np.isfinite(array).all()))
    )
