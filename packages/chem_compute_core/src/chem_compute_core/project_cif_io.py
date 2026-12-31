"""CIF viewing through pymatgen, retaining occupancy and symmetry evidence.

Editing a CIF is an explicit candidate conversion: an expanded P1 structure
cannot faithfully overwrite the original asymmetric-unit and refinement data.
"""

from __future__ import annotations

import json
import math
import re
import warnings
from collections.abc import Callable, Mapping
from hashlib import sha256
from typing import Any

from chem_compute_core.project_scientific import (
    ScientificEditError,
    structure_capabilities,
    structure_dto,
)

CIF_SYMMETRY_CONFLICT = "cif_symmetry_merges_distinct_species"
CIF_ORDER_BLOCKER = "cif_disordered_or_partial_occupancy_requires_explicit_ordered_model"


def require_ordered_ase_sites(atoms: Any) -> None:
    """ASE's CIF reader stores minority species separately from atom symbols."""
    occupancy = atoms.info.get("occupancy")
    if occupancy is None:
        return
    if not isinstance(occupancy, Mapping) or not occupancy:
        raise ScientificEditError(CIF_ORDER_BLOCKER)
    for species in occupancy.values():
        if not isinstance(species, Mapping) or len(species) != 1:
            raise ScientificEditError(CIF_ORDER_BLOCKER)
        amount = next(iter(species.values()))
        if not isinstance(amount, (int, float)) or not math.isclose(
            amount, 1.0, abs_tol=1e-8, rel_tol=0
        ):
            raise ScientificEditError(CIF_ORDER_BLOCKER)


def _ordered_cif_sites(block: Any, report: dict[str, Any]) -> Any:
    """ASE can keep just one element when symmetry identifies several input rows."""
    import numpy as np

    raw = block.get_unsymmetrized_structure()
    amounts = block.get("_atom_site_occupancy")
    if amounts is not None:
        # Inspect the original loop before ASE can combine repeated labels or
        # select the majority species. Retain the CIF, not a rounded formula.
        if not isinstance(amounts, list) or len(amounts) != len(raw):
            raise ScientificEditError(CIF_ORDER_BLOCKER)
        partial = [
            index for index, amount in enumerate(amounts)
            if not isinstance(amount, (int, float))
            or not math.isclose(amount, 1.0, abs_tol=1e-8, rel_tol=0)
        ]
        if partial:
            report["nonunit_sites"] = [
                {"row_index": i, "element": raw[i].symbol, "occupancy": str(amounts[i])[:48]}
                for i in partial[:32]
            ]
            raise ScientificEditError(CIF_ORDER_BLOCKER)
    atoms = block.get_atoms(primitive_cell=False, fractional_occupancies=True)
    require_ordered_ase_sites(atoms)
    report["expanded_atom_count"] = len(atoms)
    kinds = atoms.arrays.get("spacegroup_kinds")
    if kinds is None:
        return atoms
    represented = set(kinds.tolist())
    if len(represented) < len(raw):
        # Replay the same symmetry expansion separately for each species.
        # An orbit retained in isolation but absent in the combined expansion
        # means that another element took its place. Do not pick a winner.
        positions = raw.get_scaled_positions(wrap=False)
        report["merged_rows_0based"] = sorted(set(range(len(raw))) - represented)[:32]
        for z in np.unique(raw.numbers):
            rows = np.flatnonzero(raw.numbers == z)
            _, origins = atoms.info["spacegroup"].equivalent_sites(
                positions[rows], onduplicates="keep"
            )
            missing = set(rows[np.unique(origins)].tolist()) - represented
            if missing:
                report["conflicting_rows_0based"] = sorted(missing)[:32]
                raise ScientificEditError(CIF_SYMMETRY_CONFLICT)
        report["mapping_scope"] = "symmetry_representatives_only"
    if len(atoms) <= 1024:
        report["asymmetric_row_by_expanded_atom_0based"] = kinds.tolist()
    return atoms


def select_ordered_cif(
    path: str, frame: int | None, expected_digest: str | None, report: dict[str, Any],
) -> Any:
    """Select before expansion: ASE read() normally returns the last valid image."""
    from hashlib import file_digest

    from ase.io.cif import CIFBlock, parse_cif
    from ase.io.formats import open_with_compression

    from chem_compute_core.project_structure_io import selected_frame

    with open(path, "rb") as source:
        digest = file_digest(source, "sha256").hexdigest()
    report["source_sha256"] = digest
    if expected_digest is not None and digest != expected_digest:
        raise ValueError("cif_source_changed")
    slots: list[CIFBlock] = []
    choices = []
    try:
        with open_with_compression(path, "rb") as stream:
            for block_index, block in enumerate(parse_cif(stream)):
                if not any(tag.startswith("_atom_site_") for tag in block):
                    continue  # citation and other non-structure blocks
                try:
                    has_structure: Callable[[], bool] = block.has_structure
                    available = has_structure()
                except (ValueError, TypeError, KeyError, IndexError, AttributeError, AssertionError):
                    available = False
                choices.append({
                    "frame_index": len(slots), "block_index": block_index,
                    "block_name": block.name[:160], "has_structure": available,
                })
                slots.append(block)
    except Exception as exc:
        raise ValueError("cif_block_inventory_failed") from exc
    with open(path, "rb") as source:
        if file_digest(source, "sha256").hexdigest() != digest:
            raise ValueError("cif_source_changed")
    report.update(frame_count=len(slots), frames=choices[:64], frames_truncated=len(slots) > 64)
    index = selected_frame(len(slots), frame, "multiple_structure_frames_require_explicit_frame_selection")
    report.update(choices[index])
    if not choices[index]["has_structure"]:
        raise ValueError("cif_selected_structure_invalid")
    try:
        return _ordered_cif_sites(slots[index], report)
    except ScientificEditError:
        raise
    except Exception as exc:
        raise ValueError("cif_selected_structure_invalid") from exc


def restore_cif_candidate_order(structure: Any) -> tuple[Any, str | None]:
    """Undo parser grouping only for a complete set of explicit P1 writer labels."""
    labels = [site.label for site in structure]
    indices = [int(label[6:]) for label in labels if re.fullmatch(r"ccsite\d+", label)]
    if not indices:
        return structure, None
    if len(indices) != len(labels) or set(indices) != set(range(len(labels))):
        return structure, "cif_ccsite_labels_incomplete_or_duplicated_parser_order_used"
    from pymatgen.core.structure import Structure

    order = sorted(range(len(labels)), key=indices.__getitem__)
    return Structure.from_sites([structure[index] for index in order]), None


def read_cif_structure(engine: str, path: str, content: bytes) -> dict[str, Any]:
    from monty.json import MontyEncoder
    from pymatgen.io.cif import CifParser

    try:
        text = content.decode("utf-8")
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            parser = CifParser.from_str(
                text, occupancy_tolerance=1.0, site_tolerance=1e-8, frac_tolerance=0, check_cif=True
            )
            structures = parser.parse_structures(
                primitive=False, symmetrized=True, check_occu=True, on_error="raise"
            )
        if not structures:
            raise ValueError("no structure")
        structure, order_warning = restore_cif_candidate_order(structures[0])
        occupancy = [
            {str(species): float(amount) for species, amount in site.species.items()}
            for site in structure
        ]
        partial = any(abs(sum(values.values()) - 1) > 1e-8 for values in occupancy)
        ordered = structure.is_ordered and not partial
        raw_blocks = parser.as_dict()
        # Keep the entire raw CIF externally as source bytes. The DTO exposes
        # parsed fields needed to explain the expansion and conversion loss.
        metadata = {
            "adapter_version": "pymatgen-cif-workbench-v1",
            "frames": len(structures),
            "is_ordered": ordered,
            "partial_occupancy": partial,
            "species_occupancies": occupancy,
            "expanded_site_labels": [site.label for site in structure],
            "structure_model": structure.as_dict(),
            "cif_blocks": raw_blocks,
            "parser_warnings": [str(item.message) for item in captured]
            + ([order_warning] if order_warning else []),
            "symmetry_policy": "source_asymmetric_unit_expanded_without_primitive_reduction",
            "source_container_sha256": sha256(content).hexdigest(),
        }
        # SymmetrizedStructure includes SymmOp objects in its dictionary.
        # Preserve their scientific representation using pymatgen's standard
        # MSON encoder before returning the HTTP transport DTO.
        metadata = json.loads(json.dumps(metadata, cls=MontyEncoder, allow_nan=False))
        symbols = [site.specie.symbol if site.is_ordered else "X" for site in structure]
    except (ValueError, KeyError, TypeError, IndexError, UnicodeDecodeError) as exc:
        raise ScientificEditError("cif_structure_parse_failed") from exc
    blockers = ["cif_original_container_requires_explicit_candidate_conversion"]
    if not ordered:
        blockers.append(CIF_ORDER_BLOCKER)
    if len(structures) != 1:
        blockers.append("multiple_structure_frames_require_explicit_frame_selection")
    return structure_dto(
        engine=engine,
        path=path,
        content=content,
        format="cif",
        symbols=symbols,
        positions=structure.cart_coords.tolist(),
        cell=structure.lattice.matrix.tolist(),
        pbc=[True, True, True],
        metadata=metadata,
        blockers=blockers,
        capabilities=structure_capabilities(
            {},
            blockers=blockers,
            save_formats=("cif", "vasp", "extxyz", "xyz"),
            conversion_blockers=[
                item
                for item in blockers
                if item != "cif_original_container_requires_explicit_candidate_conversion"
            ],
        ),
    )
