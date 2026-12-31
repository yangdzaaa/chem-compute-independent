from __future__ import annotations

from collections import Counter
from typing import Any

from pydantic import Field

from chem_compute_vasp.modeling.adapters import (
    replicated_snapshot,
    snapshot_from_pymatgen,
    snapshot_to_pymatgen,
)
from chem_compute_vasp.modeling.common import (
    LocalModelCandidate,
    ModelingRequestBase,
    dependency_version,
)
from chem_compute_vasp.modeling.structures import LocalStructureSnapshot


class SlabIdentityError(ValueError):
    """A cut would discard a labelled site or constraint."""


class SlabModelingRequest(ModelingRequestBase):
    source_structure: LocalStructureSnapshot
    miller_index: tuple[int, int, int]
    min_slab_size_angstrom: float = Field(gt=0)
    min_vacuum_size_angstrom: float = Field(gt=0)
    center_slab: bool = True
    primitive: bool = True


def enumerate_slab_candidates(request: SlabModelingRequest) -> tuple[LocalModelCandidate, ...]:
    request.validate_decisions()
    from pymatgen.core.surface import SlabGenerator

    parent = snapshot_to_pymatgen(request.source_structure)
    parent.add_site_property("chem_source_row", list(range(len(parent))))
    generator = SlabGenerator(
        parent,
        request.miller_index,
        min_slab_size=request.min_slab_size_angstrom,
        min_vacuum_size=request.min_vacuum_size_angstrom,
        center_slab=request.center_slab,
        primitive=request.primitive,
    )
    slabs = generator.get_slabs(filter_out_sym_slabs=False)
    return tuple(
        _slab_candidate(request, slab, index, len(generator.oriented_unit_cell))
        for index, slab in enumerate(slabs)
    )


def build_slab_candidate(request: SlabModelingRequest) -> LocalModelCandidate:
    return enumerate_slab_candidates(request)[0]


def _slab_candidate(
    request: SlabModelingRequest, slab: Any, index: int, oriented_count: int,
) -> LocalModelCandidate:
    snapshot = snapshot_from_pymatgen(
        slab, structure_id=f"{request.request_id}.termination-{index}"
    )
    source = request.source_structure
    rows = slab.site_properties.get("chem_source_row") or []
    # Pymatgen may keep only the first site's properties when reducing
    # translated groups. That representative is not a unique parent.
    valid = (
        len(slab.oriented_unit_cell) == oriented_count
        and len(rows) == len(snapshot.species)
        and all(type(i) is int and 0 <= i < len(source.species) and source.species[i] == symbol
                for i, symbol in zip(rows, snapshot.species, strict=True))
        and len(Counter(rows)) == len(source.species)
        and len(set(Counter(rows).values())) == 1
    )
    warnings = ["surface_termination_is_a_candidate_and_requires_scientific_review"]
    if valid:
        snapshot = replicated_snapshot(snapshot, source, rows)
        if source.constraints:
            warnings.append("bulk_fixed_sites_replicated_not_a_bottom_layer_selection")
    elif source.constraints or any(
        atom.source_index != row or atom.parent_source_index is not None or atom.role != "unspecified"
        for row, atom in enumerate(source.atom_identity)
    ):
        raise SlabIdentityError("slab_site_identity_ambiguous_retry_primitive_false")
    return LocalModelCandidate.issue(
        candidate_id=f"{request.request_id}.termination-{index}.candidate",
        operation="slab_generation",
        source_structure_ref=request.source_structure.structure_id,
        structure=snapshot,
        decision_context=request.decision_context,
        algorithm_id="pymatgen.SlabGenerator",
        algorithm_version=dependency_version("pymatgen"),
        input_payload={
            **request.model_dump(mode="json", exclude={"decision_context"}),
            "termination_index": index,
        },
        metadata={
            "termination_index": index,
            "source_site_mapping": "verified_replication" if valid else "unresolved",
            "miller_index": list(request.miller_index),
            "termination_shift": getattr(slab, "shift", None),
            "is_symmetric": bool(slab.is_symmetric()),
            "broken_bonds_metric": getattr(slab, "energy", None),
        },
        warnings=tuple(warnings),
    )
