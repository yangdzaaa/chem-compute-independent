from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from chem_compute_vasp.modeling.adapters import snapshot_to_pymatgen
from chem_compute_vasp.modeling.common import (
    LocalModelCandidate,
    ModelingRequestBase,
    dependency_version,
)
from chem_compute_vasp.modeling.structures import LocalStructureSnapshot, _constraint_identity


class DefectModelingRequest(ModelingRequestBase):
    source_structure: LocalStructureSnapshot
    defect_kind: Literal["vacancy", "substitution"]
    target_species: str = Field(min_length=1)
    substitute_species: str | None = None
    max_candidates: int = Field(default=128, ge=1, le=10000)
    charge_states: tuple[int, ...] = (0,)

    @model_validator(mode="after")
    def validate_substitution(self) -> DefectModelingRequest:
        if self.target_species not in self.source_structure.species:
            raise ValueError("target_species not present in source_structure")
        if self.defect_kind == "substitution" and not self.substitute_species:
            raise ValueError("substitute_species is required for substitution")
        if self.substitute_species == self.target_species:
            raise ValueError("substitution must change the element")
        if self.defect_kind == "vacancy" and self.substitute_species is not None:
            raise ValueError("substitute_species is not used for vacancy")
        if not self.charge_states:
            raise ValueError("charge_states must contain at least one state")
        if len(set(self.charge_states)) != len(self.charge_states):
            raise ValueError("charge_states must not contain duplicates")
        if any(abs(state) > 10 for state in self.charge_states):
            raise ValueError("charge_states must be bounded between -10 and 10")
        if self.defect_kind == "vacancy" and len(self.source_structure.species) == 1:
            raise ValueError("vacancy would remove the last atom; expand the host first")
        return self


def enumerate_defect_candidates(
    request: DefectModelingRequest,
) -> tuple[LocalModelCandidate, ...]:
    """Generate geometry candidates; formation energies remain outside this adapter."""
    request.validate_decisions()
    from pymatgen.core import Element

    source = request.source_structure
    if request.substitute_species and not Element.is_valid_symbol(request.substitute_species):
        raise ValueError("substitute_species must be an elemental symbol")
    structure = snapshot_to_pymatgen(source)
    sites: list[tuple[int, str]] = []
    try:
        from pymatgen.analysis.defects.generators import (
            SubstitutionGenerator,
            VacancyGenerator,
        )

    except ImportError:
        use_symmetry = False
    else:
        # Symmetry-only grouping can merge frozen and mobile sites.
        use_symmetry = not source.constraints and all(source.pbc)
    if use_symmetry:
        if request.defect_kind == "vacancy":
            defects = VacancyGenerator().generate(structure, [request.target_species])
            generator_name = "pymatgen-analysis-defects.VacancyGenerator"
        else:
            defects = SubstitutionGenerator().generate(
                structure,
                {request.target_species: request.substitute_species},
            )
            generator_name = "pymatgen-analysis-defects.SubstitutionGenerator"
        for defect in defects:
            sites.append((int(defect.defect_site_index), str(defect.name)))
            if len(sites) >= request.max_candidates:
                break
    else:
        generator_name = "explicit_source_site_enumeration"
        sites = [
            (index, request.defect_kind)
            for index, symbol in enumerate(source.species)
            if symbol == request.target_species
        ][: request.max_candidates]
    candidates: list[LocalModelCandidate] = []
    for index, (site_index, defect_name) in enumerate(sites):
        if not 0 <= site_index < len(source.species) or source.species[site_index] != request.target_species:
            raise ValueError("defect generator returned an inconsistent source site")
        # Edit the source rows, avoiding oxidation decorations and image wrapping
        # by external generators. Group indices refer to rows, not source IDs.
        rows = list(range(len(source.species)))
        species = list(source.species)
        if request.defect_kind == "vacancy":
            del rows[site_index]
            del species[site_index]
        else:
            assert request.substitute_species is not None
            species[site_index] = request.substitute_species
        target = {parent: i for i, parent in enumerate(rows)}
        groups = tuple(tuple(target[j] for j in group if j in target) for group in source.constraints)
        constraints = tuple(group for group in groups if group)
        identities = [
            source.atom_identity[parent].model_copy(update={
                "element": species[i], "constraint_identity": _constraint_identity(i, constraints),
            }) for i, parent in enumerate(rows)
        ]
        for charge_state in request.charge_states:
            charge_suffix = "" if charge_state == 0 else f".q{charge_state:+d}"
            snapshot = LocalStructureSnapshot.from_payload(
                species=species,
                lattice_angstrom=source.lattice_angstrom,
                fractional_coordinates=[source.fractional_coordinates[j] for j in rows],
                pbc=source.pbc,
                constraints=constraints,
                atom_identity=identities,
                structure_id=f"{request.request_id}.{request.defect_kind}-{index}{charge_suffix}",
            )
            candidates.append(
                LocalModelCandidate.issue(
                    candidate_id=f"{snapshot.structure_id}.candidate",
                    operation=f"{request.defect_kind}_enumeration",
                    source_structure_ref=request.source_structure.structure_id,
                    structure=snapshot,
                    decision_context=request.decision_context,
                    algorithm_id=generator_name,
                    algorithm_version=dependency_version(
                        "pymatgen-analysis-defects"
                        if generator_name.startswith("pymatgen-analysis-defects")
                        else "pymatgen"
                    ),
                    input_payload=request.model_dump(mode="json", exclude={"decision_context"}),
                    warnings=(
                        "defect_formation_energy_requires_chemical_potentials_charge_corrections_and_reference_states",
                    ),
                    metadata={
                        "site_index": site_index,
                        "source_index": source.atom_identity[site_index].source_index,
                        "symmetry_reduced": use_symmetry,
                        "defect_name": defect_name,
                        "target_species": request.target_species,
                        "charge_state": charge_state,
                        "charge_state_policy": "explicit_enumeration_only",
                    },
                )
            )
            if len(candidates) >= request.max_candidates:
                return tuple(candidates)
    return tuple(candidates)
