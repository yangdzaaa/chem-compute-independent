"""Project a single accepted FIRE snapshot as an unlabeled periodic starting structure."""

from collections.abc import Callable
from hashlib import sha256
from io import StringIO
from typing import Annotated, Any, Literal

from chem_compute_core.project_structure_conversion import order_for_poscar
from chem_compute_core.runtime_support import JsonDict
from pydantic import Field, StrictBool, TypeAdapter

from chem_compute_ml.mlp_fitting_data import (
    SHA256,
    AtomIndex,
    MlpElectronicState,
    MlpError,
    MlpGeometry,
    MlpInput,
    digest,
    geometry_key,
)

_MeshCount = Annotated[int, Field(strict=True, ge=1)]


class SeedPreview(MlpInput):
    """Explicit physical sampling axes, never inferred from the periodic simulation cell."""

    task_family: Literal["static", "relax"]
    periodic_boundary_flags: tuple[StrictBool, StrictBool, StrictBool]
    kpoints: tuple[_MeshCount, _MeshCount, _MeshCount]


def relaxation_seed(result: JsonDict, preview: SeedPreview | None) -> JsonDict:
    from ase.constraints import FixAtoms
    from ase.io.vasp import write_vasp

    status = result.get("status")
    if (
        status not in ("ok", "partial") or result.get("stop") is not None
        or result.get("converged") is not (status == "ok")
        or len(result.get("frames", [])) != 1
    ):
        raise MlpError("no_accepted_relaxation_endpoint")
    frame = result["frames"][0]
    geometry = MlpGeometry.model_validate(frame["geometry"])
    atoms = geometry.to_ase()
    mode = result["cell_mode"]
    step = result["completed_steps"]
    if (
        type(step) is not int or step < 0 or type(frame["step"]) is not int or step != frame["step"]
        or mode not in ("fixed", "variable") or mode != frame["cell_mode"]
        or geometry_key(atoms) != frame["geometry_sha256"]
    ):
        raise MlpError("relaxation_endpoint_mismatch")
    fixed = TypeAdapter(list[AtomIndex]).validate_python(result["fixed_indices"])
    if (
        len(set(fixed)) != len(fixed) or len(fixed) >= len(atoms)
        or any(i >= len(atoms) for i in fixed) or (fixed and mode == "variable")
    ):
        raise MlpError("invalid_relaxation_constraints")
    state: MlpElectronicState | None = TypeAdapter(MlpElectronicState | None).validate_python(result["electronic_state"])
    if state is not None:
        check: Callable[..., Any] = state.check_atoms
        check(atoms)
    if fixed:
        constrain: Callable[..., Any] = atoms.set_constraint
        freeze: Callable[..., Any] = FixAtoms
        constrain(freeze(indices=fixed))
    ordered, mapping = order_for_poscar(atoms)
    output_fixed = sorted(mapping["source_to_output"][i] for i in fixed)
    if sorted(i for c in ordered.constraints for i in c.get_indices().tolist()) != output_fixed:
        raise MlpError("relaxation_fixed_index_mapping_changed")
    stream = StringIO()
    serialize: Callable[..., Any] = write_vasp
    serialize(stream, ordered, direct=True, sort=False, vasp5=True)
    content = stream.getvalue()
    structure_sha = sha256(content.encode()).hexdigest()
    handoff: JsonDict = dict(
        role="preoptimization_seed_only", scientific_qualification="not_assessed",
        model_sha256=TypeAdapter(SHA256).validate_python(result["model_sha256"]),
        relaxation_status=status, optimizer_converged=result["converged"], completed_steps=step,
        cell_mode=mode, cell_angstrom=frame["geometry"]["cell_angstrom"],
        electronic_state=result["electronic_state"], electronic_state_encoded_in_poscar=False,
        source_geometry_sha256=frame["geometry_sha256"], ordered_geometry_sha256=digest(frame["geometry"]),
        atom_index_base=0, atom_mapping=mapping, source_fixed_indices=fixed, output_fixed_indices=output_fixed,
        structure_sha256=structure_sha, poscar_content=content,
        canonical_parameters=dict(
            source_record=dict(raw_hash="sha256:" + structure_sha, content_format="poscar"),
            **(dict(charge=state.charge, spin_multiplicity=state.multiplicity) if state is not None else {}),
        ),
        submission_requested=False, preview_only=True,
        review="Check charge, spin, sampling axes, per-atom settings, species potentials and constraints. "
               "No DFT labels, electronic settings or evidence of DFT convergence transferred.",
    )
    if preview is not None:
        if any(not flag and n != 1 for flag, n in zip(preview.periodic_boundary_flags, preview.kpoints, strict=True)):
            raise MlpError("nonperiodic_mesh_must_be_one")
        if state and (state.charge != 0 or state.multiplicity != 1):
            handoff["preview_blockers"] = ["review_charge_and_spin_before_vasp"]
        else:
            handoff["application_plan"] = dict(preview_parameters=dict(
                **preview.model_dump(mode="json"), poscar_content=content,
                expected_structure_sha256=structure_sha, write=False, defer_potcar=True, prefer_vaspkit=False,
            ))
    return handoff
