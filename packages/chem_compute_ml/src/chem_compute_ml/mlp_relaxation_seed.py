"""Project a FIRE endpoint or selected holdout geometry as an unlabeled periodic structure."""

from collections.abc import Callable
from hashlib import sha256
from io import StringIO
from typing import Annotated, Any, Literal

from chem_compute_core.project_structure_conversion import order_for_poscar
from chem_compute_core.runtime_support import JsonDict
from pydantic import Field, FiniteFloat, StrictBool, TypeAdapter

from chem_compute_ml.force_conventions import compatible_force_units, valid_force_vectors
from chem_compute_ml.mlp_dynamics import RelaxationSettings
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

    def check_axes(self) -> None:
        if any(not flag and n != 1 for flag, n in zip(self.periodic_boundary_flags, self.kpoints, strict=True)):
            raise MlpError("nonperiodic_mesh_must_be_one")


def _endpoint(result: JsonDict) -> tuple[Any, list[int], MlpElectronicState | None, RelaxationSettings | None]:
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
    start = None
    if "initial_settings" in result or "initial_structure_sha256" in result:
        start = RelaxationSettings.model_validate(result["initial_settings"])
        if (
            start.structure_sha256() != result["initial_structure_sha256"]
            or start.geometry.species != geometry.species or start.cell_mode != mode
            or list(start.fixed_indices) != fixed or start.electronic_state != state or step > start.steps
            or (mode == "fixed" and start.geometry.cell_angstrom != geometry.cell_angstrom)
            or any(start.geometry.positions_angstrom[i] != geometry.positions_angstrom[i] for i in fixed)
        ):
            raise MlpError("relaxation_input_endpoint_mismatch")
    return atoms, fixed, state, start


def _endpoint_force_max(result: JsonDict, fixed: list[int], count: int) -> float:
    import numpy as np

    frame = result["frames"][0]
    if any(not compatible_force_units(row) or row.get("force_basis", "raw") != "raw" for row in (result, frame)):
        raise MlpError("endpoint_force_convention_conflict")
    vectors = frame["raw_forces_ev_per_angstrom"]
    if not valid_force_vectors(vectors, count):
        raise MlpError("invalid_endpoint_forces")
    active = np.delete(np.asarray(vectors, dtype=float), fixed, axis=0)
    fmax = float(np.linalg.norm(active, axis=1).max())
    if not np.isfinite(fmax) or not np.isclose(fmax, frame["active_fmax_ev_per_angstrom"], rtol=1e-8, atol=1e-12):
        raise MlpError("endpoint_active_force_mismatch")
    return fmax


def _ordered_poscar(
    atoms: Any, fixed: list[int], direct_partial: dict[int, list[bool]] | None = None,
) -> tuple[str, str, JsonDict, list[int]]:
    from ase.constraints import FixAtoms
    from ase.io.vasp import write_vasp

    if fixed:
        constrain: Callable[..., Any] = atoms.set_constraint
        freeze: Callable[..., Any] = FixAtoms
        constrain(freeze(indices=fixed))
    ordered, mapping = order_for_poscar(atoms)
    output_fixed = sorted(mapping["source_to_output"][i] for i in fixed)
    if sorted(i for c in ordered.constraints for i in c.get_indices().tolist()) != output_fixed:
        raise MlpError("relaxation_fixed_index_mapping_changed")
    if direct_partial:
        from ase.constraints import FixScaled

        freeze_scaled: Callable[..., Any] = FixScaled
        ordered.set_constraint([*ordered.constraints, *(
            freeze_scaled(mapping["source_to_output"][i], mask=flags) for i, flags in direct_partial.items()
        )])
    stream = StringIO()
    serialize: Callable[..., Any] = write_vasp
    serialize(stream, ordered, direct=True, sort=False, vasp5=True)
    content = stream.getvalue()
    if direct_partial:
        from ase.io.vasp import read_vasp
        from chem_compute_core.project_constraints import verify_constrained_export

        parse: Callable[..., Any] = read_vasp
        verify_constrained_export(ordered, parse(StringIO(content)), "vasp")
    structure_sha = sha256(content.encode()).hexdigest()
    return content, structure_sha, mapping, output_fixed


def _preview(preview: SeedPreview, content: str, structure_sha: str) -> JsonDict:
    return dict(preview_parameters=dict(
        **preview.model_dump(mode="json"), poscar_content=content,
        expected_structure_sha256=structure_sha, write=False, defer_potcar=True, prefer_vaspkit=False,
    ))


def holdout_preview(frame: JsonDict, preview: SeedPreview) -> JsonDict:
    """Review only this frame's geometry. Neither labels nor constraints are inferred."""
    geometry = MlpGeometry.model_validate(frame["geometry"])
    source = frame["source"]
    state = source.get("electronic_state")
    mask = frame.get("cartesian_move_mask")
    atoms = geometry.to_ase()
    fixed = [i for i, row in enumerate(mask or []) if not any(row)]
    partial = {i: row for i, row in enumerate(mask or []) if any(row) and not all(row)}
    direct: dict[int, list[bool]] = {}
    unmapped = []
    if partial:
        import numpy as np
        from chem_compute_core.project_constraints import transformed_mask

        transform = np.linalg.inv(atoms.cell.array)
        for i, row in partial.items():
            flags = transformed_mask([not movable for movable in row], transform)
            if flags is None or preview.task_family != "static":
                unmapped.append(i)
            else:
                direct[i] = flags
    content, structure_sha, mapping, output_fixed = _ordered_poscar(atoms, fixed, direct)
    order = frame.get("label_to_geometry") or list(range(len(geometry.species)))
    mapping["output_to_stored_force"] = [order.index(i) for i in mapping["output_to_source"]]
    upstream = source.get("upstream_source_to_label_atom_index")
    if upstream is not None:
        if sorted(upstream) != list(range(len(geometry.species))):
            raise MlpError("invalid_upstream_atom_mapping", frame["frame_id"])
        mapping["output_to_upstream_label"] = [upstream[i] for i in mapping["output_to_source"]]
    result: JsonDict = dict(
        origin={k: source[k] for k in ("source_ref", "source_frame_index", "source_sha256")},
        role="holdout_geometry_review_only", preview_only=True, submission_requested=False,
        atom_index_base=0, atom_mapping=mapping, structure_sha256=structure_sha,
        ordered_geometry_sha256=digest(frame["geometry"]), electronic_state=state,
        constraints_available=False, labels_included=False,
        review="No original constraints, potentials or method settings transferred. "
               "Inspect the geometry, electronic state and sampling; not a new blind test or training input.",
    )
    if mask is not None:
        result.update(constraints_available=True, constraints_transferred=not unmapped,
                      output_cartesian_move_mask=[mask[i] for i in mapping["output_to_source"]],
                      output_fixed_indices=output_fixed,
                      unmapped_output_indices=[mapping["source_to_output"][i] for i in unmapped],
                      review="Cartesian mobility in POSCAR order. Only equivalent Direct constraints are "
                             "encoded; review any unmapped axes. No potential or method transferred.")
    blockers = ["partial_cartesian_mask_requires_review"] if unmapped else []
    if not state or state["charge"] != 0 or state["multiplicity"] != 1:
        blockers.append("review_charge_and_spin_before_vasp")
    if blockers:
        result.update(preview_blockers=blockers, poscar_content=content)
    else:
        result["application_plan"] = _preview(preview, content, structure_sha)
    return result


def relaxation_seed(
    result: JsonDict, preview: SeedPreview | None, *, include_force_review: bool = False,
) -> JsonDict:
    atoms, fixed, state, start = _endpoint(result)
    frame = result["frames"][0]
    content, structure_sha, mapping, output_fixed = _ordered_poscar(atoms, fixed)
    handoff: JsonDict = dict(
        role="preoptimization_seed_only", scientific_qualification="not_assessed",
        model_sha256=TypeAdapter(SHA256).validate_python(result["model_sha256"]),
        relaxation_status=result["status"], optimizer_converged=result["converged"],
        completed_steps=result["completed_steps"], initial_structure_sha256=result.get("initial_structure_sha256"),
        initial_settings=start.model_dump(mode="json") if start else None,
        cell_mode=result["cell_mode"], cell_angstrom=frame["geometry"]["cell_angstrom"],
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
    if include_force_review:
        _endpoint_force_max(result, fixed, len(atoms))
        # DFT rows follow the exported POSCAR, not the original FIRE order.
        # Keep raw reaction forces on frozen atoms; compare_frame projects them.
        frozen = set(fixed)
        ml = dict(
            weight_ref=handoff["model_sha256"], geometry=frame["geometry"],
            force_basis="raw", force_unit="eV/angstrom",
            forces_ev_per_angstrom=frame["raw_forces_ev_per_angstrom"],
            active_mask=[[i not in frozen] * 3 for i in range(len(atoms))],
            optimizer_steps=frame["step"], optimizer_converged=result["converged"],
            **(state.model_dump(mode="json") if state else {}),
        )
        if isinstance(result.get("applicability"), dict):
            ml["applicability"] = result["applicability"]
        handoff["force_review"] = dict(atom_map=mapping["output_to_source"], ml=ml)
    if preview is not None:
        preview.check_axes()
        if state and (state.charge != 0 or state.multiplicity != 1):
            handoff["preview_blockers"] = ["review_charge_and_spin_before_vasp"]
        else:
            handoff["application_plan"] = _preview(preview, content, structure_sha)
    return handoff


def review_first_force(result: JsonDict, saved: JsonDict, sample_id: str) -> JsonDict:
    """Only first-step raw vectors, never endpoint labels or method-level scores."""
    from chem_compute_ml.dft_validation import compare_frame, electronic_checks

    health = saved.get("trajectory_health", saved)
    if not isinstance(health, dict) or health.get("schema_version") != "vasp.ionic-health.v1":
        raise MlpError("invalid_ionic_health_receipt")
    dft = health.get("first_force_reference")
    if not isinstance(dft, dict) or health.get("kpoints", {}).get("status") == "mismatch":
        raise MlpError("first_force_reference_unavailable")
    if dft.get("converged", True) is not True:
        raise MlpError("unconfirmed_first_step")
    if not all(compatible_force_units(record) for record in (saved, health, dft)):
        raise MlpError("force_unit_conflict")
    seed = relaxation_seed(result, None, include_force_review=True)
    pair = seed["force_review"]
    states = electronic_checks(pair["ml"], dft)
    if any(status in ("mismatched", "invalid") for status in states.values()):
        raise MlpError("electronic_state_conflict")
    # Only rotation-invariant errors are returned. The comparator's auxiliary
    # projection axis is not a claim about the surface normal.
    compare: Callable[..., JsonDict] = compare_frame
    try:
        matched = compare(dict(**pair, dft=dft, candidate_id=sample_id, geometry_tolerance_angstrom=2e-5,
                               near_zero_ev_per_angstrom=0., normal=[0., 0., 1.]))
    except ValueError as exc:
        raise MlpError(str(exc)) from exc
    metrics = matched["groups"]["all"]
    fields = ("max_vector_error", "vector_rmse", "component_rmse")
    return dict(
        status="geometry_only", unit="eV/angstrom", electronic_checks=states,
        method_verified=False, independent_validation=False, settings_hash=dft.get("settings_hash"),
        structure_sha256=seed["structure_sha256"], max_distance_angstrom=matched["max_distance_angstrom"],
        reference_sha256=digest(dft), atom_map=pair["atom_map"], atom_count=metrics["n"],
        raw={k: metrics[k] for k in fields}, active={k: metrics["active"][k] for k in fields},
    )


class GeometryLimits(MlpInput):
    min_distance_angstrom: Annotated[FiniteFloat, Field(strict=True, gt=0)]
    max_displacement_angstrom: Annotated[FiniteFloat, Field(strict=True, ge=0)]
    max_principal_strain: Annotated[FiniteFloat, Field(strict=True, ge=0)]


def review_endpoint(result: JsonDict, limits: GeometryLimits, expected: str | None) -> JsonDict:
    """Compare ordered sites in the final lattice after removing affine cell motion."""
    import numpy as np
    from ase.geometry import find_mic, minkowski_reduce

    after, fixed, state, start = _endpoint(result)
    if start is None:
        raise MlpError("initial_settings_unavailable")
    if expected and expected != start.structure_sha256():
        raise MlpError("initial_structure_pin_mismatch")
    before: Any = start.geometry.to_ase()
    frame = result["frames"][0]
    fmax = _endpoint_force_max(result, fixed, len(after))
    checks = []
    if fmax >= start.fmax_ev_per_angstrom:
        checks.append("force_threshold_not_met")
    stress_max = None
    if start.stress_fmax_ev_per_angstrom3 is not None:
        stress = np.asarray(frame["stress_tensile_ev_per_angstrom3"])
        if stress.shape != (6,) or stress.dtype.kind not in "fiu" or not np.isfinite(stress).all():
            raise MlpError("invalid_endpoint_stress")
        stress_max = float(np.abs(stress.astype(float)).max())
        if stress_max >= start.stress_fmax_ev_per_angstrom3:
            checks.append("stress_threshold_not_met")
    if bool(result["converged"]) != (not checks):
        raise MlpError("endpoint_convergence_mismatch")

    def nearest(atoms: Any) -> float:
        # Include the shortest nonzero self-image even for a one-site cell.
        reduce_cell: Callable[..., Any] = minkowski_reduce
        reduced, _ = reduce_cell(atoms.cell)
        distances = atoms.get_all_distances(mic=True)
        np.fill_diagonal(distances, np.inf)
        return float(min(np.linalg.norm(reduced, axis=1).min(), distances.min()))

    initial_min, final_min = nearest(before), nearest(after)
    transform = np.eye(3) if start.cell_mode == "fixed" else np.linalg.solve(before.cell.array, after.cell.array)
    principal = np.linalg.svd(transform, compute_uv=False) - 1
    mic: Callable[..., Any] = find_mic
    _, shifts = mic(after.positions - before.positions @ transform, after.cell, pbc=True)
    moved = int(np.argmax(shifts))
    if final_min < limits.min_distance_angstrom:
        checks.append("short_final_contact")
    if shifts[moved] > limits.max_displacement_angstrom:
        checks.append("large_nonaffine_displacement")
    if np.abs(principal).max() > limits.max_principal_strain:
        checks.append("large_cell_strain")
    if state is None:
        checks.append("unknown_electronic_state")
    if state and (state.charge or state.multiplicity != 1):
        checks.append("review_charge_and_spin_before_vasp")
    return dict(
        status="review" if checks else "preview_available", reasons=checks,
        model_sha256=TypeAdapter(SHA256).validate_python(result["model_sha256"]),
        initial_structure_sha256=start.structure_sha256(), input_pin_checked=bool(expected),
        electronic_state=result["electronic_state"], relaxation_status=result["status"],
        final_geometry_ordered_sha256=digest(frame["geometry"]), completed_steps=frame["step"],
        cell_mode=start.cell_mode, initial_volume_angstrom3=float(before.get_volume()),
        final_volume_angstrom3=float(after.get_volume()), principal_strain=principal.tolist(),
        initial_min_distance_angstrom=initial_min, final_min_distance_angstrom=final_min,
        max_nonaffine_displacement_angstrom=float(shifts[moved]), most_displaced_index_zero_based=moved,
        fixed_indices=fixed, final_active_fmax_ev_per_angstrom=fmax,
        fmax_target_ev_per_angstrom=start.fmax_ev_per_angstrom, final_stress_max_abs_ev_per_angstrom3=stress_max,
        stress_target_ev_per_angstrom3=start.stress_fmax_ev_per_angstrom3,
    )
