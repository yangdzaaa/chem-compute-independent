"""Deterministic, checkpointable ASE NEB path exploration with a fitted MLP."""

from __future__ import annotations

import math
from copy import deepcopy
from time import perf_counter
from typing import Annotated, Literal

from pydantic import Field, FiniteFloat, model_validator

from chem_compute_ml.mlp_fitting import PotentialArtifact, _failure, load_mlp_calculator
from chem_compute_ml.mlp_fitting_data import (
    MlpElectronicState,
    MlpError,
    MlpGeometry,
    MlpInput,
    Name,
    digest,
    geometry_key,
)

Positive = Annotated[FiniteFloat, Field(gt=0)]


class NebRequest(MlpInput):
    trajectory_id: Name
    parent_id: Name
    initial: MlpGeometry
    final: MlpGeometry
    electronic_state: MlpElectronicState | None = None
    internal_images: Annotated[int, Field(strict=True, ge=1, le=16)] = 3
    spring_constant: Positive = 0.1
    steps: Annotated[int, Field(strict=True, ge=1, le=100)] = 12
    fmax_ev_per_angstrom: Positive = 0.05
    max_step_angstrom: Positive = 0.05
    interpolation: Literal["linear", "idpp"] = "linear"
    climb: bool = False
    candidate_count: Annotated[int, Field(strict=True, ge=1, le=8)] = 2
    fixed_indices: tuple[Annotated[int, Field(strict=True, ge=0, lt=128)], ...] = ()

    @model_validator(mode="after")
    def _compatible_endpoints(self):
        initial = self.initial.to_ase()
        final = self.final.to_ase()
        if initial.get_chemical_symbols() != final.get_chemical_symbols():
            raise MlpError("neb_endpoint_composition_mismatch")
        if initial.pbc.tolist() != final.pbc.tolist() or not all(initial.pbc):
            raise MlpError("neb_requires_matching_full_periodicity")
        if not (initial.cell.array == final.cell.array).all():
            raise MlpError("neb_endpoint_cell_mismatch")
        if len(set(self.fixed_indices)) != len(self.fixed_indices) or any(
            index >= len(initial) for index in self.fixed_indices
        ):
            raise MlpError("neb_fixed_indices_invalid")
        if self.initial.model_dump(mode="json") == self.final.model_dump(mode="json"):
            raise MlpError("neb_endpoints_identical")
        return self


class NebCheckpoint(MlpInput):
    version: Literal["chem_compute_mlp.neb_checkpoint.v1"]
    run_sha256: str
    step: Annotated[int, Field(strict=True, ge=0, le=100)]
    images: tuple[MlpGeometry, ...] = Field(min_length=3, max_length=18)


def _image_records(images, *, neb_forces=None):
    import numpy as np

    rows = []
    for index, image in enumerate(images):
        energy = float(image.get_potential_energy())
        forces = np.asarray(image.get_forces(apply_constraint=False), dtype=float)
        if not math.isfinite(energy) or not np.isfinite(forces).all():
            raise MlpError("neb_nonfinite_image")
        row = {
            "image": index,
            "geometry": MlpGeometry.from_ase(image).model_dump(mode="json"),
            "geometry_sha256": geometry_key(image),
            "energy_ev": energy,
            "raw_forces_ev_per_angstrom": forces.tolist(),
            "raw_fmax_ev_per_angstrom": float(np.linalg.norm(forces, axis=1).max()),
        }
        if neb_forces is not None and 0 < index < len(images) - 1:
            projected = np.asarray(neb_forces[index - 1], dtype=float)
            row["neb_forces_ev_per_angstrom"] = projected.tolist()
            row["neb_fmax_ev_per_angstrom"] = float(np.linalg.norm(projected, axis=1).max())
        rows.append(row)
    return rows


def _candidate_rows(envelope, request, model_sha):
    path = envelope["path"]
    internal = path[1:-1]
    ranked_energy = sorted(internal, key=lambda row: row["energy_ev"], reverse=True)
    ranked_force = sorted(
        internal, key=lambda row: row.get("neb_fmax_ev_per_angstrom", row["raw_fmax_ev_per_angstrom"]),
        reverse=True,
    )
    chosen = []
    for row, reason in [
        *[(row, "neb_barrier_neighborhood") for row in ranked_energy],
        *[(row, "neb_force_peak") for row in ranked_force],
    ]:
        if row["image"] in {item[0]["image"] for item in chosen}:
            continue
        chosen.append((row, reason))
        if len(chosen) == request.candidate_count:
            break
    rows = []
    for row, reason in chosen:
        geometry = deepcopy(row["geometry"])
        step = envelope["segment_start_step"] + row["image"]
        source = {
            "task_ref": envelope["run_sha256"],
            "source_kind": "mlp_neb",
            "model_sha256": model_sha,
            "candidate_ref": f"{envelope['run_sha256']}:image-{step}",
            "step": step,
        }
        rows.append({
            "candidate_id": f"mlp-neb.{envelope['run_sha256'][:20]}.{step}",
            "candidate_ref": source["candidate_ref"],
            "comparison_group": request.parent_id,
            "parent_id": request.parent_id,
            "trajectory_id": request.trajectory_id,
            "step": step,
            "time_fs": float(step),
            "geometry": geometry,
            "geometry_sha256": row["geometry_sha256"],
            "fixed_indices": list(request.fixed_indices),
            "model_sha256": model_sha,
            "prediction": {"energy_ev": row["energy_ev"]},
            "label_status": "unlabeled",
            "selection_reason": reason,
            "uncertainty": "not_estimated",
        })
    return rows


def _run_neb(request, calculator, model_sha, versions, *, segment_steps, checkpoint=None):
    import numpy as np
    from ase.constraints import FixAtoms
    from ase.mep import NEB

    spec = NebRequest.model_validate(request)
    initial, final = spec.initial.to_ase(), spec.final.to_ase()
    images = [initial.copy()]
    images.extend(initial.copy() for _ in range(spec.internal_images))
    images.append(final.copy())
    run_sha = digest([
        "chem_compute_mlp.neb.v1", spec.model_dump(mode="json"), model_sha, versions,
    ])
    if checkpoint is not None:
        saved = NebCheckpoint.model_validate(
            {key: value for key, value in checkpoint.items() if key != "_sha256"}
        )
        if saved.run_sha256 != run_sha:
            raise MlpError("neb_checkpoint_run_mismatch")
        if digest(saved.model_dump(mode="json")) != checkpoint.get("_sha256", digest(saved.model_dump(mode="json"))):
            raise MlpError("neb_checkpoint_digest_mismatch")
        if len(saved.images) != len(images):
            raise MlpError("neb_checkpoint_image_count_mismatch")
        images = [geometry.to_ase() for geometry in saved.images]
        step_start = saved.step
    else:
        step_start = 0
        for image in images:
            image.calc = calculator
            if spec.fixed_indices:
                image.set_constraint(FixAtoms(indices=spec.fixed_indices))
        neb = NEB(
            images,
            k=spec.spring_constant,
            climb=spec.climb,
            allow_shared_calculator=True,
            method="improvedtangent",
        )
        neb.interpolate(method=spec.interpolation, apply_constraint=True)
    for image in images:
        image.calc = calculator
        if spec.fixed_indices:
            image.set_constraint(FixAtoms(indices=spec.fixed_indices))
    neb = NEB(
        images,
        k=spec.spring_constant,
        climb=spec.climb,
        allow_shared_calculator=True,
        method="improvedtangent",
    )
    if checkpoint is None:
        neb.interpolate(method=spec.interpolation, apply_constraint=True)
    last_path = None
    converged = False
    steps_done = 0
    for step in range(step_start + 1, step_start + segment_steps + 1):
        neb_forces = neb.get_forces().reshape((spec.internal_images, len(initial), 3))
        path = _image_records(images, neb_forces=neb_forces)
        max_force = max(row["neb_fmax_ev_per_angstrom"] for row in path[1:-1])
        last_path = path
        steps_done = step - step_start
        if max_force <= spec.fmax_ev_per_angstrom:
            converged = True
            continue
        for index, force in enumerate(neb_forces, start=1):
            norms = np.linalg.norm(force, axis=1, keepdims=True)
            delta = force * np.minimum(1.0, spec.max_step_angstrom / np.maximum(norms, 1e-12))
            images[index].positions[:] += delta
    if last_path is None:
        neb_forces = neb.get_forces().reshape((spec.internal_images, len(initial), 3))
        last_path = _image_records(images, neb_forces=neb_forces)
    checkpoint_model = NebCheckpoint(
        version="chem_compute_mlp.neb_checkpoint.v1",
        run_sha256=run_sha,
        step=step_start + steps_done,
        images=tuple(MlpGeometry.from_ase(image) for image in images),
    ).model_dump(mode="json")
    checkpoint_sha = digest(checkpoint_model)
    envelope = {
        "status": "ok",
        "run_sha256": run_sha,
        "model_sha256": model_sha,
        "trajectory_id": spec.trajectory_id,
        "parent_id": spec.parent_id,
        "electronic_state": (
            None
            if spec.electronic_state is None
            else spec.electronic_state.model_dump(mode="json")
        ),
        "segment_start_step": step_start,
        "end_step": step_start + steps_done,
        "completed_steps": steps_done,
        "converged": converged,
        "path": last_path,
        "path_sha256": digest(last_path),
        "checkpoint": checkpoint_model,
        "checkpoint_sha256": checkpoint_sha,
        "relabel_candidates": [],
        "relabel_candidates_sha256": digest([]),
        "runtime_versions": versions,
        "scientific_qualification": "not_assessed",
    }
    envelope["relabel_candidates"] = _candidate_rows(envelope, spec, model_sha)
    envelope["relabel_candidates_sha256"] = digest(envelope["relabel_candidates"])
    envelope["barrier_ev"] = max(row["energy_ev"] for row in last_path) - last_path[0]["energy_ev"]
    envelope["endpoint_energy_difference_ev"] = last_path[-1]["energy_ev"] - last_path[0]["energy_ev"]
    envelope["candidate_count"] = len(envelope["relabel_candidates"])
    return envelope


def run_mlp_neb(
    request,
    artifact,
    model_sha256,
    *,
    segment_steps=None,
    checkpoint=None,
    checkpoint_sha256=None,
):
    started = perf_counter()
    try:
        spec = NebRequest.model_validate(request)
        if segment_steps is None:
            segment_steps = spec.steps
        if type(segment_steps) is not int or not 1 <= segment_steps <= spec.steps:
            raise MlpError("neb_segment_steps_out_of_range")
        payload = PotentialArtifact.model_validate(artifact)
        if spec.electronic_state != payload.electronic_state:
            raise MlpError("neb_electronic_state_mismatch")
        if checkpoint is not None:
            if checkpoint_sha256 is None or digest(checkpoint) != checkpoint_sha256:
                raise MlpError("neb_checkpoint_digest_mismatch")
            checkpoint = {**checkpoint, "_sha256": checkpoint_sha256}
        calculator = load_mlp_calculator(payload, model_sha256)
        result = _run_neb(
            spec,
            calculator,
            model_sha256,
            payload.runtime_versions,
            segment_steps=segment_steps,
            checkpoint=checkpoint,
        )
        result["wall_seconds"] = perf_counter() - started
        result["steps_per_second"] = result["completed_steps"] / result["wall_seconds"]
        return result
    except (ValueError, RuntimeError, OverflowError, ImportError) as exc:
        return _failure(exc, "neb_setup")
