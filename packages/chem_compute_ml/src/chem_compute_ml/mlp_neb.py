"""Bounded, fixed-cell ASE NEB with JSON checkpoints of accepted bands."""

from __future__ import annotations

import math
from time import perf_counter
from typing import Annotated, Literal

from pydantic import Field, FiniteFloat, model_validator

from chem_compute_ml.mlp_fitting import PotentialArtifact, _failure, load_mlp_calculator
from chem_compute_ml.mlp_fitting_data import (
    SHA256,
    GroupName,
    MlpElectronicState,
    MlpError,
    MlpGeometry,
    MlpInput,
    Vector,
    digest,
    geometry_key,
)

VERSION = "chem_compute_mlp.neb.v2"
Positive = Annotated[FiniteFloat, Field(gt=0)]


class NebRequest(MlpInput):
    trajectory_id: GroupName
    parent_id: GroupName
    metal_group: GroupName | None = None
    rotation_group: GroupName | None = None
    initial: MlpGeometry
    final: MlpGeometry
    electronic_state: MlpElectronicState | None = None
    internal_images: Annotated[int, Field(strict=True, ge=1, le=16)] = 3
    spring_constant: Positive = 0.1
    steps: Annotated[int, Field(
        strict=True, ge=1, le=100, description="Total number of FIRE updates across all segments.",
    )] = 12
    fmax_ev_per_angstrom: Positive = 0.05
    max_step_angstrom: Annotated[FiniteFloat, Field(gt=0, le=0.2)] = 0.05
    max_raw_force_ev_per_angstrom: Positive | None = None
    interpolation: Literal["linear", "idpp"] = "linear"
    climb: bool = False
    candidate_count: Annotated[int, Field(strict=True, ge=1, le=8)] = 2
    fixed_indices: tuple[Annotated[int, Field(strict=True, ge=0, lt=128)], ...] = ()

    @model_validator(mode="after")
    def _compatible_endpoints(self):
        if any(len(g.species) != len(g.positions_angstrom) for g in (self.initial, self.final)):
            raise MlpError("atom_count_mismatch")
        if self.initial.species != self.final.species:
            raise MlpError("neb_endpoint_composition_mismatch")
        if not all(self.initial.pbc) or self.initial.pbc != self.final.pbc:
            raise MlpError("neb_requires_matching_full_periodicity")
        if self.initial.cell_angstrom != self.final.cell_angstrom:
            raise MlpError("neb_endpoint_cell_mismatch")
        if len(set(self.fixed_indices)) != len(self.fixed_indices) or any(
            index >= len(self.initial.species) for index in self.fixed_indices
        ):
            raise MlpError("neb_fixed_indices_invalid")
        if any(
            self.initial.positions_angstrom[index] != self.final.positions_angstrom[index]
            for index in self.fixed_indices
        ):
            raise MlpError("neb_fixed_endpoint_coordinates_differ")
        if self.initial == self.final:
            raise MlpError("neb_endpoints_identical")
        return self


class FireState(MlpInput):
    velocity: tuple[FiniteFloat, ...] | None = Field(max_length=16 * 128 * 3)
    dt: Positive
    mixing: Positive
    positive_steps: Annotated[int, Field(strict=True, ge=0, le=100)]


class NebCheckpoint(MlpInput):
    version: Literal["chem_compute_mlp.neb.v2"]
    run_sha256: SHA256
    step: Annotated[int, Field(strict=True, ge=0, le=100)]
    internal_positions: tuple[tuple[Vector, ...], ...] = Field(min_length=1, max_length=16)
    fire: FireState


def _candidate_rows(path, count):
    internal = path[1:-1]
    peak = max(internal, key=lambda row: row["energy_ev"])
    force = max(internal, key=lambda row: row["raw_fmax_ev_per_angstrom"])
    triggers = {peak["image"]: ["neb_energy_peak"]}
    triggers.setdefault(force["image"], []).append("neb_raw_force_peak")
    ranked = [peak, force, *sorted(
        internal, key=lambda row: (abs(row["image"] - peak["image"]), row["image"])
    )]
    chosen = dict((row["image"], row) for row in ranked)
    return [
        {
            "image": index,
            "path_distance_angstrom": row["path_distance_angstrom"],
            "geometry_sha256": row["geometry_sha256"],
            "triggers": triggers.get(index, ["neb_energy_peak_neighbor"]),
        }
        for index, row in list(chosen.items())[:count]
    ]


def _band_snapshot(neb, calculator, force_limit):
    import numpy as np
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.geometry import find_mic

    path = []
    distance = 0.0
    evaluations = 0
    for index, image in enumerate(neb.images):
        if image.calc is None or image.calc.check_state(image, tol=0):
            image.calc = calculator
            try:
                raw = image.get_forces(apply_constraint=False)
                energy = float(image.get_potential_energy())
            except (ValueError, RuntimeError, NotImplementedError) as exc:
                raise MlpError("neb_image_evaluation_failed", {
                    "image": index, "cause": _failure(exc, "neb_image"),
                }) from exc
            image.calc = SinglePointCalculator(image, energy=energy, forces=raw)
            evaluations += 1
        raw = image.get_forces(apply_constraint=False)
        energy = float(image.get_potential_energy())
        norm = float(np.linalg.norm(raw, axis=1).max())
        if not math.isfinite(energy) or not math.isfinite(norm):
            raise MlpError("neb_nonfinite_image", index)
        if force_limit is not None and norm > force_limit:
            raise MlpError("neb_raw_force_limit_exceeded", {"image": index, "fmax": norm})
        if index:
            delta, _ = find_mic(
                image.positions - neb.images[index - 1].positions, image.cell, image.pbc,
            )
            spacing = float(np.linalg.norm(delta))
            if spacing <= 1e-10:
                raise MlpError("neb_adjacent_images_coincide", index)
            distance += spacing
        path.append({
            "image": index, "path_distance_angstrom": distance, "energy_ev": energy,
            "geometry": MlpGeometry.from_ase(image).model_dump(mode="json"),
            "geometry_sha256": geometry_key(image), "raw_forces_ev_per_angstrom": raw.tolist(),
            "raw_fmax_ev_per_angstrom": norm,
        })
    with np.errstate(divide="ignore", invalid="ignore"):
        projected = neb.get_forces().reshape((-1, len(neb.images[0]), 3))
    if not np.isfinite(projected).all():
        raise MlpError("neb_nonfinite_projected_force")
    for row, force in zip(path[1:-1], projected, strict=True):
        row["neb_forces_ev_per_angstrom"] = force.tolist()
        row["neb_fmax_ev_per_angstrom"] = float(np.linalg.norm(force, axis=1).max())
    return path, evaluations


def _fire_state(optimizer):
    return FireState(
        velocity=None if optimizer.vel is None else optimizer.vel.tolist(),
        dt=optimizer.dt, mixing=optimizer.a, positive_steps=optimizer.Nsteps,
    )


def _run_neb(request, calculator, model_sha, versions, *, segment_steps, checkpoint=None,
             checkpoint_sha256=None):
    import numpy as np
    from ase.constraints import FixAtoms
    from ase.mep import NEB
    from ase.optimize import FIRE

    spec = NebRequest.model_validate(request)
    run_sha = digest([VERSION, spec.model_dump(mode="json"), model_sha, versions])
    initial, final = spec.initial.to_ase(), spec.final.to_ase()
    images = [initial.copy() for _ in range(spec.internal_images + 1)] + [final]
    if spec.fixed_indices:
        for image in images:
            image.set_constraint(FixAtoms(indices=spec.fixed_indices))
    band = NEB(images, k=spec.spring_constant, climb=spec.climb, method="improvedtangent")
    if (checkpoint is None) != (checkpoint_sha256 is None):
        raise MlpError("neb_checkpoint_and_digest_required_together")
    if checkpoint is None:
        band.interpolate(method=spec.interpolation, mic=True, apply_constraint=True)
        saved = None
    else:
        if digest(checkpoint) != checkpoint_sha256:
            raise MlpError("neb_checkpoint_digest_mismatch")
        saved = NebCheckpoint.model_validate(checkpoint)
        if saved.run_sha256 != run_sha:
            raise MlpError("neb_checkpoint_run_mismatch")
        expected = (spec.internal_images, len(initial), 3)
        positions = np.asarray(saved.internal_positions)
        fixed = list(spec.fixed_indices)
        if positions.shape != expected or not np.all(positions[:, fixed] == initial.positions[fixed]):
            raise MlpError("neb_checkpoint_band_mismatch")
        if saved.fire.velocity is not None and len(saved.fire.velocity) != math.prod(expected):
            raise MlpError("neb_checkpoint_optimizer_shape_mismatch")
        band.set_positions(positions.reshape((-1, 3)))
    step_start = saved.step if saved is not None else 0
    if segment_steps is None:
        segment_steps = spec.steps - step_start
    elif type(segment_steps) is not int or segment_steps < 1 or step_start + segment_steps > spec.steps:
        raise MlpError("neb_step_budget_exceeded")
    if segment_steps < 0:
        raise MlpError("neb_step_budget_exceeded")
    path, evaluations = _band_snapshot(band, calculator, spec.max_raw_force_ev_per_angstrom)
    stop = None
    end = step_start
    with FIRE(band, logfile=None, maxstep=spec.max_step_angstrom) as optimizer:
        if saved is not None:
            optimizer.vel = None if saved.fire.velocity is None else np.asarray(saved.fire.velocity)
            optimizer.dt, optimizer.a, optimizer.Nsteps = (
                saved.fire.dt, saved.fire.mixing, saved.fire.positive_steps,
            )
        accepted_state = _fire_state(optimizer)
        for step in range(step_start + 1, step_start + segment_steps + 1):
            if max(row["neb_fmax_ev_per_angstrom"] for row in path[1:-1]) <= spec.fmax_ev_per_angstrom:
                break
            old_positions = band.get_positions().copy()
            try:
                optimizer.step()
                trial, count = _band_snapshot(band, calculator, spec.max_raw_force_ev_per_angstrom)
                accepted_state = _fire_state(optimizer)
            except (ValueError, RuntimeError, NotImplementedError, FloatingPointError) as exc:
                band.set_positions(old_positions)
                stop = {**_failure(exc, "neb_step"), "rejected_step": step}
                break
            path, end, evaluations = trial, step, evaluations + count
    checkpoint = NebCheckpoint(
        version=VERSION, run_sha256=run_sha, step=end, fire=accepted_state,
        internal_positions=tuple(row["geometry"]["positions_angstrom"] for row in path[1:-1]),
    ).model_dump(mode="json")
    candidates = _candidate_rows(path, spec.candidate_count)
    peak = max(path, key=lambda row: row["energy_ev"])
    residual = max(row["neb_fmax_ev_per_angstrom"] for row in path[1:-1])
    # The optimizer never moves endpoints. Report their constrained forces
    # separately using the SinglePointCalculator data already on the band.
    endpoint_forces = {
        name: float(np.linalg.norm(images[index].get_forces(), axis=1).max())
        for name, index in (("initial", 0), ("final", -1))
    }
    return {
        "status": "stopped" if stop else "ok", "stop": stop,
        "path_version": VERSION, "run_sha256": run_sha, "model_sha256": model_sha,
        "trajectory_id": spec.trajectory_id, "parent_id": spec.parent_id,
        **{key: getattr(spec, key) for key in ("metal_group", "rotation_group")
           if getattr(spec, key) is not None},
        "electronic_state": spec.electronic_state.model_dump(mode="json") if spec.electronic_state else None,
        "segment_start_step": step_start, "end_step": end, "completed_steps": end - step_start,
        "converged": residual <= spec.fmax_ev_per_angstrom and stop is None,
        "neb_fmax_target_ev_per_angstrom": spec.fmax_ev_per_angstrom,
        "fixed_indices": list(spec.fixed_indices),
        "endpoint_active_fmax_ev_per_angstrom": endpoint_forces,
        "neb_fmax_ev_per_angstrom": residual, "path": path, "path_sha256": digest(path),
        "checkpoint": checkpoint, "checkpoint_sha256": digest(checkpoint),
        "relabel_candidates": candidates, "relabel_candidates_sha256": digest(candidates),
        "barrier_ev": peak["energy_ev"] - path[0]["energy_ev"],
        "peak_image": peak["image"], "peak_interior": 0 < peak["image"] < len(path) - 1,
        "endpoint_energy_difference_ev": path[-1]["energy_ev"] - path[0]["energy_ev"],
        "method": "ase.improvedtangent", "optimizer": "ase.FIRE",
        "accepted_band_image_evaluations": evaluations, "runtime_versions": versions,
        "scientific_qualification": "not_assessed",
    }


def run_mlp_neb(request, artifact, model_sha256, *, segment_steps=None, checkpoint=None,
                checkpoint_sha256=None):
    started = perf_counter()
    try:
        spec = NebRequest.model_validate(request)
        payload = PotentialArtifact.model_validate(artifact)
        if spec.electronic_state != payload.electronic_state:
            raise MlpError("neb_electronic_state_mismatch")
        calculator = load_mlp_calculator(payload, model_sha256)
        result = _run_neb(
            spec, calculator, model_sha256, payload.runtime_versions,
            segment_steps=segment_steps,
            checkpoint=checkpoint, checkpoint_sha256=checkpoint_sha256,
        )
        result["wall_seconds"] = perf_counter() - started
        return result
    except (ValueError, RuntimeError, OverflowError, ImportError, NotImplementedError) as exc:
        return _failure(exc, "neb_setup")
