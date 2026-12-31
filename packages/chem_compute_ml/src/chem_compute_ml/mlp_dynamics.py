"""Segmented, fixed-cell ASE dynamics with digest-bound restarts."""

from __future__ import annotations

import io
import math
from time import perf_counter
from typing import Annotated, Literal

from pydantic import Field, FiniteFloat, StringConstraints, model_validator

from chem_compute_ml.mlp_fitting import PotentialArtifact, _failure, load_mlp_calculator
from chem_compute_ml.mlp_fitting_data import (
    SHA256,
    AtomIndex,
    GroupName,
    MlpElectronicState,
    MlpError,
    MlpGeometry,
    MlpInput,
    Vector,
    digest,
    geometry_key,
)

Positive = Annotated[FiniteFloat, Field(gt=0)]
Stride = Annotated[int, Field(strict=True, ge=1, le=2000)]
Step = Annotated[int, Field(strict=True, ge=0, le=2000)]
RngWord = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]


class RelaxationSettings(MlpInput):
    geometry: MlpGeometry
    electronic_state: MlpElectronicState | None = None
    fixed_indices: tuple[AtomIndex, ...] = Field(default=(), max_length=127)
    cell_mode: Literal["fixed", "variable"] = "fixed"
    steps: Annotated[int, Field(strict=True, ge=0, le=50)]
    fmax_ev_per_angstrom: Annotated[FiniteFloat, Field(gt=0, le=1)]
    max_step_angstrom: Annotated[FiniteFloat, Field(gt=0, le=0.2)]
    stress_fmax_ev_per_angstrom3: Annotated[FiniteFloat, Field(gt=0, le=5)] | None = None

    @model_validator(mode="after")
    def _cell_mode_requires_stress_threshold(self):
        if self.cell_mode == "variable" and self.stress_fmax_ev_per_angstrom3 is None:
            raise MlpError("variable_cell_requires_stress_threshold")
        if self.cell_mode == "fixed" and self.stress_fmax_ev_per_angstrom3 is not None:
            raise MlpError("fixed_cell_disallows_stress_threshold")
        return self

    def structure_sha256(self) -> str:
        """Ordered input, fixed sites and state, independent of optimizer or potential."""
        return digest(self.model_dump(mode="json", include={"geometry", "fixed_indices", "electronic_state"}))


def relax_mlp_geometry(settings, artifact, model_sha256):
    """Run a bounded fixed-cell ASE FIRE relaxation with a fitted model."""
    import numpy as np
    from ase.constraints import FixAtoms
    from ase.optimize import FIRE

    try:
        spec = RelaxationSettings.model_validate(settings)
        atoms = spec.geometry.to_ase()
        n = len(atoms)
        if len(set(spec.fixed_indices)) != len(spec.fixed_indices) or any(
            index >= n for index in spec.fixed_indices
        ):
            raise MlpError("invalid_fixed_indices")
        if len(spec.fixed_indices) == n:
            raise MlpError("no_mobile_atoms")
        payload = PotentialArtifact.model_validate(artifact)
        if spec.electronic_state != payload.electronic_state:
            raise MlpError("relaxation_electronic_state_mismatch")
        if spec.cell_mode == "variable":
            if not payload.stress_trained:
                raise MlpError("variable_cell_model_not_stress_trained")
            if not all(spec.geometry.pbc):
                raise MlpError("variable_cell_requires_fully_periodic_geometry")
            if spec.fixed_indices:
                raise MlpError("variable_cell_disallows_fixed_atoms")
            volume_per_atom = atoms.get_volume() / n
            low, high = payload.volume_per_atom_angstrom3
            if not low <= volume_per_atom <= high:
                raise MlpError("volume_outside_training_domain", volume_per_atom)
        atoms.calc = load_mlp_calculator(payload, model_sha256)
        if spec.fixed_indices:
            atoms.set_constraint(FixAtoms(indices=spec.fixed_indices))

        if spec.cell_mode == "variable":
            from ase.filters import FrechetCellFilter

            target = FrechetCellFilter(atoms)
        else:
            target = atoms

        def snapshot(step):
            active = atoms.get_forces()
            result = {
                "step": step,
                "cell_mode": spec.cell_mode,
                "stress_fmax_ev_per_angstrom3": spec.stress_fmax_ev_per_angstrom3,
                "geometry": MlpGeometry.from_ase(atoms).model_dump(mode="json"),
                "geometry_sha256": geometry_key(atoms),
                "energy_ev": float(atoms.get_potential_energy()),
                "raw_forces_ev_per_angstrom": atoms.get_forces(apply_constraint=False).tolist(),
                "active_fmax_ev_per_angstrom": float(np.linalg.norm(active, axis=1).max()),
            }
            if spec.cell_mode == "variable":
                stress = atoms.get_stress(voigt=True, apply_constraint=False, include_ideal_gas=False)
                if not np.isfinite(stress).all():
                    raise MlpError("nonfinite_relaxation_stress")
                result["stress_tensile_ev_per_angstrom3"] = stress.tolist()
                result["stress_max_abs_ev_per_angstrom3"] = float(np.abs(stress).max())
            return result

        first = final = snapshot(0)
        converged = first["active_fmax_ev_per_angstrom"] < spec.fmax_ev_per_angstrom
        if spec.cell_mode == "variable":
            converged = converged and (
                first["stress_max_abs_ev_per_angstrom3"] < spec.stress_fmax_ev_per_angstrom3
            )
    except (ValueError, RuntimeError, OverflowError, ImportError) as exc:
        return _failure(exc, "relaxation_setup")
    stop = None
    try:
        with FIRE(target, logfile=None, maxstep=spec.max_step_angstrom) as optimizer:
            if not converged and spec.cell_mode == "fixed":
                for _ in optimizer.irun(fmax=spec.fmax_ev_per_angstrom, steps=spec.steps):
                    if optimizer.nsteps:
                        final = snapshot(optimizer.nsteps)
                        converged = final["active_fmax_ev_per_angstrom"] < spec.fmax_ev_per_angstrom
            elif not converged:
                for step in range(1, spec.steps + 1):
                    optimizer.step()
                    volume_per_atom = atoms.get_volume() / len(atoms)
                    low, high = payload.volume_per_atom_angstrom3
                    if not low <= volume_per_atom <= high:
                        raise MlpError("variable_cell_volume_outside_training_domain", volume_per_atom)
                    distances = atoms.get_all_distances(mic=True)
                    np.fill_diagonal(distances, np.inf)
                    minimum_distance = float(distances.min())
                    if minimum_distance < payload.min_distance_angstrom:
                        raise MlpError("variable_cell_distance_outside_training_domain", minimum_distance)
                    final = snapshot(step)
                    converged = (
                        final["active_fmax_ev_per_angstrom"] < spec.fmax_ev_per_angstrom
                        and final["stress_max_abs_ev_per_angstrom3"] < spec.stress_fmax_ev_per_angstrom3
                    )
                    if converged:
                        break
    except (ValueError, RuntimeError, OverflowError, FloatingPointError) as exc:
        stop = _failure(exc, "relaxation_step")
    return {
        "status": "stopped" if stop else "ok" if converged else "partial",
        "stop": stop,
        "converged": converged,
        "completed_steps": final["step"],
        "optimizer": "ase.FIRE",
        "cell_mode": spec.cell_mode,
        "stress_fmax_ev_per_angstrom3": spec.stress_fmax_ev_per_angstrom3,
        "fixed_indices": list(spec.fixed_indices),
        "electronic_state": spec.electronic_state.model_dump(mode="json") if spec.electronic_state else None,
        "model_sha256": model_sha256,
        "runtime_versions": payload.runtime_versions,
        "initial_settings": spec.model_dump(mode="json"),
        "initial_structure_sha256": spec.structure_sha256(),
        "initial_active_fmax_ev_per_angstrom": first["active_fmax_ev_per_angstrom"],
        "final_active_fmax_ev_per_angstrom": final["active_fmax_ev_per_angstrom"],
        "frames": [final],
        "scientific_qualification": "not_assessed",
    }


class DynamicsRequest(MlpInput):
    trajectory_id: GroupName
    parent_id: GroupName
    metal_group: GroupName | None = Field(default=None, exclude_if=lambda value: value is None)
    rotation_group: GroupName | None = Field(default=None, exclude_if=lambda value: value is None)
    geometry: MlpGeometry
    electronic_state: MlpElectronicState | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    ensemble: Literal["nve", "nvt"]
    timestep_fs: Annotated[FiniteFloat, Field(gt=0, le=5)]
    seed: Annotated[int, Field(strict=True, ge=0, le=2**32 - 1)]
    fixed_indices: tuple[AtomIndex, ...] = Field(default=(), max_length=127)
    initial_temperature_k: Annotated[FiniteFloat, Field(ge=0, le=5000)] | None = None
    initial_momenta_ase: tuple[Vector, ...] | None = Field(default=None, max_length=128)
    temperature_k: Annotated[FiniteFloat, Field(gt=0, le=5000)] | None = None
    friction_per_fs: Annotated[FiniteFloat, Field(gt=0, le=0.5)] | None = None
    sample_stride: Stride = 1
    candidate_stride: Stride | None = None
    capture_boundary: bool = Field(default=False, exclude_if=lambda value: not value)
    record_stress: bool = Field(default=False, exclude_if=lambda value: not value)
    max_active_force_ev_per_angstrom: Positive
    max_step_displacement_angstrom: Positive
    max_temperature_k: Positive
    max_nve_drift_ev_per_mobile_atom: Positive | None = None

    @model_validator(mode="after")
    def _check_options(self):
        if (self.initial_temperature_k is None) == (self.initial_momenta_ase is None):
            raise MlpError("specify_exactly_one_initial_velocity_source")
        if self.ensemble == "nve":
            if self.temperature_k is not None or self.friction_per_fs is not None:
                raise MlpError("nve_disallows_thermostat")
            if self.max_nve_drift_ev_per_mobile_atom is None:
                raise MlpError("nve_requires_drift_limit")
        else:
            if self.temperature_k is None or self.friction_per_fs is None:
                raise MlpError("nvt_requires_temperature_and_friction")
            if self.max_nve_drift_ev_per_mobile_atom is not None:
                raise MlpError("nvt_disallows_nve_drift_limit")
        n = len(self.geometry.species)
        if len(set(self.fixed_indices)) != len(self.fixed_indices) or any(
            index >= n for index in self.fixed_indices
        ):
            raise MlpError("invalid_fixed_indices")
        if len(self.fixed_indices) == n:
            raise MlpError("no_mobile_atoms")
        if self.initial_momenta_ase is not None and len(self.initial_momenta_ase) != n:
            raise MlpError("momentum_atom_count_mismatch")
        return self


class Pcg64State(MlpInput):
    bit_generator: Literal["PCG64"]
    state: RngWord
    increment: RngWord
    has_uint32: Literal[0, 1]
    uinteger: Annotated[int, Field(strict=True, ge=0, lt=2**32)]

    @model_validator(mode="after")
    def _check_state(self):
        if int(self.increment, 16) % 2 != 1:
            raise MlpError("invalid_pcg64_state")
        return self

    @classmethod
    def from_rng(cls, rng):
        state = rng.bit_generator.state
        return cls(
            bit_generator="PCG64",
            state=format(state["state"]["state"], "032x"),
            increment=format(state["state"]["inc"], "032x"),
            has_uint32=state["has_uint32"],
            uinteger=state["uinteger"],
        )

    def restore(self, rng):
        rng.bit_generator.state = {
            "bit_generator": self.bit_generator,
            "state": {"state": int(self.state, 16), "inc": int(self.increment, 16)},
            "has_uint32": self.has_uint32,
            "uinteger": self.uinteger,
        }


class DynamicsCheckpoint(MlpInput):
    version: Literal["chem_compute_mlp.md_checkpoint.v1"]
    run_sha256: SHA256
    step: Step
    positions_angstrom: tuple[Vector, ...] = Field(min_length=1, max_length=128)
    momenta_ase: tuple[Vector, ...] = Field(min_length=1, max_length=128)
    initial_total_energy_ev: FiniteFloat
    rng_state: Pcg64State


def _initial_momenta(atoms, request, rng):
    import numpy as np
    from ase import units
    from ase.md.velocitydistribution import thermalize_momenta
    from ase.parallel import DummyMPI

    if request.initial_momenta_ase is not None:
        momenta = np.asarray(request.initial_momenta_ase)
        if request.fixed_indices and np.any(momenta[list(request.fixed_indices)] != 0):
            raise MlpError("fixed_atom_initial_momentum_nonzero")
        atoms.set_momenta(momenta)
    else:
        thermalize_momenta(
            atoms,
            temperature_K=request.initial_temperature_k,
            comm=DummyMPI(),
            rng=rng,
        )
    if not np.isfinite(atoms.get_kinetic_energy() / units.kB):
        raise MlpError("invalid_initial_kinetic_energy")


def _integrator(atoms, request, rng):
    from ase import units
    from ase.md.langevin import Langevin
    from ase.md.verlet import VelocityVerlet
    from ase.parallel import DummyMPI

    dt = request.timestep_fs * units.fs
    if request.ensemble == "nve":
        return VelocityVerlet(atoms, dt, logfile=None)
    return Langevin(
        atoms,
        dt,
        temperature_K=request.temperature_k,
        friction=request.friction_per_fs / units.fs,
        rng=rng,
        fixcm=False,
        comm=DummyMPI(),
        logfile=None,
    )


def _observation(atoms, spec, step, initial_energy=None):
    import numpy as np

    forces = atoms.get_forces()
    active_max = float(np.linalg.norm(forces, axis=1).max())
    potential = float(atoms.get_potential_energy())
    kinetic = float(atoms.get_kinetic_energy())
    temperature = float(atoms.get_temperature())
    total = potential + kinetic
    if not all(map(math.isfinite, (potential, kinetic, total, temperature, active_max))):
        raise MlpError("nonfinite_dynamics_observation")
    drift = None
    if spec.ensemble == "nve":
        drift = (
            0.0
            if initial_energy is None
            else abs(total - initial_energy) / (len(atoms) - len(spec.fixed_indices))
        )
    if active_max > spec.max_active_force_ev_per_angstrom:
        raise MlpError("active_force_limit_exceeded", active_max)
    if temperature > spec.max_temperature_k:
        raise MlpError("temperature_limit_exceeded", temperature)
    if drift is not None and drift > spec.max_nve_drift_ev_per_mobile_atom:
        raise MlpError("nve_energy_drift_exceeded", drift)
    observation = {
        "step": step,
        "time_fs": step * spec.timestep_fs,
        "potential_energy_ev": potential,
        "kinetic_energy_ev": kinetic,
        "total_energy_ev": total,
        "temperature_k": temperature,
        "max_active_force_ev_per_angstrom": active_max,
        "nve_abs_drift_ev_per_mobile_atom": drift,
    }
    if spec.record_stress:
        stress = atoms.get_stress(voigt=True, apply_constraint=False, include_ideal_gas=False)
        if not np.isfinite(stress).all():
            raise MlpError("nonfinite_dynamics_stress")
        observation["stress_tensile_ev_per_angstrom3"] = stress.tolist()
    return observation


def _sample(atoms, observation, spec):
    return {
        **observation,
        "geometry": MlpGeometry.from_ase(atoms).model_dump(mode="json"),
        "geometry_sha256": geometry_key(atoms),
        "momenta_ase": atoms.get_momenta().tolist(),
        "fixed_indices": list(spec.fixed_indices),
    }


def _temperature_summary(frames, spec):
    import numpy as np

    temperatures = np.asarray([frame["temperature_k"] for frame in frames])
    lag = None
    if len(temperatures) >= 3:
        left = temperatures[:-1] - temperatures[:-1].mean()
        right = temperatures[1:] - temperatures[1:].mean()
        denominator = np.linalg.norm(left) * np.linalg.norm(right)
        if denominator > 0:
            lag = float(np.clip(left @ right / denominator, -1, 1))
    return {
        "sample_count": len(temperatures),
        "sample_spacing_fs": spec.sample_stride * spec.timestep_fs,
        "mean_k": float(temperatures.mean()) if temperatures.size else None,
        "lag_one_correlation": lag,
        "thermostat_target_k": spec.temperature_k,
    }


def _boundary_geometry(atoms, step, spec):
    geometry = MlpGeometry.from_ase(atoms)
    geometry.to_ase()
    return {
        "step": step,
        "time_fs": step * spec.timestep_fs,
        "geometry": geometry.model_dump(mode="json"),
        "geometry_sha256": geometry_key(atoms),
    }


def _restore(atoms, spec, checkpoint, rng, run_sha):
    import numpy as np

    if checkpoint.run_sha256 != run_sha:
        raise MlpError("checkpoint_run_mismatch")
    positions, momenta = (
        np.asarray(checkpoint.positions_angstrom),
        np.asarray(checkpoint.momenta_ase),
    )
    if positions.shape != atoms.positions.shape or momenta.shape != positions.shape:
        raise MlpError("checkpoint_atom_count_mismatch")
    fixed = list(spec.fixed_indices)
    if not np.array_equal(positions[fixed], atoms.positions[fixed]) or np.any(momenta[fixed] != 0):
        raise MlpError("checkpoint_fixed_state_mismatch")
    atoms.set_positions(positions)
    atoms.set_momenta(momenta)
    checkpoint.rng_state.restore(rng)


def run_mlp_dynamics(
    request,
    artifact,
    model_sha256,
    *,
    segment_steps,
    checkpoint=None,
    checkpoint_sha256=None,
):
    """Run one segment, returning only accepted frames and a restart from the last good step.

    The caller persists the JSON result or extxyz bytes if desired. The restart digest
    should be retained independently of the restart data.
    """
    started = perf_counter()
    try:
        spec = DynamicsRequest.model_validate(request)
        if type(segment_steps) is not int or not 1 <= segment_steps <= 500:
            raise MlpError("segment_steps_out_of_range")
        payload = PotentialArtifact.model_validate(artifact)
        if spec.electronic_state != payload.electronic_state:
            raise MlpError("dynamics_electronic_state_mismatch")
        calculator = load_mlp_calculator(payload, model_sha256)
        return _run_segment(
            spec,
            calculator,
            model_sha256,
            payload.runtime_versions,
            payload.evidence_kinds,
            segment_steps,
            checkpoint,
            checkpoint_sha256,
            started,
        )
    except (ValueError, RuntimeError, OverflowError, ImportError) as exc:
        return _failure(exc, "dynamics_setup")


def _run_segment(
    spec,
    calculator,
    model_sha,
    versions,
    evidence_kinds,
    segment_steps,
    checkpoint,
    checkpoint_sha,
    started,
):
    import numpy as np
    from ase.constraints import FixAtoms

    atoms = spec.geometry.to_ase()
    atoms.calc = calculator
    if spec.fixed_indices:
        atoms.set_constraint(FixAtoms(indices=spec.fixed_indices))
    rng = np.random.Generator(np.random.PCG64(spec.seed))
    run_sha = digest(
        ["chem_compute_mlp.dynamics.v1", spec.model_dump(mode="json"), model_sha, versions]
    )
    if (checkpoint is None) != (checkpoint_sha is None):
        raise MlpError("checkpoint_and_sha256_required_together")
    step_start, initial_energy = 0, None
    if checkpoint is None:
        _initial_momenta(atoms, spec, rng)
    else:
        checkpoint = DynamicsCheckpoint.model_validate(checkpoint)
        if digest(checkpoint.model_dump(mode="json")) != checkpoint_sha:
            raise MlpError("checkpoint_digest_mismatch")
        _restore(atoms, spec, checkpoint, rng, run_sha)
        step_start, initial_energy = checkpoint.step, checkpoint.initial_total_energy_ev
    if step_start + segment_steps > 2000:
        raise MlpError("trajectory_step_budget_exceeded")
    observation = _observation(atoms, spec, step_start, initial_energy)
    if initial_energy is None:
        initial_energy = observation["total_energy_ev"]
    last_good = _sample(atoms, observation, spec)
    frames = [last_good] if step_start == 0 else []
    candidates = []
    accepted_positions = atoms.get_positions()
    accepted_momenta = atoms.get_momenta()
    accepted_observation = observation
    saved_rng = Pcg64State.from_rng(rng)
    integrator = _integrator(atoms, spec, rng)
    stop = None
    boundary = None
    max_drift = observation["nve_abs_drift_ev_per_mobile_atom"]
    for step in range(step_start + 1, step_start + segment_steps + 1):
        try:
            integrator.step()
            displacement = np.linalg.norm(atoms.positions - accepted_positions, axis=1)
            max_displacement = float(displacement.max())
            if (
                not math.isfinite(max_displacement)
                or max_displacement > spec.max_step_displacement_angstrom
            ):
                raise MlpError(
                    "step_displacement_limit_exceeded",
                    max_displacement if math.isfinite(max_displacement) else None,
                )
            observation = _observation(atoms, spec, step, initial_energy)
            sample_frame = step % spec.sample_stride == 0
            sample_candidate = (
                spec.candidate_stride is not None and step % spec.candidate_stride == 0
            )
            snapshot = (
                _sample(atoms, observation, spec) if sample_frame or sample_candidate else None
            )
        except (ValueError, RuntimeError, OverflowError, FloatingPointError) as exc:
            stop = {**_failure(exc, "integrate"), "rejected_step": step}
            if spec.capture_boundary and stop["code"].endswith("_outside_training_domain"):
                try:
                    boundary = _boundary_geometry(atoms, step, spec)
                except ValueError:
                    stop["boundary_geometry_unavailable"] = True
            break
        accepted_positions = atoms.get_positions()
        accepted_momenta = atoms.get_momenta()
        accepted_observation = observation
        saved_rng = Pcg64State.from_rng(rng)
        if max_drift is not None:
            max_drift = max(max_drift, observation["nve_abs_drift_ev_per_mobile_atom"])
        if sample_frame:
            frames.append(snapshot)
        if sample_candidate:
            candidates.append(_label_candidate(snapshot, spec, run_sha, model_sha))
    if stop is not None:
        atoms.set_positions(accepted_positions, apply_constraint=False)
        atoms.set_momenta(accepted_momenta, apply_constraint=False)
    last_good = _sample(atoms, accepted_observation, spec)
    new_checkpoint = DynamicsCheckpoint(
        version="chem_compute_mlp.md_checkpoint.v1",
        run_sha256=run_sha,
        step=last_good["step"],
        positions_angstrom=last_good["geometry"]["positions_angstrom"],
        momenta_ase=last_good["momenta_ase"],
        initial_total_energy_ev=initial_energy,
        rng_state=saved_rng,
    ).model_dump(mode="json")
    completed = new_checkpoint["step"] - step_start
    expected_frames = (
        new_checkpoint["step"] // spec.sample_stride - step_start // spec.sample_stride
    )
    expected_frames += int(step_start == 0)
    if len(frames) != expected_frames:
        raise MlpError("mlp_dynamics_sample_count_mismatch")
    elapsed = perf_counter() - started
    return {
        "status": "stopped" if stop else "ok",
        "stop": stop,
        "ensemble": spec.ensemble,
        "run_sha256": run_sha,
        "model_sha256": model_sha,
        "trajectory_id": spec.trajectory_id,
        "parent_id": spec.parent_id,
        **{
            key: getattr(spec, key)
            for key in ("metal_group", "rotation_group")
            if getattr(spec, key) is not None
        },
        "electronic_state": None
        if spec.electronic_state is None
        else spec.electronic_state.model_dump(),
        "segment_start_step": step_start,
        "end_step": new_checkpoint["step"],
        "completed_steps": completed,
        "sample_stride": spec.sample_stride,
        "expected_sampled_frames": expected_frames,
        "boundary": boundary,
        "frames": frames,
        "frames_sha256": digest(frames),
        "relabel_candidates": candidates,
        "relabel_candidates_sha256": digest(candidates),
        "checkpoint": new_checkpoint,
        "checkpoint_sha256": digest(new_checkpoint),
        "random_state": {
            "algorithm": saved_rng.bit_generator,
            "restored": step_start > 0 or checkpoint is not None,
            "used_for_thermostat": spec.ensemble == "nvt",
        },
        "momenta_restored": checkpoint is not None,
        "last_good": last_good,
        "max_nve_abs_drift_ev_per_mobile_atom": max_drift,
        "sampled_temperature": _temperature_summary(frames, spec),
        "runtime_versions": versions,
        "model_label_evidence_kinds": list(evidence_kinds),
        "scientific_qualification": "not_assessed",
        "wall_seconds": elapsed,
        "steps_per_second": completed / elapsed if elapsed > 0 else None,
    }


def _label_candidate(frame, spec, run_sha, model_sha):
    candidate_id = f"mlp-md.{run_sha[:20]}.{frame['step']}"
    return {
        "candidate_id": candidate_id,
        "candidate_ref": candidate_id,
        "comparison_group": spec.parent_id,
        "parent_id": spec.parent_id,
        "trajectory_id": spec.trajectory_id,
        "step": frame["step"],
        "time_fs": frame["time_fs"],
        "geometry": frame["geometry"],
        "geometry_sha256": frame["geometry_sha256"],
        "fixed_indices": frame["fixed_indices"],
        "model_sha256": model_sha,
        "prediction": {"energy_ev": frame["potential_energy_ev"]},
        "label_status": "unlabeled",
        "selection_reason": "trajectory_stride",
        "uncertainty": "not_estimated",
    }


def trajectory_segment_extxyz(result, *, candidates_only=False):
    """Serialize sampled frames or relabel candidates as ASE-readable extxyz text."""
    from ase.constraints import FixAtoms
    from ase.io.extxyz import write_extxyz

    if result["status"] not in ("ok", "stopped"):
        raise MlpError("segment_has_no_trajectory")
    field = "relabel_candidates" if candidates_only else "frames"
    rows = result[field]
    if digest(rows) != result[f"{field}_sha256"]:
        raise MlpError("segment_payload_digest_mismatch", field)
    stream = io.StringIO()
    for row in rows:
        atoms = MlpGeometry.model_validate(row["geometry"]).to_ase()
        atoms.info.update(
            trajectory_id=result["trajectory_id"],
            parent_id=result["parent_id"],
            md_step=row["step"],
            time_fs=row["time_fs"],
            model_sha256=result["model_sha256"],
            label_status="unlabeled",
        )
        if candidates_only:
            atoms.info["candidate_id"] = row["candidate_id"]
        else:
            atoms.set_momenta(row["momenta_ase"])
            atoms.info["mlp_energy_ev"] = row["potential_energy_ev"]
        if row["fixed_indices"]:
            atoms.set_constraint(FixAtoms(indices=row["fixed_indices"]))
        write_extxyz(stream, atoms, write_results=False)
    return stream.getvalue()
