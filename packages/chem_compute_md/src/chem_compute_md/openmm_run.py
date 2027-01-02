"""Bounded local OpenMM runs with independently committed production segments."""

import fcntl
import hashlib
import json
import math
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

from chem_compute_core.runtime_support import JsonDict
from pydantic import BaseModel, ConfigDict, Field, model_validator

from chem_compute_md.plumed_input import RestraintWindow


class DistanceUmbrella(RestraintWindow):
    """One periodic harmonic distance window active from minimization through production."""

    distance_pair: list[int] = Field(
        min_length=2, max_length=2, description="Two distinct zero-based particle indices"
    )
    center: float = Field(gt=0, description="Equilibrium minimum-image distance in nm")
    k: float = Field(gt=0, description="k in kJ/mol/nm^2 for 0.5*k*(distance-center)^2")


def _distance_grid(grid: JsonDict, seeds: list[int]) -> list[DistanceUmbrella]:
    windows = [
        DistanceUmbrella.model_validate({**row, "distance_pair": grid["distance_pair"]})
        for row in grid["windows"]
    ]
    if not 2 <= len(windows) <= 8 or len(seeds) % len(windows):
        raise ValueError("provide one distinct seed per window in each complete umbrella grid")
    edges = grid["edges_nm"]
    if (
        not 2 <= len(edges) <= 10001
        or edges[0] < 0
        or not all(math.isfinite(x) for x in edges)
        or any(a >= b for a, b in pairwise(edges))
        or not edges[0] <= windows[0].center < windows[-1].center < edges[-1]
        or any(a.center >= b.center for a, b in pairwise(windows))
    ):
        raise ValueError(
            "grid edges and umbrella centers must increase; centers must lie inside the grid"
        )
    return windows


def _analysis_inputs(grid: JsonDict, runs: list[JsonDict]) -> JsonDict:
    import numpy as np

    from chem_compute_md.online import analysis_times

    windows = [run["bias_window"] for run in runs]
    first = windows[0]
    clock = first["step_clock"]
    steps = np.array([clock["first_step"], first["expected_last_step"]], dtype=np.int64)
    return dict(
        trajectory_windows=windows,
        topology=runs[0]["interface_inputs"]["topology"],
        temperature_k=first["temperature_k"],
        distance_pair=first["distance_pair"],
        cv_unit=first["cv_unit"],
        edges=grid["edges_nm"],
        time_range_ps=analysis_times(steps, clock).tolist(),
        overlap_only=True,
    )


def _prepare_umbrella(
    prepared: tuple[Any, Any, str], info: JsonDict, window: DistanceUmbrella
) -> tuple[Any, Any, str]:
    import numpy as np
    import openmm as mm

    pair = window.distance_pair
    if len(set(pair)) != 2 or min(pair) < 0 or max(pair) >= info["particles"]:
        raise ValueError("distance_pair requires distinct zero-based indices in this topology")
    cell = np.asarray(info["cell_nm"])
    if not np.array_equal(cell, np.diag(cell.diagonal())) or 2 * window.center >= min(
        cell.diagonal()
    ):
        raise ValueError(
            "distance umbrella requires an orthorhombic cell and center below half its shortest side"
        )
    gro, top, xml = prepared
    system = mm.XmlSerializer.deserialize(xml)
    if any(system.isVirtualSite(i) for i in pair) or any(
        set(system.getConstraintParameters(i)[:2]) == set(pair)
        for i in range(system.getNumConstraints())
    ):
        raise ValueError("distance umbrella requires real particles without a pair constraint")
    if any(force.getForceGroup() == 31 for force in system.getForces()):
        raise ValueError("OpenMM force group 31 is already in use")
    # OpenMM 8.6.1 reports CustomBondForce bonds to the barostat even
    # inside a CustomCVForce. A compound distance term leaves the original
    # molecular groups intact (covered by the cross-boundary pair test).
    bias = mm.CustomCompoundBondForce(2, "0.5*k*(distance(p1,p2)-r0)^2")
    bias.addPerBondParameter("k")
    bias.addPerBondParameter("r0")
    bias.addBond(pair, [window.k, window.center])
    bias.setUsesPeriodicBoundaryConditions(True)
    bias.setForceGroup(31)
    system.addForce(bias)
    return gro, top, mm.XmlSerializer.serialize(system)


def _umbrella_evidence(sim, run, window, protocol, topology_info):
    import numpy as np
    from openmm import unit

    state = sim.context.getState(energy=True, positions=True, groups={31})
    xyz = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    lengths = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer).diagonal()
    a, b = window.distance_pair
    delta = xyz[a] - xyz[b]
    distance = float(np.linalg.norm(delta - np.rint(delta / lengths) * lengths))
    energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    if not math.isfinite(energy) or not math.isfinite(distance):
        raise ValueError("nonfinite distance umbrella endpoint")
    run["umbrella_endpoint"] = dict(
        distance_nm=distance,
        bias_kj_mol=energy,
        molecules=len(sim.context.getMolecules()),
    )
    if run["complete"]:
        from chem_compute_md.trajectory_sources import umbrella_window_digest

        first, *rest = run["interface_inputs"]["paths"]
        run["bias_window"] = dict(
            path=first,
            continuations=rest,
            segment_sha256=[segment["files"]["trajectory.trr"] for segment in run["segments"]],
            distance_pair=window.distance_pair,
            center=window.center,
            k=window.k,
            temperature_k=protocol.temperature_k,
            cv_unit="nm",
            step_interval=protocol.output_stride,
            step_clock=run["interface_inputs"]["step_clock"],
            expected_last_step=run["last_step"],
        )
        record = run["bias_window"]
        order = topology_info["atom_order_sha256"]
        # Compare the force-field sources, including TOP includes. The resolved
        # XML contains the starting box and the bias itself, which vary by window.
        ensemble = hashlib.sha256(
            json.dumps(
                [
                    [item["sha256"] for item in topology_info["topology_sources"]],
                    protocol.cutoff_nm,
                    protocol.pressure_bar,
                ]
            ).encode()
        ).hexdigest()
        record["openmm_source"] = dict(
            seed=run["seed"],
            atom_order_sha256=order,
            ensemble_sha256=ensemble,
        )
        record["openmm_source"]["window_sha256"] = umbrella_window_digest(
            record, record["segment_sha256"], order, ensemble
        )


class OpenMMProtocol(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)

    temperature_k: float = Field(gt=0)
    pressure_bar: float = Field(gt=0)
    dt_ps: float = Field(gt=0)
    friction_per_ps: float = Field(gt=0)
    cutoff_nm: float = Field(gt=0)
    em_iterations: int = Field(ge=1, le=5000)
    max_force_kj_mol_nm: float = Field(gt=0)
    nvt_steps: int = Field(ge=1, le=20000)
    npt_steps: int = Field(ge=1, le=20000)
    barostat_interval: int = Field(ge=1)
    production_ensemble: Literal["npt", "nvt"] = Field(
        default="npt",
        description="For unbiased NVT production, freeze each seed's cell at the NPT endpoint.",
    )
    record_current: bool = Field(
        default=False,
        description="NVT only. Append total fixed-charge current from native half-step velocities to thermo.tsv.",
    )
    production_steps: int = Field(ge=2, le=200000)
    segment_steps: int = Field(ge=1, le=20000)
    output_stride: int = Field(ge=1)
    platform: Literal["Reference", "CPU", "CUDA", "OpenCL"] = "Reference"

    @model_validator(mode="after")
    def check_sampling(self):
        if self.segment_steps % self.output_stride or self.production_steps % self.segment_steps:
            raise ValueError(
                "output stride must divide segments and segments must divide production"
            )
        if self.production_steps < 2 * self.output_stride:
            raise ValueError("production requires two or more saved frames")
        if self.production_steps // self.segment_steps > 256:
            raise ValueError("production exceeds 256 segments")
        if self.record_current and self.production_ensemble != "nvt":
            raise ValueError("record_current requires NVT production")
        if self.npt_steps < self.barostat_interval:
            raise ValueError("NPT must include a barostat attempt")
        return self


def _hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _missing_warmup_hint(seed_dir, protocol):
    """Recognize a possible child for recovery advice only, never as verified evidence."""
    end = protocol.nvt_steps + protocol.npt_steps + protocol.production_steps + protocol.segment_steps
    child = seed_dir / f"production-{end:09}"
    record = child / "record.json"
    if not child.is_symlink() and not record.is_symlink() and record.is_file():
        try:
            data = json.loads(record.read_text())
        except (ValueError, OSError):
            data = None
        if isinstance(data, dict) and isinstance(data.get("extension_parent"), dict):
            return (
                "Found an unverified extension record, not an original run. A child alone "
                "cannot establish the chain. Reopen the original extend_from request (parent directory and "
                "parent checkpoint digest, child output_dir) with execute=true, max_segments=0. "
                "Use next_extend_from for a new preview; omitting history branches instead."
            )
    return (
        "missing equilibration checkpoint. Restore the original seed archive including "
        "equilibrated and production records and "
        "state.chk files. Trajectory frames or snapshots cannot restore checkpoint state."
    )


def _read_record(directory, identity, start, stop):
    if directory.is_symlink() or (directory / "record.json").is_symlink():
        raise ValueError(f"symlink in checkpoint segment {directory.name}")
    if not (directory / "record.json").is_file():
        raise ValueError(f"missing {directory.name}/record.json; restore the original segment")
    record = json.loads((directory / "record.json").read_text())
    if not isinstance(record, dict) or not isinstance(record.get("files"), dict):
        raise ValueError(f"invalid checkpoint record at {directory.name}")
    if start is None and not isinstance(record.get("equilibration"), dict):
        raise ValueError("missing OpenMM equilibration evidence")
    if (record.get("identity"), record.get("start_step"), record.get("end_step")) != (
        identity,
        start,
        stop,
    ):
        raise ValueError(f"checkpoint identity or step mismatch at {directory.name}")
    names = {"state.chk", "trajectory.trr", "thermo.tsv"} if start is not None else {"state.chk"}
    if set(record.get("files", {})) != names:
        raise ValueError(f"missing output identity at {directory.name}")
    for name, digest in record["files"].items():
        file = directory / name
        if not file.is_symlink() and not file.is_file():
            hint = " Trajectory frames cannot replace checkpoint state." if name == "state.chk" else ""
            raise ValueError(
                f"missing {directory.name}/{name}; restore the original file matching record.json."
                + hint
            )
        if file.is_symlink() or _hash(file) != digest:
            raise ValueError(f"output identity changed at {directory.name}/{name}")
    return record


def _commit(directory, sim, record, writer=None):
    with TemporaryDirectory(prefix=".openmm-", dir=directory.parent) as temporary:
        pending = Path(temporary)
        if writer is not None:
            writer(pending)
        sim.saveCheckpoint(str(pending / "state.chk"))
        record["files"] = {path.name: _hash(path) for path in pending.iterdir()}
        (pending / "record.json").write_text(json.dumps(record, allow_nan=False))
        pending.rename(directory)
    return record


def _build(prepared, protocol, seed):
    import openmm as mm
    from openmm import app

    gro, top, system_xml = prepared
    system = mm.XmlSerializer.deserialize(system_xml)
    barostat = mm.MonteCarloBarostat(
        protocol.pressure_bar,
        protocol.temperature_k,
        protocol.barostat_interval if protocol.production_ensemble == "npt" else 0,
    )
    barostat.setRandomNumberSeed(seed)
    system.addForce(barostat)
    integrator = mm.LangevinMiddleIntegrator(
        protocol.temperature_k, protocol.friction_per_ps, protocol.dt_ps
    )
    integrator.setRandomNumberSeed(seed)
    try:
        platform = mm.Platform.getPlatformByName(protocol.platform)
    except Exception as exc:
        raise ValueError(f"OpenMM platform {protocol.platform} is unavailable") from exc
    properties = {}
    if protocol.platform == "CPU":
        requested = int(os.environ.get("OPENMM_CPU_THREADS", "8"))
        if requested < 1:
            raise ValueError("OPENMM_CPU_THREADS must be positive")
        properties["Threads"] = str(min(8, requested, os.cpu_count() or 1))
    sim = app.Simulation(top.topology, system, integrator, platform, properties)
    xml = mm.XmlSerializer.serialize(system)
    return sim, barostat, gro.positions, hashlib.sha256(xml.encode()).hexdigest()


def _cell_nm(sim: Any) -> list[list[float]]:
    from openmm import unit

    return [
        list(row)
        for row in sim.context.getState().getPeriodicBoxVectors().value_in_unit(unit.nanometer)
    ]


class _MinimizationRejected(ValueError):
    def __init__(self, message: str, diagnostic: JsonDict):
        super().__init__(message)
        self.diagnostic = diagnostic


def _rigid_triplet_diagnostic(sim, forces, limit):
    """Diagnostic only: unweighted Cartesian projection, one 9 x 3 solve per triangle."""
    import numpy as np
    from openmm import unit

    system = sim.system
    n = system.getNumParticles()
    # Small homogeneous boxes only. Reject mixed sites, partial constraints and
    # inter-residue links before requesting any coordinates from the Context.
    if not 0 < n <= 768 or n % 3 or system.getNumConstraints() != n:
        return None
    groups = [tuple(a.index for a in r.atoms()) for r in sim.topology.residues()]
    if groups != [(i, i + 1, i + 2) for i in range(0, n, 3)]:
        return None
    edges = [{} for _ in groups]
    for index in range(n):
        i, j, distance = system.getConstraintParameters(index)
        if i == j or i // 3 != j // 3:
            return None
        edges[i // 3][tuple(sorted((i % 3, j % 3)))] = distance.value_in_unit(unit.nanometer)
    if len(edges[0]) != 3 or any(row != edges[0] for row in edges):
        return None
    masses = [system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(n)]
    if masses != masses[:3] * len(groups) or not all(math.isfinite(m) and m > 0 for m in masses):
        return None
    tolerance = sim.integrator.getConstraintTolerance()
    if not math.isfinite(tolerance) or tolerance <= 0:
        return None
    state = sim.context.getState(positions=True)
    xyz = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    residual = peak = 0.0
    for start in range(0, n, 3):
        jacobian = np.zeros((3, 3, 3))
        for k, ((i, j), length) in enumerate(edges[0].items()):
            # OpenMM constraints use direct displacements, not minimum images.
            delta = xyz[start + i] - xyz[start + j]
            r = np.linalg.norm(delta)
            if not (0 < r < math.inf and 0 < length < math.inf):
                return None
            residual = max(residual, abs(float(r) / length - 1))
            jacobian[k, i] = delta / r
            jacobian[k, j] = -jacobian[k, i]
        matrix = jacobian.reshape(3, 9).T
        f = forces[start : start + 3].reshape(9)
        multipliers, _, rank, singular = np.linalg.lstsq(matrix, f, rcond=None)
        if rank != 3 or singular[-1] <= math.sqrt(np.finfo(float).eps) * singular[0]:
            return None
        tangent = (f - matrix @ multipliers).reshape(3, 3)
        value = float(np.linalg.norm(tangent, axis=1).max())
        if not math.isfinite(value):
            return None
        peak = max(peak, value)
    result = dict(
        scope="Identical three-site constrained triangles only; Cartesian tangent projection, "
        "not mass-weighted dynamics or a convergence test. Raw atom force still rejects this run.",
        raw_max_force_kj_mol_nm=float(np.linalg.norm(forces, axis=1).max()),
        requested_max_force_kj_mol_nm=limit,
        constraint_tolerance=tolerance,
        max_relative_constraint_error=residual,
        constraints_within_tolerance=residual <= tolerance,
    )
    if residual <= tolerance:
        result["tangent_max_force_kj_mol_nm"] = peak
    return result


def _equilibrate(sim, barostat, positions, protocol, seed):
    import numpy as np
    from openmm import OpenMMException, unit

    barostat.setFrequency(0)
    sim.context.reinitialize()
    sim.context.setPositions(positions)
    minimizer_tolerance = protocol.max_force_kj_mol_nm / math.sqrt(3 * len(positions))
    sim.minimizeEnergy(tolerance=minimizer_tolerance, maxIterations=protocol.em_iterations)
    forces = sim.context.getState(forces=True).getForces(asNumpy=True)
    force_limit = float(
        np.linalg.norm(forces.value_in_unit(unit.kilojoule_per_mole / unit.nanometer), axis=1).max()
    )
    if not math.isfinite(force_limit) or force_limit > protocol.max_force_kj_mol_nm:
        message = f"minimization maximum atom force {force_limit:g} exceeds requested tolerance"
        if math.isfinite(force_limit):
            try:
                diagnostic = _rigid_triplet_diagnostic(
                    sim, forces.value_in_unit(unit.kilojoule_per_mole / unit.nanometer),
                    protocol.max_force_kj_mol_nm,
                )
            except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError, OpenMMException):
                diagnostic = None
            if diagnostic:
                raise _MinimizationRejected(message, diagnostic)
        raise ValueError(message)
    sim.context.setVelocitiesToTemperature(protocol.temperature_k, seed)
    conversion = _temperature_conversion(sim.system)["kelvin_per_kinetic_kj_mol"]

    def endpoint():
        state = sim.context.getState(energy=True)
        kinetic = state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
        potential = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        volume = state.getPeriodicBoxVolume().value_in_unit(unit.nanometer**3)
        if not np.isfinite([kinetic, potential, volume]).all() or volume <= 0 or kinetic < 0:
            raise ValueError(f"invalid OpenMM warmup state at step {sim.currentStep}")
        return dict(
            step=sim.currentStep,
            temperature_k=conversion * kinetic if conversion is not None else None,
            potential_kj_mol=potential,
            volume_nm3=volume,
        )

    sim.step(protocol.nvt_steps)
    nvt = endpoint()
    barostat.setFrequency(protocol.barostat_interval)
    sim.context.reinitialize(preserveState=True)
    sim.step(protocol.npt_steps)
    npt = endpoint()
    if protocol.production_ensemble == "nvt":
        npt["cell_nm"] = _cell_nm(sim)
        # Freeze before the first checkpoint. _build also starts fresh
        # contexts with a disabled barostat when resuming these runs.
        barostat.setFrequency(0)
        sim.context.reinitialize(preserveState=True)
    return {
        "max_force_kj_mol_nm": force_limit,
        "nvt_end_step": protocol.nvt_steps,
        "npt_end_step": sim.currentStep,
        "endpoint_evidence": {"NVT": nvt, "NPT": npt},
        "thermalization_status": "unassessed_from_endpoints",
    }


@contextmanager
def _trr_writer(md: Any, path: Path) -> Iterator[Callable[..., None]]:
    """Write coordinates in native nm and ps, including in non-ASCII workdirs."""
    try:
        writer = md.open(str(path), "w")
    except UnicodeEncodeError:
        if str(path).isascii():
            raise
        try:
            from MDAnalysis.lib.formats.libmdaxdr import TRRFile  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ValueError(
                "MDTraj could not open this TRR path. Install MDAnalysis for "
                "non-ASCII output paths and resume with the same inputs."
            ) from exc

        # Use the same private staging directory and the same raw XDR layout:
        # coordinates and box only, no velocity or force arrays.
        with TRRFile(str(path), "w") as raw:

            def write(positions: Any, *, time: Any, step: Any, box: Any) -> None:
                for x, t, s, cell in zip(positions, time, step, box, strict=True):
                    raw.write(x, None, None, cell, int(s), float(t), 0.0, len(x))

            yield write
    else:
        with writer:
            yield writer.write


def _write_segment(directory, sim, protocol, barostat, stop, fixed_cell=None, charges=None):
    import mdtraj as md
    import numpy as np
    from openmm import unit

    from .openmm_thermo import CURRENT_FIELDS, FIELDS

    # MDTraj accepts consecutive frames in one call. Bound buffering by
    # both frames and positions, including a shorter final batch.
    particles = sim.system.getNumParticles()
    capacity = min(
        256, protocol.segment_steps // protocol.output_stride, max(1, 65536 // particles)
    )
    positions = np.empty((capacity, particles, 3), dtype=np.float32)
    cells = np.empty((capacity, 3, 3), dtype=np.float32)
    times = np.empty(capacity, dtype=np.float32)
    steps = np.empty(capacity, dtype=np.int32)
    saved = 0
    with (
        _trr_writer(md, directory / "trajectory.trr") as write_frames,
        (directory / "thermo.tsv").open("w") as thermo,
    ):
        thermo.write("\t".join(FIELDS + (CURRENT_FIELDS if charges is not None else [])) + "\n")
        while sim.currentStep < stop:
            sim.step(protocol.output_stride)
            state = sim.context.getState(positions=True, energy=True, velocities=charges is not None)
            step = sim.currentStep
            time = state.getTime().value_in_unit(unit.picosecond)
            _check_time(time, step, protocol.dt_ps)
            xyz = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
            cell = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
            potential = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            kinetic = state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
            pressure = barostat.computeCurrentPressure(sim.context).value_in_unit(unit.bar)
            if fixed_cell is not None and not np.array_equal(cell, fixed_cell):
                raise ValueError(f"OpenMM NVT cell changed at step {step}")
            volume = np.linalg.det(cell)
            if (
                not np.isfinite([time, potential, kinetic, pressure, volume]).all()
                or not np.isfinite(xyz).all()
                or volume <= 0
            ):
                raise ValueError(f"nonfinite OpenMM production state at step {step}")
            positions[saved], cells[saved] = xyz, cell
            times[saved], steps[saved] = time, step
            saved += 1
            if saved == capacity or step == stop:
                if not all(np.isfinite(v[:saved]).all() for v in (positions, cells, times)):
                    raise ValueError("OpenMM output exceeds TRR single precision range")
                write_frames(
                    positions[:saved],
                    time=times[:saved],
                    step=steps[:saved],
                    box=cells[:saved],
                )
                saved = 0
            extra = ""
            if charges is not None:
                velocity = state.getVelocities(asNumpy=True).value_in_unit(
                    unit.nanometer / unit.picosecond
                )
                current = charges @ velocity
                if not np.isfinite(current).all():
                    raise ValueError(f"nonfinite OpenMM current at step {step}")
                # Staggered leapfrog velocities are not synchronous with positions.
                velocity_ps = (step - 0.5) * protocol.dt_ps
                extra = f"\t{velocity_ps:.17g}" + "".join(f"\t{value:.17g}" for value in current)
            thermo.write(
                f"{step}\t{time:.12g}\t{potential:.12g}\t{kinetic:.12g}\t{pressure:.12g}\t{volume:.12g}{extra}\n"
            )


def _check_time(time_ps: float, step: int, dt_ps: float) -> None:
    if not math.isclose(time_ps, step * dt_ps, rel_tol=1e-9, abs_tol=1e-10):
        raise ValueError(
            f"OpenMM time {time_ps:g} ps disagrees with step {step} and dt {dt_ps:g} ps"
        )


def _total_mass_da(system: Any) -> float | None:
    """Only a true virtual site can safely contribute zero simulated mass."""
    from openmm import unit

    if not system.usesPeriodicBoundaryConditions():
        return None
    masses = []
    for i in range(system.getNumParticles()):
        value = system.getParticleMass(i).value_in_unit(unit.dalton)
        if not (0 < value < math.inf or (value == 0 and system.isVirtualSite(i))):
            return None
        masses.append(value)
    total = math.fsum(masses)
    return total if total else None


def _temperature_conversion(system):
    from openmm import CMMotionRemover, unit

    mobile = [system.getParticleMass(i) > 0 * unit.dalton for i in range(system.getNumParticles())]
    dof = 3 * sum(mobile)
    for i in range(system.getNumConstraints()):
        a, b, _ = system.getConstraintParameters(i)
        dof -= int(mobile[a] or mobile[b])
    if any(isinstance(force, CMMotionRemover) for force in system.getForces()):
        dof -= 3
    gas_constant = unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole / unit.kelvin)
    return dict(
        degrees_of_freedom=dof,
        kelvin_per_kinetic_kj_mol=2 / (dof * gas_constant) if dof > 0 else None,
    )


def _segment_output(segment, record):
    return dict(
        path=str(segment / "trajectory.trr"),
        checkpoint_path=str(segment / "state.chk"),
        thermo_path=str(segment / "thermo.tsv"),
        start_step=record["start_step"],
        end_step=record["end_step"],
        context_restarted=record.get("context_restarted"),
        files=record["files"],
        parent_checkpoint_sha256=record.get("parent_checkpoint_sha256"),
    )


def _barostat_schedule(segments, protocol):
    """Estimate MC proposals, never acceptance or exact stochastic continuation.

    OpenMM b399af4 MonteCarloBarostatImpl starts its counter at zero per
    Context. ContextImpl checkpoints do not serialize its adaptation counters.
    A fresh production Context also loses any partial proposal interval.
    """
    if protocol.production_ensemble == "nvt":
        return dict(
            status="disabled_nvt",
            restarted_at_steps=[s["start_step"] for s in segments if s["context_restarted"]],
            unrecorded_start_steps=[
                s["start_step"] for s in segments if type(s["context_restarted"]) is not bool
            ],
            interrupted_intervals_at_steps=[],
            scheduled_attempts=0,
            continuous_attempts=0,
            interpretation="No pressure control in production; cell fixed at each NPT endpoint.",
        )
    interval = protocol.barostat_interval
    phase = protocol.npt_steps % interval
    warmup = protocol.nvt_steps + protocol.npt_steps
    continuous = (phase + segments[-1]["end_step"] - warmup) // interval
    restarted = []
    unknown = []
    shifted = []
    attempts = 0
    for segment in segments:
        start = segment["start_step"]
        if type(segment["context_restarted"]) is not bool:
            unknown.append(start)
        elif segment["context_restarted"]:
            restarted.append(start)
            if phase and not unknown:
                shifted.append(start)
            phase = 0
        count, phase = divmod(phase + segment["end_step"] - start, interval)
        attempts += count
    if unknown:
        status = "unrecorded_boundaries"
    elif not attempts:
        status = "no_production_attempts"
    elif shifted:
        status = "shifted_schedule"
    elif restarted:
        status = "adaptation_unverified"
    else:
        status = "single_context"
    return dict(
        status=status,
        restarted_at_steps=restarted,
        unrecorded_start_steps=unknown,
        interrupted_intervals_at_steps=shifted,
        scheduled_attempts=None if unknown else attempts,
        continuous_attempts=continuous,
        interpretation=(
            "Estimated production attempts from the per-context counter, not accepted moves. "
            "A new context may reset proposal timing and adaptive volume scale."
        ),
    )


def _explicit_elements(topology, amber) -> list[int] | None:
    # Both OpenMM loaders can guess elements from atom names if atomic
    # numbers are absent. Never turn a guessed force-field type into a label.
    if amber:
        declared = topology._prmtop.has_atomic_number
    else:
        declared = all(
            topology._atomTypes[fields[1]][2] is not None
            for name, count in topology._molecules
            if count
            for fields in topology._moleculeTypes[name].atoms
        )
    elements = [a.element for a in topology.topology.atoms()]
    if not declared or None in elements:
        return None
    return [element.atomic_number for element in elements]


def _export_final_frame(
    seed_dir, numbers, run, sim, protocol, *, gro_source=None, top=None, label_top=None,
    exclusive=False,
):
    """Publish the last saved structure only after matching it to the live checkpoint."""
    import mdtraj as md
    import numpy as np
    from openmm import unit

    from chem_compute_md.online import check_trr_records
    from chem_compute_md.trajectory_stream import _open_xdr

    last = run["segments"][-1]
    records = check_trr_records(last["path"], sim.system.getNumParticles())
    with _open_xdr(md, last["path"]) as reader:
        if len(reader) != records or records != protocol.segment_steps // protocol.output_stride:
            raise ValueError("unexpected final TRR frame count")
        reader.seek(len(reader) - 1)
        xyz, times, steps, boxes = reader.read(n_frames=1)[:4]
    state = sim.context.getState(positions=True, velocities=gro_source is not None)
    positions = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    cell = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
    time_ps = run["last_step"] * protocol.dt_ps
    if (
        len(steps) != 1
        or steps[0] != run["last_step"]
        or not math.isclose(times[0], time_ps, rel_tol=1e-7)
        or not np.isfinite(xyz).all()
        or not np.isfinite(boxes).all()
        or np.linalg.det(boxes[0]) <= 0
        or not np.array_equal(xyz[0], positions.astype(np.float32))
        or not np.array_equal(boxes[0], cell.astype(np.float32))
    ):
        raise ValueError("final TRR frame disagrees with OpenMM checkpoint")
    # Do not collide with an earlier, already archived export retaining OpenMM aliases.
    gro_name = "final.top.gro" if label_top is not None else "final.gro"
    path = seed_dir / (gro_name if gro_source is not None else "final.extxyz")
    with TemporaryDirectory(prefix=".openmm-", dir=seed_dir) as temporary:
        staging = Path(temporary) / path.name
        if gro_source is not None:
            from chem_compute_md.openmm_gro import write_final_gro

            velocities = state.getVelocities(asNumpy=True).value_in_unit(
                unit.nanometer / unit.picosecond
            )
            extra = write_final_gro(
                staging, gro_source, run, positions, velocities, cell, time_ps, label_top=label_top
            )
            extra.update(
                length_unit="nm", structure_inputs=dict(coordinate=str(path), topology=top)
            )
        else:
            from ase import Atoms
            from ase.io import write

            atoms = Atoms(
                numbers=numbers,
                positions=xyz[0].astype(float) * 10,
                cell=boxes[0].astype(float) * 10,
                pbc=True,
                info=dict(
                    md_step=run["last_step"],
                    md_time_ps=time_ps,
                    seed=run["seed"],
                    source_trr_sha256=last["files"]["trajectory.trr"],
                ),
            )
            write(staging, atoms, format="extxyz", write_results=False)
            extra = dict(
                length_unit="angstrom",
                scope="Geometry only, original TRR images and topology order; no velocities or labels.",
            )
        digest = _hash(staging)
        try:
            os.link(staging, path)
            reused = False
        except FileExistsError:
            if exclusive:
                raise ValueError("GRO destination already exists; choose a fresh directory") from None
            if path.is_symlink() or not path.is_file() or _hash(path) != digest:
                raise ValueError(f"existing final frame differs or is unsafe: {path}") from None
            reused = True
    return dict(
        status="verified",
        path=str(path),
        sha256=digest,
        reused=reused,
        step=run["last_step"],
        time_ps=time_ps,
        source_trr_sha256=last["files"]["trajectory.trr"],
        **extra,
    )


def _bind_interface(
    run: JsonDict, topology_info: JsonDict, analysis_topology: Path, numbers: list[int] | None
) -> None:
    from chem_compute_md.trajectory_sources import interface_trajectory_digest

    inputs = run["interface_inputs"]
    identity = run["input_identity"]
    # The serialized System includes the barostat seed. Compare the physical
    # inputs instead, including force field includes and any applied restraint.
    protocol = identity["protocol"]
    ensemble = hashlib.sha256(
        json.dumps(
            [
                [item["sha256"] for item in topology_info["topology_sources"]],
                {
                    k: protocol[k]
                    for k in (
                        "temperature_k",
                        "pressure_bar",
                        "cutoff_nm",
                        "dt_ps",
                        "friction_per_ps",
                        "barostat_interval",
                        "production_ensemble",
                    )
                    if k in protocol
                },
                identity.get("distance_umbrella"),
            ],
            sort_keys=True,
        ).encode()
    ).hexdigest()
    key = "coordinate_sha256" if analysis_topology.suffix.lower() == ".gro" else "topology_sha256"
    elements = hashlib.sha256(bytes(numbers)).hexdigest() if numbers is not None else None
    segments = [segment["files"]["trajectory.trr"] for segment in run["segments"]]
    inputs["openmm_binding"] = {
        "ensemble_sha256": ensemble,
        "last_step": run["last_step"],
        "segments_sha256": segments,
        **({"atomic_numbers_sha256": elements} if elements is not None else {}),
        "trajectory_sha256": interface_trajectory_digest(
            run["seed"],
            inputs["step_clock"],
            inputs["step_interval"],
            run["last_step"],
            topology_info[key],
            segments,
            ensemble,
            elements,
        ),
    }


def _advance(
    seed_dir,
    analysis_topology,
    prepared,
    topology_info,
    protocol,
    seed,
    max_segments,
    numbers,
    export,
    export_gro,
    umbrella,
    activity,
    charges,
    extension=None,
):
    import openmm as mm
    from openmm import unit

    warmup = seed_dir / "equilibrated"
    if not warmup.exists() and any(seed_dir.glob("production-*")):
        raise ValueError(_missing_warmup_hint(seed_dir, protocol))
    sim, barostat, positions, system_hash = _build(prepared, protocol, seed)
    recorded = protocol.model_dump(mode="json")
    if not protocol.record_current:
        recorded.pop("record_current")
    if protocol.production_ensemble == "npt":
        # Preserve the exact checkpoint identity for original NPT runs.
        recorded.pop("production_ensemble")
    identity = {
        "version": 1,
        "openmm": mm.__version__,
        "platform": protocol.platform,
        "seed": seed,
        "coordinate_sha256": topology_info["coordinate_sha256"],
        "topology_sha256": topology_info["topology_sha256"],
        "system_sha256": system_hash,
        "protocol": recorded,
    }
    if charges is not None:
        identity["ordered_charges_sha256"] = hashlib.sha256(charges.astype("<f8")).hexdigest()
        identity["base_system_sha256"] = topology_info["system_sha256"]
    if umbrella is not None:
        identity["distance_umbrella"] = umbrella.model_dump()
    warmup_step = protocol.nvt_steps + protocol.npt_steps
    restarted = warmup.exists()
    if extension and not restarted:
        raise ValueError(_missing_warmup_hint(seed_dir, protocol))
    if restarted:
        warmup_record = _read_record(warmup, identity, None, warmup_step)
    elif max_segments == 0:
        raise ValueError("missing equilibration checkpoint; verification never starts a run")
    else:
        activity["execution_performed"] = True
        equilibration = _equilibrate(sim, barostat, positions, protocol, seed)
        warmup_record = _commit(
            warmup,
            sim,
            dict(
                identity=identity,
                start_step=None,
                end_step=warmup_step,
                equilibration=equilibration,
            ),
        )
        activity["files_written"] = True

    segments = []
    latest = warmup
    reused = 0
    created = 0
    missing = False
    unchecked = []
    parent = warmup_record["files"]["state.chk"]
    for offset in range(0, protocol.production_steps, protocol.segment_steps):
        start = warmup_step + offset
        stop = start + protocol.segment_steps
        segment = seed_dir / f"production-{stop:09}"
        if not segment.exists():
            missing = True
            continue
        if missing:
            raise ValueError("OpenMM production segments contain a gap")
        record = _read_record(segment, identity, start, stop)
        if "parent_checkpoint_sha256" not in record:
            unchecked.append(stop)
        elif record["parent_checkpoint_sha256"] != parent:
            raise ValueError(f"OpenMM checkpoint parent mismatch at {segment.name}")
        parent = record["files"]["state.chk"]
        latest = segment
        segments.append(_segment_output(segment, record))
        reused += 1
    if max_segments == 0 and not segments:
        raise ValueError("no committed production segment; verification never propagates")
    step = warmup_step + reused * protocol.segment_steps
    target = warmup_step + protocol.production_steps
    branch = {}
    if extension:
        from .openmm_thermo import extension_parent

        if missing or unchecked:
            raise ValueError("extension requires complete production with verified checkpoint parents")
        if parent != extension["checkpoint_sha256"]:
            raise ValueError("extension parent checkpoint digest mismatch")
        if set(seed_dir.glob("production-*")) != {Path(s["path"]).parent for s in segments}:
            raise ValueError("unexpected production directories after the original target")
        destination = extension["output"]
        # Consume the complete ordered history before planning a single new segment.
        # On verification, also consume the final directory (pinned by its record).
        for link in [*extension["history"], None]:
            target += protocol.segment_steps
            branch = dict(extension_parent=extension_parent(
                identity, warmup_record["files"]["state.chk"], segments,
            ))
            seed_dir = (destination if link is None else Path(link["output_dir"])) / seed_dir.name
            if link is None and not extension["verify"]:
                break
            latest = seed_dir / f"production-{target:09}"
            if seed_dir.is_symlink():
                raise ValueError("symlink in extension seed directory")
            if set(seed_dir.glob("production-*")) != {latest} or (seed_dir / "equilibrated").exists():
                raise ValueError(f"expected exactly one extension segment ending at step {target}")
            record = _read_record(latest, identity, step, target)
            if (record.get("extension_parent") != branch["extension_parent"]
                    or record.get("parent_checkpoint_sha256") != parent
                    or record.get("context_restarted") is not True):
                raise ValueError("extension checkpoint parent mismatch")
            parent = record["files"]["state.chk"]
            if link is not None and link["checkpoint_sha256"] != parent:
                raise ValueError(f"extension history checkpoint digest mismatch at step {target}")
            segments.append(_segment_output(latest, record))
            reused += 1
            step = target
    sim.loadCheckpoint(str(latest / "state.chk"))
    if sim.currentStep != step:
        raise ValueError("OpenMM checkpoint contains an unexpected step")
    _check_time(sim.context.getTime().value_in_unit(unit.picosecond), step, protocol.dt_ps)
    fixed_cell = None
    if protocol.production_ensemble == "nvt":
        fixed_cell = _cell_nm(sim)
        if fixed_cell != warmup_record["equilibration"].get("endpoint_evidence", {}).get(
            "NPT", {}
        ).get("cell_nm"):
            raise ValueError("OpenMM NVT checkpoint does not match the NPT endpoint cell")
    if extension and max_segments:
        # Only reserve a fresh destination after loading the pinned parent and checking its clock.
        destination.mkdir()
        activity["files_written"] = True
        seed_dir.mkdir()
    while step < target and created < max_segments:
        activity["execution_performed"] = True
        stop = step + protocol.segment_steps
        segment = seed_dir / f"production-{stop:09}"
        record = _commit(
            segment,
            sim,
            dict(
                identity=identity,
                start_step=step,
                end_step=stop,
                parent_checkpoint_sha256=parent,
                context_restarted=restarted and created == 0,
                **branch,
            ),
            lambda parent, end=stop: _write_segment(
                parent, sim, protocol, barostat, end, fixed_cell, charges
            ),
        )
        activity["files_written"] = True
        segments.append(_segment_output(segment, record))
        parent = record["files"]["state.chk"]
        created += 1
        step = stop
    run = dict(
        seed=seed,
        production_ensemble=protocol.production_ensemble,
        last_step=step,
        reused_segments=reused,
        new_segments=created,
        checkpoint_chain=dict(
            status="unrecorded_parents" if unchecked else "verified_parents",
            equilibrated_sha256=warmup_record["files"]["state.chk"],
            last_checkpoint_sha256=parent,
            unverified_parent_end_steps=unchecked,
            bitwise_continuation_verified=False,
            barostat=_barostat_schedule(segments, protocol),
        ),
        complete=step == target,
        **branch,
        segments=segments,
        interface_inputs=dict(
            paths=[row["path"] for row in segments],
            topology=str(analysis_topology),
            discard_ps=0,
            stride=1,
            seed=seed,
            step_interval=protocol.output_stride,
            step_clock=dict(
                dt_ps=protocol.dt_ps,
                origin_ps=0,
                max_step_gap=protocol.output_stride,
                first_step=warmup_step + protocol.output_stride,
            ),
            expected_last_step=step,
        ),
        temperature=_temperature_conversion(sim.system),
        total_mass_da=_total_mass_da(sim.system),
        equilibration=warmup_record["equilibration"],
        input_identity=identity,
    )
    _bind_interface(run, topology_info, analysis_topology, numbers)
    if umbrella is not None:
        _umbrella_evidence(sim, run, umbrella, protocol, topology_info)
    external = extension.get("gro_directory") if extension else None
    if external is not None and (
        not run["complete"] or created or extension["gro_pin"] != _gro_pin(run)
    ):
        raise ValueError("export_verified_gro does not match the verified extension endpoint")
    for key, enabled in (("final_frame", export), ("final_gro", export_gro)):
        if not enabled or not run["complete"]:
            continue
        try:
            run[key] = _export_final_frame(
                external if external is not None else seed_dir,
                numbers,
                run,
                sim,
                protocol,
                exclusive=external is not None,
                gro_source=analysis_topology if key == "final_gro" else None,
                label_top=prepared[1]
                if key == "final_gro" and topology_info.get("gro_openmm_aliases")
                else None,
                top=topology_info["topology_sources"][0]["path"] if key == "final_gro" else None,
            )
            if key == "final_gro":
                from .openmm_gro import nonbonded_settings, velocity_scope

                run[key].update(
                    velocity_scope(sim.system, topology_info["atom_blocks"]),
                    **nonbonded_settings(sim.system),
                    nonbonded_method=topology_info["nonbonded_method"],
                    cutoff_nm=topology_info["cutoff_nm"],
                )
            if not run[key]["reused"]:
                activity["files_written"] = True
        except (
            OSError,
            ValueError,
            ImportError,
            RuntimeError,
            EOFError,
            mm.OpenMMException,
        ) as exc:
            # A derived-file conflict does not invalidate the completed run.
            run[key] = dict(status="blocked", diagnostic=str(exc))
    return run


def _gro_pin(run):
    return dict(
        step=run["last_step"],
        checkpoint_sha256=run["checkpoint_chain"]["last_checkpoint_sha256"],
        trajectory_sha256=run["interface_inputs"]["openmm_binding"]["trajectory_sha256"],
    )


def minimization_action(runs):
    """Also used when rendering old partial receipts with generic resume advice."""
    failures = [r["minimization_diagnostic"] for r in runs if r.get("minimization_diagnostic")]
    if len(failures) != len(runs):
        return (
            "Raw force rejected minimization for diagnosed seeds; no checkpoint for those seeds. "
            "Check constraint errors and tangent residuals. Review other seeds separately; "
            "preserve their checkpoints."
        )
    prefix = "Raw force rejected minimization; no checkpoint to resume. "
    if not all(d.get("constraints_within_tolerance") is True for d in failures):
        return prefix + "Check constraint lengths, initial geometry and topology before interpreting forces."
    if all(
        isinstance(d.get("tangent_max_force_kj_mol_nm"), (float, int))
        and isinstance(d.get("requested_max_force_kj_mol_nm"), (float, int))
        and 0 <= d["tangent_max_force_kj_mol_nm"] <= d["requested_max_force_kj_mol_nm"]
        for d in failures
    ):
        return prefix + (
            "Small tangent residual: review forces normal to constraints and the raw-force criterion. "
            "Not convergence or permission to change the threshold."
        )
    return prefix + (
        "Check contacts and tangent forces. If still high, compare a larger minimization "
        "iteration budget at unchanged threshold in a fresh directory."
    )


def _production_action(runs, target, segment_steps):
    """A segment budget cannot extend the protocol recorded in a checkpoint."""
    if any(row.get("minimization_diagnostic") for row in runs):
        return minimization_action(runs)
    if any("error" in row for row in runs):
        return (
            "Check replica errors and the original inputs, seed and protocol. Changing "
            "production_steps is not a checkpoint extension. Verify the archive with "
            "max_segments=0 and both exports off before any retry."
        )
    if any(row["checkpoint_chain"]["status"] != "verified_parents" for row in runs):
        return "Check unverified checkpoint parents before interpreting continuity or resuming."
    pending = [row for row in runs if not row["complete"]]
    if pending:
        first = pending[0]
        return (
            f"Seed {first['seed']} at step {first['last_step']} of {target}. To resume within "
            f"the original target, keep inputs and protocol; max_segments=1 advances up to "
            f"{segment_steps} steps per enabled seed. Not an independent replica."
        )
    if not any(row["new_segments"] for row in runs):
        return (
            f"Already at original target step {target}; no new production. "
            "max_segments cannot extend the run. Do not edit "
            "production_steps in place. For one unbiased seed preview extend_from in a fresh "
            "directory. Completion is not equilibration."
        )
    return (
        f"Reached original target step {target}. Check measured temperature and sampling "
        "before interpreting geometry. Completion is not equilibration."
    )


def _extension_record(root: Path, directory: str) -> dict:
    """Read one explicitly supplied extension root. Do not search for parents."""
    path = Path(directory)
    if (path.is_symlink() or not path.is_dir() or root == path.resolve()
            or not path.resolve().is_relative_to(root)):
        raise ValueError("expected an extension directory under the evidence root")
    seeds = list(path.glob("seed-*"))
    if len(seeds) != 1 or seeds[0].is_symlink() or not seeds[0].is_dir():
        raise ValueError("expected one OpenMM extension seed directory")
    segments = list(seeds[0].glob("production-*"))
    if len(segments) != 1 or segments[0].is_symlink() or not segments[0].is_dir():
        raise ValueError("expected one committed extension segment")
    file = segments[0] / "record.json"
    if file.is_symlink() or not file.is_file():
        raise ValueError("missing extension record.json")
    record = json.loads(file.read_bytes())
    if not isinstance(record, dict) or not isinstance(record.get("extension_parent"), dict):
        raise ValueError("expected an OpenMM extension record")
    seed, end = record["identity"]["seed"], record["end_step"]
    if (type(seed) is not int or type(end) is not int or seeds[0].name != f"seed-{seed}"
            or segments[0].name != f"production-{end:09}"):
        raise ValueError("extension record does not match its directory")
    return record


def reopen_extension(request: JsonDict) -> JsonDict:
    """Recover a single-seed extension via the ordinary zero-budget verifier."""
    configured_root = os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT")
    if not configured_root:
        raise ValueError("set CHEM_COMPUTE_EVIDENCE_ROOT for local verification")
    root = Path(configured_root).resolve(strict=True)
    terminal = _extension_record(root, request["output_dir"])
    identity = terminal["identity"]
    protocol = OpenMMProtocol.model_validate(identity["protocol"])
    end = terminal["end_step"]
    original = protocol.nvt_steps + protocol.npt_steps + protocol.production_steps
    depth, rest = divmod(end - original, protocol.segment_steps)
    if (rest or not 1 <= depth <= 255 or terminal["start_step"] != end - protocol.segment_steps
            or depth + protocol.production_steps // protocol.segment_steps > 256):
        raise ValueError("inconsistent extension step bounds")
    ancestors = request.get("parent_dirs", [])
    if not request.get("coordinate") or not request.get("topology") or len(ancestors) != depth:
        return dict(
            status="BLOCK", blockers=["openmm_extension_sources_required"],
            execution_performed=False, files_written=False, scientific_qualification_passed=False,
            recorded_window=dict(
                verified=False, seed=identity["seed"], end_step=end,
                first_saved_step=terminal["start_step"] + protocol.output_stride,
                saved_interval_steps=protocol.output_stride, dt_ps=protocol.dt_ps,
                target_temperature_k=protocol.temperature_k,
            ),
            expected_parent_count=depth,
            qualification_boundary="Recorded schedule only; no checkpoint or observations verified",
            diagnostic="Extension metadata only; not a verified chain or measured temperature.",
            next_action=(
                "Use the last complete result's thermo_inputs for temperature. To verify, "
                f"supply reopen.coordinate, reopen.topology and {depth} parent_dirs ordered "
                "from original through previous extension. No user-entered hashes."
            ),
        )
    # Each child pins its immediate predecessor. The verifier checks these
    # against actual bytes, source identity, full prefix manifest and clock.
    children = [_extension_record(root, path) for path in ancestors[1:]] + [terminal]
    pins = [
        dict(output_dir=path, checkpoint_sha256=child["parent_checkpoint_sha256"])
        for path, child in zip(ancestors, children, strict=True)
    ]
    origin = pins[0]
    if pins[1:]:
        origin["history"] = pins[1:]
    return run_openmm(dict(
        coordinate=request["coordinate"], topology=request["topology"],
        protocol=protocol.model_dump(), seeds=[identity["seed"]],
        output_dir=request["output_dir"], extend_from=origin, execute=True, max_segments=0,
    ))


def run_openmm(arguments):
    from openmm import OpenMMException

    from chem_compute_md.solution import _inspect_topology

    protocol = OpenMMProtocol.model_validate(arguments["protocol"])
    coordinate, topology = (
        Path(arguments[key]).resolve(strict=True) for key in ("coordinate", "topology")
    )
    coordinate_format, topology_format = coordinate.suffix.lower(), topology.suffix.lower()
    amber = topology_format in {".prmtop", ".parm7"} and coordinate_format in {".inpcrd", ".rst7"}
    if not amber and (coordinate_format, topology_format) != (".gro", ".top"):
        raise ValueError("OpenMM runner requires GRO/TOP or AMBER INPCRD/RST7 with PRMTOP/PARM7")
    seeds = arguments["seeds"]
    if (
        not 1 <= len(seeds) <= 8
        or len(set(seeds)) != len(seeds)
        or any(type(seed) is not int or not 0 < seed < 2**31 for seed in seeds)
    ):
        raise ValueError("provide 1 to 8 distinct positive seeds")
    max_segments = arguments.get("max_segments", 1)
    if type(max_segments) is not int or not 0 <= max_segments <= 8:
        raise ValueError("max_segments must be between 0 and 8")
    selected = arguments.get("advance_seeds")
    if selected is not None and (
        not max_segments
        or not selected
        or len(set(selected)) != len(selected)
        or any(type(seed) is not int or seed not in seeds for seed in selected)
    ):
        raise ValueError("advance_seeds requires distinct declared seeds and positive max_segments")
    topology_info, prepared = _inspect_topology(
        str(coordinate),
        str(topology),
        cutoff_nm=protocol.cutoff_nm,
        prepare_run=True,
        legacy_gro_verification=(
            arguments.get("execute") is True and max_segments == 0 and "extend_from" not in arguments
        ),
        charge_audit=arguments.get("charge_audit"),
    )
    if topology_info["particles"] * protocol.segment_steps // protocol.output_stride > 2_000_000:
        raise ValueError("segment exceeds two million saved particle positions")
    charges = None
    if protocol.record_current:
        from .openmm_current import fixed_charges

        charges = fixed_charges(prepared[2], None if amber else prepared[1])
    gro_request = arguments.get("export_verified_gro")
    if gro_request is not None and (amber or max_segments or "extend_from" not in arguments
                                    or arguments.get("execute") is not True):
        raise ValueError("export_verified_gro requires a GRO/TOP extension's zero-budget reopen_inputs")
    export = arguments.get("export_final_frame", False)
    if type(export) is not bool:
        raise ValueError("export_final_frame must be boolean")
    export_gro = arguments.get("export_final_gro", False)
    if type(export_gro) is not bool or (export_gro and amber):
        raise ValueError("export_final_gro must be boolean and requires GRO/TOP when enabled")
    if (max_segments == 0 or selected is not None) and (export or export_gro):
        raise ValueError(
            "checkpoint verification requires export_final_frame=false and export_final_gro=false"
        )
    # A verified GRO/TOP handoff can identify atoms without writing a final
    # structure. Keep the same binding for execution and read-only recovery.
    numbers = _explicit_elements(prepared[1], amber) if export or not amber else None
    if export and numbers is None:
        raise ValueError("export_final_frame requires explicit atomic numbers for all particles")
    grid = arguments.get("distance_umbrella_grid")
    umbrellas = []
    if grid is not None:
        if "distance_umbrella" in arguments:
            raise ValueError("choose a single distance umbrella or a grid, not both")
        umbrellas = _distance_grid(grid, seeds)
    elif "distance_umbrella" in arguments:
        umbrellas = [DistanceUmbrella.model_validate(arguments["distance_umbrella"])]
    extension = None
    if "extend_from" in arguments:
        if (len(seeds) != 1 or selected is not None or max_segments > 1 or umbrellas
                or export or export_gro or protocol.record_current or "msd_handoff" in arguments):
            raise ValueError(
                "extend_from requires one unbiased seed, max_segments=1 (0 to verify an "
                "extension), no advance_seeds, exports, current or msd_handoff"
            )
        if not max_segments and arguments.get("execute") is not True:
            raise ValueError("preview a one-segment extension with max_segments=1")
        extension = arguments["extend_from"]
        if not isinstance(extension, dict):
            raise ValueError("extend_from requires original output_dir and checkpoint_sha256")
        if protocol.production_steps // protocol.segment_steps + len(extension.get("history", [])) >= 256:
            raise ValueError("extension would exceed 256 bound trajectory segments")
    msd_plan = None
    if "msd_handoff" in arguments:
        from chem_compute_md.openmm_msd import MolecularMSD

        if amber or umbrellas:
            raise ValueError("msd_handoff requires unbiased GRO/TOP runs")
        msd_plan = MolecularMSD.model_validate(arguments["msd_handoff"]).prepare(
            prepared, topology_info, protocol
        )
        # GRO labels can be ambiguous even when the TOP declares every element.
        # Bound the ordered hint to the single-frame extraction limit; the
        # analysis reader still verifies its digest before trusting any labels.
        if numbers is not None and len(numbers) <= 50_000:
            msd_plan["topology_symbols"] = [
                atom.element.symbol for atom in prepared[1].topology.atoms()
            ]
    if umbrellas:
        if protocol.production_ensemble != "npt":
            raise ValueError("distance umbrellas require NPT production")
        from chem_compute_md.trajectory_sources import umbrella_atom_order

        if protocol.production_steps // protocol.segment_steps > 32:
            raise ValueError("distance umbrella analysis supports up to 32 TRR segments per window")
        # Common pair and system: validating the largest center covers the box
        # restriction for every window before the first checkpoint is created.
        last_window = _prepare_umbrella(prepared, topology_info, umbrellas[-1])
        topology_info["atom_order_sha256"] = umbrella_atom_order(
            topology if amber else coordinate,
            topology_info["topology_sha256" if amber else "coordinate_sha256"],
        )
    initialization = (
        "New runs generate seeded thermal velocities after minimization; input velocities "
        "are not used. Resumes load the original OpenMM checkpoint."
    )
    preview = arguments.get("execute") is not True
    if preview and extension is None:
        return dict(
            status="planned",
            source_mode="preview",
            execution_completed=False,
            files_written=False,
            qualification_boundary="Topology and protocol preview only",
            export_final_frame=export,
            export_final_gro=export_gro,
            **({"msd_plan": msd_plan} if msd_plan else {}),
            **({"distance_umbrella": umbrellas[0].model_dump()} if len(umbrellas) == 1 else {}),
            **({"distance_umbrella_grid": grid} if grid is not None else {}),
            initial_velocities=initialization,
            topology=topology_info,
            protocol=protocol.model_dump(),
            seeds=seeds,
            **({"advance_seeds": selected} if selected is not None else {}),
            execution_performed=False,
            scientific_qualification_passed=False,
        )
    configured_root = os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT")
    if not configured_root:
        raise ValueError("set CHEM_COMPUTE_EVIDENCE_ROOT for local execution")
    root = Path(configured_root).resolve(strict=True)
    output = Path(arguments["output_dir"]).resolve()
    if extension is not None:
        source = Path(extension["output_dir"]).resolve(strict=True)
        destination = Path(arguments["output_dir"])
        if destination.is_symlink():
            raise ValueError("extension output_dir cannot be a symlink")
        destination = destination.resolve()
        if (not source.is_relative_to(root) or not destination.is_relative_to(root)
                or source.is_relative_to(destination) or destination.is_relative_to(source)
                or not destination.parent.is_dir()):
            raise ValueError("extension requires separate directories under the evidence root")
        if max_segments and destination.exists():
            raise ValueError("extension requires a new output_dir; use max_segments=0 to verify")
        history = []
        roots = [source, destination]
        for link in extension.get("history", []):
            path = Path(link["output_dir"])
            if path.is_symlink() or not path.is_dir():
                raise ValueError("extension history requires existing segment directories")
            path = path.resolve(strict=True)
            if not path.is_relative_to(root) or any(
                path.is_relative_to(other) or other.is_relative_to(path) for other in roots
            ):
                raise ValueError("extension history requires disjoint directories under the evidence root")
            roots.append(path)
            history.append(dict(output_dir=str(path), checkpoint_sha256=link["checkpoint_sha256"]))
        extension = dict(
            history=history,
            checkpoint_sha256=extension["checkpoint_sha256"],
            output=destination,
            verify=not max_segments,
        )
        if gro_request is not None:
            folder = Path(gro_request["directory"])
            if folder.is_symlink() or not folder.is_dir():
                raise ValueError("export_verified_gro requires an existing non-symlink directory")
            folder = folder.resolve(strict=True)
            if not folder.is_relative_to(root) or folder == root or any(
                folder.is_relative_to(other) or other.is_relative_to(folder) for other in roots
            ):
                raise ValueError("GRO export requires a separate directory under the evidence root")
            extension.update(gro_directory=folder, gro_pin=gro_request["pin"])
            export_gro = True
        output = source
    if not output.is_relative_to(root) or output == root:
        raise ValueError("output_dir must be an isolated child of CHEM_COMPUTE_EVIDENCE_ROOT")
    if max_segments and not extension:
        output.mkdir(exist_ok=True)
    elif not output.is_dir():
        raise ValueError("missing output directory; verification never creates it")
    runs = []
    activity = dict(execution_performed=False, files_written=False)
    for index, seed in enumerate(seeds):
        # Keep the original positions: filtering the seeds would change which
        # restraint and replica a checkpoint belongs to.
        budget = max_segments if selected is None or seed in selected else 0
        seed_dir = output / f"seed-{seed}"
        fd = None
        try:
            if seed_dir.is_symlink():
                raise ValueError(f"symlink in output path for seed {seed}")
            if budget and not extension:
                seed_dir.mkdir(exist_ok=True)
            elif not seed_dir.is_dir():
                raise ValueError(
                    f"missing checkpoint directory for seed {seed}; use the original output_dir "
                    "with its seed archive. Snapshots cannot restore checkpoint state."
                )
            fd = os.open(seed_dir, os.O_RDONLY | os.O_NOFOLLOW)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(f"OpenMM seed {seed} is active in another process") from exc
            umbrella = umbrellas[index % len(umbrellas)] if umbrellas else None
            setup = prepared
            if umbrella is not None:
                setup = (
                    last_window
                    if umbrella is umbrellas[-1]
                    else _prepare_umbrella(prepared, topology_info, umbrella)
                )
            runs.append(
                _advance(
                    seed_dir,
                    topology if amber else coordinate,
                    setup,
                    topology_info,
                    protocol,
                    seed,
                    0 if preview else budget,
                    numbers,
                    export,
                    export_gro,
                    umbrella,
                    activity,
                    charges,
                    extension,
                )
            )
        except (ValueError, OSError, RuntimeError, OpenMMException) as exc:
            if extension and not activity["files_written"]:
                raise ValueError(f"cannot verify extension: {exc}") from exc
            runs.append(dict(seed=seed, complete=False, error=str(exc)))
            if isinstance(exc, _MinimizationRejected):
                runs[-1]["minimization_diagnostic"] = exc.diagnostic
        finally:
            if fd is not None:
                os.close(fd)
        if selected is not None:
            runs[-1]["verification_only"] = not budget
    if preview:
        return dict(
            status="planned", source_mode="preview", execution_completed=False,
            **activity, scientific_qualification_passed=False,
            qualification_boundary="Verified parent checkpoint; no production propagated",
            extension_parent=runs[0]["extension_parent"], protocol=protocol.model_dump(),
            topology=topology_info, seeds=seeds,
            next_action="Review the pinned checkpoint and new output_dir. Execute only to add "
            "one segment to this same seed, not an independent replica.",
        )
    complete = all(
        row["complete"]
        and (not export or row["final_frame"]["status"] == "verified")
        and (not export_gro or row["final_gro"]["status"] == "verified")
        for row in runs
    )
    result = dict(
        status="ok" if complete else "partial",
        source_mode="real.local",
        backend="md",
        execution_requested=True,
        execution_completed=all(row["complete"] for row in runs),
        **activity,
        qualification_boundary="Local OpenMM trajectory and checkpoint evidence; equilibration and sampling quality unassessed",
        scientific_qualification_passed=False,
        initial_velocities=initialization,
        base_system_sha256=topology_info["system_sha256"],
        base_system_scope=topology_info["fingerprint_scope"],
        topology_sources=topology_info["topology_sources"],
        replicas=runs,
    )
    if result["execution_completed"] and not complete:
        result["next_action"] = "Production is complete. Inspect the failed final export; do not repeat dynamics."
    else:
        result["next_action"] = _production_action(
            runs, protocol.nvt_steps + protocol.npt_steps + protocol.production_steps,
            protocol.segment_steps,
        )
    if max_segments == 0:
        result["verification_only"] = gro_request is None
        if "legacy_gro_input" in topology_info:
            result["legacy_gro_input"] = topology_info["legacy_gro_input"]
    if grid is not None and complete:
        result["analysis_inputs"] = _analysis_inputs(grid, runs)
    if extension:
        result["initial_velocities"] = "Checkpoint continuation; no velocity initialization."
        result["next_action"] = (
            "One extra segment verified. Use replicas[0].interface_inputs once for the "
            "combined trajectory, not independent replicas. Use thermo_inputs for all segments; "
            "production_start_ps selects a later window. For another segment preview use "
            "next_extend_from if present and a fresh output_dir; omitting history branches. "
            "Equilibration unassessed."
            if complete else "Inspect the extension failure and its reserved directory before retrying."
        )
    if gro_request is not None:
        result["export_only"] = True
        result["next_action"] = (
            "Use replicas[0].final_gro.structure_inputs and final_gro in md_system_preflight "
            "for a new GROMACS calculation, not checkpoint continuation."
            if complete else "Inspect final_gro.diagnostic. Do not repeat dynamics."
        )
    if complete and not umbrellas and all(
        row["checkpoint_chain"]["status"] == "verified_parents" for row in runs
    ):
        from chem_compute_md.openmm_thermo import thermo_inputs

        result["thermo_inputs"] = (
            thermo_inputs(extension["output"], runs, parent_output=output, history=extension["history"])
            if extension else thermo_inputs(output, runs)
        )
        if extension:
            if not amber:
                result["gro_export_pin"] = _gro_pin(runs[0])
            result["reopen_inputs"] = dict(
                coordinate=str(coordinate), topology=str(topology), output_dir=str(extension["output"]),
                seeds=seeds, protocol=protocol.model_dump(), extend_from=arguments["extend_from"],
                execute=True, max_segments=0,
                **({"charge_audit": arguments["charge_audit"]} if "charge_audit" in arguments else {}),
            )
        if extension and len(runs[0]["segments"]) < 256:
            result["next_extend_from"] = dict(
                output_dir=str(output), checkpoint_sha256=extension["checkpoint_sha256"],
                history=[*extension["history"], dict(
                    output_dir=str(extension["output"]),
                    checkpoint_sha256=runs[0]["checkpoint_chain"]["last_checkpoint_sha256"],
                )],
            )
        if protocol.record_current:
            result["transport_inputs"] = dict(
                project_root=str(output),
                method="green_kubo",
                property="conductivity",
                openmm_current=result["thermo_inputs"]["openmm_production"],
            )
    if (
        max_segments == 0 and not extension and not umbrellas and len(runs) == 1
        and not runs[0]["complete"] and runs[0].get("segments")
        and runs[0].get("checkpoint_chain", {}).get("status") == "verified_parents"
        and runs[0]["temperature"]["degrees_of_freedom"] > 0
    ):
        from chem_compute_md.openmm_thermo import thermo_inputs

        interim = thermo_inputs(output, runs)
        interim["openmm_production"]["progress_end_step"] = runs[0]["last_step"]
        result["progress_thermo_inputs"] = interim
        result["next_action"] += (
            " Read the verified prefix with progress_thermo_inputs in md_analysis_energy_table; "
            "optional thermo_window_ps selects an absolute saved window. Not a complete run."
        )
    if msd_plan:
        from chem_compute_md.openmm_msd import analysis_inputs, block_review

        if complete:
            result["analysis_inputs"] = analysis_inputs(msd_plan, runs)
            if "fit_ps" in msd_plan["msd_comparison"] and all(
                row["checkpoint_chain"]["status"] == "verified_parents" for row in runs
            ):
                result["msd_block_review"] = block_review(msd_plan, protocol)
        elif (
            all(
                not row["complete"]
                and row.get("checkpoint_chain", {}).get("status") == "verified_parents"
                for row in runs
            )
            and len({row["last_step"] for row in runs}) == 1
        ):
            # Use a common closed prefix of the *declared* ensemble. Never
            # manufacture a smaller, apparently complete set of replicas.
            saved = len(runs[0]["segments"]) * protocol.segment_steps // protocol.output_stride
            if saved >= msd_plan["block_frames"]:
                result["progress_msd_inputs"] = analysis_inputs(msd_plan, runs)
                result["progress_msd_note"] = (
                    f"Interim molecular COM MSD only: {saved} of "
                    f"{protocol.production_steps // protocol.output_stride} frames per seed. "
                    "Not a diffusion coefficient. Pass the returned md_analysis_interface "
                    "resume_state with the next handoff for the same selection."
                )
    if "charge_audit" in topology_info:
        result["charge_audit"] = topology_info["charge_audit"]
    return result
