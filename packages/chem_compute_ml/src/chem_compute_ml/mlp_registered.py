"""Run a registered ASE calculator in its own interpreter for a complete MD or NEB segment."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import socket
import subprocess
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from typing import Annotated, ClassVar, Literal

from chem_compute_core.local_process import local_science_environment
from pydantic import Field, FiniteFloat

from chem_compute_ml.local_catalog import select_local_model, verify_recipe
from chem_compute_ml.local_worker import weight_stat
from chem_compute_ml.mlip_availability import FAMILY_SPECS, _probe_packages
from chem_compute_ml.mlp_fitting_data import SHA256, MlpError, MlpGeometry, MlpInput, Name, digest

WORKER = Path(__file__).with_name("local_worker.py")
MAX_MESSAGE_BYTES = 128_000


class RegisteredMlpModel(MlpInput):
    weight_ref: Name
    expected_weight_sha256: SHA256 = Field(description="Required SHA-256 from the local model catalog.")
    device: Literal["cpu", "mps", "cuda"] = "cpu"
    dtype: Literal["float32", "float64"] | None = None
    mps_fallback: bool = False
    threads: Annotated[int, Field(strict=True, ge=1, le=4)] = 1
    min_distance_angstrom: Annotated[FiniteFloat, Field(
        ge=0.4, le=4, description="Periodic atom-pair collision floor in Å. This is not a calibrated domain.",
    )]
    head: Name | None = None
    species_to_type_name: dict[Name, Name] | None = Field(default=None, max_length=128)
    energy_units_to_eV: Annotated[FiniteFloat, Field(gt=0)] | None = None
    length_units_to_A: Literal[1.0] | None = None


def registered_binding(spec, settings, geometry):
    args = spec.model_dump(exclude_none=True)
    state = settings.electronic_state
    if state is not None and (
        state.charge != 0 or state.multiplicity != 1 or state.magnetic_state != "unknown"
    ):
        raise MlpError("registered_mlp_cannot_condition_electronic_state")
    atoms = geometry.to_ase()
    if state is not None:
        state.check_atoms(atoms)
    try:
        recipe = select_local_model(args, symbols=list(geometry.species), pbc=geometry.pbc)
        family = recipe["model_id"]
        if family not in {"mace", "nequip", "allegro", "sevennet"}:
            raise MlpError("registered_mlp_family_unsupported", family)
        if recipe["weights_sha256"] != spec.expected_weight_sha256:
            raise MlpError("selected_weight_fingerprint_mismatch")
        if not Path(recipe["weights_path"]).is_file():
            raise MlpError("registered_mlp_weight_file_required")
        observed = weight_stat(recipe["weights_path"])
        verified = verify_recipe(recipe)
        if observed != weight_stat(recipe["weights_path"]):
            raise MlpError("registered_mlp_weights_changed_during_verification")
    except MlpError:
        raise
    except (KeyError, OSError, ValueError) as exc:
        raise MlpError("registered_mlp_recipe_unavailable", str(exc)) from exc
    distributions = ["ase", "numpy", "torch", "e3nn", FAMILY_SPECS[family]["distribution"]]
    if family == "allegro":
        distributions.append("nequip")
    versions = {key: row.get("version") for key, row in _probe_packages(
        recipe["python"], distributions,
    ).items()}
    if missing := [name for name, version in versions.items() if version is None]:
        raise MlpError("registered_mlp_runtime_unavailable", missing)
    identity = {
        **verified, "family": family, "weight_ref": spec.weight_ref,
        "python_environment": recipe["python_environment"], "requested_device": recipe["device"],
        "dtype": recipe["dtype"], "mps_fallback": spec.mps_fallback, "threads": spec.threads,
        "variant": recipe["variant"], "head": recipe.get("head"), "modal": recipe.get("model_modal"),
        "min_distance_angstrom": spec.min_distance_angstrom,
        "species_to_type_name": recipe.get("species_to_type_name"),
        "energy_units_to_eV": recipe.get("energy_units_to_eV"),
        "length_units_to_A": recipe.get("length_units_to_A"),
        "runtime_versions": versions,
        "integrator_versions": {
            "ase": importlib.metadata.version("ase"), "numpy": importlib.metadata.version("numpy"),
            "python": platform.python_version(), "platform": platform.system(),
            "architecture": platform.machine(),
        },
        "worker_sha256": hashlib.sha256(WORKER.read_bytes()).hexdigest(),
    }
    return {**recipe, "threads": spec.threads, "verified_weight_stat": observed}, identity


@contextmanager
def _session(recipe, versions):
    """One model load. A private socket carries only bounded numeric ASE requests."""
    env = local_science_environment(recipe["threads"])
    if recipe["device"] == "mps":
        env["PYTORCH_ENABLE_MPS_FALLBACK"] = str(int(recipe["mps_fallback"]))
    parent, child = socket.socketpair()
    with parent, child:
        deadline = perf_counter() + 180
        with subprocess.Popen(
            [recipe["python"], "-I", str(WORKER), "--ase-socket", str(child.fileno())],
            pass_fds=(child.fileno(),), env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        ) as process:
            child.close()
            try:
                with parent.makefile("rb") as reader:
                    def call(message):
                        try:
                            remaining = deadline - perf_counter()
                            if remaining <= 0:
                                raise MlpError("registered_mlp_segment_timeout")
                            parent.settimeout(min(45, remaining))
                            content = json.dumps(message, allow_nan=False).encode()
                            if len(content) >= MAX_MESSAGE_BYTES:
                                raise MlpError("registered_mlp_message_limit")
                            parent.sendall(content + b"\n")
                            line = reader.readline(MAX_MESSAGE_BYTES)
                        except TimeoutError as exc:
                            raise MlpError("registered_mlp_calculator_timeout") from exc
                        except OSError as exc:
                            raise MlpError("registered_mlp_transport_failed", type(exc).__name__) from exc
                        if not line.endswith(b"\n"):
                            raise MlpError("registered_mlp_worker_closed_or_reply_too_large")
                        reply = json.loads(line)
                        if reply["status"] != "ok":
                            raise MlpError(reply["code"], reply.get("detail"))
                        return reply

                    start = perf_counter()
                    info = call({"recipe": recipe, "versions": versions})
                    info["load_seconds"] = perf_counter() - start
                    yield call, info
                    if weight_stat(recipe["weights_path"]) != recipe["verified_weight_stat"]:
                        raise MlpError("registered_mlp_weights_changed_during_segment")
            finally:
                # Closing the write direction lets the worker exit at the next read.
                parent.close()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def _registered_calculator(call, identity, diagnostics, *, record_stress):
    import numpy as np
    from ase.calculators.calculator import Calculator, all_changes
    from ase.neighborlist import neighbor_list

    class HotCalculator(Calculator):
        implemented_properties: ClassVar[list[str]] = ["energy", "forces", "stress"]

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            geometry = MlpGeometry.from_ase(self.atoms)
            clean = geometry.to_ase()
            if (
                clean.get_volume() / len(clean) < 3
                or np.linalg.svd(clean.cell.array, compute_uv=False).min() < 2
            ):
                raise MlpError("cell_too_dense_for_backend")
            floor = identity["min_distance_angstrom"]
            distances = neighbor_list("d", clean, floor, self_interaction=False)
            if distances.size:
                raise MlpError("distance_below_support_limit", float(distances.min()))
            start = perf_counter()
            diagnostics["calculator_evaluations"] += 1
            try:
                reply = call({
                    "geometry": geometry.model_dump(mode="json"), "stress": record_stress,
                })
                self.results = {
                    name: float(value) if name == "energy" else np.asarray(value, dtype=float)
                    for name, value in reply["properties"].items()
                }
            except MlpError:
                self.reset()
                raise
            finally:
                diagnostics["inference_seconds"] += perf_counter() - start
            for operator in reply["cpu_fallback_operators"]:
                if operator not in diagnostics["cpu_fallback_operators"]:
                    diagnostics["cpu_fallback_operators"].append(operator)

    return HotCalculator()


def _relax_registered_calculator(operation, calculator, model_sha, versions, diagnostics, info, identity, recipe):
    import numpy as np
    from ase.constraints import FixAtoms
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE

    from chem_compute_ml.mlp_dynamics import RelaxationSettings
    from chem_compute_ml.mlp_fitting_data import geometry_key

    spec = RelaxationSettings.model_validate(operation.settings)
    atoms = spec.geometry.to_ase()
    n = len(atoms)
    if len(set(spec.fixed_indices)) != len(spec.fixed_indices) or any(
        index >= n for index in spec.fixed_indices
    ):
        raise MlpError("invalid_fixed_indices")
    if len(spec.fixed_indices) == n:
        raise MlpError("no_mobile_atoms")
    if spec.cell_mode == "variable":
        if not all(spec.geometry.pbc):
            raise MlpError("variable_cell_requires_fully_periodic_geometry")
        if spec.fixed_indices:
            raise MlpError("variable_cell_disallows_fixed_atoms")
    atoms.calc = calculator
    if spec.fixed_indices:
        atoms.set_constraint(FixAtoms(indices=spec.fixed_indices))
    target = FrechetCellFilter(atoms) if spec.cell_mode == "variable" else atoms

    def _support_check():
        if atoms.get_volume() / n < 3 or np.linalg.svd(atoms.cell.array, compute_uv=False).min() < 2:
            raise MlpError("cell_too_dense_for_backend")
        distances = atoms.get_all_distances(mic=True)
        np.fill_diagonal(distances, np.inf)
        minimum = float(distances.min())
        if minimum < identity["min_distance_angstrom"]:
            raise MlpError("distance_below_support_limit", minimum)

    def _snapshot(step):
        _support_check()
        active = atoms.get_forces()
        row = {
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
            row["stress_tensile_ev_per_angstrom3"] = stress.tolist()
            row["stress_max_abs_ev_per_angstrom3"] = float(np.abs(stress).max())
        return row

    first = final = _snapshot(0)
    converged = first["active_fmax_ev_per_angstrom"] < spec.fmax_ev_per_angstrom
    if spec.cell_mode == "variable":
        converged = converged and (
            first["stress_max_abs_ev_per_angstrom3"] < spec.stress_fmax_ev_per_angstrom3
        )
    stop = None
    if not converged:
        with FIRE(target, logfile=None, maxstep=spec.max_step_angstrom) as optimizer:
            if spec.cell_mode == "fixed":
                for _ in optimizer.irun(fmax=spec.fmax_ev_per_angstrom, steps=spec.steps):
                    if optimizer.nsteps:
                        final = _snapshot(optimizer.nsteps)
                        converged = final["active_fmax_ev_per_angstrom"] < spec.fmax_ev_per_angstrom
                        if converged:
                            break
            else:
                for step in range(1, spec.steps + 1):
                    optimizer.step()
                    final = _snapshot(step)
                    converged = (
                        final["active_fmax_ev_per_angstrom"] < spec.fmax_ev_per_angstrom
                        and final["stress_max_abs_ev_per_angstrom3"] < spec.stress_fmax_ev_per_angstrom3
                    )
                    if converged:
                        break
    return {
        "status": "ok" if converged else "partial",
        "stop": stop,
        "converged": converged,
        "completed_steps": final["step"],
        "optimizer": "ase.FIRE",
        "cell_mode": spec.cell_mode,
        "stress_fmax_ev_per_angstrom3": spec.stress_fmax_ev_per_angstrom3,
        "fixed_indices": list(spec.fixed_indices),
        "electronic_state": spec.electronic_state.model_dump(mode="json") if spec.electronic_state else None,
        "model_sha256": model_sha,
        "runtime_versions": versions,
        "initial_settings": spec.model_dump(mode="json"),
        "initial_structure_sha256": spec.structure_sha256(),
        "initial_active_fmax_ev_per_angstrom": first["active_fmax_ev_per_angstrom"],
        "final_active_fmax_ev_per_angstrom": final["active_fmax_ev_per_angstrom"],
        "frames": [final],
        "scientific_qualification": "not_assessed",
        "model_identity": identity,
        "device": info["device"],
        "model_load_seconds": info["load_seconds"],
        "runtime_resources": info["resources"],
        "applicability": recipe["applicability"],
        **diagnostics,
        "stress_convention": "tensile_positive_eV_per_angstrom3_no_kinetic_term"
        if spec.cell_mode == "variable" else None,
    }


def run_registered_relaxation(operation, binding):
    settings = operation.settings
    recipe, identity = binding
    versions = identity["runtime_versions"]
    started = perf_counter()
    diagnostics = {"calculator_evaluations": 0, "inference_seconds": 0.0, "cpu_fallback_operators": []}
    record_stress = settings.cell_mode == "variable"
    try:
        with _session(recipe, versions) as (call, info):
            model_sha = digest([identity, info["device"], info["resources"]])
            calculator = _registered_calculator(
                call, identity, diagnostics, record_stress=record_stress,
            )
            result = _relax_registered_calculator(
                operation, calculator, model_sha, versions, diagnostics,
                info, identity, recipe,
            )
        result["wall_seconds"] = perf_counter() - started
        return result
    except (ValueError, RuntimeError, NotImplementedError, OSError) as exc:
        from chem_compute_ml.mlp_fitting import _failure

        return _failure(exc, "registered_mlp_relaxation")


def run_registered_segment(operation, binding, checkpoint, checkpoint_sha256):
    from chem_compute_ml.mlp_dynamics import _run_segment
    from chem_compute_ml.mlp_fitting import _failure
    from chem_compute_ml.mlp_neb import _run_neb

    settings = operation.settings
    recipe, identity = binding
    versions = identity["runtime_versions"]
    started = perf_counter()
    diagnostics = {"calculator_evaluations": 0, "inference_seconds": 0.0, "cpu_fallback_operators": []}
    try:
        with _session(recipe, versions) as (call, info):
            model_sha = digest([identity, info["device"], info["resources"]])
            simulation_versions = {**versions, **{
                f"integrator_{key}": value
                for key, value in identity["integrator_versions"].items()
            }}
            record_stress = operation.operation == "dynamics" and settings.record_stress
            calculator = _registered_calculator(
                call, identity, diagnostics, record_stress=record_stress,
            )
            if operation.operation == "neb":
                result = _run_neb(
                    settings, calculator, model_sha, simulation_versions,
                    segment_steps=operation.steps,
                    checkpoint=checkpoint, checkpoint_sha256=checkpoint_sha256,
                )
            else:
                result = _run_segment(
                    settings, calculator, model_sha, simulation_versions, (), operation.steps,
                    checkpoint, checkpoint_sha256, started,
                )
        return {
            **result, **diagnostics, "wall_seconds": perf_counter() - started,
            "model_identity": identity, "device": info["device"], "model_load_seconds": info["load_seconds"],
            "runtime_resources": info["resources"], "applicability": recipe["applicability"],
            "stress_convention": "tensile_positive_eV_per_angstrom3_no_kinetic_term"
            if record_stress else None,
        }
    except (ValueError, RuntimeError, NotImplementedError, OSError) as exc:
        return _failure(exc, "registered_mlp_segment")
