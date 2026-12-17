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
            finally:
                # Closing the write direction lets the worker exit at the next read.
                parent.close()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def run_registered_segment(operation, binding, checkpoint, checkpoint_sha256):
    import numpy as np
    from ase.calculators.calculator import Calculator, all_changes
    from ase.neighborlist import neighbor_list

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

            calculator = HotCalculator()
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
