"""Isolated worker for local MLIP inference in a registered Python environment."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import json
import math
import os
import sys
import tempfile
import time
import traceback
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from ase import Atoms

MODEL_DISTRIBUTIONS = {
    "sevennet": "sevenn",
    "chgnet": "chgnet",
    "mattersim": "mattersim",
    "mace": "mace-torch",
    "matgl": "matgl",
    "aimnet2": "aimnet",
    "orb": "orb-models",
    "upet": "upet",
    "nequip": "nequip",
    "allegro": "nequip-allegro",
}


def _package_version(model_id: str) -> str:
    distribution = MODEL_DISTRIBUTIONS.get(model_id)
    if distribution is None:
        raise ValueError("local_mlip_model_not_supported")
    return importlib.metadata.version(distribution)


def _observed_graph_cutoffs(calculator, model_id):
    if model_id == "sevennet":
        values = {"atom": getattr(calculator, "cutoff", None)}
    elif model_id == "chgnet":
        converter = getattr(getattr(calculator, "model", None), "graph_converter", None)
        values = {
            "atom": getattr(converter, "atom_graph_cutoff", None),
            "three_body": getattr(converter, "bond_graph_cutoff", None),
        }
    elif model_id == "mattersim":
        model = getattr(getattr(calculator, "potential", None), "model", None)
        config = getattr(model, "model_args", {})
        values = {"atom": config.get("cutoff"), "three_body": config.get("threebody_cutoff")}
    elif model_id in {"nequip", "allegro"}:
        cutoff = getattr(calculator, "r_max", None)
        scale = getattr(calculator, "length_units_to_A", 1.0)
        values = {"atom": cutoff * scale if cutoff is not None else None}
    else:
        return {}
    return {key: value for key, value in values.items()
            if type(value) in (float, int) and value > 0 and math.isfinite(value)}


def _cell_determinant(cell):
    """Scalar triple product, retaining batch dimensions, handedness and gradients."""
    a, b, c = cell.unbind(-2)
    ax, ay, az = a.unbind(-1)
    bx, by, bz = b.unbind(-1)
    cx, cy, cz = c.unbind(-1)
    return ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx)


def _mps_calculation(calculator, torch, family):
    """Use equivalent MPS tensor operations only inside the selected calculator."""
    from torch.overrides import TorchFunctionMode

    class MpsOperations(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if (
                family == "sevennet" and func is torch.Tensor.scatter_reduce_
                and len(args) == 4 and kwargs.get("reduce") == "sum"
                and kwargs.get("include_self", True) is True and args[0].device.type == "mps"
            ):
                return args[0].scatter_add_(*args[1:])
            if (
                family == "mace" and func is torch.linalg.det and len(args) == 1 and not kwargs
                and args[0].device.type == "mps" and args[0].shape[-2:] == (3, 3)
            ):
                return _cell_determinant(args[0])
            # ScaleShiftMACE.forward explicitly calls .double() on copies
            # used for node_energy. The E/F/stress derivatives use inter_e.
            if (
                family == "mace" and func is torch.Tensor.double and args[0].device.type == "mps"
                and args[0].dtype == torch.float32 and args[0].ndim == 1
            ):
                return args[0]
            return func(*args, **kwargs)

    calculate = calculator.calculate

    def calculate_on_mps(*args, **kwargs):
        with MpsOperations():
            return calculate(*args, **kwargs)

    calculator.calculate = calculate_on_mps
    if family == "mace":
        calculator._chem_compute_mace_node_energy_dtype = "float32"


def _calculator(payload: Any) -> Any:
    torch = importlib.import_module("torch")

    torch.set_num_threads(
        int(
            payload.get("threads")
            or os.environ.get("CHEM_MLIP_THREADS")
            or os.environ.get("OMP_NUM_THREADS", "2")
        )
    )
    model_id = payload["model_id"]
    weights_path = payload["weights_path"]
    device = payload.get("device", "cpu")
    if device not in {"cpu", "mps", "cuda"}:
        raise ValueError("local_mlip_device_not_supported")
    dtype = payload.get("dtype", "float32")
    variant = payload.get("variant", "generic")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("local_mlip_cuda_device_unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("local_mlip_mps_device_unavailable")
    if model_id == "sevennet":
        SevenNetCalculator = importlib.import_module("sevenn.calculator").SevenNetCalculator

        calculator = SevenNetCalculator(
            model=weights_path,
            file_type="checkpoint",
            device=device,
            modal=payload["model_modal"],
        )
        # SevenNet 0.12.1 warns and ignores a modal on single-modal checkpoints.
        if payload["model_modal"] is not None and getattr(calculator, "modal", None) != payload["model_modal"]:
            raise ValueError("local_mlip_loaded_selection_mismatch:modal")
        if device == "mps" and _package_version("sevennet") == "0.12.1":
            _mps_calculation(calculator, torch, "sevennet")
    elif model_id == "chgnet":
        CHGNet = importlib.import_module("chgnet.model").CHGNet
        CHGNetCalculator = importlib.import_module("chgnet.model.dynamics").CHGNetCalculator

        compatibility = {}
        if version := payload.get("chgnet_model_version"):
            compatibility = {"version": version, "mlp_out_bias": version == "0.2.0"}
        model = CHGNet.from_file(weights_path, **compatibility).to(device)
        calculator = CHGNetCalculator(model=model, use_device=device)
    elif model_id == "mattersim":
        MatterSimCalculator = importlib.import_module("mattersim.forcefield").MatterSimCalculator
        M3Gnet = importlib.import_module("mattersim.forcefield.potential").M3Gnet
        Potential = importlib.import_module("mattersim.forcefield.potential").Potential

        checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
        if not isinstance(checkpoint, dict) or checkpoint.get("model_name") != "m3gnet":
            raise ValueError("mattersim_checkpoint_model_name_must_be_m3gnet")
        model = M3Gnet(device=device, **checkpoint["model_args"]).to(device)
        # MatterSim 1.2.3 allows extra legacy buffers. Never accept an
        # uninitialized learned parameter as part of a registered prediction.
        keys = model.load_state_dict(checkpoint["model"], strict=False)
        if set(keys.missing_keys).intersection(dict(model.named_parameters())):
            raise ValueError("mattersim_checkpoint_missing_model_parameters")
        model.eval()
        potential = Potential(
            model,
            device=device,
            model_name="m3gnet",
            last_epoch=-1,
            validation_metrics={"loss": 0.0},
            description="local prescreen inference",
        )
        calculator = MatterSimCalculator(
            potential=potential,
            compute_stress=bool(payload.get("record_stress")),
            device=device,
        )
    elif model_id == "mace":
        calculators = importlib.import_module("mace.calculators")

        if device == "mps":
            # MACE 0.3.16 can create forward helper tensors from the process
            # default dtype even when its model parameters use float32.
            torch.set_default_dtype(torch.float32)
        # MACE deserializes modules while loading. MPS cannot materialize the
        # registered checkpoint's float64 tensors, so deserialize on CPU and
        # move the explicitly requested float32 model after construction.
        load_device = "cpu" if device == "mps" else device
        kwargs = {"device": load_device, "default_dtype": dtype}
        if payload.get("head"):
            kwargs["head"] = payload["head"]
        if variant == "generic":
            calculator = calculators.MACECalculator(model_paths=[weights_path], **kwargs)
        else:
            loader = {
                "mp": calculators.mace_mp,
                "off": calculators.mace_off,
                "omol": calculators.mace_omol,
                "polar": calculators.mace_polar,
            }[variant]
            calculator = loader(model=weights_path, **kwargs)
        # MACE 0.3.16 can fall back to the last head with only a warning.
        if payload.get("head") is not None and getattr(calculator, "head", None) != payload["head"]:
            raise ValueError("local_mlip_loaded_selection_mismatch:head")
        if device == "mps":
            if dtype != "float32" or not hasattr(calculator, "models"):
                raise ValueError("local_mace_mps_requires_float32_calculator")
            fallback = payload.get("mps_fallback", False)
            node_energy_compat = (
                _package_version("mace") == "0.3.16"
                and all(
                    type(model).__module__ == "mace.modules.models"
                    and type(model).__name__ == "ScaleShiftMACE"
                    for model in calculator.models
                )
            )
            if fallback and not node_energy_compat:
                calculator._chem_compute_execution_device = "cpu"
            else:
                calculator.models = [model.to(dtype=torch.float32, device=device) for model in calculator.models]
                calculator.device = torch.device(device)
                if node_energy_compat:
                    _mps_calculation(calculator, torch, "mace")
    elif model_id == "matgl":
        matgl = importlib.import_module("matgl")
        PESCalculator = importlib.import_module("matgl.ext.ase").PESCalculator

        potential = matgl.load_model(weights_path)
        if hasattr(potential, "to"):
            potential = potential.to(device)
        # MatGL 1.3.0 Potential returns GPa. PESCalculator defaults to GPa
        # and accepts unrelated **kwargs (including stress=False) silently.
        calculator = PESCalculator(potential=potential, stress_unit="eV/A3")
        if payload.get("record_stress"):
            from ase.units import GPa

            if not math.isclose(getattr(calculator, "stress_weight", 0.0), GPa):
                raise ValueError("matgl_stress_unit_conversion_unverified")
    elif model_id == "aimnet2":
        AIMNet2ASE = importlib.import_module("aimnet.calculators").AIMNet2ASE
        AIMNet2Calculator = importlib.import_module("aimnet.calculators").AIMNet2Calculator

        base = AIMNet2Calculator(
            payload["model_argument"],
            ensemble_member=payload.get("ensemble_member", 0),
            device=device,
            compile_model=False,
            cuda_graph=False,
        )
        calculator = AIMNet2ASE(base, charge=payload["charge"], mult=payload["multiplicity"])
    elif model_id == "orb":
        pretrained = importlib.import_module("orb_models.forcefield.pretrained")
        ORBCalculator = importlib.import_module(
            "orb_models.forcefield.inference.calculator"
        ).ORBCalculator

        loader = {
            "orb_v3": pretrained.orb_v3_conservative_inf_omat,
            "orbmol": pretrained.orbmol_v2,
        }[variant]
        model, adapter = loader(
            weights_path=weights_path,
            device=device,
            precision=dtype,
            compile=False,
        )
        calculator = ORBCalculator(
            model=model,
            atoms_adapter=adapter,
            device=device,
            edge_method="knn_scipy",
        )
    elif model_id == "upet":
        UPETCalculator = importlib.import_module("upet.ase").UPETCalculator

        calculator = UPETCalculator(
            checkpoint_path=weights_path,
            device=device,
            dtype=getattr(torch, dtype),
            non_conservative=False,
        )
    elif model_id in {"nequip", "allegro"}:
        # NequIP and Allegro checkpoints must be deployed TorchScript models.
        # Raw training checkpoints do not carry the graph metadata required by
        # the ASE calculator and must never be loaded through a guessed route.
        metadata = payload.get("metadata")
        species_to_type_name = payload.get("species_to_type_name")
        if species_to_type_name is None and isinstance(metadata, dict):
            species_to_type_name = metadata.get("species_to_type_name")
        if not isinstance(species_to_type_name, dict) or not species_to_type_name:
            raise ValueError("local_mlip_species_mapping_required")
        if any(
            not isinstance(symbol, str) or not isinstance(type_name, str)
            for symbol, type_name in species_to_type_name.items()
        ):
            raise ValueError("local_mlip_species_mapping_invalid")
        from ase.data import atomic_numbers

        NequIPCalculator = importlib.import_module("nequip.ase").NequIPCalculator
        deployment = importlib.import_module("nequip.scripts.deploy")
        TypeMapper = importlib.import_module("nequip.data.transforms").TypeMapper
        try:
            model, deployed = deployment.load_deployed_model(
                model_path=weights_path,
                device=device,
                set_global_options="warn",
            )
            type_names = deployed[deployment.TYPE_NAMES_KEY].split()
            if len(set(type_names)) != len(type_names) or not type_names:
                raise ValueError("invalid_deployed_type_names")
            count = deployed.get("n_species")
            if count and int(count) != len(type_names):
                raise ValueError("deployed_species_count_mismatch")
            if (
                not set(species_to_type_name) <= atomic_numbers.keys()
                or set(species_to_type_name.values()) != set(type_names)
                or len(species_to_type_name) != len(type_names)
            ):
                raise ValueError("deployed_type_mapping_mismatch")
            cutoff = float(deployed[deployment.R_MAX_KEY])
            energy_scale = payload["energy_units_to_eV"]
            length_scale = payload["length_units_to_A"]
            if any(
                type(value) not in (float, int) or not math.isfinite(value) or value <= 0
                for value in (cutoff, energy_scale, length_scale)
            ):
                raise ValueError("invalid_deployed_units_or_cutoff")
            if length_scale != 1.0:
                raise ValueError("local_nequip_length_units_must_be_angstrom")
            # NequIP 0.6.2's factory filters on type names before applying its
            # symbol map. Construct its public TypeMapper for custom type names.
            transform = TypeMapper(chemical_symbol_to_type={
                symbol: type_names.index(name) for symbol, name in species_to_type_name.items()
            }, type_names=type_names)
            calculator = NequIPCalculator(
                model=model, r_max=cutoff, device=device, transform=transform,
                energy_units_to_eV=energy_scale, length_units_to_A=length_scale,
            )
            calculator._chem_compute_deployment = {
                "format": "nequip_torchscript",
                "type_names": type_names,
                "species_to_type_name": species_to_type_name,
                "energy_units_to_eV": energy_scale,
                "length_units_to_A": length_scale,
                "deployed_nequip_version": deployed.get("nequip_version") or None,
                "deployed_torch_version": deployed.get("torch_version") or None,
                "deployed_e3nn_version": deployed.get("e3nn_version") or None,
                "deployed_model_dtype": deployed.get("model_dtype") or None,
            }
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            raise ValueError("local_mlip_deployed_model_required") from exc
    else:
        raise ValueError("local_mlip_model_not_supported")
    return calculator, _package_version(model_id)


def main() -> int:
    try:
        if hasattr(os, "nice"):
            os.nice(10)
        payload = json.load(sys.stdin)
        with contextlib.redirect_stdout(sys.stderr):
            result = _run_payload(payload)
        if sys.platform in ("darwin", "linux"):
            import resource

            peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            result["worker_peak_rss_bytes"] = peak_rss * (1024 if sys.platform == "linux" else 1)
        # Do not stream half a success object before discovering a non-finite value.
        sys.stdout.write(json.dumps(result, allow_nan=False, separators=(",", ":")))
        return 0
    except Exception as exc:  # worker errors are normalized by the parent MCP process
        json.dump(
            {
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc)[:500],
                "traceback": traceback.format_exc(limit=8)[-3000:],
            },
            sys.stdout,
        )
        return 1


def weight_stat(path):
    info = Path(path).stat()
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def read_ase_frames(path, index):
    """Read the literal input with explicit formats for local handoff files."""
    from ase.io import read
    from ase.io.formats import get_compression

    # ASE 3.29 filetype checks *POSCAR* and *CONTCAR* before file magic
    # and extensions. Otherwise even a binary trajectory is opened as text.
    suffix = Path(get_compression(str(path))[0]).suffix.lower()
    fmt = {".traj": "traj", ".extxyz": "extxyz", ".xyz": "extxyz"}.get(suffix)
    return read(path, index=index, format=fmt, do_not_split_by_at_sign=True)


def artifact_stats(recipe):
    """Detect replacement around deserialization, including MatGL directory members."""
    stamps = {}
    for key in ("weights_path", "config_path"):
        if not recipe.get(key):
            continue
        path = Path(recipe[key])
        stamps[str(path)] = weight_stat(path)
        if path.is_dir():
            for item in path.rglob("*"):
                if item.is_file():
                    stamps[str(item)] = weight_stat(item)
    return stamps


def _ase_socket(fd):
    """Serve a single isolated MD/NEB worker, without importing the host ML environment."""
    import re
    import socket
    import warnings

    import numpy as np
    from ase import Atoms
    from ase.calculators.calculator import PropertyNotImplementedError

    if hasattr(os, "nice"):
        os.nice(10)
    calculator = None
    with socket.socket(fileno=fd) as connection, connection.makefile("rb") as reader:
        while line := reader.readline(128_000):
            try:
                command = json.loads(line)
                if calculator is None:
                    recipe = command["recipe"]
                    if weight_stat(recipe["weights_path"]) != recipe["verified_weight_stat"]:
                        raise ValueError("registered_mlp_weights_changed_before_load")
                    if any(
                        importlib.metadata.version(name) != version
                        for name, version in command["versions"].items()
                    ):
                        raise ValueError("model_environment_changed")
                    loaded, _ = _calculator(recipe)
                    if weight_stat(recipe["weights_path"]) != recipe["verified_weight_stat"]:
                        raise ValueError("registered_mlp_weights_changed_during_load")
                    calculator = loaded
                    resources = runtime_resources()
                    models = getattr(calculator, "models", None) or [getattr(calculator, "model", None)]
                    floating_dtypes = sorted({
                        str(parameter.dtype).removeprefix("torch.")
                        for model in models if model is not None
                        for parameter in model.parameters() if parameter.is_floating_point()
                    })
                    resources["model_parameter_dtypes"] = floating_dtypes
                    dtype = getattr(calculator, "_chem_compute_mace_node_energy_dtype", None)
                    if dtype is not None:
                        resources["mace_node_energy_dtype"] = dtype
                    reply = {
                        "device": getattr(calculator, "_chem_compute_execution_device", recipe["device"]),
                        "resources": resources,
                    }
                else:
                    row = command["geometry"]
                    atoms = Atoms(row["species"], positions=row["positions_angstrom"],
                                  cell=row["cell_angstrom"], pbc=row["pbc"])
                    atoms.calc = calculator
                    with warnings.catch_warnings(record=True) as caught:
                        values = {"forces": atoms.get_forces(apply_constraint=False),
                                  "energy": float(atoms.get_potential_energy())}
                        if command["stress"]:
                            values["stress"] = atoms.get_stress(
                                voigt=True, apply_constraint=False, include_ideal_gas=False,
                            )
                    if not all(np.isfinite(value).all() for value in values.values()):
                        raise ValueError("nonfinite_native_prediction")
                    if values["forces"].shape != (len(atoms), 3) or (
                        "stress" in values and values["stress"].shape != (6,)
                    ):
                        raise ValueError("invalid_native_prediction_shape")
                    fallback = []
                    for warning in caught:
                        message = str(warning.message)
                        if "fall back to run on the CPU" in message:
                            match = re.search(r"aten::[A-Za-z0-9_.]+", message)
                            if match:
                                fallback.append(match.group())
                    reply = {
                        "properties": {
                            key: value.tolist() if isinstance(value, np.ndarray) else value
                            for key, value in values.items()
                        },
                        "cpu_fallback_operators": fallback,
                    }
                reply["status"] = "ok"
            except (ValueError, RuntimeError, ImportError, OSError, TypeError, NotImplementedError) as exc:
                reply = {
                    "status": "blocked",
                    "code": "registered_mlp_stress_unavailable"
                    if isinstance(exc, PropertyNotImplementedError) else "registered_mlp_calculator_failed",
                    "detail": f"{type(exc).__name__}: {exc}"[:500],
                }
                if calculator is not None:
                    calculator.reset()
            connection.sendall(json.dumps(reply, allow_nan=False).encode() + b"\n")
    return 0


def _surface_points(payload, records, scan, candidates):
    """Bisect each rigid path near its lowest sampled energy, round robin."""
    from itertools import pairwise

    import numpy as np
    from scipy.spatial.transform import Rotation

    rigid = payload["rigid"]
    ids = rigid["indices"]
    image_shifts = np.asarray(rigid["image_shifts"])
    paths = scan["perturbations"]
    offsets = scan["offsets_A"]
    grids = [{0.0: offsets.index(p["z_A"]), 1.0: len(offsets) + j} for j, p in enumerate(paths)]
    for step in range(scan["surface_steps"]):
        j = step % len(paths)
        p, grid = paths[j], grids[j]
        knots = sorted(grid)

        def energy(t, grid=grid):
            return records[grid[t]]["energy_ev"]

        best = min(knots, key=energy)
        intervals = [(a, b) for a, b in pairwise(knots) if best in (a, b)]
        a, b = max(intervals, key=lambda ab: (ab[1] - ab[0], -sum(map(energy, ab))))
        t = (a + b) / 2
        if not a < t < b:
            break
        base = candidates[grid[0.0]]
        positions = np.array(base["positions"], float)
        unwrapped = positions[ids] - image_shifts
        center = np.average(unwrapped, axis=0, weights=rigid["masses"])
        lateral = t * np.array(p.get("lateral_A", [0.0, 0.0, 0.0]))
        if "rotation_vector_deg" in p:
            rotvec = t * np.asarray(p["rotation_vector_deg"], float)
            angle_fields = {"rotation_vector_deg": rotvec.tolist()}
        else:
            angle = t * p.get("angle_deg", 0)
            rotvec = angle * np.asarray(rigid["normal"])
            angle_fields = {"angle_deg": angle}
        positions[ids] = (
            Rotation.from_rotvec(rotvec, degrees=True).apply(unwrapped - center)
            + center + lateral + image_shifts
        )
        grid[t] = len(records)
        payload["refined"].append(
            dict(
                z_A=p["z_A"], **angle_fields, lateral_A=lateral.tolist(), path_index=j, fraction=t
            )
        )
        yield {**base, "candidate_id": f"frame-{len(records)}", "positions": positions.tolist()}


def _candidates(payload: Any, records: list[Any]) -> Any:
    """Use the loaded model for additional bisections near sampled energy minima."""
    from itertools import groupby

    import numpy as np

    candidates = list(payload["candidates"])
    yield from candidates
    scan = payload.get("adaptive_scan")
    if not scan:
        return
    offsets = {i: float(z) for i, z in enumerate(scan["offsets_A"])}
    payload["refined"] = []
    if scan.get("surface_steps"):
        for point in _surface_points(payload,records,scan,candidates):
            candidates.append(point)
            yield point
    while len(records) < scan["budget"]:
        indices = sorted(offsets, key=offsets.get)
        intervals = []
        start = 0
        for energy, run in groupby(indices, key=lambda index: records[index]["energy_ev"]):
            stop = start + sum(1 for _ in run)
            if start > 0 and stop < len(indices):
                before, after = indices[start - 1], indices[stop]
                if energy < min(records[before]["energy_ev"], records[after]["energy_ev"]):
                    intervals.extend([(before, indices[start]), (indices[stop - 1], after)])
            start = stop
        if not intervals:
            break
        a, b = max(intervals, key=lambda pair: (
            offsets[pair[1]] - offsets[pair[0]],
            -sum(records[k]["energy_ev"] for k in pair),
        ))
        midpoint = (offsets[a] + offsets[b]) / 2
        if not offsets[a] < midpoint < offsets[b]:
            break
        positions = np.mean([candidates[k]["positions"] for k in (a, b)], axis=0)
        offsets[len(records)] = midpoint
        candidates.append(
            {
                **candidates[0],
                "positions": positions.tolist(),
                "candidate_id": f"frame-{len(records)}",
            }
        )
        yield candidates[-1]
    payload["sampled_offsets"] = offsets


def _run_payload(payload: Any) -> Any:
    if payload.get("checkpoint_dir") and os.name == "posix":
        import fcntl

        # Distinct requests may share frames within one exact model namespace.
        path = Path(payload["checkpoint_dir"]) / ".frames.lock"
        with path.open("a") as lock:
            started = time.monotonic()
            fcntl.flock(lock, fcntl.LOCK_EX)
            waited = time.monotonic() - started
            return dict(_evaluate(payload), checkpoint_wait_seconds=waited)
    return _evaluate(payload)


def finite_json_number(value: object) -> bool:
    # JSON booleans compare equal to 0 and 1, but are not measured quantities.
    if type(value) is not int and type(value) is not float:
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        # JSON integers can exceed the range of the worker's floating-point values.
        return False


def ordered_geometry(atoms: Atoms) -> dict[str, object]:
    return {
        "species": list(atoms.symbols),
        "positions_angstrom": atoms.positions.tolist(),
        "cell_angstrom": atoms.cell.tolist(),
        "pbc": atoms.pbc.tolist(),
    }


def evaluated_thread_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(
        str(row["evaluated_threads"]) for row in records if row.get("evaluated_threads") is not None
    )
    return dict(sorted(counts.items()))


def compatible_force_units(row: Mapping[str, object]) -> bool:
    """Check explicit units before reading a forces_ev_per_angstrom array."""
    for key in ("force_unit", "force_units"):
        if key in row:
            unit = row[key]
            if not isinstance(unit, str) or unit.strip().replace(" ", "").replace("Å", "angstrom") not in (
                "eV/angstrom", "eV/A", "eV/ang", "eVangstrom^-1",
            ):
                return False
    return True


def _read_checkpoint(checkpoint, key, *, record_stress=False, geometry_sha256=None):
    envelope = json.loads(checkpoint.read_text())
    data = envelope["record"]
    if (
        envelope["key"] != key
        or hashlib.sha256((key + data).encode()).hexdigest() != envelope["sha256"]
    ):
        raise ValueError("checkpoint_digest_mismatch")
    previous = json.loads(data)
    if not isinstance(previous, dict) or not {
        "wall_seconds", "geometry", "energy_ev", "forces_ev_per_angstrom"
    } <= previous.keys():
        raise ValueError("checkpoint_record_incomplete")
    threads = previous.get("evaluated_threads")
    if threads is not None and (type(threads) is not int or threads < 1):
        raise ValueError("checkpoint_thread_count_invalid")
    # A valid envelope can still contain an incomplete native result. Check
    # before counting a hit so that a bounded retry can repair just that frame.
    geometry = previous["geometry"]
    if geometry_sha256 is not None and _checkpoint_key(geometry) != geometry_sha256:
        raise ValueError("checkpoint_geometry_mismatch")
    n = len(geometry["species"])
    if (
        not n or not finite_json_number(previous["energy_ev"])
        or previous.get("force_basis", "raw") != "raw"
        or not compatible_force_units(previous)
        or not finite_json_number(previous.get("free_energy_ev", 0))
        or not finite_json_number(previous["wall_seconds"]) or previous["wall_seconds"] < 0
        or len(geometry["pbc"]) != 3 or not all(type(value) is bool for value in geometry["pbc"])
        or any(
            len(rows) != size or any(
                len(row) != 3 or not all(map(finite_json_number, row)) for row in rows
            )
            for rows, size in (
                (previous["forces_ev_per_angstrom"], n),
                (geometry["positions_angstrom"], n),
                (geometry["cell_angstrom"], 3),
            )
        )
    ):
        raise ValueError("checkpoint_invalid_prediction")
    if record_stress:
        stress = previous["stress_tensile_ev_per_angstrom3"]
        if len(stress) != 6 or not all(map(finite_json_number, stress)):
            raise ValueError("checkpoint_invalid_stress")
    return previous


def _checkpoint_key(identity: list[object] | dict[str, object]) -> str:
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def _use_initial_score(calculator, atoms, values):
    """Serve initial ASE properties without replacing the native calculator's state."""
    from ase.calculators.calculator import PropertyNotImplementedError, compare_atoms

    initial = atoms.copy()
    native = calculator.get_property
    available = True

    def get_property(name, atoms=None, allow_calculation=True):
        nonlocal available
        if available and atoms is not None and compare_atoms(initial, atoms, tol=0):
            available = False
        if available and name == "free_energy" and name not in values:
            # FIRE/BFGS probe for a logging energy at step zero. Use ASE's
            # energy fallback when the saved prediction lacks free energy.
            raise PropertyNotImplementedError("free_energy absent from initial score")
        if available and name in values and name in calculator.implemented_properties:
            value = values[name]
            return value.copy() if hasattr(value, "copy") else value
        return native(name, atoms, allow_calculation)

    calculator.get_property = get_property
    return native


def optimizer_constraints(atoms):
    """Use the same Euclidean projection for an ASE step and its force.

    FixScaled freezes fractional components. Their Cartesian normals are
    reciprocal vectors. On a skew cell ASE's FixScaled.adjust_forces is not
    an orthogonal projector. Keep the original flags on the published frame.
    """
    from ase.constraints import FixAtoms, FixCartesian, FixedLine, FixedPlane, FixScaled

    if not any(isinstance(c, FixScaled) for c in atoms.constraints) and (
        len(atoms.constraints) <= 1
        or not all(isinstance(c, (FixAtoms, FixCartesian, FixedLine, FixedPlane)) for c in atoms.constraints)
    ):
        return atoms.constraints

    import numpy as np

    # Each row describes the intersection of Direct and Cartesian constraints.
    # Factor each distinct set of frozen axes once, not once per atom or step.
    # Oblique planes and lines need the same joint projection. Sequential
    # projections can restore motion that an earlier constraint forbade.
    directions = []
    memberships = []
    frozen = np.zeros((len(atoms), 6), dtype=bool)
    constraints = []
    for c in atoms.constraints:
        if isinstance(c, FixAtoms):
            frozen[c.get_indices(), 3:] = True
        elif isinstance(c, FixScaled):
            frozen[c.get_indices(), :3] |= c.mask
        elif isinstance(c, FixCartesian):
            frozen[c.get_indices(), 3:] |= c.mask
        elif isinstance(c, (FixedPlane, FixedLine)):
            # A line forbids both directions in its orthogonal complement.
            normals = (np.linalg.qr(c.dir[:, None], mode="complete")[0][:, 1:].T
                       if isinstance(c, FixedLine) else c.dir[None, :])
            members = np.zeros((len(atoms), len(normals)), dtype=bool)
            members[c.get_indices()] = True
            memberships.append(members)
            directions.append(normals)
        else:
            constraints.append(c)
    if memberships:
        frozen = np.column_stack([frozen, *memberships])
    axes = np.vstack([atoms.cell.complete().reciprocal(), np.eye(3), *directions])
    for flags in np.unique(frozen, axis=0):
        if not flags.any():
            continue
        indices = np.flatnonzero(np.all(frozen == flags, axis=1))
        if not flags[:3].any() and not flags[6:].any():
            constraints.append(
                FixAtoms(indices=indices) if flags[3:6].all() else FixCartesian(indices, mask=flags[3:6])
            )
            continue
        normals = axes[flags]
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        _, values, basis = np.linalg.svd(normals, full_matrices=len(normals) < 3)
        rank = np.count_nonzero(values > values[0] * max(normals.shape) * np.finfo(float).eps)
        if rank == 3:
            constraints.append(FixAtoms(indices=indices))
        elif rank == 2:
            constraints.append(FixedLine(indices, basis[-1]))
        else:
            constraints.append(FixedPlane(indices, basis[0]))
    return constraints


def _evaluate(payload: Any) -> Any:
    calculator = None
    resources = None
    graph_cutoffs = {}
    load_seconds = 0.0
    requested_device = payload.get("device", "cpu")
    package_version = (
        _package_version(payload["model_id"]) if payload.get("checkpoint_dir") else None
    )
    frames = {}
    records = []
    current_scores = {}
    duplicate_rows = {}
    fresh = 0
    rejected_checkpoints = []
    optimizer_id = payload["optimizer_id"]
    state = {
        name: value for name, value in (
            ("charge", payload.get("charge")),
            ("spin", payload.get("multiplicity")),
            ("external_field", payload.get("external_field")),
        ) if value is not None
    }
    for candidate in _candidates(payload, records):
        started = time.monotonic()
        cpu_start = time.process_time()
        checkpoint = None
        score_checkpoint = None
        atoms: Any = None
        if payload.get("content_identity"):
            # The parent already supplied ASE's ordered frame. Keep ordinary
            # cache hits independent of NumPy, ASE and optimizer import time.
            encoded = candidate["encoded_frame"]
            if "positions" in candidate:
                from ase.io.jsonio import decode, encode

                atoms = decode(encoded)
                atoms.positions[:] = candidate["positions"]
                encoded = encode(atoms)
            identity = hashlib.sha256(encoded.encode()).hexdigest()
            score_identity = _checkpoint_key([identity, state, bool(payload.get("record_stress"))])
            if optimizer_id == "none" and score_identity in current_scores:
                original = current_scores[score_identity]
                records.append(dict(
                    records[original], candidate_id=candidate["candidate_id"], reused=True,
                    calculator_evaluations=0, wall_seconds=time.monotonic() - started,
                    cpu_seconds=time.process_time() - cpu_start,
                ))
                duplicate_rows[len(records) - 1] = original
                continue
        if payload.get("checkpoint_dir"):
            if payload.get("content_identity"):
                # The native calculator sees this exact ordered geometry, arrays and state.
                score_mode = ["score", "tensile_stress"] if payload.get("record_stress") else "score"
                score_key = _checkpoint_key([package_version, score_identity, score_mode])
                score_checkpoint = Path(payload["checkpoint_dir"]) / score_key
                key = score_key
                if optimizer_id != "none":
                    mode = [
                        optimizer_id, payload["max_steps"], payload["fmax_ev_per_angstrom"],
                        payload.get("capture_trajectory", False),
                    ]
                    if payload.get("record_stress"):
                        mode = [mode, "tensile_stress"]
                    key = _checkpoint_key([package_version, score_identity, mode])
            else:
                legacy_identity = candidate
                if candidate.get("frame_sha256"):
                    legacy_identity = {"frame_sha256": candidate["frame_sha256"]}
                elif "positions" in candidate:
                    legacy_identity = {"scan_positions_angstrom": candidate["positions"]}
                key = _checkpoint_key([package_version, legacy_identity])
            checkpoint = Path(payload["checkpoint_dir"]) / key
            if checkpoint.exists():
                try:
                    expected = None
                    if optimizer_id == "none":
                        # Adaptive scans can generate new positions after decoding the frame.
                        expected = (
                            _checkpoint_key(ordered_geometry(atoms)) if atoms is not None
                            else candidate.get("geometry_sha256")
                        )
                    previous = _read_checkpoint(
                        checkpoint, key, record_stress=payload.get("record_stress"),
                        geometry_sha256=expected,
                    )
                except (ValueError, TypeError, KeyError, OverflowError):
                    rejected_checkpoints.append(candidate["candidate_id"])
                else:
                    records.append(
                        {
                            **previous,
                            "candidate_id": candidate["candidate_id"],
                            "reused": True,
                            "original_wall_seconds": previous["wall_seconds"],
                            "calculator_evaluations": 0,
                            "initial_score_reused": False,
                            "wall_seconds": time.monotonic() - started,
                            "cpu_seconds": time.process_time() - cpu_start,
                        }
                    )
                    if payload.get("content_identity") and optimizer_id == "none":
                        current_scores[score_identity] = len(records) - 1
                    continue
        if fresh >= payload.get("max_new_frames", 128):
            return dict(
                status="budget_exhausted",
                completed_frames=len(records),
                evaluated_thread_counts=evaluated_thread_counts(records),
                new_frames=fresh,
                reused_frames=len(records) - fresh,
                model_loaded=calculator is not None,
                next_candidate=candidate["candidate_id"],
                rejected_checkpoint_ids=rejected_checkpoints,
                calculator_evaluations=sum(row["calculator_evaluations"] for row in records),
            )
        import numpy as np

        fresh += 1
        if calculator is None:
            load_start = time.monotonic()
            # A wrong load must never populate the verified checkpoint namespace.
            expected = payload.get("verified_artifacts")
            if expected and artifact_stats(payload) != expected:
                raise ValueError("local_mlip_artifacts_changed_before_load")
            calculator, loaded_version = _calculator(payload)
            if expected and artifact_stats(payload) != expected:
                raise ValueError("local_mlip_artifacts_changed_during_load")
            if package_version is not None and package_version != loaded_version:
                raise ValueError("local_mlip_package_version_changed")
            package_version = loaded_version
            load_seconds = time.monotonic() - load_start
            resources = runtime_resources()
            node_energy_dtype = getattr(calculator, "_chem_compute_mace_node_energy_dtype", None)
            if node_energy_dtype is not None:
                resources["mace_node_energy_dtype"] = node_energy_dtype
            graph_cutoffs = _observed_graph_cutoffs(calculator, payload.get("model_id"))
            started = time.monotonic()
            cpu_start = time.process_time()
        structure = candidate.get("structure")
        if structure is not None:
            from ase import Atoms
            from ase.constraints import FixAtoms

            atoms = Atoms(
                symbols=structure["species"],
                scaled_positions=structure["fractional_coordinates"],
                cell=structure["lattice_angstrom"],
                pbc=structure["pbc"],
            )
            fixed = sorted({index for group in structure["constraints"] for index in group})
            if fixed:
                cast(Any, atoms.set_constraint)(cast(Any, FixAtoms)(indices=fixed))
        elif atoms is None and "encoded_frame" in candidate:
            from ase.io.jsonio import decode

            encoded = candidate["encoded_frame"]
            if (not payload.get("content_identity")
                    and hashlib.sha256(encoded.encode()).hexdigest() != candidate["frame_sha256"]):
                raise ValueError("source_frame_changed")
            atoms = decode(encoded)
        elif atoms is None:
            from ase.io.jsonio import encode

            path = candidate["path"]
            if path not in frames:
                frames[path] = (
                    read_ase_frames(path, ":")
                    if candidate.get("frame", -1) != -1
                    else [read_ase_frames(path, -1)]
                )
            atoms = frames[path][candidate.get("frame", -1)].copy()
            if candidate.get("frame_sha256") and (
                hashlib.sha256(encode(atoms).encode()).hexdigest() != candidate["frame_sha256"]
            ):
                raise ValueError("source_frame_changed")
            if "positions" in candidate:
                atoms.positions[:] = candidate["positions"]
        atoms.info.update(state)
        # Different candidates and electronic states cannot reuse ASE result caches.
        calculator.reset()
        atoms.calc = calculator
        seeded = False
        native_property = None
        initial_values = {}
        if optimizer_id != "none" and score_checkpoint is not None and score_checkpoint.is_file():
            try:
                previous = _read_checkpoint(
                    score_checkpoint, score_key, record_stress=payload.get("record_stress"),
                    geometry_sha256=_checkpoint_key(ordered_geometry(atoms)),
                )
                energy = float(previous["energy_ev"])
                dtype = previous["force_dtype"]
                if dtype not in ("float32", "float64"):
                    raise ValueError("invalid_initial_score_dtype")
                forces = np.asarray(previous["forces_ev_per_angstrom"], dtype=dtype)
                props = {"energy": energy, "forces": forces}
                if payload.get("record_stress"):
                    tensor = np.asarray(previous["stress_tensile_ev_per_angstrom3"], dtype=float)
                    if tensor.shape != (6,) or not np.isfinite(tensor).all():
                        raise ValueError("invalid_initial_stress")
                    props["stress"] = tensor
                if previous.get("free_energy_ev") is not None:
                    props["free_energy"] = float(previous["free_energy_ev"])
                if (
                    forces.shape != (len(atoms), 3) or not np.isfinite(forces).all()
                    or not all(np.isfinite(v) for k, v in props.items() if k in ("energy", "free_energy"))
                ):
                    raise ValueError("invalid_initial_score")
            except (OSError, ValueError, TypeError, KeyError, OverflowError):
                rejected_checkpoints.append(candidate["candidate_id"])
            else:
                initial_values = props
                native_property = _use_initial_score(calculator, atoms, initial_values)
                seeded = True
        optimizer_converged = None
        optimizer_steps = None
        snapshots = []
        calls = []
        first_step = []
        calculate = calculator.calculate

        atom_count = len(atoms)

        def counted(*args, calculate=calculate, calls=calls, count=atom_count, calc=calculator, **kwargs):
            calls.append(None)
            value = calculate(*args, **kwargs)
            # ASE applies constraints after get_property. A NaN on a fixed
            # atom would be zeroed there and invisible to FIRE convergence.
            for name in ("energy", "free_energy", "forces"):
                native = calc.results.get(name)
                if native is None:
                    continue
                if name == "forces" and np.shape(native) != (count, 3):
                    raise ValueError("invalid_native_prediction_shape")
                if not np.isfinite(native).all():
                    raise ValueError(f"nonfinite_native_prediction:{name}")
            return value

        calculator.calculate = counted
        if optimizer_id != "none":
            from ase.optimize import BFGS, FIRE

            atoms.set_constraint(optimizer_constraints(atoms))
            optimizer_type = {"BFGS": BFGS, "FIRE": FIRE}[optimizer_id]
            optimizer = optimizer_type(atoms, logfile=None)
            if payload.get("capture_trajectory") or seeded:
                def capture(snapshots=snapshots, atoms=atoms, calls=calls, first_step=first_step,
                            initial_values=initial_values):
                    if not first_step:
                        first_step.append(len(calls))
                    if not payload.get("capture_trajectory"):
                        return
                    active = atoms.get_forces()
                    snapshots.append(
                        {
                            "positions": atoms.positions.tolist(),
                            "active_max": float(np.linalg.norm(active, axis=1).max()),
                        }
                    )
                    # ASE applies constraints to a copy, leaving the raw vector
                    # in the calculator. Never request a separate initial score.
                    if len(snapshots) == 1:
                        values = initial_values if not calls and initial_values else atoms.calc.results
                        raw = values.get("forces")
                        if raw is not None:
                            snapshots[0]["raw_forces"] = np.asarray(raw).tolist()
                            value = values.get("energy")
                            if value is not None:
                                snapshots[0]["energy_ev"] = float(value)

                optimizer.attach(capture, interval=1)
            optimizer_converged = bool(
                optimizer.run(
                    fmax=payload["fmax_ev_per_angstrom"],
                    steps=payload["max_steps"],
                )
            )
            optimizer_steps = int(getattr(optimizer, "nsteps", 0))
        # Some ASE adapters return both properties only for a force request.
        forces = np.asarray(cast(Any, atoms.get_forces)(apply_constraint=False))
        energy = float(cast(Any, atoms.get_potential_energy)())
        if forces.shape != (len(atoms), 3):
            raise ValueError("invalid_native_prediction_shape")
        if not math.isfinite(energy) or not np.isfinite(forces).all():
            raise ValueError("nonfinite_native_prediction")
        stress = None
        if payload.get("record_stress"):
            stress = np.asarray(atoms.get_stress(
                voigt=True, apply_constraint=False, include_ideal_gas=False
            ))
            if stress.shape != (6,) or not np.isfinite(stress).all():
                raise ValueError("local_mlip_invalid_tensile_stress")
        calculator.calculate = calculate
        if native_property is not None:
            calculator.get_property = native_property
        record = {
            "calculator_evaluations": len(calls),
            "wall_seconds": time.monotonic() - started,
            "cpu_seconds": time.process_time() - cpu_start,
            "evaluated_threads": (resources or {}).get("torch_num_threads"),
            "candidate_id": candidate["candidate_id"],
            "energy_ev": energy,
            "forces_ev_per_angstrom": forces.tolist(),
            "force_dtype": str(forces.dtype),
            "force_basis": "raw",
            "force_unit": "eV/angstrom",
            "energy_unit": "eV",
            "geometry": ordered_geometry(atoms),
        }
        if requested_device == "mps":
            record["evaluated_device"] = getattr(
                calculator, "_chem_compute_execution_device", requested_device,
            )
            if "mace_node_energy_dtype" in resources:
                record["mace_node_energy_dtype"] = resources["mace_node_energy_dtype"]
        if stress is not None:
            record["stress_tensile_ev_per_angstrom3"] = stress.tolist()
        if optimizer_id == "none" and calculator.results.get("free_energy") is not None:
            record["free_energy_ev"] = float(calculator.results["free_energy"])
        if graph_cutoffs:
            record["graph_cutoffs_angstrom"] = graph_cutoffs
        deployment = getattr(calculator, "_chem_compute_deployment", None)
        if deployment is not None:
            record["deployment"] = deployment
        if optimizer_id != "none":
            record.update(
                {
                    "fractional_coordinates": cast(Any, atoms.get_scaled_positions)(
                        wrap=False
                    ).tolist(),
                    "optimizer_converged": optimizer_converged,
                    "optimizer_steps": optimizer_steps,
                    "initial_score_reused": seeded and first_step == [0],
                }
            )
        if snapshots:
            record["snapshots"] = snapshots
        if checkpoint:
            data = json.dumps(record, allow_nan=False)
            partial = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=checkpoint.parent, prefix=".frame-", suffix=".tmp",
                    delete=False,
                ) as stream:
                    partial = Path(stream.name)
                    json.dump(
                        dict(record=data, key=key, sha256=hashlib.sha256((key + data).encode()).hexdigest()),
                        stream,
                    )
                os.replace(partial, checkpoint)
            finally:
                if partial is not None:
                    partial.unlink(missing_ok=True)
        records.append(record)
        if payload.get("content_identity") and optimizer_id == "none":
            current_scores[score_identity] = len(records) - 1
    evaluated_device = records[0].get("evaluated_device", requested_device) if records else requested_device
    if resources is None:
        resources = {"torch_num_threads": None}
        if records and "mace_node_energy_dtype" in records[0]:
            resources["mace_node_energy_dtype"] = records[0]["mace_node_energy_dtype"]
    if payload.get("compact_worker_records"):
        for index, original in duplicate_rows.items():
            row = records[index]
            records[index] = {
                "reused_record_index": original,
                **{key: row[key] for key in (
                    "candidate_id", "reused", "calculator_evaluations", "wall_seconds", "cpu_seconds",
                )},
            }
    return {
        "status": "ok",
        "package_version": package_version,
        "device": evaluated_device,
        "requested_device": requested_device,
        "mps_fallback": bool(payload.get("mps_fallback", False)),
        "model_load_seconds": load_seconds,
        "model_loaded": calculator is not None,
        "rejected_checkpoint_ids": rejected_checkpoints,
        "runtime_resources": resources,
        "sampled_offsets": payload.get("sampled_offsets"),
        "refined":payload.get("refined",[]),
        "records": records,
    }


def runtime_resources() -> dict[str, Any]:
    torch = importlib.import_module("torch")
    return {
        "torch_num_threads": torch.get_num_threads(),
        "environment": {
            name: os.environ.get(name)
            for name in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "PYTORCH_ENABLE_MPS_FALLBACK",
            )
        },
    }


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--ase-socket":
        raise SystemExit(_ase_socket(int(sys.argv[2])))
    raise SystemExit(main())
