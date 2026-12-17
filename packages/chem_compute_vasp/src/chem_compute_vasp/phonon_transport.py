"""Read aggregate conductivity written by phono3py's HDF5 writer."""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from typing import Any


def _local_file(root: Path, name: str) -> Path:
    requested = Path(name)
    path = root / requested
    if (requested.is_absolute() or path.is_symlink()
            or not path.resolve().is_relative_to(root) or not path.is_file()):
        raise ValueError("phono3py_source_required_under_workdir")
    return path


def _dataset(handle, name, *, required=True):
    import h5py

    link = handle.get(name, getlink=True)
    if link is None and not required:
        return None
    if link is None:
        raise ValueError("phono3py_dataset_missing:" + name)
    if not isinstance(link, h5py.HardLink):
        raise ValueError("phono3py_external_or_linked_dataset:" + name)
    dataset = handle[name]
    if not isinstance(dataset, h5py.Dataset) or dataset.is_virtual or dataset.external:
        raise ValueError("phono3py_invalid_local_dataset:" + name)
    return dataset


def _tensor_layout(dataset, count):
    if dataset.dtype.kind not in "iuf":
        raise ValueError("phono3py_kappa_tensor_invalid")
    if dataset.shape not in {(count, 6), (count, 3, 3)}:
        raise ValueError("phono3py_kappa_shape_invalid")


def _tensor(values):
    import numpy as np

    tensor = np.asarray(values, dtype=float)
    if tensor.ndim == 2:
        # phono3py writes xx, yy, zz, yz, xz, xy.
        tensor = tensor[:, [[0, 5, 4], [5, 1, 3], [4, 3, 2]]]
    if (not np.isfinite(tensor).all()
            or not np.allclose(tensor, tensor.swapaxes(1, 2), atol=1e-10, rtol=0)):
        raise ValueError("phono3py_kappa_tensor_invalid")
    if np.any(np.linalg.eigvalsh(tensor) < -1e-10):
        raise ValueError("phono3py_kappa_tensor_not_positive_semidefinite")
    return tensor


def _selected_tensors(dataset, temperatures, spec):
    import numpy as np

    _tensor_layout(dataset, len(temperatures))
    requested = spec.get("select_temperature_k")
    recover = spec.get("allow_partial_temperatures", False)
    if requested is None:
        if recover:
            raise ValueError("phono3py_partial_requires_temperature_selection")
        return temperatures, _tensor(dataset[:]), []
    indices = np.searchsorted(temperatures, requested)
    if np.any(indices == len(temperatures)) or not np.array_equal(temperatures[indices], requested):
        raise ValueError("phono3py_requested_temperature_missing")
    if not recover:
        order = np.argsort(indices)
        tensors = _tensor(dataset[indices[order]])[np.argsort(order)]
        return temperatures[indices], tensors, []
    selected, tensors, retry = [], [], []
    for index in indices:
        temperature = float(temperatures[index])
        try:
            tensor = _tensor(dataset[index:index + 1])[0]
        except (OSError, ValueError) as exc:
            retry.append({"temperature_k": temperature, "dataset_row": int(index),
                          "reason": "phono3py_conductivity_row_unreadable" if isinstance(exc, OSError) else str(exc)})
        else:
            selected.append(temperature)
            tensors.append(tensor)
    return np.asarray(selected), np.asarray(tensors).reshape(-1, 3, 3), retry


def _scalar(handle, name):
    dataset = _dataset(handle, name, required=False)
    if dataset is None:
        return None
    if dataset.shape != () or dataset.dtype.kind not in "iuf":
        raise ValueError("phono3py_expected_scalar:" + name)
    return dataset[()]


def _transport_arrays(handle, spec):
    import numpy as np

    if any(name in handle for name in ("grid_point", "band_index")):
        raise ValueError("phono3py_requires_aggregate_transport_file")
    temperature_data = _dataset(handle, "temperature")
    if (temperature_data.ndim != 1 or temperature_data.dtype.kind not in "iuf"
            or not 0 < temperature_data.shape[0] <= 4096):
        raise ValueError("phono3py_temperature_grid_invalid")
    temperatures = np.asarray(temperature_data, dtype=float)
    if not np.isfinite(temperatures).all() or np.any(temperatures < 0) or np.any(np.diff(temperatures) <= 0):
        raise ValueError("phono3py_temperature_grid_invalid")
    if "expected_temperature_k" in spec and temperatures.tolist() != spec["expected_temperature_k"]:
        raise ValueError("phono3py_temperature_grid_mismatch")
    mesh_data = _dataset(handle, "mesh", required=False)
    mesh = None
    if mesh_data is not None:
        if mesh_data.shape != (3,) or mesh_data.dtype.kind not in "iu" or np.any(mesh_data[:] < 1):
            raise ValueError("phono3py_mesh_invalid")
        mesh = mesh_data[:].tolist()
    if "expected_mesh" in spec and mesh != spec["expected_mesh"]:
        raise ValueError("phono3py_mesh_mismatch")
    return temperatures, mesh


def _selection(handle, spec, temperatures):
    import numpy as np

    rta = _dataset(handle, "kappa_RTA", required=False)
    primary = _dataset(handle, "kappa")
    sigma = _scalar(handle, "sigma")
    cutoff = _scalar(handle, "sigma_cutoff_width")
    if any(value is not None and (not math.isfinite(value) or value <= 0) for value in (sigma, cutoff)):
        raise ValueError("phono3py_smearing_invalid")
    if "expected_sigma_thz" in spec and spec["expected_sigma_thz"] != sigma:
        raise ValueError("phono3py_sigma_mismatch")
    if "expected_sigma_cutoff_width" in spec and spec["expected_sigma_cutoff_width"] != cutoff:
        raise ValueError("phono3py_sigma_cutoff_mismatch")
    solver = spec.get("solver")
    if solver == "lbte" and rta is None:
        raise ValueError("phono3py_lbte_companion_dataset_missing")
    if solver == "lbte":
        _tensor_layout(rta, len(temperatures))
    if solver == "rta" and rta is None:
        raise ValueError("phono3py_rta_dataset_unverified")
    if solver == "rta" and rta is not None:
        dataset, dataset_name, solver_evidence = rta, "kappa_RTA", "lbte_rta_companion"
    else:
        dataset, dataset_name = primary, "kappa"
        solver_evidence = "lbte_with_rta_companion" if rta is not None else "primary_solver_unverified"
    temperatures, tensors, retry = _selected_tensors(dataset, temperatures, spec)
    report = {
        "temperature_k": temperatures.tolist(), "kappa_tensors_w_m_k": tensors.tolist(),
        "kappa_dataset": dataset_name, "solver_requested": solver,
        "solver_evidence": solver_evidence, "sigma_thz": None if sigma is None else float(sigma),
        "sigma_cutoff_width": None if cutoff is None else float(cutoff),
    }
    if retry:
        report.update(retry_temperatures=retry, status="partial" if len(temperatures) else "unavailable")
    if "cartesian_direction" in spec:
        direction = np.asarray(spec["cartesian_direction"], dtype=float)
        if direction.shape != (3,) or not np.isfinite(direction).all() or not np.any(direction):
            raise ValueError("phono3py_cartesian_direction_invalid")
        direction /= np.max(np.abs(direction))
        direction /= np.linalg.norm(direction)
        projected = direction @ tensors @ direction
        if not np.isfinite(projected).all():
            raise ValueError("phono3py_directional_conductivity_outside_numeric_range")
        report.update(cartesian_unit_direction=direction.tolist(), directional_kappa_w_m_k=projected.tolist())
    return report


def _bound_cell(workdir, binding, digest):
    import numpy as np
    import yaml

    if binding["kappa_sha256"].lower() != digest:
        raise ValueError("phono3py_conductivity_digest_mismatch")
    source = _local_file(workdir, binding["phono3py_yaml"])
    raw = source.read_bytes()
    cell_digest = hashlib.sha256(raw).hexdigest()
    if cell_digest != binding["yaml_sha256"].lower():
        raise ValueError("phono3py_cell_digest_mismatch")
    try:
        metadata = yaml.safe_load(raw)
        unit = metadata["physical_unit"]["length"]
        lattice = np.asarray(metadata["primitive_cell"]["lattice"], dtype=float)
    except (yaml.YAMLError, KeyError, TypeError) as exc:
        raise ValueError("phono3py_primitive_cell_missing") from exc
    if str(unit).lower() != "angstrom" or lattice.shape != (3, 3) or not np.isfinite(lattice).all():
        raise ValueError("phono3py_primitive_cell_invalid")
    volume = float(abs(np.linalg.det(lattice)))
    expected, tolerance = binding["volume_angstrom3"], binding["volume_tolerance_angstrom3"]
    if (not 0 < volume < math.inf or not 0 < expected < math.inf or not 0 <= tolerance < math.inf
            or abs(volume - expected) > tolerance):
        raise ValueError("phono3py_primitive_volume_mismatch")
    return {"status": "caller_bound_artifacts", "source": str(source), "sha256": cell_digest,
            "primitive_lattice_angstrom": lattice.tolist(), "primitive_volume_angstrom3": volume}


def read_thermal_conductivity(workdir: Path, spec: dict[str, Any]) -> dict[str, Any]:
    """Return mesh, solver and transport data from a stable local artifact."""
    import h5py

    source = _local_file(workdir, spec["kappa_file"])
    unit = spec["thermal_conductivity_unit"]
    if unit != "W/m/K":
        raise ValueError("phono3py_thermal_conductivity_unit_must_be_W_per_m_K")
    binding = spec.get("primitive_cell")
    try:
        with source.open("rb") as stream:
            before = os.fstat(stream.fileno())
            with h5py.File(stream, "r") as handle:
                temperatures, mesh = _transport_arrays(handle, spec)
                report = _selection(handle, spec, temperatures)
                gamma_present = _dataset(handle, "gamma", required=False) is not None
                if binding is not None:
                    cell_digest = handle.attrs.get("chem_compute_primitive_sha256")
                    if cell_digest is not None and (
                        not isinstance(cell_digest, str) or cell_digest != binding["yaml_sha256"].lower()
                    ):
                        raise ValueError("phono3py_native_primitive_binding_mismatch")
            stream.seek(0)
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            after = source.stat()
            fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
            if any(getattr(before, field) != getattr(after, field) for field in fields):
                raise ValueError("phono3py_source_changed_during_read")
    except OSError as exc:
        raise ValueError("phono3py_hdf5_unreadable") from exc
    report.update(
        status=report.get("status", "review"), source=str(source), source_sha256=digest, mesh=mesh,
        thermal_conductivity_unit=unit, scattering_rate_dataset_present=gamma_present,
        scattering_rate_scope="dataset_present_without_unit_interpretation" if gamma_present else "unavailable",
        scientific_qualification_status="not_evaluated",
    )
    if binding is not None:
        report["primitive_cell"] = _bound_cell(workdir, binding, digest)
    return report
