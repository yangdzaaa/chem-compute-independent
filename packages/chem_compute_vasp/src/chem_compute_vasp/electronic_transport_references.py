"""Source and coordinate matching for derived transport quantities."""

import json
from bisect import bisect_left
from collections import defaultdict

import numpy as np

from chem_compute_vasp.electronic_descriptors import unchanged, verified_file
from chem_compute_vasp.phonon_transport import read_thermal_conductivity


def lattice_artifact(root, recipe, *, cache=None):
    """Use the phonon reader's native tensor convention and verify the source revision."""
    ref = recipe["source"]
    path, stamp = verified_file(root, ref, 512_000_000, incremental=cache is not None)
    stamps = [(path, stamp)]
    spec = {
        "kappa_file": str(path.relative_to(root)),
        "thermal_conductivity_unit": recipe["unit"],
    }
    if "solver" in recipe:
        spec["solver"] = recipe["solver"]
    if cell := recipe.get("primitive_cell"):
        cell_path, cell_stamp = verified_file(root, {
            "path": cell["phono3py_yaml"], "source_sha256": cell["yaml_sha256"],
        }, 1_000_000, incremental=cache is not None)
        stamps.append((cell_path, cell_stamp))
        spec["primitive_cell"] = {**cell, "phono3py_yaml": str(cell_path.relative_to(root))}
    digest = ref["source_sha256"].lower()

    def read():
        report = read_thermal_conductivity(root, spec)
        if report["source_sha256"] != digest:
            raise ValueError("lattice_thermal_conductivity_digest_mismatch")
        return json.dumps({
            "source_sha256": digest,
            "temperatures_k": report["temperature_k"],
            "tensors_w_m_k": report["kappa_tensors_w_m_k"],
            "mesh": report["mesh"],
            "dataset": report["kappa_dataset"],
            "solver_evidence": report["solver_evidence"],
            "primitive_volume_angstrom3": report.get("primitive_cell", {}).get("primitive_volume_angstrom3"),
        }, allow_nan=False)

    key = ["transport_phono3py.v2", digest, recipe["unit"], recipe.get("solver"), spec.get("primitive_cell")]
    raw = cache.get(key, read, count=False) if cache is not None else read()
    unchanged(stamps)
    return json.loads(raw)


def lattice_series(options, artifact, direction, inactive):
    legacy = options.get("lattice_thermal_conductivity")
    native = options.get("lattice_phono3py")
    if native and legacy:
        raise ValueError("select_one_lattice_thermal_conductivity_reference")
    if native:
        if inactive:
            return (), (), "low_dimensional_lattice_normalization_unverified"
        if artifact is None:
            return (), (), "phono3py_lattice_source_unavailable"
        rotation = np.asarray(native.get("phonon_to_electronic_rotation", np.eye(3)), dtype=float)
        if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8, rtol=0)
                or not np.isclose(np.linalg.det(rotation), 1, atol=1e-8, rtol=0)):
            return (), (), "lattice_cartesian_rotation_invalid"
        if direction is None:
            return (), (), "direction_required_for_total_zt"
        phonon_direction = rotation.T @ direction
        try:
            temperatures = np.asarray(artifact["temperatures_k"], dtype=float)
            tensors = np.asarray(artifact["tensors_w_m_k"], dtype=float)
        except (KeyError, TypeError, ValueError):
            return (), (), "phono3py_lattice_tensor_invalid"
        if (temperatures.ndim != 1 or tensors.shape != (len(temperatures), 3, 3)
                or not np.isfinite(temperatures).all() or not np.isfinite(tensors).all()
                or np.any(np.diff(temperatures) <= 0)):
            return (), (), "phono3py_lattice_tensor_invalid"
        return temperatures, phonon_direction @ tensors @ phonon_direction, None
    if legacy:
        try:
            temperatures = np.asarray(legacy["temperatures_k"], dtype=float)
            values = np.asarray(legacy["values_w_m_k"], dtype=float)
        except (KeyError, TypeError, ValueError):
            return (), (), "lattice_thermal_conductivity_reference_invalid"
        if (temperatures.ndim != 1 or values.ndim != 1 or len(temperatures) != len(values)
                or not len(temperatures) or not np.isfinite(temperatures).all()
                or not np.isfinite(values).all() or np.any(temperatures < 0)
                or np.any(values < 0) or np.any(np.diff(np.sort(temperatures)) == 0)):
            return (), (), "lattice_thermal_conductivity_reference_invalid"
        order = np.argsort(temperatures)
        return temperatures[order], values[order], None
    return (), (), "lattice_thermal_conductivity_unavailable"


def bracket(axis, coordinate, *, interpolate, exact_atol=0.0):
    index = bisect_left(axis, coordinate)
    candidates = [j for j in (index - 1, index) if 0 <= j < len(axis) and abs(axis[j] - coordinate) <= exact_atol]
    if candidates:
        match = min(candidates, key=lambda j: abs(axis[j] - coordinate))
        return match, match, 0.0
    if interpolate and 0 < index < len(axis):
        return index - 1, index, (coordinate - axis[index - 1]) / (axis[index] - axis[index - 1])
    return None


class CarrierReference:
    def __init__(self, reference):
        self.series = {}
        self.interpolate = False
        if reference is None:
            return
        if (reference.get("unit") != "cm^-3" or not reference.get("source")
                or not reference.get("source_sha256")):
            raise ValueError("carrier_reference_invalid")
        self.interpolate = reference.get("interpolation") == "linear_mu"
        if self.interpolate and reference.get("energy_reference") is None:
            raise ValueError("carrier_interpolation_requires_energy_reference")
        shift = reference.get("offset_to_wannier_ev", 0.0)
        if reference.get("energy_reference") == "relative_to_fermi" and "offset_to_wannier_ev" not in reference:
            raise ValueError("carrier_fermi_reference_requires_offset")
        if reference.get("energy_reference") != "relative_to_fermi" and shift != 0:
            raise ValueError("carrier_offset_requires_relative_to_fermi_reference")
        groups = defaultdict(dict)
        for row in reference["values"]:
            temperature = row["temperature_k"]
            mu = row["chemical_potential_ev"] + shift
            concentration = row["concentration_cm3"]
            if not all(np.isfinite([mu, temperature, concentration])) or temperature <= 0 or concentration < 0:
                raise ValueError("carrier_reference_invalid_coordinate_or_concentration")
            if mu in groups[temperature]:
                raise ValueError("carrier_reference_duplicate_coordinate")
            groups[temperature][mu] = (row["carrier_type"], concentration)
        self.series = {temperature: (sorted(rows), rows) for temperature, rows in groups.items()}

    def at(self, mu, temperature):
        axis, series = self.series.get(temperature, ((), {}))
        match = bracket(axis, mu, interpolate=self.interpolate, exact_atol=1e-12)
        if match is None:
            return None, None, "unmatched"
        left, right, fraction = match
        first_type, first = series[axis[left]]
        if left == right:
            return first_type, first, "exact"
        last_type, last = series[axis[right]]
        if first_type != last_type or first_type not in {"electron", "hole", "intrinsic"}:
            return None, None, "carrier_type_changes_or_unresolved"
        return first_type, (1 - fraction) * first + fraction * last, "interpolated_mu"
