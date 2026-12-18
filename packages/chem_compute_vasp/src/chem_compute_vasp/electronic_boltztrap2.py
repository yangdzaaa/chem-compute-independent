"""Read numeric observables from BoltzTraP2's native .btj result."""

import json
import lzma
import math

import numpy as np
from scipy.constants import physical_constants

from chem_compute_vasp.electronic_transport_tensors import conductivity_dissipation

_TENSOR_AXES = [left + right for left in "xyz" for right in "xyz"]
_HARTREE_EV = physical_constants["Hartree energy in eV"][0]
_MAX_JSON_BYTES = 128_000_000


def _array(value, name):
    try:
        if isinstance(value, dict):
            array_type = value.get("array_type")
            if (value.get("BoltzTraP2_type") != "Array" or not isinstance(array_type, str)
                    or not array_type.startswith(("NumPy/float", "NumPy/int", "NumPy/uint", "NumPy/bool"))):
                raise ValueError
            value = value["data"]
        result = np.asarray(value, dtype=float)
        if not np.isfinite(result).all():
            raise ValueError
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("boltztrap2_invalid_array:" + name) from exc
    return result


def _read(path):
    if path.suffix != ".btj":
        raise ValueError("boltztrap2_native_btj_required")
    try:
        with lzma.open(path, "rb") as stream:
            raw = stream.read(_MAX_JSON_BYTES + 1)
        if len(raw) > _MAX_JSON_BYTES:
            raise ValueError("boltztrap2_decompressed_size_limit")
        payload = json.loads(raw)
    except (OSError, EOFError, lzma.LZMAError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("boltztrap2_btj_unreadable") from exc
    if not isinstance(payload, list) or len(payload) != 13 or not isinstance(payload[-1], dict):
        raise ValueError("boltztrap2_result_layout_unrecognized")
    metadata = payload[-1]
    if metadata.get("format_version") not in ("0.2", "0.3"):
        raise ValueError("boltztrap2_result_version_unrecognized")
    if metadata.get("scattering_model") != "uniform_tau":
        raise ValueError("boltztrap2_scattering_model_requires_uniform_tau")

    dft, fermi, temperatures, _, potentials = payload[:5]
    temperatures, potentials = _array(temperatures, "temperature"), _array(potentials, "chemical_potential")
    if temperatures.ndim != 1 or not temperatures.size or np.any(temperatures <= 0):
        raise ValueError("boltztrap2_invalid_temperature_grid")
    if potentials.ndim == 1:
        potentials = np.broadcast_to(potentials, (len(temperatures), len(potentials)))
    if (potentials.ndim != 2 or potentials.shape[0] != len(temperatures)
            or not 0 < potentials.size <= 100_000):
        raise ValueError("boltztrap2_invalid_chemical_potential_grid")
    ev = potentials.ravel() * _HARTREE_EV
    if not np.isfinite(ev).all():
        raise ValueError("boltztrap2_invalid_chemical_potential_grid")
    coordinates = list(zip(ev, np.repeat(temperatures, potentials.shape[1]), strict=True))
    if len(set(coordinates)) != len(coordinates):
        raise ValueError("boltztrap2_duplicate_grid_coordinate")
    fermi = _array(fermi, "fermi") * _HARTREE_EV
    if fermi.ndim or not np.isfinite(fermi):
        raise ValueError("boltztrap2_invalid_fermi")
    if not isinstance(dft, dict) or dft.get("BoltzTraP2_type") != "DFTData":
        raise ValueError("boltztrap2_dft_metadata_missing")
    atoms = dft.get("atoms")
    if not isinstance(atoms, dict) or atoms.get("BoltzTraP2_type") != "Atoms":
        raise ValueError("boltztrap2_cell_missing")
    cell = _array(atoms.get("cell"), "cell")
    volume = abs(float(np.linalg.det(cell))) if cell.shape == (3, 3) else 0
    if not 0 < volume < math.inf:
        raise ValueError("boltztrap2_cell_invalid")
    pbc = _array(atoms.get("pbc"), "periodicity")
    if pbc.shape != (3,) or not np.all(pbc == 1):
        raise ValueError("boltztrap2_requires_three_dimensional_cell")

    tensors = {}
    issues = {}
    carrier = None
    try:
        count = _array(payload[5], "negative_electron_count")
        neutral = _array(dft.get("nelect"), "neutral_electron_count")
        if count.shape != potentials.shape or neutral.ndim or neutral <= 0 or np.any(count > 0):
            raise ValueError("boltztrap2_carrier_count_shape_or_sign_invalid")
        concentration = (count.ravel() + neutral) / (volume * 1e-24)
        if not np.isfinite(concentration).all():
            raise ValueError("boltztrap2_carrier_concentration_invalid")
        carrier = {
            "neutral_electron_count_cell": float(neutral),
            "signed_concentration_cm3": concentration.tolist(),
        }
    except ValueError as exc:
        issues["carrier_count"] = str(exc)
    for name, raw_tensor in zip(("conductivity", "seebeck", "open_circuit_kappa"), payload[8:11], strict=True):
        try:
            tensor = _array(raw_tensor, name)
            if tensor.shape != (*potentials.shape, 3, 3):
                raise ValueError("boltztrap2_tensor_shape_mismatch:" + name)
            tensors[name] = tensor.reshape(-1, 9).tolist()
        except ValueError as exc:
            issues[name] = str(exc)
    return {
        "coordinates": [{"chemical_potential_ev": mu, "temperature_k": temperature} for mu, temperature in coordinates],
        "tensors": tensors, "issues": issues, "format_version": metadata["format_version"],
        "cell_angstrom": cell.tolist(), "volume_angstrom3": volume, "fermi_ev": float(fermi),
        "carrier": carrier,
    }


def transport(path, item, *, digest, cache=None):
    tau = item.get("relaxation_time_fs")
    if tau is not None and (not math.isfinite(tau) or tau <= 0 or tau * 1e-15 <= 0):
        raise ValueError("boltztrap2_relaxation_time_invalid")
    def read():
        return json.dumps(_read(path), allow_nan=False, separators=(",", ":"))

    raw = cache.get(["boltztrap2_native.v2", digest, path.suffix], read, count=False) if cache is not None else read()
    data = json.loads(raw)
    issues = data["issues"]
    tensors = {}
    unscaled = {}
    for name, values in data["tensors"].items():
        if name == "seebeck":
            tensors[name] = dict(unit="V/K", values=values)
            continue
        unit = "S/m" if name == "conductivity" else "W/(m K)"
        if tau is None:
            unscaled[name] = dict(unit=unit + "/s", values=values)
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            scaled = np.asarray(values) * (tau * 1e-15)
        if np.isfinite(scaled).all():
            tensors[name] = dict(unit=unit, values=scaled.tolist())
        else:
            issues[name] = "boltztrap2_relaxation_time_scaling_overflow"
    for table in list(tensors.values()) + list(unscaled.values()):
        table.update(axes=_TENSOR_AXES, source_sha256=digest)
    quality = conductivity_dissipation(tensors["conductivity"], tuple("xyz")) if "conductivity" in tensors else None
    if quality and quality["row_counts"].get("indefinite"):
        issues["conductivity_dissipation"] = "indefinite_conductivity"
    if tau is None:
        issues["relaxation_time"] = "boltztrap2_constant_relaxation_time_required_for_absolute_transport"
    carrier_reference = None
    if carrier := data["carrier"]:
        carrier_reference = {
            "unit": "cm^-3", "source": "BoltzTraP2 native .btj", "source_sha256": digest,
            "energy_reference": "backend_native", "normalization": {
                "neutral_electron_count_cell": carrier["neutral_electron_count_cell"],
                "volume_angstrom3": data["volume_angstrom3"],
                "signed_carrier_convention": "positive_doped_holes",
            },
            "values": [
                {**coordinate, "carrier_type": "hole" if concentration > 0 else "electron" if concentration < 0 else "intrinsic",
                 "concentration_cm3": abs(concentration)}
                for coordinate, concentration in zip(data["coordinates"], carrier["signed_concentration_cm3"], strict=True)
            ],
        }
    return {
        "response_status": "partial" if issues else "observed",
        "convergence_status": "not_assessed",
        "scientific_qualification": "not_established",
        "backend": "BoltzTraP2",
        "result_format_version": data["format_version"],
        "relaxation_time_model": "constant" if tau is not None else "uniform_tau_unscaled",
        "relaxation_time_fs": tau,
        "relaxation_time_source": "caller_declared" if tau is not None else None,
        "relaxation_time_reason": issues.get("relaxation_time"),
        "chemical_potential_reference": "native BoltzTraP2 absolute energy (Hartree converted to eV)",
        "fermi_ev_as_reported": data["fermi_ev"],
        "cell_angstrom_as_reported": data["cell_angstrom"],
        "volume_angstrom3_as_reported": data["volume_angstrom3"],
        "_native_carrier_reference": carrier_reference,
        "open_circuit_thermal_conductivity_computed": False,
        "conductivity_dissipation": quality,
        "two_dimensional_nonperiodic_axis_as_reported": None,
        "periodicity_mode": "three_dimensional_cell_reported",
        "coordinates": data["coordinates"],
        "table_rows": len(data["coordinates"]),
        "transport": tensors,
        "transport_per_relaxation_time": unscaled,
        "issues": issues,
    }
